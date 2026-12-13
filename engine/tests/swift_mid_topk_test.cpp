#include "strata/core/swift_mid_topk.hpp"
#include "strata/core/device_hits_plan.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>

using namespace strata::core;
#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using C = SwiftMidTopK;
    const auto fixed = C::parse("6", nullptr);
    const auto mass = C::parse(nullptr, "0.92");
    const auto mass_hi = C::parse(nullptr, "0.9999");
    REQUIRE(!C::parse(nullptr, nullptr).enabled());
    REQUIRE(!C::parse("6", "0.92").enabled());
    for (const char* v : {"0", "5", "7", "8", "6x", "6 ", " 6", "\t6"}) REQUIRE(!C::parse(v, nullptr).enabled());
    for (const char* v : {"0", "0.91", "1", "1.0", "nan", "Inf", "-0.95", "0.92x", " 0.92", "\t0.95", "0.95 "})
        REQUIRE(!C::parse(nullptr, v).enabled());
    REQUIRE(fixed.enabled() && mass.enabled() && mass_hi.enabled());
    REQUIRE(!C{std::numeric_limits<float>::quiet_NaN()}.enabled());
    REQUIRE(!C{std::numeric_limits<float>::infinity()}.enabled());
    REQUIRE(!C{-0.95f}.enabled());
    REQUIRE(C::geometry(40, 256, 8, 2048, 512));
    REQUIRE(!C::geometry(48, 256, 8, 2048, 512));
    REQUIRE(!C::geometry(40, 512, 8, 2048, 512));
    REQUIRE(!C::geometry(40, 256, 10, 2048, 512));
    REQUIRE(!C::geometry(40, 256, 8, 4096, 512));
    REQUIRE(!C::geometry(40, 256, 8, 2048, 1024));
    int count = 0;
    for (int l = -1; l <= 40; ++l) {
        REQUIRE(C::middle(l) == (l >= 6 && l < 34));
        count += C::middle(l);
    }
    REQUIRE(count == 28);
    // Null pointer and negative index safety
    REQUIRE(fixed.prune(nullptr) == 8);
    REQUIRE(mass.prune(nullptr) == 8);
    using Row = std::array<float, 8>;
    const Row equal{.125f,.125f,.125f,.125f,.125f,.125f,.125f,.125f};
    Row w = equal;
    REQUIRE(!C::skip(w.data(), -1) && !C::skip(w.data(), -8) && !C::skip(w.data(), -3));
    REQUIRE(mass.prune(w.data()) == 8 && w == equal);
    REQUIRE(fixed.prune(w.data()) == 6);
    REQUIRE(w[6] == 0 && w[7] == 0 && std::abs(w[0] - 1.f/6) < 1e-6f);
    w.fill(.0625f); // the selected mass need not be normalized to one
    REQUIRE(fixed.prune(w.data()) == 6 && std::abs(w[0] * 6 - .5f) < 1e-6f);
    auto copy_low = w;
    REQUIRE(C{}.prune(w.data()) == 8 && w == copy_low);
    w = {.8f,.1f,.04f,.02f,.01f,.01f,.01f,.01f};
    REQUIRE(mass.prune(w.data()) == 5 && w[5] == 0);
    w = {.3f,.2f,.16f,.11f,.08f,.07f,.05f,.03f};
    REQUIRE(mass.prune(w.data()) == 6);
    // k = 7 boundary: first 6 sum to 0.90 < 0.92, first 7 sum to 0.96 >= 0.92
    w = {.25f,.20f,.15f,.12f,.10f,.08f,.06f,.04f};
    REQUIRE(mass.prune(w.data()) == 7 && w[6] > 0.f && w[7] == 0.f);
    // Trailing zeros already present: kept weights stay bit-exact
    const Row sparse{.4f,.25f,.15f,.12f,.08f,0.f,0.f,0.f};
    w = sparse;
    REQUIRE(fixed.prune(w.data()) == 6 && std::memcmp(w.data(), sparse.data(), 6 * sizeof(float)) == 0 && w[6] == 0.f && w[7] == 0.f);
    w = sparse;
    REQUIRE(mass.prune(w.data()) == 5 && std::memcmp(w.data(), sparse.data(), 5 * sizeof(float)) == 0 && w[5] == 0.f);
    // Tiny positive subnormals / underflow safety
    w = {1e-38f,1e-38f,1e-38f,1e-38f,1e-38f,1e-38f,1e-38f,1e-38f};
    REQUIRE(fixed.prune(w.data()) == 6 && w[6] == 0.f && w[7] == 0.f && std::isfinite(w[0]));
    for (auto bad : {Row{}, Row{.2f,.3f,.1f,.1f,.1f,.1f,.05f,.05f},
                     Row{.4f,.3f,.1f,.1f,.1f,.1f,.1f,-.2f},
                     Row{1.1f,.0f,.0f,.0f,.0f,.0f,.0f,.0f},
                     Row{std::numeric_limits<float>::infinity()},
                     Row{std::numeric_limits<float>::quiet_NaN()}}) {
        const auto copy = bad;
        REQUIRE(fixed.prune(bad.data()) == 8 && std::memcmp(bad.data(), copy.data(), sizeof bad) == 0);
    }
    std::mt19937 rng(1);
    for (int i = 0; i < 10000; ++i) {
        Row a;
        for (auto& x : a) x = float(rng() % 10000 + 1);
        std::sort(a.rbegin(), a.rend());
        float total = 0;
        for (float x : a) total += x;
        for (auto& x : a) x /= total;
        w = a;
        const int kept = mass.prune(w.data());
        REQUIRE(kept >= 5 && kept <= 8);
        double sum = 0, orig = 0;
        for (int r = 0; r < 8; ++r) {
            sum += w[r];
            if (r < kept) orig += a[r];
            REQUIRE((w[r] > 0) == (r < kept));
        }
        REQUIRE(std::abs(sum - 1) < 1e-6 && orig >= .92 - 1e-6);
        REQUIRE(kept == 5 || orig - a[kept - 1] <= .92 + 1e-6);
        if (kept == 8) REQUIRE(w == a);
    }
    // One expert can be dropped for token A and still resident & active for B.
    // Exercise real grouped hit-plan offsets with two cold and two hot drops.
    int32_t ids[16] = {0,1,2,3,4,5,6,7, 6,1,2,3,4,5,0,7};
    float weights[16];
    std::fill_n(weights, 16, .125f);
    fixed.prune(weights);
    fixed.prune(weights + 8);
    int32_t res[8] = {0,1,2,3,4,-1,5,-1};
    int32_t filtered[16];
    int cold = 0, drops = 0;
    for (int i = 0; i < 16; ++i) {
        REQUIRE(!C::skip(nullptr, i));
        const bool skip = C::skip(weights, i);
        filtered[i] = skip ? -1 : ids[i]; // mirror the GPU's internal hit predicate
        drops += skip;
        cold += !skip && res[ids[i]] < 0;
    }
    alignas(8) int32_t plan[192]{};
    build_device_hits_plan(filtered, 16, 8, res, 8, 4096, nullptr, 16, plan, 16);
    REQUIRE(plan[0] == 6 && plan[1] == 10 && cold == 2 && drops == 4);
    const int32_t* dst = plan + 4 + 17;
    const int32_t* tok = dst + 16;
    for (int i = 0; i < 10; ++i) {
        REQUIRE(!C::skip(weights, dst[i]) && tok[i] == dst[i] / 8 && res[ids[dst[i]]] >= 0);
    }
    std::puts("swift_mid_topk: OK (10000 rows + 2-token mixed residency + edge hardening)");
}
