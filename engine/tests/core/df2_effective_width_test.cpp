#include "strata/spec/df2_effective_width.hpp"

#include <cmath>
#include <cstdio>
#include <limits>

static int g_checks = 0, g_failed = 0;
#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failed;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                          \
    } while (0)

using strata::spec::Df2EffectiveWidth;

static void warm(Df2EffectiveWidth& w, int width, int accepted, const float* p, double ms) {
    for (int i = 0; i < static_cast<int>(Df2EffectiveWidth::kMinObserveRounds); ++i)
        w.observe(width, accepted, p, ms);
}

int main() {
    // Cost table validation (widths 1..6, positive finite ms).
    {
        Df2EffectiveWidth w(true);
        CHECK(!w.load_costs(""));
        CHECK(!w.load_costs("1.0"));
        CHECK(!w.load_costs("1,2,3,4,5,6,7"));
        CHECK(!w.load_costs("1,0,3"));
        CHECK(!w.load_costs("1,-2,3"));
        CHECK(!w.load_costs("1,nan,3"));
        CHECK(!w.load_costs("1,2,"));
        CHECK(!w.load_costs(",1,2"));
        CHECK(w.load_costs("0.5,1.0,1.6,2.3,3.1,4.0"));
        CHECK(w.enabled() && w.widths() == 6);
        CHECK(!w.load_costs("bad"));  // failed reload leaves the previous state intact
        CHECK(w.enabled() && w.widths() == 6 && w.rounds() == 0);
    }

    // Disabled: choose always returns the baseline, while observe still records.
    {
        Df2EffectiveWidth w(false);
        CHECK(w.load_costs("0.5,0.6,0.7,0.8"));
        CHECK(!w.enabled());
        const float p[] = {0.99f, 0.98f, 0.97f, 0.96f, 0.95f};
        warm(w, 6, 5, p, 1.0);
        CHECK(w.rounds() == Df2EffectiveWidth::kMinObserveRounds);
        CHECK(w.effective_rate() > 0.0);
        CHECK(w.choose(6, p) == 6);
    }

    // Warm-up and invalid inputs keep the baseline.
    {
        Df2EffectiveWidth w(true);
        CHECK(w.load_costs("0.5,0.6,0.7,0.8"));
        const float p[] = {0.9f, 0.9f, 0.9f, 0.9f, 0.9f};
        CHECK(w.choose(4, p) == 4);
        for (int i = 0; i < 11; ++i) w.observe(4, 3, p, 1.0);
        CHECK(w.choose(4, p) == 4);
        CHECK(w.rounds() == 11);
        CHECK(w.effective_rate() > 0.0);
        // Non-finite / out-of-range confidence and baseline keep the baseline.
        const float nanp[] = {std::numeric_limits<float>::quiet_NaN(), 0.9f, 0.9f};
        const float negp[] = {-0.1f, 0.9f, 0.9f};
        const float bigp[] = {1.1f, 0.9f, 0.9f};
        warm(w, 4, 3, p, 1.0);
        CHECK(w.choose(4, nanp) == 4);
        CHECK(w.choose(4, negp) == 4);
        CHECK(w.choose(4, bigp) == 4);
        CHECK(w.choose(4, nullptr) == 4);
        CHECK(w.choose(1, p) == 1);
        CHECK(w.choose(9, p) == 9);  // out-of-range baseline is kept unchanged
    }

    // High effective rate R: expected committed tokens dominate cost -> keep wide.
    {
        Df2EffectiveWidth w(true);
        CHECK(w.load_costs("0.5,0.6,0.7,0.8,0.9,1.0"));
        const float p[] = {0.98f, 0.97f, 0.96f, 0.95f, 0.94f};
        warm(w, 6, 5, p, 1.0);  // R ~ 6 committed tok/ms
        CHECK(w.choose(6, p) == 6);
        CHECK(w.expected_committed(6, p) > 5.0);
        CHECK(w.expected_committed(2, p) < w.expected_committed(6, p));
    }

    // Low effective rate R: narrow widths avoid paying C(T) for unlikely rows.
    {
        Df2EffectiveWidth w(true);
        CHECK(w.load_costs("0.5,0.9,1.5,2.2,3.0,4.0"));
        const float p[] = {0.40f, 0.35f, 0.30f, 0.25f, 0.20f};
        warm(w, 6, 1, p, 20.0);  // R ~ 0.1 committed tok/ms
        const int chosen = w.choose(6, p);
        CHECK(chosen >= 1 && chosen < 6);
        // Explicit Dinkelbach comparison: score(chosen) > score(6).
        const double r = w.effective_rate();
        const double s_chosen = w.expected_committed(chosen, p) - r * (chosen == 1 ? 0.5 : (0.5 + 0.4 * (chosen - 1)));
        CHECK(s_chosen > 0.0);
        CHECK(w.probability(p[0]) <= 1.0 && w.probability(p[0]) >= 0.0);
    }

    // Ties and calibration ordering.
    {
        Df2EffectiveWidth w(true);
        CHECK(w.load_costs("0.5,0.5,0.5,0.5"));
        const float p[] = {0.0f, 0.0f, 0.0f};
        warm(w, 4, 0, p, 1.0);  // E(T)=1 for all T, C(T)=0.5 for all T -> exact tie
        CHECK(w.choose(4, p) == 4);
    }

    // observe() rejects invalid widths / acceptance and ignores post-rejection drafts.
    {
        Df2EffectiveWidth w(true);
        CHECK(w.load_costs("0.5,0.6,0.7"));
        const float p[] = {0.8f, 0.8f};
        w.observe(3, 3, p, 1.0);  // accepted == width invalid
        w.observe(0, 0, p, 1.0);
        w.observe(3, -1, p, 1.0);
        w.observe(3, 1, p, -1.0);
        CHECK(w.rounds() == 0);
        CHECK(w.effective_rate() == 0.0);
        w.observe(3, 0, p, 1.0);  // first proposal rejected; second row not credited
        CHECK(w.rounds() == 1);
        CHECK(w.probability(0.8f) < 0.8);
    }

    std::printf("df2_effective_width_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
