// Host proof of exact row coverage and single-source staging for
// ordinary Swift paired Down CTA dispatch.
#include "strata/kernels/hc_down_pair.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace h = strata::kernels::hc_down_pair;

void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "%s\n", msg); std::exit(1); }
}

int main() {
    check(h::can_pair(true, true, 1, 2048, 4, 256, 2), "exact gfx1101 Swift shape with opt-in");
    check(!h::can_pair(false, true, 1, 2048, 4, 256, 2), "default-off");
    check(!h::can_pair(true, false, 1, 2048, 4, 256, 2), "another device");
    check(!h::can_pair(true, true, 2, 2048, 4, 256, 2), "a verifier window wider than one");
    check(!h::can_pair(true, true, 1, 2560, 4, 320, 2), "another geometry");
    check(!h::can_pair(true, true, 1, 2048, 4, 256, 1), "explicit one-row-per-wave control");

    for (bool injection : {false, true}) {
        std::array<bool, 260> stock{};
        std::array<bool, 260> paired{};
        const int rows = 256 + (injection ? 4 : 0), slices = 8;
        uint64_t norm_requested[2]{};
        int active_waves[2]{};
        for (bool pair : {false, true}) {
            auto& outputs = pair ? paired : stock;
            const int waves = h::wave_count(pair);
            check(waves == (pair ? 16 : 8), "8 original waves or 16 combined ones");
            const int groups = h::group_count(rows, 2, waves);
            check(groups == (pair ? 8 : 16) + int(injection), "no dormant final group without inject");
            for (int block = 0; block < groups; ++block) {
                int producers = 0;
                for (int thread = 0; thread < waves * 32; ++thread) {
                    const bool stage = h::stage_lane(pair, thread);
                    check(stage == (thread < 256), "unchanged staging lanes, including the RMS tree");
                    if (stage) ++producers;
                }
                check(producers == 256, "same norm/R/sum stage thread lanes, once per CTA");
                norm_requested[pair] += uint64_t(producers) * 4 * sizeof(float) * slices;
                for (int wave = 0; wave < waves; ++wave) {
                    const int first = h::first_row(block, wave, 2, waves);
                    if (first >= rows) continue;
                    ++active_waves[pair];
                    for (int r : {first, first + 1}) {
                        check(r < rows && !outputs[r], "each output row is owned exactly once");
                        outputs[r] = true;
                    }
                }
            }
        }
        check(stock == paired && active_waves[0] == active_waves[1] && active_waves[0] == rows / 2,
              "active waves and row writers are unchanged");
        for (int i = 0; i < rows; ++i) check(paired[i], "no row or inject hole");
        check(norm_requested[0] - norm_requested[1] == 262144, "exact fetched w_norm footprint delta per half");
    }
    std::puts("HC Down paired CTA: every row, injection tail, 256 norm producer lanes, and 262144 B avoided per half");
}
