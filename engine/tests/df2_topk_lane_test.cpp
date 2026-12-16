#include "strata/kernels/df2_topk_lane.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    constexpr float inf = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    std::mt19937 r(0x7391);
    int cases = 0;
    for (int n : {1, 15, 16, 17, 31, 32, 63, 64, 255, 256, 257, 511, 965, 2049, 4095, 4096})
    for (int trial = 0; trial < 256; ++trial) {
        std::vector<float> values(n);
        for (float& f : values) {
            float mix[] = {-inf, inf, nan, -0.f, 0.f, float(int32_t(r() % 101) - 50)};
            f = trial == 0 ? -inf : trial == 1 ? -0.f :
                trial < 128 ? mix[r() % std::size(mix)] : float(int32_t(r() % 100003) - 50001);
        }
        auto stock = values;
        std::array<k::Df2LaneWinner, 256> lanes;
        for (int l = 0; l < 256; ++l)
            lanes[l] = k::df2_scan_lane(values.data(), n, l);
        for (int draw = 0; draw < 16; ++draw) {
            // Independent full-list oracle using the old comparator.
            float best = -inf;
            int idx = std::numeric_limits<int>::max();
            for (int i = 0; i < n; ++i)
                if (stock[i] > best || (stock[i] == best && i < idx)) {
                    best = stock[i]; idx = i;
                }
            k::Df2LaneWinner pick{};
            for (const auto own : lanes) pick.offer(own.score, own.index);
            CHECK(std::memcmp(&best, &pick.score, sizeof(float)) == 0);
            CHECK(idx == pick.index);
            if (best != -inf && draw != 15) {
                stock[idx] = values[pick.index] = -inf;
                const int lane = pick.index & 255;
                lanes[lane] = k::df2_scan_lane(values.data(), n, lane);
            }
        }
        ++cases;
    }
    std::printf("%d exact lane-winner Top-16 cases; NaN, +/-Inf, signed zero, ties and tails\n", cases);
}
