#include "strata/core/expert_dispatch_work.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::core::detail;
void require(bool pass) { if (!pass) std::abort(); }

int main() {
    std::mt19937 rng(24152);
    constexpr int cap = 256;
    for (int t = 1; t <= 16; ++t) for (int k = 1; k <= cap / t; ++k) for (int rep = 0; rep < 9; ++rep) {
        std::array<int32_t, cap> kind;
        int n = t * k;
        for (int i = 0; i < n; ++i) kind[i] = rep == 0 ? 0 : int(rng() % 5) - 2;
        CpuExpertRows<cap> work(kind.data(), t, k);
        int q = 0;
        uint32_t mask = 0;
        for (int i = 0; i < n; ++i)
            if (kind[i] == -1) {
                require(work.index[q++] == i);
                mask |= uint32_t{1} << (i / k);
            }
        require(q == work.size && mask == work.tokens);
    }
    for (int rep = 0; rep < 2600; ++rep) {
        const int experts = 1 + rng() % 64;
        const int rows = 1 + rng() % cap;
        std::array<uint8_t, 64> state;
        std::array<int, cap> expert;
        for (int e = 0; e < experts; ++e) state[e] = rng() % 2;
        PendingExpertRows<cap> pending;
        for (int i = 0; i < rows; ++i) {
            expert[i] = rng() % experts;
            if (state[expert[i]] == 1) pending.add(i, expert[i]);
        }
        int done = 0;
        while (true) {
            bool left = false;
            for (int e = 0; e < experts; ++e) if (state[e] == 1) { left = true; break; }
            if (!left) break;
            for (int e = 0; e < experts; ++e) if (state[e] == 1) {
                state[e] = 2;
                if (rng() & 1) break;
            }
            std::vector<int> expected, actual;
            for (int i = 0; i < rows; ++i) if (state[expert[i]] == 2) expected.push_back(i);
            require(pending.drain(state.data(), [&](int row) { actual.push_back(row); return true; }));
            require(actual == expected);
            done += int(actual.size());
            auto copy = state;
            const auto next = settle_cold_batch(state.data(), experts, true);
            bool ref_left = false;
            for (int e = 0; e < experts; ++e) {
                if (copy[e] == 2) copy[e] = 3;
                ref_left |= copy[e] == 1;
                require(copy[e] == state[e]);
            }
            require(next.left == ref_left && !next.landed);
        }
        require(!pending.size && done <= rows);
    }
    {
        PendingExpertRows<4> pending;
        pending.add(2, 0); pending.add(7, 1);
        const uint8_t landed[] = {2,2};
        int actual = 0;
        require(!pending.drain(landed, [&](int i) { actual = i; return false; }));
        require(actual == 2);
        auto state = std::array<uint8_t, 3>{0,1,2};
        const auto after = settle_cold_batch(state.data(), 3, false);
        require(after.left && after.landed && state[2] == 2);
    }
    require(host_plan_covers_every_row(8, 8, true, false, 0));
    require(host_plan_covers_every_row(16, 16, true, false, 0));
    require(!host_plan_covers_every_row(8, 7, true, false, 0));
    require(!host_plan_covers_every_row(8, -1, true, false, 0));
    require(!host_plan_covers_every_row(8, 8, false, false, 0));
    require(!host_plan_covers_every_row(8, 8, true, true, 0));
    require(!host_plan_covers_every_row(8, 8, true, false, 1));
    std::vector<uint64_t> scratch;
    for (int experts : {1,64,65,256,512,513,257,2048,513,256}) {
        for (int rep = 0; rep < 20; ++rep) {
            WindowRoutedExperts mark(experts, scratch);
            std::vector<bool> ref(experts);
            for (int i = 0; i < 66; ++i) {
                const int e = rng() % experts;
                ref[e] = true;
                mark.add(e);
            }
            for (int e = 0; e < experts; ++e) require(mark.has(e) == ref[e]);
        }
    }
    std::puts("expert dispatch work: PASS");
}
