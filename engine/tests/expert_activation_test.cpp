// Standalone host test: the route array is final after peer/remote assignment.
#include "strata/core/expert_activation.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(7800);
    int checked = 0;
    for (int tokens : {1, 4, 8, 12, 16}) {
        for (int k : {1, 2, 10, 16}) {
            std::array<int32_t, 256> kind{};
            for (int trial = 0; trial < 512; ++trial) {
                // Include windows of hits, skipped tails and just one CPU miss.
                for (int i = 0; i < tokens * k; ++i)
                    kind[i] = trial < 4 ? trial - 2 : int(rng() % 5) - 2;
                if (trial == 3) kind[tokens * k - 1] = -1;
                const bool any_cpu = std::count(kind.begin(), kind.begin() + tokens * k, -1) != 0;
                for (bool dump : {false, true}) for (bool remote_opt : {false, true}) {
                    for (int t = 0; t < tokens; ++t) {
                        const int32_t* row = kind.data() + t * k;
                        const bool consumed = std::count(row, row + k, -1) != 0;
                        const bool old = any_cpu && (!remote_opt || *std::min_element(row, row + k) < 0);
                        const bool actual = any_cpu && strata::core::expert_activation_needed(row, k, dump, remote_opt);
                        if (actual != (dump ? old : consumed)) {
                            std::fprintf(stderr, "tokens=%d k=%d trial=%d row=%d dump=%d remote_opt=%d\n",
                                         tokens, k, trial, t, dump, remote_opt);
                            return 1;
                        }
                        ++checked;
                    }
                }
            }
        }
    }
    std::printf("expert activation: %d checks passed\n", checked);
}
