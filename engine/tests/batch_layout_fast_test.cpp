#include "strata/core/batch_rows.hpp"
#include "strata/kernels/sampler.hpp"

#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)
int main() {
    using namespace strata::core;
    std::mt19937 rng(42);
    std::vector<int32_t> ids(12000);
    std::iota(ids.begin(), ids.end(), 1000);
    for (int trial = 0; trial < 20000; ++trial) {
        int rows[16];
        int64_t pos[16];
        int32_t tokens[16];
        const int S = 1 + rng() % 16;
        bool unique = true, contiguous = true;
        for (int t = 0; t < S; ++t) {
            rows[t] = rng() % 8 + (trial % 3 == 0 ? 0 : 62);
            pos[t] = t;
            tokens[t] = t * 21;
            for (int i = 0; i < t; ++i) if (rows[i] == rows[t]) {
                unique = false;
                if (rows[t - 1] != rows[t]) contiguous = false;
            }
        }
        CHECK(one_row_per_slot(rows, S) == unique);
        CHECK((batch_rows_error(rows, S, pos, 70, 16, 0, false, 0) == nullptr) == contiguous);
        const int n = rng() % 12001, reply = rng() % (n + 11), width = rng() % 4097;
        const auto view = slot_penalty_tail(ids.data(), n, reply, width);
        const int from = std::min(n, std::max(reply, n - width));
        std::vector<int32_t> owned(ids.begin() + from, ids.begin() + n), a(width), b(width);
        CHECK(view.count == n - from);
        if (width) {
            strata::kernels::slot_penalty_row(rows, tokens, S - 1, owned.data(), owned.size(), width, a.data());
            strata::kernels::slot_penalty_row(rows, tokens, S - 1, view.data, view.count, width, b.data());
            CHECK(a == b);
        }
    }
    std::cout << "20000 batch layouts and borrowed histories OK\n";
}
