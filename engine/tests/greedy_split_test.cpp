#include "strata/kernels/greedy_split.hpp"
#include "head_fixture.hpp"
#include <climits>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace split = strata::kernels::greedy_split;

// Reconstruct the 4 Wave32 stripes per block and two candidate lists per
// merge lane. The oracle does a single ascending scan, without partitioning.
static int reconstruct(const float* row, int n, int blocks) {
    auto better = [&](int a, int b) {
        if (b >= n || !(row[b] > -std::numeric_limits<float>::infinity())) return a;
        return a == n || row[b] > row[a] || (row[b] == row[a] && b < a) ? b : a;
    };
    int id = n;
    for (int lane = 0; lane < 32; ++lane) {
        int candidate = n;
        for (int b = lane; b < blocks; b += 32) {
            int tile = n;
            for (int w = 0; w < 4; ++w)
                for (int i = 0; i < 32; ++i)
                    for (int j = 0; j < 32; ++j)
                        tile = better(tile, b * 4096 + w * 1024 + i + 32 * j);
            candidate = better(candidate, tile);
        }
        id = better(id, candidate);
    }
    return id == n ? 0 : id;
}

int main() {
    CHECK(!split::requested(nullptr));
    for (const char* s : {"", "0", "01", "10", "true"}) CHECK(!split::requested(s));
    CHECK(split::requested("1"));
    CHECK(!split::device("gfx11010", 32) && !split::device("gfx1100", 32));
    CHECK(!split::device(nullptr, 32) && !split::device("gfx1101", 64));
    CHECK(split::device("gfx1101:sramecc-:xnack-", 32));
    for (int rows : {-1, 0, 65, INT_MAX}) CHECK(!split::blocks(rows, 248320, 0, false));
    for (int n : {-1, 0, 4096, 262145, INT_MAX}) CHECK(!split::blocks(1, n, 0, false));
    CHECK(!split::blocks(1, 248320, 1, false));
    CHECK(!split::blocks(1, 248320, 0, true));
    CHECK(split::blocks(64, 262144, 0, false) == 64);
    CHECK(split::blocks(1, 248320, 0, false) == 61);

    for (int n : head_fixture::widths) {
        const int blocks = split::blocks(1, n, 0, false);
        CHECK(blocks == (n > 4096 && n <= 262144 ? (n + 4095) / 4096 : 0));
        if (!blocks) continue;
        std::vector<float> row(n);
        for (int replay = 0; replay < 5; ++replay) {
            for (int r = 0; r < 4; ++r) {
                head_fixture::fill(row.data(), n, replay, r);
                CHECK(reconstruct(row.data(), n, blocks) == head_fixture::reference(row.data(), n).id);
            }
        }
    }
}
