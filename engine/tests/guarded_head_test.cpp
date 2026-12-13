#include "head_fixture.hpp"
#include "strata/kernels/guarded_head.hpp"
#include <cstdio>
#include <cstring>

namespace g = strata::kernels::guarded_head;
static_assert(g::stripes == head_fixture::stripes);
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    for (int n : {-1, 0, 4095, 524289, std::numeric_limits<int>::max()}) CHECK(!g::plan(n).blocks());
    size_t ranges = 0;
    for (int n = 4096; n <= 524288; ++n) {
        const auto p = g::plan(n);
        const int span = (n + 15) / 16;
        CHECK(p.blocks() >= 16 && p.blocks() <= 128);
        for (int stripe = 0; stripe < 16; ++stripe) {
            int next = stripe * span;
            for (int b = stripe; b < p.blocks(); b += 16) {
                const auto range = p.range(b, n);
                CHECK(range.first == next && range.end > next && range.end - next <= 4096);
                next = range.end;
                ++ranges;
            }
            CHECK(next == std::min(n, (stripe + 1) * span));
        }
    }
    for (int n : head_fixture::widths) {
        std::vector<float> row(n);
        const auto p = g::plan(n);
        for (int replay = 0; replay < 5; ++replay) for (int r = 0; r < 16; ++r) {
            head_fixture::fill(row.data(), n, replay, r);
            const auto ref = head_fixture::reference(row.data(), n);
            head_fixture::Result got;
            int winner = n;
            for (int b = 0; b < p.blocks(); ++b) {
                const auto range = p.range(b, n);
                int id = n;
                float best = -std::numeric_limits<float>::infinity();
                bool bad = false;
                for (int i = range.first; i < range.end; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &row[i], sizeof(bits));
                    bad |= g::nonfinite(bits);
                    if (row[i] > best) { best = row[i]; id = i; }
                }
                const int encoded = g::pack(id, bad);
                CHECK(g::unpack(encoded) == id);
                got.flags[b % 16] |= encoded < 0;
                if (id != n && (winner == n || best > row[winner] || (best == row[winner] && id < winner)))
                    winner = id;
            }
            got.id = winner == n ? 0 : winner;
            CHECK(got.id == ref.id && got.flags == ref.flags);
        }
    }
    std::printf("%zu ranges and %zu host rows OK\n", ranges, std::size(head_fixture::widths) * 80);
}
