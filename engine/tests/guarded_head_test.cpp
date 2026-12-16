#include "head_fixture.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#include "strata/kernels/guarded_head.hpp"
#include <cstdio>
#include <cstring>

namespace g = strata::kernels::guarded_head;
static_assert(g::stripes == head_fixture::stripes);
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace q = strata::kernels::q6_head_reduce;

static int check_q6_wide() {
    for (int t : {1, 2, 3}) for (int vocab : {65536, 95324, 248320}) {
        CHECK(q::wide_rows("1", 2048, vocab, t) == 1 && q::wide_rows("2", 2048, vocab, t) == 2);
        CHECK(!q::wide_rows(nullptr, 2048, vocab, t) && !q::wide_rows("2x", 2048, vocab, t));
        CHECK(!q::wide_rows("2", 1024, vocab, t) && !q::wide_rows("1", 2048, 65535, t));
        CHECK(!q::wide_rows("2", 2048, vocab + 1, t));
    }
    CHECK(!q::wide_rows("2", 2048, q::vocab, 0) && !q::wide_rows("1", 2048, q::vocab, 4));
    CHECK(!q::wide_rows("0", 2048, q::vocab, 1) && !q::wide_rows("3", 2048, q::vocab, 1));
    q::WideRoute outer{}, inner{};
    {
        q::ObserveWideRoute observe(&outer);
        q::note_wide_route(q::WideRoute::raw_v1);
        {
            q::ObserveWideRoute nested(&inner);
            q::note_wide_route(q::WideRoute::wide2);
        }
        CHECK(outer == q::WideRoute::raw_v1 && inner == q::WideRoute::wide2);
        q::note_wide_route(q::WideRoute::wide1);
    }
    q::note_wide_route(q::WideRoute::wide2); // no observer
    CHECK(outer == q::WideRoute::wide1);
    // Independent Q6_K v1 addressing. Check both byte orders of adjacent
    // signed scale pairs and every phase of the 210-byte block stride.
    alignas(8) uint8_t w[8 * 210 + 6];
    for (int seed = 0; seed < 256; ++seed) {
        for (size_t i = 0; i < sizeof(w); ++i) w[i] = uint8_t(seed + i * 37);
        for (int sb = 0; sb < 8; ++sb) for (int pad = 0; pad < 8; pad += 2) {
            const auto* b = w + pad + 210 * sb;
            uint64_t tile[26];
            for (int i = 0; i < 26; ++i) std::memcpy(tile + i, b + i * 8, 8);
            for (int l = 0; l < 32; ++l) {
                const int h = l / 16, g = l / 4 % 4, off = l % 4 * 8;
                const int sc = h * 8 + 2 * g + off / 16;
                CHECK(!std::memcmp(tile + q::low_lane(l), b + h * 64 + (g % 2) * 32 + off, 8));
                CHECK(!std::memcmp(tile + q::high_lane(l), b + 128 + h * 32 + off, 8));
                CHECK(q::scale_byte(tile[q::scale_lane(l)], l) == int(int8_t(b[192 + sc])));
            }
        }
    }
    return 0;
}

static int check_partial_head() {
    constexpr int n = q::vocab;
    constexpr float neg = -std::numeric_limits<float>::infinity();
    CHECK(q::shape_ok(2048, 248320, 1));
    CHECK(!q::shape_ok(1024, n, 1) && !q::shape_ok(2048, n, 2) && !q::shape_ok(2048, n - 1, 1));
    CHECK(q::parts * q::rows * g::stripes == n);
    CHECK(q::parts * sizeof(q::Pick) * g::stripes == 62080);
    // Compare the producer lanes against the original v1 ql/qh offsets.
    int uses[24]{};
    for (int lane = 0; lane < 32; ++lane) {
        const int half = lane / 16, group = lane / 4 % 4, l = lane % 4 * 8;
        const int lo = q::low_lane(lane), hi = q::high_lane(lane);
        CHECK(lo * 8 == half * 64 + (group % 2) * 32 + l);
        CHECK(hi * 8 == 128 + half * 32 + l);
        ++uses[lo]; ++uses[hi];
    }
    for (int i = 0; i < 24; ++i) CHECK(uses[i] == (i < 16 ? 2 : 4));
    std::vector<float> row(n);
    for (int replay = 0; replay < 6; ++replay) for (int r = 0; r < 16; ++r) {
        head_fixture::fill(row.data(), n, replay, r);
        if (replay == 5) {
            // Equal maxima in lanes 31,0: lane order is not token order.
            std::fill(row.begin(), row.end(), neg);
            row[r * (n / 16) + 31 * 32 + 31] = row[r * (n / 16) + 32 * 32] = -100;
        }
        const auto ref = head_fixture::reference(row.data(), n);
        head_fixture::Result got;
        q::Pick best{neg, n};
        for (int stripe = 0; stripe < 16; ++stripe) {
            q::Pick lanes[32];
            for (int l = 0; l < 32; ++l) {
                lanes[l] = {neg, n};
                for (int block = l; block < q::parts; block += 32) {
                    q::Pick local{neg, n};
                    const int base = q::first(stripe, block);
                    for (int i = base; i < base + q::rows; ++i) {
                        uint32_t bits;
                        std::memcpy(&bits, &row[i], sizeof(bits));
                        local.append(row[i], bits, i);
                    }
                    lanes[l].merge(local);
                }
            }
            for (int d = 16; d; d /= 2)
                for (int l = 0; l < d; ++l) lanes[l].merge(lanes[l + d]);
            got.flags[stripe] = g::is_bad(lanes[0].encoded);
            best.merge(lanes[0]);
        }
        got.id = best.result();
        CHECK(got.id == ref.id && got.flags == ref.flags);
    }
    return 0;
}

int main() {
    CHECK(check_q6_wide() == 0);
    CHECK(check_partial_head() == 0);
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
