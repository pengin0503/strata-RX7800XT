#include "head_fixture.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#include "strata/kernels/swift_q6_pack.hpp"
#include "strata/kernels/guarded_head.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace g = strata::kernels::guarded_head;
static_assert(g::stripes == head_fixture::stripes);
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace q = strata::kernels::q6_head_reduce;

// Exercise the production row transpose by comparing all 4 fields of
// every block against raw GGUF in signed and extreme byte cases.
static int check_swift_q6_pack() {
    namespace p = strata::kernels::swift_q6_pack;
    CHECK(p::shape(2048, 248320));
    CHECK(!p::shape(2048, 95324) && !p::shape(1024, 248320));
    int seen[p::row_bytes / 2] = {};
    for (int i = 0; i < p::row_bytes / 2; ++i) {
        const int j = p::raw_half(i);
        CHECK(j >= 0 && j < p::row_bytes / 2 && !seen[j]);
        seen[j] = 1;
    }
    for (uint32_t seed = 0; seed < 2048; ++seed) {
        uint16_t raw[p::row_bytes / 2], got[p::row_bytes / 2], expected[p::row_bytes / 2];
        uint32_t rng = seed;
        for (auto& v : raw) { rng = rng * 1664525u + 1013904223u; v = uint16_t(rng >> 16); }
        for (int i = 0; i < 8; ++i) {
            const auto* b = raw + i * 105;
            std::memcpy(expected + i * 64, b, 128);
            std::memcpy(expected + 512 + i * 32, b + 64, 64);
            std::memcpy(expected + 768 + i * 8, b + 96, 16);
            expected[832 + i] = b[104];
        }
        for (int i = 0; i < p::row_bytes / 4; ++i) {
            const uint32_t v = p::pack_word(i, [&](int j) { return raw[j]; });
            got[2 * i] = uint16_t(v);
            got[2 * i + 1] = uint16_t(v >> 16);
        }
        CHECK(std::memcmp(got, expected, sizeof got) == 0);
    }
    return 0;
}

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
            uint64_t tile[27];
            for (int i = 0; i < 27; ++i) {
                const int off = q::owner_offset(i);
                CHECK(!(off & 1) && off >= 0 && off + 8 <= 210);
                std::memcpy(tile + i, b + off, 8);
            }
            uint16_t d;
            std::memcpy(&d, b + 208, 2);
            CHECK((tile[26] >> 48) == d);
            uint64_t rows[32]{};
            int owners = 0;
            for (int l = 0; l < 32; ++l) {
                const int start = q::row_owner_offset(l);
                if (start == -1) continue;
                CHECK(start >= 0 && !(start & 1) && start + 8 <= 210);
                std::memcpy(rows + l, b + start, 8);
                ++owners;
            }
            CHECK(owners == 27 && (rows[q::row_d_owner] >> 48) == d);
            for (int l = 0; l < 32; ++l) {
                const int h = l / 16, g = l / 4 % 4, off = l % 4 * 8;
                const int sc = h * 8 + 2 * g + off / 16;
                CHECK(!std::memcmp(tile + q::low_lane(l), b + h * 64 + (g % 2) * 32 + off, 8));
                CHECK(!std::memcmp(tile + q::high_lane(l), b + 128 + h * 32 + off, 8));
                CHECK(q::scale_byte(tile[q::scale_lane(l)], l) == int(int8_t(b[192 + sc])));
                auto broadcast = [&](uint32_t pattern) {
                    return rows[16 * h + ((pattern >> (4 * (l & 7))) & 15)];
                };
                CHECK(broadcast(q::row_ql) == tile[q::low_lane(l)]);
                CHECK(broadcast(q::row_qh) == tile[q::high_lane(l)]);
                CHECK(broadcast(q::row_scale) == tile[q::scale_lane(l)]);
            }
        }
    }
    return 0;
}

// Compare the production bias + raw code dot with an independent scalar
// unpack. Exercise all signed activation bytes in each of the eight slots,
// both nibbles and all four high-bit planes, including -128 activations.
static int check_bias() {
    auto dot = [](int w, int a, int acc) {
        for (int i = 0; i < 4; ++i)
            acc += int(int8_t(uint32_t(w) >> (8 * i))) * int(int8_t(uint32_t(a) >> (8 * i)));
        return acc;
    };
    for (int seed = 0; seed < 256; ++seed) {
        uint64_t x = 0;
        for (int i = 0; i < 8; ++i)
            x |= uint64_t(uint8_t(seed + i * 71)) << (8 * i);
        const int bias = q::activation_bias(x, dot);
        for (int ordinal = 0; ordinal < 64; ++ordinal) for (int g = 0; g < 4; ++g) {
            uint64_t lo = 0, hi = 0;
            int ref = 0;
            for (int i = 0; i < 8; ++i) {
                const int code = (ordinal + 17 * i) & 63;
                const int ls = 8 * i + (g >= 2 ? 4 : 0), hs = 8 * i + 2 * g;
                lo |= uint64_t(code & 15) << ls;
                hi |= uint64_t(code >> 4) << hs;
                ref += (code - 32) * int(int8_t(seed + i * 71));
            }
            // Poison unselected bits to catch a missing mask.
            lo |= (g >= 2 ? 0x0f0f0f0f0f0f0f0full : 0xf0f0f0f0f0f0f0f0ull);
            hi |= ~(0x0303030303030303ull << (2 * g));
            CHECK(q::biased_dot(lo, hi, g >= 2 ? 4 : 0, 2 * g, x, bias, dot) == ref);
        }
    }
    return 0;
}

static int check_partial_head(int mode) {
    const char flag[] = {char('0' + mode), 0};
    const auto plan = q::layout(mode ? flag : nullptr);
    CHECK(plan.mode == mode);
    CHECK(plan.rows_per_wave == (mode >= 2 ? 160 : 32));
    CHECK(plan.parts_per_stripe * plan.rows_per_wave * g::stripes == q::vocab);
    CHECK(plan.parts_per_stripe * sizeof(q::Pick) * g::stripes == (mode >= 2 ? 12416u : 62080u));
    CHECK(plan.parts_per_stripe * g::stripes % 8 == 0);
    CHECK(!q::layout("").mode && !q::layout("0").mode && !q::layout("1x").mode &&
          !q::layout("2x").mode && !q::layout("-1").mode && !q::layout("3x").mode && !q::layout("4x").mode && !q::layout("5").mode);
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
            row[r * (n / 16) + 32 * plan.rows_per_wave - 1] = row[r * (n / 16) + 32 * plan.rows_per_wave] = -100;
        }
        const auto ref = head_fixture::reference(row.data(), n);
        head_fixture::Result got;
        q::Pick best{neg, n};
        for (int stripe = 0; stripe < 16; ++stripe) {
            q::Pick lanes[32];
            for (int l = 0; l < 32; ++l) {
                lanes[l] = {neg, n};
                for (int block = l; block < plan.parts_per_stripe; block += 32) {
                    q::Pick local{neg, n};
                    const int base = plan.start(stripe, block);
                    CHECK(base == stripe * (n / 16) + block * plan.rows_per_wave);
                    for (int i = base; i < base + plan.rows_per_wave; ++i) {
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

static int check_screened_head() {
    using namespace strata::kernels::head_screen;
    CHECK(!swift_route(nullptr, true, true) && !swift_route("2", false, true));
    CHECK(!swift_route("1", true, false) && !swift_route("4", true, true));
    CHECK(!swift_route("1x", true, true) && swift_route("2", true, true) == 2);
    CHECK(swift_route("1", true, true) == 1);
    for (int m : {1, 2, 3}) for (int k : {256, 512}) {
        CHECK(route(k, true, false, true, m) == route(k, true, false, true) + 16*m);
    }
    CHECK(swift_route("3", true, true) == 3);
    CHECK(active_route(3, false) == 0 && active_route(3, true) == 3 && active_route(2, false) == 2);
    // In either direction (8 words x 4 rows per Wave32, then a full
    // 32-row slice) each 32-bit word occupies a different logical bank.
    for (int w = 0; w < 8; ++w) {
        uint32_t banks = 0;
        for (int l = 0; l < 32; ++l) banks |= 1u << tile_lane(4 * w + (l >> 3), l & 7);
        CHECK(banks == ~0u);
    }
    for (int word = 0; word < 16; ++word) {
        uint32_t banks = 0;
        for (int l = 0; l < 32; ++l) banks |= 1u << tile_lane(l, word);
        CHECK(banks == ~0u);
    }
    // Eight partials of four signed Q8 products versus the serial dot.
    for (int seed = 0; seed < 2048; ++seed) {
        int lane[32] = {}, ref[4] = {};
        for (int l = 0; l < 32; ++l) for (int j = 0; j < 4; ++j) {
            const int x = seed < 2 ? -128 + seed * 255 : int8_t((seed ^ (l * 4 + j)) * 61);
            lane[l] += x;
            ref[l >> 3] += x;
        }
        for (int delta : {4, 2, 1}) for (int l = 0; l < 32; ++l) {
            if (!(l & delta)) lane[l] += lane[l ^ delta];
        }
        for (int i = 0; i < 4; ++i) CHECK(lane[i * 8] == ref[i]);
    }
    // Compare the fragment ownership map against direct byte loads,
    // including the last, two-byte-aligned block with no padding.
    for (unsigned seed = 0; seed < 2048; ++seed) {
        uint8_t block[210];
        uint64_t payload[27];
        unsigned state = seed;
        for (auto& b : block) { state = state*1664525u+1013904223u; b = uint8_t(state >> 24); }
        for (int i = 0; i < 27; ++i) {
            CHECK(payload_offset(i) >= 0 && payload_offset(i) + 8 <= 210);
            std::memcpy(payload + i, block + payload_offset(i), 8);
        }
        for (int lane = 0; lane < 32; ++lane) {
            const auto f = fragment(lane, [&](int i) { return payload[i]; });
            uint32_t ql, qh;
            std::memcpy(&ql, block + lane * 4, 4);
            std::memcpy(&qh, block + 128 + (8 * (lane / 16) + (lane & 7)) * 4, 4);
            const int sc = 192 + 8 * (lane / 16) + (lane % 16) / 4;
            CHECK(f.ql == ql && f.qh == qh);
            CHECK(f.sc0 == int8_t(block[sc]) && f.sc1 == int8_t(block[sc + 4]));
            CHECK(f.d == (block[208] | block[209] << 8));
        }
    }
    // Rank in a 16-way bucket is by *arrival index*, not vocabulary ID.
    for (int count : {2, 15, 16}) for (int seed = 0; seed < 8192; ++seed) {
        float a[16];
        int expected[2] = {-1, -1}, got[2] = {-1, -1};
        float first = -1e30f, second = -1e30f;
        for (int i = 0; i < 16; ++i) {
            a[i] = i >= count || seed == 0 ? -1e30f : seed == 1 ? (i & 1 ? -0.f : 0.f) :
                   seed == 2 ? INFINITY : seed == 3 && i == 0 ? NAN : float(((i ^ seed)*911) % 7);
            if (a[i] > first) { second = first; expected[1] = expected[0]; first = a[i]; expected[0] = i; }
            else if (a[i] > second) { second = a[i]; expected[1] = i; }
        }
        for (int i = 0; i < 16; ++i) {
            const int r = bucket_rank(a[i], i, [&](int j) { return a[j]; });
            if (r < 2) { CHECK(got[r] == -1); got[r] = i; }
        }
        CHECK(got[0] == expected[0] && got[1] == expected[1]);
    }
    // Every legal combination of four Q6_K codes. In particular 0x00000000
    // must not turn into 0xdfdfe0e0 by borrowing across packed bytes.
    for (uint32_t x = 0; x < (1u << 24); ++x) {
        uint32_t packed = 0, expected = 0;
        for (unsigned b = 0; b < 4; ++b) {
            const uint32_t code = (x >> (6 * b)) & 63;
            packed |= code << (8 * b);
            expected |= ((code - 32u) & 255u) << (8 * b);
        }
        CHECK(center_q6(packed) == expected);
    }
    // The old variable-index loop is the oracle. Equal scores must keep
    // arrival order, including ties displaced by a new, larger score.
    for (int seed = 0; seed < 4096; ++seed) {
        float ref[4]{-1e30f, -1e30f, -1e30f, -1e30f}, got[4];
        std::memcpy(got, ref, sizeof(got));
        int32_t ids[4]{}, actual[4]{};
        uint32_t r = uint32_t(seed);
        for (int i = 1; i <= 16; ++i) {
            r = r * 1664525u + 1013904223u;
            const float val = (r & 64u) ? float((r >> 16) % 5) : -1e30f;
            if (val > ref[3]) {
                int pos = 3;
                while (pos && val > ref[pos - 1]) {
                    ref[pos] = ref[pos - 1];
                    ids[pos] = ids[pos - 1];
                    --pos;
                }
                ref[pos] = val;
                ids[pos] = i;
            }
            insert_four(got, actual, val, i);
            CHECK(!std::memcmp(got, ref, sizeof(got)) && !std::memcmp(ids, actual, sizeof(ids)));
        }
    }
    CHECK(route(256, false, false) == 1 && route(512, true, true) == 8);
    CHECK(route(256, true, false) != route(256, false, true));
    CHECK(!enabled(nullptr) && !enabled("") && !enabled("01") && !enabled("1x") && enabled("1"));
    auto wave = [](Winner* a) {
        for (int delta = 16; delta; delta >>= 1)
            for (int lane = 0; lane < delta; ++lane)
                a[lane] = combine(a[lane], a[lane ^ delta]);
        return a[0];
    };
    for (int k : {256, 512}) for (int seed = 0; seed < 2048; ++seed) {
        Winner lanes[256], winners[32], ref{};
        for (int i = 0; i < k; ++i) {
            const int id = (i * 163 + seed) % 997;
            const bool bad = seed == 0 || (seed > 2 && i == seed % k);
            const float s = bad ? -1e30f : seed == 1 ? (i & 1 ? 0.f : -0.f) :
                            seed == 2 ? -1e35f : float((i * 17 + seed) % 37);
            if (!i || s > ref.score || (s == ref.score && id < ref.id)) {
                ref.score = s;
                ref.id = id;
            }
            ref.bad |= uint32_t(bad);
            const Winner item{s, id, uint32_t(bad)};
            if (i < 256) lanes[i] = item;
            else lanes[i - 256] = combine(lanes[i - 256], item);
        }
        for (int w = 0; w < 8; ++w) winners[w] = wave(lanes + w * 32);
        for (int l = 8; l < 32; ++l) winners[l] = winners[l & 7];
        const Winner actual = wave(winners);
        CHECK(actual.id == ref.id && actual.bad == ref.bad && actual.score == ref.score);
    }
    return 0;
}

int main() {
    if (check_swift_q6_pack()) return 1;
    CHECK(check_screened_head() == 0);
    CHECK(check_q6_wide() == 0);
    CHECK(check_bias() == 0);
    for (int mode : {0, 1, 2, 3, 4}) CHECK(check_partial_head(mode) == 0);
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
