// Test exact weighted tile emission and Wave32 transposition against stable sort.
#include "strata/kernels/qsa_wide_masks.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

namespace {
using strata::kernels::QsaWideMasks;

static void check(bool ok, int line) {
    if (!ok) { std::fprintf(stderr, "wide QSA masks failed at line %d\n", line); std::exit(1); }
}
#define CHECK(x) check((x), __LINE__)

uint32_t key_of(uint32_t bits) {
    const auto abs = bits & 0x7fffffff;
    if (abs > 0x7f800000) return 0;
    if (abs == 0) return 0x80000000;
    return bits >> 31 ? ~bits : bits | 0x80000000;
}

struct Work { uint64_t reads = 0, segments = 0, active = 0; };

Work compare(const std::vector<uint32_t>& keys, int cells, int width) {
    constexpr int NW = 32, W = 32, B = 4;
    const int nb = (cells + B - 1) / B, per = QsaWideMasks::tiles_per_wave(nb);
    CHECK(per == (nb + NW * W - 1) / (NW * W));
    CHECK(per <= QsaWideMasks::kRounds * W && nb == int(keys.size()));
    const auto weight = [&](int b) { return std::clamp(cells - B * b, 0, B); };
    std::vector<int> blocks(nb), expected, got(width + 2, -1);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::stable_sort(blocks.begin(), blocks.end(), [&](int a, int b) { return keys[a] > keys[b]; });
    uint32_t threshold = 0;
    for (int b : blocks) {
        for (int j = 0; j < weight(b) && int(expected.size()) < width; ++j)
            expected.push_back(B * b + j);
        if (int(expected.size()) == width) { threshold = keys[b]; break; }
    }
    std::sort(expected.begin(), expected.end());
    int above = 0, ties = 0;
    for (int b = 0; b < nb; ++b) {
        if (keys[b] > threshold) above += weight(b);
        if (keys[b] == threshold) ties += weight(b);
    }
    const int budget = width - above;
    CHECK(budget > 0 && budget <= ties);
    struct Pair { uint32_t gt = 0, eq = 0; };
    std::array<std::array<Pair, QsaWideMasks::kRounds * W>, NW> transposed{};
    std::array<int, NW> all_gt{}, all_eq{};
    Work work;
    // Parallel count: tile group 'g', rank 'r' within group goes into lane r's slot g.
    for (int w = 0; w < NW; ++w)
        for (int s = 0; s < per; ++s) {
            auto& m = transposed[w][s];
            for (int l = 0; l < W; ++l) {
                const int b = (w * per + s) * W + l;
                if (b >= nb) break;
                if (keys[b] > threshold) { m.gt |= 1u << l; all_gt[w] += weight(b); }
                if (keys[b] == threshold) { m.eq |= 1u << l; all_eq[w] += weight(b); }
                ++work.reads;
            }
            work.segments += ((w * per + s) * W < nb);
        }
    CHECK(work.reads == uint64_t(nb));
    int prev_gt = 0, prev_eq = 0;
    for (int w = 0; w < NW; ++w) {
        int eq_left = std::max(0, budget - prev_eq);
        int out = prev_gt + std::min(prev_eq, budget);
        if (eq_left || all_gt[w]) {
            for (int g = 0; g < QsaWideMasks::kRounds && g * W < per; ++g) {
                uint32_t active = 0;
                for (int l = 0; l < W; ++l) {
                    const Pair m = transposed[w][g * W + l];
                    if (m.gt || (eq_left && m.eq)) active |= 1u << l;
                }
                while (active) {
                    int first = 0;
                    for (uint32_t m = active; !(m & 1u); m >>= 1) ++first;
                    const int s = g * W + first;
                    active &= active - 1;
                    const Pair m = transposed[w][s];
                    const int off = (w * per + s) * W;
                    uint32_t tail_bit = 0;
                    const int tail = cells % B;
                    if (tail && off <= nb - 1 && nb - 1 < off + W) tail_bit = 1u << (nb - 1 - off);
                    const QsaWideMasks mask{m.gt, eq_left ? m.eq : 0u, tail_bit, tail};
                    if (!(mask.gt | mask.eq)) continue;
                    ++work.active;
                    for (int l = 0; l < W; ++l) {
                        const auto pick = mask.lane(l, eq_left);
                        for (int i = 0; i < pick.count; ++i) {
                            const int idx = out + pick.before + i;
                            CHECK(idx >= 0 && idx < width && got[idx] == -1);
                            got[idx] = B * (off + l) + i;
                        }
                    }
                    const int take = std::min(eq_left, mask.cells(mask.eq));
                    out += mask.cells(mask.gt) + take;
                    eq_left -= take;
                }
            }
        }
        prev_gt += all_gt[w];
        prev_eq += all_eq[w];
        CHECK(out == prev_gt + std::min(prev_eq, budget));
    }
    CHECK(std::equal(expected.begin(), expected.end(), got.begin()));
    CHECK(got[width] == -1 && got[width + 1] == -1);
    return work;
}
}  // namespace

int main() {
    // A 64-bit HIP result is not a Wave64 guarantee. Hit compaction
    // and wide top-k both need all 32 logical groups, even odd ones.
    for (unsigned w = 0; w < 32; ++w) {
        for (int b = 0; b < 32; ++b) {
            const uint32_t one = 1u << b;
            const uint64_t native64 = (uint64_t(~one) << 32) | one;
            CHECK(strata::core::wave32_ballot_segment(one, 32, w) == one);
            CHECK(strata::core::wave32_ballot_segment(native64, 64, w) == ((w & 1) ? ~one : one));
        }
    }
    constexpr int Mi = 1 << 20;
    std::mt19937 rng(914165);
    const uint32_t special[] = {0, 0x80000000, 0xff800000, 0x7f800000, 0xffc00004, 0x7fc01000, 0x80000001, 1,
                                0xbf800000, 0x3f800000, 0x3fffffffu, 0xbf800001};
    const int sizes[] = {2052, 4099, 131071, 131072, 131073, 262142, 262143, 262144, 262145,
                         524285, 524286, 524287, 524288, Mi - 3, Mi - 2, Mi - 1, Mi, Mi + 8};
    int rows = 0;
    for (int n : sizes)
        for (int pattern = 0; pattern < 6; ++pattern) {
            std::vector<uint32_t> keys((n + 3) / 4);
            for (auto& k : keys) {
                switch (pattern) {
                    case 0: k = key_of((uint32_t) rng()); break;
                    case 1: k = key_of(special[rng() % std::size(special)]); break;
                    case 2: k = key_of(0xc0983333); break;  // all tied, negative
                    case 3: k = key_of(0); break;           // all tied, early zeros
                    case 4: k = key_of(0xbf000000u | ((uint32_t) rng() & 0x7fffff)); break;
                    case 5: k = key_of(0x3f800000u + rng() % 32); break;
                }
            }
            if (n % 4 && pattern < 2) keys.back() = key_of(0x7f800000);
            if (pattern == 3 && n > 5000) { keys.back() = key_of(0xffc00004); keys[keys.size() - 257] = key_of(0x40000000); }
            const auto work = compare(keys, n, std::min(2051, n));
            if (n == Mi) std::printf("1M pattern %d: replay reads=%llu->0; tile visits %llu->%llu\n", pattern,
                (unsigned long long) work.reads, (unsigned long long) work.segments, (unsigned long long) work.active);
            ++rows;
        }
    for (int n = 1; n <= 513; ++n) {
        std::vector<uint32_t> k((n + 3) / 4);
        for (auto& x : k) x = key_of(special[rng() % std::size(special)]);
        compare(k, n, 1 + (int)(rng() % n));
        ++rows;
    }
    std::printf("%d stable-sort parity rows, including signed ties and exact 1M\n", rows);
}
