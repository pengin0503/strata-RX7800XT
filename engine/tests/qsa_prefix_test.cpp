// CPU oracle for the gfx1101 register selector's exact early exit. No GPU timing here.
#include "strata/kernels/qsa_prefix.hpp"
#include "strata/kernels/qsa.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {
using strata::kernels::QsaPrefix;
using Keys = std::vector<uint32_t>;

// Mirror the engine's order_key for a raw IEEE-754 fixture (+/-0 are tied, NaNs last).
uint32_t order(float f) {
    f += 0.0f;
    if (f != f) return 0;
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (u >> 31) ? ~u : (u | 0x80000000u);
}

// Every lane accumulates its three hot bytes; a full Wave32 butterfly combines
// them before lanes 0..2 flush the nonempty fields. Compare all bins, not just
// the one at the cut, including the empty wave and a tail in a hot bin.
using Histogram = std::array<int, 256>;
struct Counts { int all = 0, first = 0, grouped = 0, compact = 0, heavy = 0; };

Histogram wave_first(const Keys& scores, int n, Counts* cost) {
    using Wave = strata::kernels::QsaWave;
    const int nb = n / 4 + 1, per = (nb + 1023) / 1024;
    Histogram h{};
    int adds = 0;
    for (int wave = 0; wave < nb + 32 * per && wave < 1024 * per; wave += 32 * per) {
        const auto base = Wave::base(wave < nb ? scores[wave] : 0,
                                     per > 1 && wave + 1 < nb ? scores[wave + 1] : 0);
        assert(base <= 253);
        std::array<int, 32> lanes{};
        for (int lane = 0; lane < 32; ++lane) {
            const int start = wave + lane * per;
            for (int j = 0; j < 11; ++j) {
                const int b = start + j;
                if (b >= std::min(start + per, nb)) continue;
                const auto bin = scores[b] >> 24;
                const auto digit = bin - base;
                if (b < n / 4 && digit < 3) lanes[lane] += Wave::hit(digit);
                else if (int w = std::min(4, n - 4 * b)) {
                    h[bin] += w;
                    ++adds;
                }
            }
        }
        for (int d = 16; d; d >>= 1) {
            const auto prev = lanes;
            for (int i = 0; i < 32; ++i) lanes[i] += prev[i ^ d];
        }
        for (int i = 0; i < 3; ++i) {
            const int cells = Wave::cells(lanes[i], i);
            h[base + i] += cells;
            adds += cells != 0;
        }
    }
    assert(adds <= (n + 3) / 4);
    if (cost) { cost->first += (n + 3) / 4; cost->grouped += adds; }
    return h;
}

// Sort complete blocks with their real partial tail; expand only the chosen cells.
int check(const Keys& scores, int n, int width, Counts* cost = nullptr) {
    assert(n >= width && width > 0 && width <= 2051 && int(scores.size()) > n / 4);
    std::vector<int> blocks((n + 3) / 4), want(width + 8, -1), out(width + 8, -1);
    std::iota(blocks.begin(), blocks.end(), 0);
    std::stable_sort(blocks.begin(), blocks.end(), [&](int i, int j) { return scores[i] > scores[j]; });
    int count = 0;
    for (int i : blocks) {
        for (int c = 4 * i; c < std::min(n, 4 * i + 4) && count < width; ++c) want[count++] = c;
        if (count == width) break;
    }
    std::sort(want.begin(), want.begin() + width);
    if (n <= width) {
        std::iota(out.begin(), out.begin() + n, 0);
        assert(out == want);
        return 0;
    }
    QsaPrefix p;
    int above = 0, passes = 0;
    const int nb = n / 4 + 1;
    auto weight = [&](int i) { return std::min(4, n - 4 * i); };
    // Leave private rows poisoned/stale once all lanes share one histogram.
    // Test the fold and the previous digit's reset independently of the oracle.
    std::array<Histogram, 32> partial;
    const int stride = (nb + 1023) / 1024;
    bool compact = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (!compact) for (auto& h : partial) h.fill(0);
        if (cost) ++(compact ? cost->compact : cost->heavy);
        std::array<int, 256> hist{};
        const uint32_t mask = shift == 24 ? 0 : (~0u << (shift + 8));
        for (int i = 0; i < nb; ++i) {
            if ((scores[i] & mask) != p.low) continue;
            const int bucket = (scores[i] >> shift) & 255u;
            hist[bucket] += weight(i);
            partial[compact ? 0 : i / (32 * stride)][bucket] += weight(i);
            if (cost && weight(i)) ++cost->all;
        }
        if (shift == 24) {
            const auto grouped = wave_first(scores, n, cost);
            assert(grouped == hist);
            hist = grouped;
        }
        for (int b = 0; b != 256; ++b) {
            int folded = partial[0][b];
            if (!compact) for (int w = 1; w != 32; ++w) folded += partial[w][b];
            assert(folded == hist[b]);
            partial[0][b] = 0;
        }
        int digit = 255;
        while (above + hist[digit] < width) above += hist[digit--];
        ++passes;
        const int word = QsaPrefix::encode_compact(digit, hist[digit], width - above);
        if (p.append(word, shift)) break;
        compact = QsaPrefix::compact(word);
        assert(compact == (hist[digit] <= 512));
    }

    // Same per-thread ranges and packed exclusive scan as register<11>, executed serially.
    int scan = 0;
    const int per = (nb + 1023) / 1024, budget = width - above;
    assert(per <= 11);
    for (int b0 = 0; b0 < nb; b0 += per) {
        const int end = std::min(b0 + per, nb);
        int gt = 0, eq = 0;
        for (int b = b0; b < end; ++b) {
            if (scores[b] > p.high()) gt += weight(b);
            else if (scores[b] >= p.low) eq += weight(b);
        }
        int pos = (scan & 4095) + std::min(scan >> 12, budget);
        int left = std::clamp(budget - (scan >> 12), 0, eq);
        scan += gt + (eq << 12);
        for (int b = b0; b < end; ++b) {
            const int take = scores[b] > p.high() ? weight(b) : scores[b] >= p.low ? std::min(weight(b), left) : 0;
            if (scores[b] <= p.high()) left -= take;
            for (int c = 0; c < take; ++c) out.at(pos++) = 4 * b + c;
        }
    }
    assert((scan & 4095) == above && (scan >> 12) >= budget);
    assert(out == want);
    return passes;
}

void boundaries() {
    // 128 tied full blocks fit the compact step, one more cell does not.
    Keys tied(129, 0xff112233u);
    Counts within, over;
    assert(check(tied, 512, 9, &within) == 4 && within.compact == 3);
    assert(check(tied, 513, 9, &over) == 4 && !over.compact);
    // Partial cut inside a singleton with nonzero low bits; selected bin crosses 0xff.
    assert(check({0xffffffffu, 0x04000001u, 0}, 8, 3) == 1);
    // A whole bin is needed; its internal order does not matter for chronological emit.
    assert(check({0x8a222222u, 0x8affffffu, 0x00ffffffu, 0}, 12, 8) == 1);
    // Two blocks in one bin including a one-cell tail (weight 5): cannot exit yet.
    assert(check({0x8a100000u, 0x8a300001u}, 5, 3) == 2);
    assert(check({0x00000000u, 0x00000000u, 0xffffffffu}, 8, 5) == 4);
    const uint32_t alphabet[] = {0u, 0x811122feu, 0x811122ffu, 0xffffffffu};
    for (int code = 0; code < 256; ++code) {
        Keys k(5, 0xffffffffu);
        for (int i = 0; i < 4; ++i) k[i] = alphabet[(code >> (2 * i)) & 3];
        for (int n = 1; n <= 16; ++n)
            for (int width = 1; width <= n; ++width) check(k, n, width);
    }
}

void sustained() {
    std::mt19937 rng(20261214);
    constexpr uint32_t exceptional[] = {0, 0x80000000u, 0x7fc00113u, 0xffc0000au, 0x7f800000u,
                                         0xff800000u, 1u, 0x80000001u, 0x7f7fffffu, 0xbf800000u};
    // Rewinds and empty/1/2/3-cell tails, including both ends of the long generation.
    for (int n : {2051, 2052, 2055, 2053, 2054, 2049, 32768, 32771, 32769, 32770, 40960, 40957, 40958, 40959, 45051}) {
        Keys k(11264, ~0u);
        for (int i = 0; i <= n / 4; ++i) {
            float f;
            const auto bits = exceptional[i % 10];
            std::memcpy(&f, &bits, sizeof f);
            k[i] = order(f);
        }
        check(k, n, std::min(n, 2051));
        std::iota(k.begin(), k.end(), 0x8a000001u);
        check(k, n, std::min(n, 2051));
        std::reverse(k.begin(), k.end());
        check(k, n, std::min(n, 2051));
    }
    // Reach the 11-block stride, including full waves of 352 blocks in
    // one field, 0/255 edges, mixed fields and a shortened final wave.
    for (uint32_t start : {0u, 87u, 253u}) {
        Keys test(11264);
        for (int i = 0; i < 11264; ++i) test[i] = (start + i % 3) << 24;
        check(test, 45051, 2051);
        std::fill(test.begin(), test.end(), (start + 2) << 24);
        check(test, 45051, 2051);
    }
    for (int pattern = 0; pattern < 4; ++pattern) {
        Counts cost;
        int total = 0;
        for (int bin = 0; bin < 8; ++bin) {
            for (int row = 0; row < 4; ++row) {
                const int n = 32768 + bin * 1024 + 509 + row;
                Keys k(10242, ~0u);
                for (int b = 0; b <= n / 4; ++b) {
                    float score = 0;
                    for (int h = 0; h < 4; ++h) {
                        const int x = int(rng() & 65535);
                        const int y = int(rng() & 65535);
                        score += std::max(0, x + y - 65535) / 32768.f;
                    }
                    if (pattern == 1) score = int(score * 8) / 8.f;
                    if (pattern == 2) score = .25f;
                    k[b] = order(score + (b == n / 4 && n % 4 && pattern != 2 ? 1e9f : 0.f));
                }
                if (pattern == 3) for (auto& x : k) x = rng();  // diffuse raw order keys
                total += check(k, n, 2051, &cost);
            }
        }
        std::printf("%s: 128 -> %d radix passes (32 synthetic rows); first atomics %d -> %d, all %d -> %d\n",
                    pattern == 0 ? "relu" : pattern == 1 ? "rounded" : pattern == 2 ? "all ties" : "diffuse",
                    total, cost.first, cost.grouped, cost.all, cost.all - cost.first + cost.grouped);
        std::printf("  compact %d/%d, histogram bins folded %d -> %d\n", cost.compact, total,
                    total * 8192, cost.heavy * 8192 + cost.compact * 256);
        assert(cost.compact + cost.heavy == total);
        if (pattern == 0) assert(cost.compact > 0);
        if (pattern == 2) assert(cost.compact == 0);
        if (pattern < 3) assert(cost.grouped < cost.first);
        if (pattern == 0) assert(total < 128);
        if (pattern == 2) assert(total == 128);
    }
}
}  // namespace

int main() {
    {
        using namespace strata::kernels;
        // Single-sequence graph dispatch agrees with the per-row selector at the tail boundary.
        for (int t = 1; t <= 32; ++t) {
            for (int end = 2047; end <= 2055; ++end) {
                assert(qsa_dense_contiguous_window(end - t, t, 2051) == (end <= 2051));
            }
        }
        assert(!qsa_dense_contiguous_window(-1, 1, 2051));
        assert(!qsa_dense_contiguous_window(0, 0, 2051));
        assert(!qsa_dense_contiguous_window(INT64_MAX, 32, 2051));
        assert(!qsa_dense_contiguous_window(0, 2, 1));
        assert(!qsa_dense_contiguous_window(0, 1, INT64_MIN));
        std::vector<int32_t> steps(2070 * kStepCount, 0);
        for (int i = 0; i < 2070; ++i) {
            auto* row = steps.data() + i * kStepCount;
            row[kStepNKv] = i + 1;
            row[kStepWidth] = std::min(i + 1, 2051);
        }
        assert(qsa_dense_score_free_prefix(steps.data(), 2070, 2051) == 2051);
        assert(qsa_dense_score_free_prefix(steps.data() + 2049 * kStepCount, 2, 2051) == 2);
        assert(qsa_dense_score_free_prefix(steps.data() + 2051 * kStepCount, 1, 2051) == 0);
        assert(qsa_dense_score_free_prefix(nullptr, 100, 2051) == 0);
        assert(qsa_dense_score_free_prefix(steps.data(), 100, 0) == 0);
        steps[122 * kStepCount + kStepWidth] = 1;
        assert(qsa_dense_score_free_prefix(steps.data(), 300, 2051) == 122);
        steps[kStepNKv] = -1;
        assert(qsa_dense_score_free_prefix(steps.data(), 2070, 2051) == 0);
        assert(qsa_dense_score_free_prefix(steps.data() + 2049 * kStepCount, 2, 2049) == 0);
    }

    boundaries();
    sustained();
}
