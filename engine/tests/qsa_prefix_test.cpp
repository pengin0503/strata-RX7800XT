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
struct Counts {
    int all = 0, first = 0, grouped = 0, compact = 0, heavy = 0;
    int rank = 0, saved = 0, max_keys = 0, words = 0;
};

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

// Model one wave per pivot: atomic arrival order is intentionally unrelated
// to block order. Only the threshold and strictly higher cell count escape.
void wave_rank(const Keys& packed, QsaPrefix& p, int& above, int n, int width) {
    using W = strata::kernels::QsaWaveRank;
    assert(!packed.empty() && packed.size() <= 32);
    int winners = 0;
    uint32_t winner = 0;
    int prior = 0;
    for (unsigned w = 0; w < packed.size(); ++w) {
        const uint32_t pivot = W::suffix(packed[w]);
        uint32_t gt = 0, eq = 0, tail = 0;
        for (unsigned lane = 0; lane < packed.size(); ++lane) {
            const uint32_t bit = 1u << lane;
            if (W::suffix(packed[lane]) > pivot) gt |= bit;
            if (W::suffix(packed[lane]) == pivot) eq |= bit;
            if (W::partial(packed[lane])) tail |= bit;
        }
        const int before = above + W::cells(__builtin_popcount(gt), gt & tail, n % 4);
        const int ties = W::cells(__builtin_popcount(eq), eq & tail, n % 4);
        if (!W::wins(eq, w, before, ties, width)) continue;
        ++winners;
        prior = before;
        winner = p.low | pivot;
    }
    assert(winners == 1);
    p.low = winner;
    above = prior;
}

// Sort complete blocks with their real partial tail; expand only the chosen cells.
int check(const Keys& scores, int n, int width, Counts* cost = nullptr, bool wave = false) {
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
    using W = strata::kernels::QsaWaveRank;
    std::array<Histogram, 32> partial;
    std::array<std::array<uint32_t, 128>, 32> pairs;
    const int stride = (nb + 1023) / 1024;
    bool compact = false;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (!compact) {
            if (wave) { for (auto& h : pairs) h.fill(0); }
            else { for (auto& h : partial) h.fill(0); }
        }
        if (cost && !wave) ++(compact ? cost->compact : cost->heavy);
        if (cost && wave) cost->words += compact ? 128 : 4096;
        std::array<int, 256> hist{};
        const uint32_t mask = shift == 24 ? 0 : (~0u << (shift + 8));
        for (int i = 0; i < nb; ++i) {
            if ((scores[i] & mask) != p.low) continue;
            const int bucket = (scores[i] >> shift) & 255u;
            hist[bucket] += weight(i);
            const int row = compact ? 0 : i / (32 * stride);
            if (wave) pairs[row][bucket >> 1] += W::addend(bucket, weight(i));
            else partial[row][bucket] += weight(i);
            if (cost && !wave && weight(i)) ++cost->all;
        }
        if (shift == 24 && !wave) {
            const auto grouped = wave_first(scores, n, cost);
            assert(grouped == hist);
            hist = grouped;
        }
        int digit = -1;
        if (wave) {
            int prior = above;
            for (int pair = 127; pair >= 0; --pair) {
                uint32_t sum = pairs[0][pair];
                if (!compact) for (int w = 1; w < 32; ++w) sum += pairs[w][pair];
                pairs[0][pair] = 0;
                const int odd = int(sum >> 16), even = int(sum & 65535u);
                assert(odd == hist[pair * 2 + 1] && even == hist[pair * 2]);
                if (prior < width && width <= prior + odd + even) {
                    const auto cut = W::cut(pair, odd, even, prior, width);
                    assert(digit == -1 && cut.cells == hist[cut.digit]);
                    assert(cut.above < width && width <= cut.above + cut.cells);
                    digit = cut.digit;
                    assert(cut.above == above + std::accumulate(hist.begin() + digit + 1, hist.end(), 0));
                    above = cut.above;
                }
                prior += odd + even;
            }
            assert(digit >= 0);
        } else {
            for (int b = 0; b != 256; ++b) {
                int folded = partial[0][b];
                if (!compact) for (int w = 1; w != 32; ++w) folded += partial[w][b];
                assert(folded == hist[b]);
                partial[0][b] = 0;
            }
            digit = 255;
            while (above + hist[digit] < width) above += hist[digit--];
        }
        ++passes;
        const int word = QsaPrefix::encode_compact(digit, hist[digit], width - above)
                         | (wave && W::eligible(shift, hist[digit]) ? W::flag : 0);
        if (p.append(word, shift)) break;
        if (word & W::flag) {
            Keys packed;
            for (int i = 0; i < nb; ++i) {
                if (weight(i) && W::matches(scores[i], p.low, shift))
                    packed.push_back(W::pack(scores[i], weight(i)));
            }
            assert(int(packed.size()) == (hist[digit] + 3) / 4);
            for (unsigned seed = 1; seed <= 3; ++seed) {
                std::shuffle(packed.begin(), packed.end(), std::mt19937(seed));
                auto temp = p;
                int gt = above;
                wave_rank(packed, temp, gt, n, width);
                int expected = 0, same = 0;
                for (int b : blocks) {
                    if (scores[b] > temp.low) expected += weight(b);
                    if (scores[b] == temp.low) same += weight(b);
                }
                assert(expected == gt && gt < width && width <= gt + same);
            }
            wave_rank(packed, p, above, n, width);
            if (cost) {
                ++cost->rank;
                cost->max_keys = std::max(cost->max_keys, int(packed.size()));
            }
            break;
        }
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
    if (!wave) {
        const int shortened = check(scores, n, width, cost, true);
        assert(shortened <= passes);
        if (cost) cost->saved += passes - shortened;
    }
    return passes;
}

void boundaries() {
    // A 32-slot wave may hold a partial block but never a 33rd key.
    for (int n : {125, 126, 127, 128, 129}) {
        Keys keys(33, 0xffffffffu);
        keys[0] = 0xffff0000u;
        keys[n / 4] = 0xffffaaaau;
        for (int w = 1; w < n; ++w) {
            Counts c;
            check(keys, n, w, &c);
            assert(c.rank == (n <= 128));
            if (c.rank) assert(c.max_keys == 32);
        }
    }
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
        std::printf("  wave-rank: hits %d/32, peak keys %d, radix passes %d -> %d\n",
                    cost.rank, cost.max_keys, total, total - cost.saved);
        std::printf("  wave-rank: folded words %d -> %d\n", cost.heavy * 8192 + cost.compact * 256, cost.words);
        assert(2 * cost.words <= cost.heavy * 8192 + cost.compact * 256);
        if (pattern == 0) assert(cost.rank > 0 && cost.saved >= cost.rank);
        if (pattern == 2) assert(!cost.rank && !cost.saved);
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
