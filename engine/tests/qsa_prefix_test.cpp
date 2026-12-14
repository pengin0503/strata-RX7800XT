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

// Sort complete blocks with their real partial tail; expand only the chosen cells.
int check(const Keys& scores, int n, int width) {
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
    for (int shift = 24; shift >= 0; shift -= 8) {
        std::array<int, 256> hist{};
        const uint32_t mask = shift == 24 ? 0 : (~0u << (shift + 8));
        for (int i = 0; i < nb; ++i)
            if ((scores[i] & mask) == p.low) hist[(scores[i] >> shift) & 255u] += weight(i);
        int digit = 255;
        while (above + hist[digit] < width) above += hist[digit--];
        ++passes;
        if (p.append(QsaPrefix::encode(digit, hist[digit], width - above), shift)) break;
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
    for (int pattern = 0; pattern < 3; ++pattern) {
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
                total += check(k, n, 2051);
            }
        }
        std::printf("%s: 128 -> %d radix passes (32 synthetic rows)\n",
                    pattern == 0 ? "relu" : pattern == 1 ? "rounded" : "all ties", total);
        if (pattern == 0) assert(total < 128);
        if (pattern == 2) assert(total == 128);
    }
}
}  // namespace

int main() {
    {
        using namespace strata::kernels;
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
