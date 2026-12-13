// Hardware-free indexing/recurrence oracle. This does not validate a
// device compiler's exp approximation, shuffle or barrier implementation.
#include "strata/kernels/gdn_rolling_layout.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

namespace {
using strata::kernels::gdn_rolling::locate;
using Column = std::array<float, 128>;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

void reference(Column& s, const float* k, float v, float g, float beta) {
    float sum[4]{};
    for (int i = 0; i < 128; ++i) sum[i/32] = std::fma(s[i], k[i], sum[i/32]);
    const float delta = (v - g * (sum[0] + sum[1] + sum[2] + sum[3])) * beta;
    for (int i = 0; i < 128; ++i) s[i] = std::fma(g, s[i], k[i] * delta);
}

int check(int hk, int hv) {
    constexpr int max_t = 16;
    const int channels = (2 * hk + hv) * 128 + 7;
    std::vector<float> input(channels * max_t);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = float(int((i * 173 + i / 17) % 1021) - 510) / 8192;
    int columns = 0;
    for (int head = 0; head < hv; ++head) {
#ifdef STRATA_GDN_PAIR_GROUPED
        const int qh = head / (hv / hk);
#else
        const int qh = head % hk;
#endif
        for (int col = 0; col < 128; ++col) {
            for (int rg = 0; rg < 4; ++rg) {
                const auto l = locate(head, col / 32, rg, col % 32, hk, hv);
                CHECK(l.col == col && l.k == (hk + qh) * 128 + rg * 32 + col % 32);
                CHECK(l.v == (2 * hk + head) * 128 + col);
                for (int r = 0; r < 32; ++r)
                    CHECK(l.base + r * l.stride + l.col == size_t(((rg * 32 + r) * hv + head) * 128 + col));
            }
            // Representative wave boundaries. Check every prefix, not
            // only the last state (a stale next row could otherwise hide).
            if (col % 32 != 0 && col % 32 != 31) continue;
            Column ref{}, got{}, keys{};
            for (int i = 0; i < 128; ++i) ref[i] = got[i] = float(i + col - 56) / 1024;
            for (int t = 0; t < max_t; ++t) {
                const float* row = input.data() + t * channels;
                const float gate = std::exp(-0.02f * (t + head + 1));
                const float beta = (t + 1) / 32.f;
                reference(ref, row + (hk + qh) * 128, row[(2 * hk + head) * 128 + col], gate, beta);
                float sums[4]{};
                for (int rg = 0; rg < 4; ++rg) {
                    for (int lane = 0; lane < 32; ++lane)
                        keys[32 * rg + lane] = row[locate(head, col / 32, rg, lane, hk, hv).k];
                    for (int r = 0; r < 32; ++r) {
                        const int i = 32 * rg + r;
                        sums[rg] = std::fma(got[i], keys[i], sums[rg]);
                    }
                }
                const float v = row[locate(head, col / 32, 0, col % 32, hk, hv).v];
                const float delta = (v - gate * (sums[0] + sums[1] + sums[2] + sums[3])) * beta;
                for (int i = 0; i < 128; ++i) got[i] = std::fma(gate, got[i], keys[i] * delta);
                CHECK(std::memcmp(ref.data(), got.data(), sizeof(float) * 128) == 0);
                ++columns;
            }
        }
    }
    return columns;
}
}  // namespace

int main() {
    const int columns = check(1, 1) + check(2, 6) + check(16, 32) + check(16, 48);
    std::printf("%d bitwise host column-prefix comparisons OK\n", columns);
}
