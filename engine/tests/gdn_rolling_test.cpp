// Hardware-free indexing/recurrence oracle. This does not validate a
// device compiler's exp approximation, shuffle or barrier implementation.
#include "strata/kernels/gdn_rolling_layout.hpp"
#include "strata/kernels/gdn_conv_fusion.hpp"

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

void check_guard() {
    using namespace strata::kernels::gdn_rolling;
    constexpr int hv = 2, c = 512, rows = 4, layers = 3;
    constexpr int state = hv * 128 * 128, stride = state + 3 * c;
    constexpr int hs = rows * c, gb = rows * hv;
    std::vector<float> out(stride * layers), qkv(hs * layers), h(hs * layers), gate(gb * layers), beta(gb * layers);
    int32_t keep = 0;
    auto ok = [&](int64_t ss, int64_t conv, int64_t qs, const float* q, const float* input, const float* g,
                  const float* b, const int32_t* count) {
        return can_fuse(out.data(), ss, conv, q, qs, input, hs, g, b, gb, c, 1, hv, rows, layers, count);
    };
    CHECK(ok(stride, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride - 1, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state - 1, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs - 1, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, INT64_MAX, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(INT64_MAX, INT64_MAX - 1, hs, qkv.data(), h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, nullptr, h.data(), gate.data(), beta.data(), &keep));
    // A one-word overlap with the very last layer still forbids fusion.
    const float* tail = &out.back();
    CHECK(!ok(stride, state, hs, tail, h.data(), gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), tail, gate.data(), beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), tail, beta.data(), &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), gate.data(), tail, &keep));
    CHECK(!ok(stride, state, hs, qkv.data(), h.data(), gate.data(), beta.data(), reinterpret_cast<const int32_t*>(tail)));
    for (int width : {c - 1, c, 512 * hv, 512 * hv + 1}) {
        constexpr int max_c = 512 * hv + 1;
        std::vector<float> padded(state + 3 * max_c), a(rows * max_c), b(rows * max_c);
        CHECK(can_fuse(padded.data(), padded.size(), state, a.data(), a.size(), b.data(), b.size(),
                       gate.data(), beta.data(), gb, width, 1, hv, rows, 1, &keep) == (width >= c && width <= 512 * hv));
    }
}

void check_history(int hv, int c) {
    using namespace strata::kernels::gdn_rolling;
    std::vector<float> qkv(16 * c), initial(3 * c + 11);
    for (int i = 0; i < 16 * c; ++i) qkv[i] = float(i + 1);
    for (size_t i = 0; i < initial.size(); ++i) initial[i] = -float(i + 1);
    for (int n = 0; n <= 16; ++n) {
        auto hist = initial;
        std::vector<int> writes(c);
        for (int head = 0; head < hv; ++head) for (int block = 0; block < 4; ++block)
            for (int rg = 0; rg < 4; ++rg) for (int lane = 0; lane < 32; ++lane) {
                const auto ch = channel(head, block, rg, lane);
                if (ch < size_t(c)) ++writes[ch];
                append_history(hist.data(), qkv.data(), c, ch, n);
            }
        for (int i = 0; i < c; ++i) {
            CHECK(writes[i] == 1);
            float a = initial[3 * i], b = initial[3 * i + 1], d = initial[3 * i + 2];
            for (int t = 0; t < n; ++t) { a = b; b = d; d = qkv[t * c + i]; }
            CHECK(hist[3 * i] == a && hist[3 * i + 1] == b && hist[3 * i + 2] == d);
        }
        for (size_t j = 3 * c; j < hist.size(); ++j) CHECK(hist[j] == initial[j]);
    }
}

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
    check_guard();
    check_history(1, 384);
    check_history(6, 1281);
    check_history(32, 16384);
    check_history(48, 10240);
    const int columns = check(1, 1) + check(2, 6) + check(16, 32) + check(16, 48);
    std::printf("%d bitwise host column-prefix comparisons OK\n", columns);
}
