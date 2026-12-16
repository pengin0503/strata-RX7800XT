#include "strata/kernels/qsa_score_stripe.hpp"
#include "strata/prefill/qsa_score_slab.hpp"
#include "strata/prefill/qsa_rope_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::prefill;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
using Stripe = strata::kernels::QsaScoreStripe;

// Replay the producer-to-consumer addresses, including rows whose tail
// coincides with the next row's *pooled* block. Count logical operands,
// not DRAM traffic; the warp reference loads 4 query heads + one key.
void stripe_case(int ctx, int rows, int pitch) {
    constexpr int head = 128 * sizeof(float);
    CHECK(Stripe::eligible(rows, pitch, ctx / 4 + 1));
    uint64_t stock = 0, staged = 0, pooled = 0, dead = 0;
    for (int group = 0; group < Stripe::groups(rows); ++group) {
        const int q0 = group * Stripe::queries;
        const int n = Stripe::rows(rows, q0);
        CHECK(n == std::min(rows - q0, 4));
        int last[4] = {};
        int top = -1;
        for (int q = 0; q < n; ++q) {
            last[q] = (ctx - rows + q0 + q + 1) / 4;
            top = std::max(top, last[q]);
            stock += uint64_t(last[q] + 1) * 5 * head;
        }
        std::vector<int8_t> seen(n * pitch);
        for (int x = 0; x < Stripe::stripes(ctx / 4 + 1); ++x) {
            staged += n * 4 * head;
            for (int wave = 0; wave < Stripe::waves; ++wave) {
                const int end = Stripe::end(x, top);
                for (int b = Stripe::first(x, wave); b < end; b += Stripe::waves) {
                    CHECK(b < pitch && b <= top);
                    if (b < top) pooled += head;
                    bool used_tail = false;
                    for (int q = 0; q < n; ++q) {
                        if (b > last[q]) continue;
                        CHECK(!seen[q * pitch + b]);
                        const bool tail = b == last[q];
                        used_tail |= tail;
                        seen[q * pitch + b] = tail ? 2 : 1;
                    }
                    if (used_tail) dead += head;
                }
            }
        }
        for (int q = 0; q < n; ++q)
            for (int b = 0; b < pitch; ++b)
                CHECK(seen[q * pitch + b] == (b < last[q] ? 1 : b == last[q] ? 2 : 0));
    }
    CHECK(staged + pooled + dead < stock / 10);
    if (rows == 256 || ctx == 1048576)
        std::printf("QSA score stripe ctx=%d rows=%d reference=%llu B stripe=%llu B\n", ctx, rows,
                    (unsigned long long) stock, (unsigned long long) (staged + pooled + dead));
}
void score_stripe() {
    CHECK(!Stripe::eligible(31, 2049, 2049));
    CHECK(!Stripe::eligible(257, 2049, 2049));
    CHECK(!Stripe::eligible(64, 262146, 1024));  // live, not reserved
    CHECK(!Stripe::eligible(64, 262146, 0));     // captured decode
    CHECK(!Stripe::eligible(64, 1024, 1025));
    CHECK(!Stripe::eligible(64, INT64_MAX, INT64_MAX));
    for (int ctx : {4096, 4097, 4098, 4099, 4607, 4608, 8192, 32768, 65539})
        for (int n : {32, 33, 63, 64, 65, 127, 255, 256})
            stripe_case(ctx, n, ctx / 4 + (n & 1 ? 1 : 32));
    stripe_case(1048576, 64, 262146);
}
}  // namespace

int main() {
    score_stripe();
    CHECK(qsa_pair_reload_layout(0x10000, 0x10000, 4, 2, 512, 256, 512, 256));
    CHECK(qsa_pair_reload_layout(0x10000, 0x40000, 4, 16, 8192, 512, 4096, 256));
    CHECK(!qsa_pair_reload_layout(0x10000, 0x10004, 1, 1, 256, 256, 256, 256));
    CHECK(!qsa_pair_reload_layout(0x10004, 0x10000, 1, 1, 256, 256, 256, 256));
    CHECK(!qsa_pair_reload_layout(0x10000, 0x10000, 4, 2, 512, 256, 1024, 256));
    CHECK(!qsa_pair_reload_layout(0x10000, 0x20000, 4, 2, 256, 256, 512, 256));
    CHECK(!qsa_pair_reload_layout(UINTPTR_MAX - 4, 0x20000, 4, 2, 512, 256, 512, 256));
    CHECK(!qsa_pair_reload_layout(0x10000, 0x20000, INT64_MAX, INT64_MAX, 512, 256, 512, 256));
    CHECK(qsa_pair_reload_layout(0x10000, 0x10400, 1, 1, 256, 256, 256, 256));
    constexpr int64_t max_blocks = (1 << 20) / 4 + 2;
    const auto old = qsa_score_slab(max_blocks, 256, false);
    const auto compact = qsa_score_slab(max_blocks, 256, true);
    CHECK(old.cells == 256 * max_blocks);
    CHECK(compact.cells == 64 * max_blocks);
    CHECK(qsa_score_slab(max_blocks, 40, true).cells == 40 * max_blocks);
    CHECK(!qsa_score_slab(0, 256, true).cells);
    CHECK(!qsa_score_slab(max_blocks, 0, true).cells);
    CHECK(!qsa_score_slab(INT64_MAX, 256, true).cells);

    int64_t checked = 0;
    constexpr int step_count = 4, k_bid = 2;
    std::mt19937 rng(13823);
    for (const int64_t ctx : {8192, 32768, 131072, 262144, 524288, 1048576}) {
        for (int64_t configured : {16, 33, 64, 256}) {
            const auto off = qsa_score_slab(ctx / 4 + 2, configured, false);
            const auto on = qsa_score_slab(ctx / 4 + 2, configured, true);
            for (const int64_t prompt : {1, 63, 256, 302, 4096, 8192}) {
                for (int64_t pos : {int64_t(0), int64_t(rng() % uint32_t(ctx - prompt + 1)), ctx - prompt}) {
                    std::vector<int32_t> steps(size_t(prompt) * step_count);
                    for (int64_t i = 0; i < prompt; ++i) steps[i * step_count + k_bid] = int32_t((pos + i + 1) / 4);
                    for (const auto& slab : {off, on}) {
                        for (int64_t i = 0; i < prompt;) {
                            const auto batch = qsa_score_batch(slab, steps.data(), prompt, i);
                            CHECK(batch.rows >= 1 && batch.rows <= prompt - i && batch.rows <= configured);
                            CHECK(batch.pitch >= 1 && batch.pitch <= slab.pitch_max);
                            CHECK(batch.rows * batch.pitch <= slab.cells);
                            for (int64_t r = i; r < i + batch.rows; ++r)
                                CHECK(steps[r * step_count + k_bid] < batch.pitch);
                            if (!slab.compact) CHECK(batch.rows == std::min(configured, prompt - i) && batch.pitch == slab.pitch_max);
                            if (ctx == 1048576 && configured == 256) {
                                if (pos == 0 && prompt >= 256 && i == 0) CHECK(batch.rows == 256);
                                if (pos >= ctx - 8192 && prompt >= 256 && i == 0 && slab.compact) CHECK(batch.rows >= 64 && batch.rows < 67);
                            }
                            i += batch.rows;
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    const std::array<int32_t, 4> malformed{0, 0, int32_t(max_blocks), 0};
    CHECK(qsa_score_batch(compact, malformed.data(), 1, 0).rows == 0);
    CHECK(qsa_score_batch(compact, malformed.data(), 1, 1).rows == 0);
    std::printf("%lld QSA score slab batches verified\n", (long long) checked);
}
