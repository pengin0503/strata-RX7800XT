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

int main() {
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
