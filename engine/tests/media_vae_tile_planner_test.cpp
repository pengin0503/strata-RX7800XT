// engine/tests/media_vae_tile_planner_test.cpp
//
// Standalone C++20/23 offline unit tests for the generic VAE tile planner
// (engine/include/strata/media/vae_tile_planner.hpp).
//
// Build (no GPU, no HIP/ROCm, no CMake):
//   g++ -std=c++23 -O2 -Wall -Wextra -Werror -Iengine/include
//       engine/tests/media_vae_tile_planner_test.cpp -o /tmp/media_vae_tile_planner_test
//   /tmp/media_vae_tile_planner_test

#include "strata/media/vae_tile_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

constexpr std::uint64_t MIB = 1024ULL * 1024ULL;

void test_spec_validation() {
    using namespace strata::media;
    const TileSpec def{};
    CHECK(def.valid());
    CHECK((!TileSpec{512, 600, 16, 32}.valid()));   // stride > tile
    CHECK((!TileSpec{512, 496, 16, 32}.valid()));   // overlap 16 < 2*border
    CHECK((!TileSpec{500, 384, 16, 32}.valid()));   // misaligned tile
    CHECK((!TileSpec{512, 384, 100, 32}.valid()));  // border too wide
    CHECK((TileSpec{512, 384, 16, 1}.valid()));
}

void test_partition_and_coverage() {
    using namespace strata::media;
    const TileSpec spec{};  // 512 / 384 / 16 / 32
    const TilePlan plan = plan_2d_tiles(1024, 1024, spec);
    CHECK(plan.valid());
    CHECK(plan.nx() == 3 && plan.ny() == 3 && plan.tiles.size() == 9);

    // Every pixel lies inside at least one tile and inside at least one kept region.
    std::vector<std::uint32_t> cover(1024 * 1024, 0), kept(1024 * 1024, 0);
    for (const auto& t : plan.tiles) {
        CHECK(t.x + t.w <= plan.width && t.y + t.h <= plan.height);
        CHECK(t.keep_x1 < t.w && t.keep_y1 < t.h);
        CHECK(t.keep_x0 + t.keep_x1 < t.w && t.keep_y0 + t.keep_y1 < t.h);
        for (std::uint32_t y = t.y; y < t.y + t.h; ++y) {
            for (std::uint32_t x = t.x; x < t.x + t.w; ++x) cover[y * 1024 + x]++;
        }
        for (std::uint32_t y = t.y + t.keep_y0; y < t.y + t.h - t.keep_y1; ++y) {
            for (std::uint32_t x = t.x + t.keep_x0; x < t.x + t.w - t.keep_x1; ++x) {
                kept[y * 1024 + x]++;
            }
        }
    }
    for (std::uint32_t p : cover) CHECK(p >= 1);
    for (std::uint32_t p : kept) CHECK(p >= 1);

    // Separable feather weights form a partition of unity on every pixel.
    CHECK(verify_axis_partition(plan.ax) && verify_axis_partition(plan.ay));
    for (std::uint32_t y = 0; y < 1024; y += 7) {
        for (std::uint32_t x = 0; x < 1024; x += 7) {
            double sum = 0.0;
            for (std::size_t i = 0; i < plan.tiles.size(); ++i) {
                const double w = plan.weight(i, x, y);
                CHECK(w >= -1e-12 && w <= 1.0 + 1e-12);
                sum += w;
            }
            CHECK(std::fabs(sum - 1.0) < 1e-9);
        }
    }
    // Exact half-and-half feather at the first cut point.
    const std::uint32_t c0 = plan.ax.cut[0];
    CHECK(c0 == 448);
    CHECK(std::fabs(plan.weight(0, c0, 100) - 0.5) < 1e-12);
    CHECK(std::fabs(plan.weight(1, c0, 100) - 0.5) < 1e-12);
    CHECK(std::fabs(plan.weight(2, c0, 100)) < 1e-12);

    // 2048^2 Qwen-style 2K grid: 512 / 384 -> 6 x 6 tiles, sampled partition.
    const TilePlan big = plan_2d_tiles(2048, 2048, spec);
    CHECK(big.valid() && big.nx() == 5 && big.ny() == 5);
    CHECK(big.ax.origin.back() + big.ax.width.back() == 2048);
    CHECK(verify_axis_partition(big.ax));
    CHECK(verify_axis_partition(big.ay));
    for (std::uint32_t y = 0; y < 2048; y += 31) {
        for (std::uint32_t x = 0; x < 2048; x += 31) {
            double sum = 0.0;
            for (std::size_t i = 0; i < big.tiles.size(); ++i) sum += big.weight(i, x, y);
            CHECK(std::fabs(sum - 1.0) < 1e-9);
        }
    }

    // Non-multiple-of-stride extent (Wan TI2V 1280x704) stays covered.
    const TilePlan odd = plan_2d_tiles(704, 1280, spec);
    CHECK(odd.valid() && verify_axis_partition(odd.ax) && verify_axis_partition(odd.ay));
    CHECK(odd.ax.origin.back() + odd.ax.width.back() == 1280);
    CHECK(odd.ay.origin.back() + odd.ay.width.back() == 704);
}

void test_budget_selection() {
    using namespace strata::media;
    const std::vector<TileSpec> cands{
        TileSpec{512, 384, 16, 32}, TileSpec{384, 288, 16, 32},
        TileSpec{256, 192, 16, 32}, TileSpec{128, 96, 4, 32},
    };
    VaeBudget b;
    b.vram_budget_bytes = 4096 * MIB;
    b.weights_bytes = 680 * MIB;
    b.fixed_scratch_bytes = 512 * MIB;
    b.latent_channels = 64;
    const auto huge = choose_tile_plan(1024, 1024, b, cands, 1536);
    CHECK(huge.fits && !huge.tiled);

    const auto forced = choose_tile_plan(2048, 2048, b, cands, 1536);
    CHECK(forced.fits && forced.tiled && forced.spec.tile == 512);

    VaeBudget tight = b;
    tight.vram_budget_bytes = 800 * MIB;
    tight.fixed_scratch_bytes = 64 * MIB;
    const auto small = choose_tile_plan(2048, 2048, tight, cands, 1536);
    CHECK(small.fits && small.tiled && small.spec.tile == 256);
    CHECK(small.estimated_peak_bytes <= tight.vram_budget_bytes);
    CHECK(estimate_decode_peak_bytes(tight, 512, 512) > tight.vram_budget_bytes);

    // No candidate fits: report fits=false even for the smallest spec.
    const std::vector<TileSpec> big_only{TileSpec{512, 384, 16, 32}};
    const auto none = choose_tile_plan(2048, 2048, tight, big_only, 1536);
    CHECK(!none.fits);

    // Invalid specs are skipped.
    const std::vector<TileSpec> invalid{TileSpec{512, 508, 16, 32}};
    CHECK(!choose_tile_plan(2048, 2048, b, invalid, 1536).fits);
}

void test_causal_3d_chunks() {
    using namespace strata::media;
    CHECK(valid_video_frame_count(81, 4) && valid_video_frame_count(121, 4));
    CHECK(valid_video_frame_count(121, 8) && !valid_video_frame_count(80, 4));
    CHECK(!valid_video_frame_count(122, 8) && !valid_video_frame_count(121, 0));
    CHECK(latent_frames_from_video_frames(81, 4) == 21);
    CHECK(latent_frames_from_video_frames(121, 4) == 31);
    CHECK(latent_frames_from_video_frames(121, 8) == 16);
    CHECK(latent_frames_from_video_frames(80, 4) == 0);

    const auto chunks = plan_causal_chunks(121, 4, 8, 2, 2);
    CHECK(chunks.size() == 4);
    CHECK(chunks.front().frame_begin == 0 && chunks.back().frame_end == 121);
    CHECK(chunks.front().latent_begin == 0 && chunks.back().latent_end == 31);
    for (std::size_t i = 0; i < chunks.size(); ++i) {
        const auto& c = chunks[i];
        CHECK(c.cache_end == c.latent_begin && c.cache_end - c.cache_begin <= 2);
        CHECK(c.causal_pad == 4);
        CHECK(c.frame_end > c.frame_begin);
        if (i > 0) CHECK(chunks[i - 1].frame_end == c.frame_begin);
        if (i + 1 < chunks.size()) CHECK(c.latent_end == chunks[i + 1].latent_begin);
    }
    CHECK(chunks[0].frame_end == 29 && chunks[1].frame_begin == 29);
    CHECK(chunks[1].cache_begin == 6 && chunks[3].cache_begin == 22);

    const auto ltx = plan_causal_chunks(121, 8, 4, 2, 2);
    CHECK(ltx.size() == 4 && ltx.front().frame_begin == 0 && ltx.back().frame_end == 121);
    CHECK(ltx[1].frame_begin == ltx[0].frame_end && ltx[1].cache_begin == 2);

    CHECK(plan_causal_chunks(80, 4, 8).empty());
    CHECK(plan_causal_chunks(121, 4, 0).empty());
}

}  // namespace

int main() {
    test_spec_validation();
    test_partition_and_coverage();
    test_budget_selection();
    test_causal_3d_chunks();
    std::cout << "MEDIA_VAE_TILE_PLANNER_TEST PASS (" << g_checks << " checks)\n";
    return 0;
}
