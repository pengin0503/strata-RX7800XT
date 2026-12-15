#include "strata/kernels/mtp_attn_live_chunks.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {
using namespace strata::kernels::mtp_attn_live;
void require(bool ok, const char* what) {
    if (!ok) { std::cerr << "FAIL: " << what << '\n'; std::exit(1); }
}

void check(int capacity, int heads, std::initializer_list<int> widths) {
    const int chunks = capacity / 64;
    const int groups = grid_chunks(chunks, heads);
    require(groups > 0 && groups <= chunks, "bounded grid");
    int prior_generation = 0;
    // Replayed graph may leave poisoned partials from a larger prior width in
    // the dead suffix, but the bounded merge reads only this generation.
    std::vector<int> partials(chunks, 0);
    for (int width : widths) {
        ++prior_generation;
        const int live = active_chunks(width, chunks);
        const int expected = (std::clamp(width, 0, capacity) + 63) / 64;
        require(live == expected, "exact width / ragged last chunk");
        std::vector<int> visited(chunks, 0);
        int queries = 0;
        for (int group = 0; group < groups; ++group) {
            bool first = true;
            for (int chunk = group; chunk < live; chunk += groups) {
                if (first) ++queries;
                first = false;
                ++visited[chunk];
                partials[chunk] = prior_generation;
            }
        }
        require(queries == std::min(live, groups), "one query staging per active group");
        for (int c = 0; c < chunks; ++c) {
            require(visited[c] == (c < live), "every live chunk exactly once, no empty work");
            if (c < live) require(partials[c] == prior_generation, "everything merged was refreshed");
            else require(partials[c] != prior_generation, "no writes to stable dead suffix");
        }
    }
}
// The stock single-chunk kernel reuses dead Q storage for these two
// value-phase arrays. The tiled path may *not* preserve that alias:
// wavegroup 0 must score again with precisely its original Q image.
template<int Scales>
void query_survives_value_phase(int width) {
    QueryAndValueTiles<8, 256, Scales> tile{};
    constexpr int cap = 32768 / 64, groups = grid_chunks(cap, 2);
    static_assert(groups == 120);
    for (int h = 0; h < 8; ++h)
        for (int d = 0; d < 256; ++d)
            tile.query[h][d] = float(256 * h + d + 1);
    const int live = active_chunks(width, cap);
    int done = 0;
    for (int chunk = 0; chunk < live; chunk += groups) {  // workgroup zero
        for (int h = 0; h < 8; ++h)
            for (int d = 0; d < 256; ++d)
                require(tile.query[h][d] == float(256 * h + d + 1), "Q survives prior value phase");
        for (int c = 0; c < kCellsPerChunk; ++c)
            for (float& score : tile.score_rows()[c]) score = -5.0f - float(chunk);
        for (int g = 0; g < Scales; ++g)
            for (float& scale : tile.scale_groups()[g]) scale = -101.0f - float(chunk);
        // Maintain proof of the final round too, not just the rounds that
        // happen to enter the loop again at these widths.
        for (int h = 0; h < 8; ++h)
            for (int d = 0; d < 256; ++d)
                require(tile.query[h][d] == float(256 * h + d + 1), "value phase never aliases Q");
        ++done;
    }
    require(done == 1 + (live - 1) / groups, "successive live chunks validated");
}
}  // namespace

int main() {
    require(grid_chunks(512, 2) == 120 && grid_chunks(512, 4) == 60, "budget for both KV heads of Swift");
    require(grid_chunks(0, 2) == 0 && grid_chunks(16, 0) == 0, "invalid capacity or heads");
    for (int cap : {64, 128, 4096, 8192, 32768, 1048576}) {
        for (int heads : {1, 2, 4, 8, 32, 256}) {
            check(cap, heads, {-1, 0, 1, 31, 63, 64, 65, 127, 128, 129, cap - 1, cap,
                               cap + 17, 4097, 63, 0, cap / 3, cap / 2, cap, 1});
        }
    }
    for (int width : {7680, 7681, 8192, 32768}) {
        query_survives_value_phase<0>(width);
        query_survives_value_phase<4>(width);
        query_survives_value_phase<8>(width);
    }
    std::cout << "PASS: 720 schedule cases plus 12 tiled Q/value lifetime cases\n";
}
