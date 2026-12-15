#include "strata/prefill/shared_pfg.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::prefill::shared_pfg;

static void coverage(int rows) {
    // Independently count every output of the candidate CTA/wave/lane map.
    const int grid = ((rows + 127) / 128) * 8;
    std::vector<uint8_t> seen(size_t(rows) * 512);
    for (int b = 0; b < grid; ++b) {
        const auto tile = block_origin(b, rows);
        for (int lane = 0; lane < 256; ++lane) {
            const int f = tile.feature + output_feature(lane);
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 8; ++j) {
                const int r = tile.row + output_row(lane, i, j);
                if (r >= rows) continue;
                assert(f >= 0 && f < 512 && r >= 0);
                ++seen[size_t(r) * 512 + f];
            }
        }
    }
    assert(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));
}

static void verify_dot_order() {
    uint32_t rng = 1241377;
    auto next = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return rng;
    };
    constexpr int cols = 512, k = 2048;
    std::vector<float> weight[2] = {std::vector<float>(cols * k), std::vector<float>(cols * k)};
    for (auto& w : weight) {
        // Decode Q8_0-style blocks to binary16 for the independent reference.
        // Generated scales are exact binary fractions in both images.
        for (size_t i = 0; i < w.size(); i += 32) {
            const _Float16 scale = _Float16(float((next() % 511) + 1) / 8192.0f);
            for (size_t j = 0; j < 32; ++j)
                w[i + j] = float(_Float16(float(scale) * float(int(next() & 255) - 128)));
        }
    }
    for (int r = 0; r < 9; ++r) {
        std::vector<float> x(k);
        for (auto& v : x) v = float(_Float16(float(int(next() & 2047) - 1024) / 128.0f));
        for (int logical = 0; logical < cols; ++logical) {
            float ref[2]{}, out[2]{};
            for (int branch = 0; branch < 2; ++branch)
                for (int c = 0; c < k; ++c)
                    ref[branch] = std::fma(x[c], weight[branch][logical * k + c], ref[branch]);
            const int base = logical - logical % 64;
            const int lane = ((logical % 64) / 16) * 64 + (logical % 16);
            assert(base + output_feature(lane) == logical);
            const int gates = weight_stage_row(lane, false), ups = weight_stage_row(lane, true);
            for (int block = 0; block < k; block += 32) {
                for (int frag = 0; frag < 32; frag += 16)
                    for (int c = block + frag; c < block + frag + 16; ++c) {
                        out[0] = std::fma(x[c], weight[weight_branch(gates)][(base + weight_feature(gates)) * k + c], out[0]);
                        out[1] = std::fma(x[c], weight[weight_branch(ups)][(base + weight_feature(ups)) * k + c], out[1]);
                    }
            }
            assert(std::memcmp(out, ref, sizeof(ref)) == 0);
            const float separate = ref[0] / (1.0f + std::exp(-ref[0])) * ref[1];
            const float fused = swiglu_value(out[0], out[1], [](float v) { return std::exp(v); });
            assert(std::memcmp(&separate, &fused, sizeof(fused)) == 0);
        }
    }
}

int main() {
    static_assert(!shape(4095, 512, 2048, 2 * 512 * 2048, false));
    static_assert(!shape(8192, 513, 2048, 2 * 513 * 2048, false));
    static_assert(!shape(8192, 512, 2304, 2 * 512 * 2304, false));
    static_assert(!shape(8192, 512, 2048, 2 * 512 * 2048 - 1, false));
    static_assert(!shape(8192, 512, 2048, 2 * 512 * 2048, true));
    static_assert(shape(8192, 512, 2048, 2 * 512 * 2048, false));
    static_assert(shape(8192, 512, 2048, 2 * 512 * 2112, true));
    for (int rows : {1, 15, 16, 17, 127, 128, 129, 1023, 1024, 1025, 4096, 4097, 8191, 8192}) coverage(rows);
    verify_dot_order();
    std::puts("14 shared PFG tile shapes and 4608 exact paired CPU dots passed");
}
