#include "strata/kernels/mtp_pair_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <limits>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    namespace k = strata::kernels;
    int cases = 0;
    for (int max_t = 2; max_t <= 8; ++max_t) {
        for (int rows = 1; rows <= max_t; ++rows) for (int steps = 1; steps < max_t; ++steps) {
            for (int heads : {8, 16, 32, 64}) for (int32_t p : {0, 1, 2, 62, 63, 64, 65, 32765, 32768, 1048570,
                                                              std::numeric_limits<int32_t>::max() - 16}) {
                constexpr int32_t unset = -12345;
                std::array<int32_t, 8> ids{12, 1063, 9, 98765, 0, 42, 95323, 248319};
                std::array<int32_t, 8> tok, ref;
                std::array<int32_t, 16 * 4> step, step_ref;
                std::array<int32_t, 16 * 64> pos, pos_ref;
                tok.fill(unset); step.fill(unset); pos.fill(unset);
                ref = tok; step_ref = step; pos_ref = pos;
                auto stage = [&](int i, int32_t cell) {
                    step_ref[i * 4] = cell;
                    step_ref[i * 4 + 1] = step_ref[i * 4 + 3] = cell + 1;
                    step_ref[i * 4 + 2] = (cell + 1) / 4;
                    std::fill_n(pos_ref.begin() + i * heads, heads, cell);
                };
                for (int i = 0; i < rows; ++i) { ref[i] = ids[i]; stage(i, p + i); }
                for (int j = 1; j < steps; ++j) stage(max_t + j - 1, p + rows - 1 + j);
                const k::MtpSerialLayout plan{rows, max_t, heads};
                for (int lane = 0; lane < 32; ++lane)
                    plan.stage_lane(lane, p, steps, ids.data(), tok.data(), step.data(), pos.data());
                CHECK(ref == tok && step_ref == step && pos_ref == pos);
                ++cases;
            }
        }
    }
    std::printf("%d exact MTP metadata shapes/positions (including untouched slots)\n", cases);
}
