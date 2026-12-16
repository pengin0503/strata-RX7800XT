#pragma once

#include <cstdint>

namespace strata::kernels {

// Serial two-draft packet: one variable-width catch-up, then one row.
// A single Wave32 reads [tokens, base cell] from mapped memory. Both
// positions and step records are regenerated in the graph, including
// the continuation (cell base + rows). Its token is produced, not copied.
struct MtpPairLayout {
    int rows, heads;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    void stage_lane(int lane, int32_t base, const int32_t* ids, int32_t* tokens,
                    int32_t* step, int32_t* pos) const {
        if (lane < rows) tokens[lane] = ids[lane];
        if (lane <= rows) {
            const int32_t cell = base + lane;
            step[4 * lane] = cell;
            step[4 * lane + 1] = cell + 1;
            step[4 * lane + 2] = (cell + 1) / 4;
            step[4 * lane + 3] = cell + 1;
        }
        for (int i = lane; i < (rows + 1) * heads; i += 32)
            pos[i] = base + i / heads;
    }
};

// The serial round owns both the accepted front records and the disjoint
// standalone continuation slots. Unlike the joined-pair graph, subsequent
// steps keep their original indices (max_t + j - 1) and graph boundaries.
struct MtpSerialLayout {
    int rows, max_t, heads;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    void stage_lane(int lane, int32_t base, int steps, const int32_t* ids, int32_t* tokens,
                    int32_t* step, int32_t* pos) const {
        if (steps < 1 || steps >= max_t) return;
        if (lane < rows) tokens[lane] = ids[lane];
        for (int i = 0; i < rows + steps - 1; ++i) {
            const int dst = i < rows ? i : max_t + i - rows;
            const int32_t cell = base + i;
            if (lane == i) {
                step[4 * dst] = cell;
                step[4 * dst + 1] = cell + 1;
                step[4 * dst + 2] = (cell + 1) / 4;
                step[4 * dst + 3] = cell + 1;
            }
            for (int h = lane; h < heads; h += 32)
                pos[dst * heads + h] = cell;
        }
    }
};

}  // namespace strata::kernels
