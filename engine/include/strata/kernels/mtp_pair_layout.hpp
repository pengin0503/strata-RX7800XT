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

}  // namespace strata::kernels
