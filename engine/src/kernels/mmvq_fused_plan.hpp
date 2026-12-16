// Host selection and block mapping shared by the HIP launcher and the CPU contract test.
#pragma once

#include "strata/kernels/native_mmvq.hpp"
#include <climits>

namespace strata::kernels::mmvq_fusion {

struct Plan {
    NativeMmvqProjection a, b, c;
    int begin_b, begin_c, blocks;
    unsigned mask;

    // The final block of an odd-sized projection belongs to that projection
    // alone. Never combine two rows with different weights or output strides.
#if defined(__HIPCC__)
    __host__ __device__
#endif
    NativeMmvqProjection select(int& block) const {
        if (block >= begin_c) { block -= begin_c; return c; }
        if (block >= begin_b) { block -= begin_b; return b; }
        return a;
    }
};

inline Plan plan(const NativeMmvqProjection* p, int count, int n_in, int ncols,
                 const char* extra_t1 = nullptr) {
    if (!p || (count != 2 && count != 3) || ncols < 1 || ncols > 8 || n_in <= 0 || n_in > INT_MAX / ncols)
        return {};
    // K,V,Q may not all share a quant. Pick the matching pair, including K+Q or V+Q.
    int i = 0, j = 1;
    if (p[0].type != p[1].type) {
        if (count != 3) return {};
        j = 2;
        if (p[0].type != p[2].type) i = 1;
        if (p[i].type != p[j].type) return {};
    }
    const int type = p[i].type;
    const bool small = type == 2 || type == 6 || type == 8;
    if (ncols == 1) {
        const bool original = type == 8 || type == 12 || type == 13 || type == 23;
        const bool extra = extra_t1 && extra_t1[0] == '1' && !extra_t1[1] &&
                           (type == 2 || type == 6 || type == 11 || type == 14 || type == 20);
        if (n_in != 2048 || !(original || extra)) return {};
    } else if ((!small && type != 12 && type != 13 && type != 14) || n_in % (small ? 32 : 256)) return {};
    const int tile = type == 23 ? 4 : 2;
    const bool triple = j == 1 && count == 3 && type == p[2].type;
    const unsigned mask = triple ? 7u : (1u << i) | (1u << j);
    int total = 0;
    for (int k = 0; k < count; ++k) {
        if (!(mask & (1u << k))) continue;
        const auto& q = p[k];
        if (q.rows <= 0 || q.rows > INT_MAX / ncols || q.rows > INT_MAX - total || !q.weights || !q.y ||
            (reinterpret_cast<std::uintptr_t>(q.weights) & 3) || (reinterpret_cast<std::uintptr_t>(q.y) & 3))
            return {};
        // T=1 uses full tiles, without tail predicates in the unrolled dot loop.
        if (ncols == 1 && q.rows % tile) return {};
        total += q.rows;
    }
    const auto tiles = [tile](int rows) { return rows / tile + (rows % tile != 0); };
    const int b = tiles(p[i].rows), c = b + tiles(p[j].rows);
    return {p[i], p[j], triple ? p[2] : NativeMmvqProjection{}, b, c, c + (triple ? tiles(p[2].rows) : 0), mask};
}

} // namespace strata::kernels::mmvq_fusion
