#pragma once

#include "strata/kernels/elementwise.hpp"

namespace strata::kernels {

// Exclusive prefix ends for at most eight independent transfers. A scalar
// transfer uses word units, an aligned float4 transfer uses vector units.
// Empty ranges consume no blocks. The existing 32-block cap is per copy.
struct MappedCopyGrid {
    unsigned end[8] = {};
    unsigned blocks = 0;
};

inline MappedCopyGrid mapped_copy_grid(const MappedCopy* copies, int n, unsigned threads) noexcept {
    MappedCopyGrid g;
    if (!copies || n <= 0 || n > 8 || !threads) return g;
    for (int i = 0; i < n; ++i) {
        const MappedCopy& c = copies[i];
        if (c.words > 0) {
            const bool vec = (c.words & 3) == 0 && ((uintptr_t) c.dst & 15u) == 0u &&
                             ((uintptr_t) c.src & 15u) == 0u;
            const int64_t units = vec ? c.words / 4 : c.words;
            const int64_t need = 1 + (units - 1) / threads;
            g.blocks += static_cast<unsigned>(need < 32 ? need : 32);
        }
        g.end[i] = g.blocks;
    }
    return g;
}

} // namespace strata::kernels
