// Exact stopping rule for QSA's weighted radix selection (four-cell blocks).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_QSA_HD __host__ __device__
#else
#define STRATA_QSA_HD
#endif

namespace strata::kernels {

struct QsaPrefix {
    static constexpr int stop = 256;
    uint32_t low = 0;
    uint32_t suffix = 0;

    // A winning bin with <=4 cells is a single nonempty block: only the
    // tail can have fewer than four. Otherwise stop only if ALL its cells
    // fit. In either case treating the whole interval as a tie is exact.
    STRATA_QSA_HD static constexpr int encode(int digit, int cells, int needed) {
        return digit | ((cells <= 4 || cells == needed) ? stop : 0);
    }

    // Called by every lane with the same word after the existing LDS barrier.
    STRATA_QSA_HD constexpr bool append(int word, int shift) {
        low |= (uint32_t(word) & 255u) << shift;
        if (!(word & stop)) return false;
        suffix = (1u << shift) - 1u;
        return true;
    }

    STRATA_QSA_HD constexpr uint32_t high() const { return low | suffix; }
};

}  // namespace strata::kernels

#undef STRATA_QSA_HD
