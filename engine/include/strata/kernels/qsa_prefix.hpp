// Exact stopping rule for QSA's weighted radix selection (four-cell blocks).
#pragma once

#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_QSA_HD __host__ __device__
#else
#define STRATA_QSA_HD
#endif

namespace strata::kernels {

// First digit only: choose a three-byte window from the high bits of two
// register keys. Its position affects contention only, never which keys count.
// Each field holds <= 32 * 11 full blocks, so neither carry nor signed
// overflow is possible at any level of the wave sum. Tails go directly to LDS.
struct QsaWave {
    STRATA_QSA_HD static constexpr unsigned base(uint32_t a, uint32_t b) {
        const unsigned center = (a > b ? a : b) >> 24;
        return center > 254 ? 253 : center > 0 ? center - 1 : 0;
    }
    STRATA_QSA_HD static constexpr int hit(unsigned slot) { return 1 << (10 * slot); }  // slot in [0, 3)
    STRATA_QSA_HD static constexpr int cells(int packed, unsigned slot) {
        return ((packed >> (10 * slot)) & 1023) * 4;
    }
};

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
