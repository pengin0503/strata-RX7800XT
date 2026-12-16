// H11P consumes pairs of existing 64-row tiles. Inclusive pair offsets fit
// in the existing count words after the only reader of the counts is done.
#pragma once
#include <cstdlib>
namespace strata::prefill {

inline int h11p_pair_prefix_mode() {
#if (defined(__HIPCC__) || defined(STRATA_USE_HIP)) && defined(__linux__)
    // Producer and consumer must agree for every grouping table in the
    // process, including bounds-built ones and CTA-local routing.
    static const int mode = [] {
        const char* v = std::getenv("STRATA_PF_H11P_PAIR_PREFIX");
        return v && (*v == '0' || *v == '1') && !v[1] ? *v - '0' : -1;
    }();
    return mode;
#else
    return -1;
#endif
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int h11p_pair_count(int tiles) { return tiles / 2 + (tiles & 1); }

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int h11p_local_pair_prefix(const int* prefix, int begin, int end) {
    return prefix[end] - (begin ? prefix[begin - 1] : 0);
}

// At most 256 experts: eight Wave32 totals per field. The first wave
// scans three independent groups in parallel. All lanes must execute
// every shuffle, including those with no live predecessor.
template<class Shift>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
int h11p_inclusive8(int x, int lane, Shift shift) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (int delta = 1; delta < 8; delta *= 2) {
        const int prev = shift(x, delta);
        if ((lane & 7) >= delta) x += prev;
    }
    return x;
}

inline int h11p_pair_table_mode(bool gfx1101, int n, int width, int ff) {
    return gfx1101 && n > 0 && n <= 256 && width == 2048 && ff == 512 ? h11p_pair_prefix_mode() : -1;
}

}  // namespace strata::prefill
