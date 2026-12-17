#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_QSA_LAYOUT_HD __host__ __device__
#else
#define STRATA_QSA_LAYOUT_HD
#endif

namespace strata::prefill {

// [token][head][2*dim] input and [token][heads*dim] canonical output.
// This also defines the fallback gate's optionally padded destination.
template<int64_t Heads, int64_t Dim>
struct QsaLegacyLayout {
    static_assert(Heads > 0 && Dim > 0);
    static constexpr int64_t width = Heads * Dim;

    static STRATA_QSA_LAYOUT_HD constexpr int64_t elements(int64_t tokens) { return tokens * width; }
    static STRATA_QSA_LAYOUT_HD constexpr int64_t query(int64_t i) { return 2 * Dim * (i / Dim) + i % Dim; }
    static STRATA_QSA_LAYOUT_HD constexpr int64_t gate(int64_t i) { return query(i) + Dim; }
    static STRATA_QSA_LAYOUT_HD constexpr int64_t output(int64_t i, int64_t stride) {
        return (i / width) * stride + i % width;
    }
};

} // namespace strata::prefill

#undef STRATA_QSA_LAYOUT_HD
