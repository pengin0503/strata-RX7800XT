#pragma once

#include "strata/kernels/gdn_pairing.hpp"
#include <cstddef>

namespace strata::kernels::gdn_rolling {
struct Layout {
    int col, k, v;
    std::size_t stride, base;
};

// One four-wave CTA per 32 columns. Within a wave, lane r supplies
// the K for local row r to every column; V depends on the column.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr Layout locate(int head, int block, int rg, int lane, int h_k, int h_v) {
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int col = block * 32 + lane;
    const std::size_t stride = (std::size_t) h_v * 128;
    return {col, 128 * (h_k + qh) + rg * 32 + lane, 128 * (2 * h_k + head) + col,
            stride, (std::size_t) rg * 32 * stride + head * 128};
}
}  // namespace strata::kernels::gdn_rolling
