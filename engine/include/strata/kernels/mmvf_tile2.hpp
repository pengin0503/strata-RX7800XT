// Two adjacent output rows share a 256-thread K=2048 MMVF workgroup.
#pragma once

#include "strata/kernels/bf16_bits.hpp"
#include <cmath>

#if defined(__HIPCC__)
#define STRATA_MMVF_HD __host__ __device__ __forceinline__
#else
#define STRATA_MMVF_HD inline
#endif

namespace strata::kernels::mmvf_tile2 {

constexpr bool shape(int64_t k, int64_t rows, int64_t query_rows, int tokens) {
    return k == 2048 && (tokens == 1 || tokens == 3) &&
           ((rows == 256 && query_rows == 0) || (rows == 128 && query_rows == 512));
}

// Never steal a producer from a separate stream, compute unused queries,
// batch an explicitly per-token window or change multi-slot scheduling.
constexpr bool index_allowed(int tokens, bool batched, bool dense, bool query_branch, bool slots) {
    return !dense && !query_branch && !slots && (tokens == 1 || (tokens == 3 && batched));
}

struct Rows { int first; int stride; bool query; };

STRATA_MMVF_HD constexpr Rows map(int block, bool index) {
    const int row = 2 * block;
    const bool query = index && row >= 128;
    return {query ? row - 128 : row, index ? (query ? 512 : 128) : 256, query};
}

STRATA_MMVF_HD constexpr int pair(int thread, int pass) { return thread + 256 * pass; }

STRATA_MMVF_HD float dot(uint32_t w, float x0, float x1, float acc) {
    const float lo = f32_from_bf16(uint16_t(w)), hi = f32_from_bf16(uint16_t(w >> 16));
#if defined(__HIP_DEVICE_COMPILE__)
    return __fmaf_rn(hi, x1, __fmaf_rn(lo, x0, acc));
#else
    return std::fma(hi, x1, std::fma(lo, x0, acc));
#endif
}

} // namespace strata::kernels::mmvf_tile2
#undef STRATA_MMVF_HD
