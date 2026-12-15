// FP32 factors produced by one GDN verify window for its subsequent commit.
// Every row packs [head-major delta columns, decay per head]. K is already
// in the normalized H buffer and is not duplicated.
#pragma once

#include <cmath>
#include <cstddef>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_GDN_LOG_HD __host__ __device__ __forceinline__
#else
#define STRATA_GDN_LOG_HD inline
#endif

namespace strata::kernels::gdn_commit_log {

inline constexpr int kState = 128;
STRATA_GDN_LOG_HD constexpr size_t stride(int h_v) { return size_t(h_v) * (kState + 1); }
STRATA_GDN_LOG_HD constexpr size_t delta_word(int row, int h_v, int head, int col) {
    return size_t(row) * stride(h_v) + size_t(head) * kState + col;
}
STRATA_GDN_LOG_HD constexpr size_t decay_word(int row, int h_v, int head) {
    return size_t(row) * stride(h_v) + size_t(h_v) * kState + head;
}

// As in the rolling control: round K*delta once, then do the FP32 FMA.
STRATA_GDN_LOG_HD float apply(float state, float decay, float key, float delta) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
    return fmaf(decay, state, key * delta);
#else
    return std::fma(decay, state, key * delta);
#endif
}

}  // namespace strata::kernels::gdn_commit_log
#undef STRATA_GDN_LOG_HD
