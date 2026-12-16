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

// The serial verifier partitions a two-group window at ceil(T/2).
// Only the second group may borrow the factors just produced by the first.
constexpr int prefix_rows(bool enabled, int groups, int tokens) {
    return enabled && groups == 2 && tokens > 1 ? (tokens + 1) / 2 : 0;
}

struct PrefixWords { size_t key, delta, decay; };
STRATA_GDN_LOG_HD constexpr PrefixWords prefix_words(int t, int channels, int h_k, int h_v, int head,
                                                     int qh, int rg, int col) {
    return {size_t(t) * channels + (h_k + qh) * kState + rg * 32,
            delta_word(t, h_v, head, col), decay_word(t, h_v, head)};
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
/// Single verifier, gfx1101 Wave32 only. The same stream has just recorded
/// rows [0,first) into this layer's log from this *unchanged* state. Produce
/// [first,tokens) only, appending to that log. The q8 buffer is group-local.
void step_tail(float* state, const float* h, int channels, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int tokens,
               void* stream, int first, void* xq_out, float* log);
#endif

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
