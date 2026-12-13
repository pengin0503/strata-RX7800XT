#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::kernels::gdn_rolling {
// Capture-time proof, in units of float words. Reject a questionable
// layout instead of assuming that separate launches may run together.
struct Span {
    std::uintptr_t begin, end;
    bool separate(Span other) const {
        return begin && other.begin && (end <= other.begin || other.end <= begin);
    }
};
inline Span span(const void* p, int layers, int64_t stride, int64_t used) {
    if (!p || layers < 1 || used <= 0 || stride < used) return {};
    const auto first = reinterpret_cast<std::uintptr_t>(p);
    const auto available = (std::numeric_limits<std::uintptr_t>::max() - first) / sizeof(float);
    if (uint64_t(used) > available || uint64_t(layers - 1) > (available - used) / stride) return {};
    return {first, first + (uint64_t(layers - 1) * stride + used) * sizeof(float)};
}

inline bool can_fuse(const float* state, int64_t state_stride, int64_t conv_off,
                     const float* qkv, int64_t qkv_stride, const float* h, int64_t h_stride,
                     const float* gate, const float* beta, int64_t gb_stride,
                     int c, int hk, int hv, int rows, int layers, const int32_t* keep) {
    static_assert(sizeof(int32_t) == sizeof(float));
    if (hk <= 0 || hv <= 0 || hv % hk || rows <= 0 || layers <= 0 ||
        c < 128LL * (2LL * hk + hv) || c > 512LL * hv ||
        conv_off < 128LL * 128 * hv || state_stride < conv_off ||
        state_stride - conv_off < 3LL * c) return false;
    const Span out = span(state, layers, state_stride, conv_off + 3LL * c);
    return out.separate(span(qkv, layers, qkv_stride, int64_t(rows) * c)) &&
           out.separate(span(h, layers, h_stride, int64_t(rows) * c)) &&
           out.separate(span(gate, layers, gb_stride, int64_t(rows) * hv)) &&
           out.separate(span(beta, layers, gb_stride, int64_t(rows) * hv)) &&
           out.separate(span(keep, 1, 1, 1));
}

#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr std::size_t channel(int head, int block, int rg, int lane) {
    return std::size_t(head) * 512 + block * 128 + rg * 32 + lane;
}

// Read all sources before committing. In particular, keeping one row
// still needs the last TWO words of the previous history.
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void append_history(float* hist, const float* qkv, int c, std::size_t ch, int kept) {
    if (kept <= 0 || ch >= std::size_t(c)) return;
    float seq[3];
#if defined(__HIPCC__)
#pragma unroll
#endif
    for (int j = 0; j < 3; ++j) {
        const int src = kept + j;
        seq[j] = src < 3 ? hist[ch * 3 + src] : qkv[std::size_t(src - 3) * c + ch];
    }
    hist[ch * 3] = seq[0];
    hist[ch * 3 + 1] = seq[1];
    hist[ch * 3 + 2] = seq[2];
}
}  // namespace strata::kernels::gdn_rolling
