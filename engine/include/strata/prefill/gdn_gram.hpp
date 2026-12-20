// Native (interleaved-head) GDN prompt prep and scan, not the grouped q4lite mixer.
#pragma once
#include <cstdint>

namespace strata::prefill {

enum class GdnOnceRoute : int { other = -1, control = 0, once = 1 };
using GdnGramRoute = GdnOnceRoute;
struct GdnScanRoute {
    GdnOnceRoute factors = GdnOnceRoute::other;
    GdnOnceRoute gram_gate = GdnOnceRoute::other;
    GdnOnceRoute bundle = GdnOnceRoute::other;
    GdnOnceRoute direct_out = GdnOnceRoute::other;
    GdnOnceRoute causal_p = GdnOnceRoute::other;
    GdnOnceRoute compact = GdnOnceRoute::other;
};

// Called only from the H16/FP16 specialization. An explicit 0 requests a
// control receipt, distinct from an unset flag or an ineligible fallback.
inline GdnOnceRoute gdn_once_route(const char* opt, bool gfx1101_wave32, bool swizzle, bool split,
                                   int64_t rows, int hk, int hv) {
    if (!opt || !*opt || opt[1] || !gfx1101_wave32 || swizzle || split || rows < 2048 || hk != 16 || hv != 32)
        return GdnOnceRoute::other;
    return *opt == '1' ? GdnOnceRoute::once : *opt == '0' ? GdnOnceRoute::control : GdnOnceRoute::other;
}

inline GdnOnceRoute gdn_gram_gate_route(const char* flag, bool gfx1101_wave32, bool swizzle, bool split,
                                        int64_t rows, int hk, int hv, GdnOnceRoute gram, GdnOnceRoute decay,
                                        GdnOnceRoute factors) {
    if (gram != GdnOnceRoute::once || decay != GdnOnceRoute::once ||
        factors != GdnOnceRoute::once) return GdnOnceRoute::other;
    return gdn_once_route(flag, gfx1101_wave32, swizzle, split, rows, hk, hv);
}

// Narrow LDS V storage and direct output on top of the packed factor
// and shared-RMS path. Never change existing single-switch comparisons.
inline GdnOnceRoute gdn_compact_scan_route(const char* flag, bool gfx1101_wave32, bool swizzle, bool split,
                                           int64_t rows, int hk, int hv, GdnOnceRoute gram, GdnOnceRoute decay,
                                           GdnOnceRoute factors, GdnOnceRoute rms) {
    if (rms != GdnOnceRoute::once) return GdnOnceRoute::other;
    return gdn_gram_gate_route(flag, gfx1101_wave32, swizzle, split, rows, hk, hv, gram, decay, factors);
}

// Supplying this job asks the fused path to produce gate and beta before
// consuming them. If it declines the entire call the caller still owns it.
struct GdnGateWork {
    const float *ab, *dt, *ssm_a;
    float *gate, *beta;
};

inline GdnOnceRoute gdn_bundle_route(const char* opt, bool gfx1101_wave32, bool swizzle, bool split,
                                     int64_t rows, int hk, int hv) {
    return gdn_once_route(opt, gfx1101_wave32, swizzle, split, rows, hk, hv);
}

// Stock tiled FP32 conv + separate L2 only. The H16 path has first
// refusal and its own independent control; never change scan precision.
inline GdnOnceRoute gdn_fp32_route(const char* opt, bool gfx1101_wave32, bool serial, int conv_l2,
                                    int64_t rows, int hk, int hv) {
    if (serial || conv_l2 != 0 || rows < 2048 || rows > INT32_MAX || hk != 16 || hv != 32 ||
        !gfx1101_wave32 || !opt || !*opt || opt[1]) return GdnOnceRoute::other;
    return *opt == '1' ? GdnOnceRoute::once : *opt == '0' ? GdnOnceRoute::control : GdnOnceRoute::other;
}

// Disallow write/write and write/read overlap: unlike separate launches,
// the producer CTAs may now interleave. Read-only slabs may share space.
inline bool gdn_fp32_disjoint(int64_t rows, float* history, const float* qkv, const float* conv_w,
                               float* h, GdnGateWork job) {
    if (rows < 1 || rows > INT32_MAX) return false;
    const uint64_t n = rows;
    const float* ptr[] = {history, h, job.gate, job.beta, qkv, conv_w, job.ab, job.dt, job.ssm_a};
    const uint64_t sizes[] = {8192*3, n*8192, n*32, n*32, n*8192, 8192*4, n*64, 32, 32};
    for (int i = 0; i < 9; ++i) {
        const auto a = reinterpret_cast<uintptr_t>(ptr[i]);
        if (!a || a % alignof(float) || sizes[i]*sizeof(float) > UINTPTR_MAX - a) return false;
        for (int j = 0; j < i && j < 4; ++j) {
            const auto b = reinterpret_cast<uintptr_t>(ptr[j]);
            if (a < b + sizes[j]*sizeof(float) && b < a + sizes[i]*sizeof(float)) return false;
        }
    }
    return true;
}

// Four gate rows per V CTA, in the first 16 of 32 unnormalised heads.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t gdn_bundle_gate(int tile, int head, int lane, int64_t rows) {
    const int64_t i = int64_t(tile) * 64 * 32 + (head - 32) * 128 + lane;
    return head >= 32 && head < 48 && rows > 0 && i >= 0 && i / 32 < rows ? i : -1;
}
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t gdn_bundle_row(int64_t t, int64_t rows) {
    return t < rows ? t : rows - 1;
}
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr bool gdn_bundle_history_owner(int tile) { return tile == 0; }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int64_t gdn_bundle_tail(int64_t rows, int c, int k) { return (rows - 3 + k) * 8192 + c; }

inline GdnGramRoute gdn_gram_route(const char* opt, bool gfx1101_wave32, bool swizzle, bool split,
                                   int64_t rows, int hk, int hv) {
    return gdn_once_route(opt, gfx1101_wave32, swizzle, split, rows, hk, hv);
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_gram_key(int block, int wave) { return 2 * block + wave; }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_gram_value(int key, int pass) { return key + 16 * pass; }

// Three groups of 16 FP32 values fit in *whole words* in P's
// strict upper triangle, already a structural +0. No extra storage.
// Divide those words into two 4x4 rectangles and two 4x2 rectangles.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned gdn_factor_slot(unsigned plane, unsigned lane) {
    if (plane < 2) return 128u + 32u * plane + 8u * (lane >> 2) + 4u + (lane & 3u);
    return 128u + 8u * (lane >> 1) + ((lane < 8u) ? 2u : 38u) + (lane & 1u);
}

// The state multiplier is prefix[15], even for a partial last chunk.
// Keep both exponentials in FP32. Suffix is not prefix[15] / prefix[t]:
// that changes rounding and can divide by zero for underflowed prefixes.
template<class Exp>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline void gdn_scan_decay(float& prefix, float& suffix, float g, float last, Exp ex) {
    prefix = ex(g);
    suffix = ex(last - g);
}

// Wave-major partials make the 16 row sums bank-distinct. Within
// each subgroup of eight lanes v owns row 2*v + half-wave parity.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_rms_offset(int wave, int row) { return 16 * wave + row; }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_rms_owner(int lane) { return 2 * (lane & 7) + (lane >> 4); }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr unsigned gdn_rms_broadcast(unsigned v) { return 0x249249u * v; }

// Match the H16 convolution's four-wave FP32 sum, in order.
template<class Inv>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline float gdn_conv_norm_factor(const float* parts, float eps, Inv inverse_root) {
    return inverse_root(parts[0] + parts[1] + parts[2] + parts[3] + eps);
}

// Wave32 WMMA FP32 accumulator: column is lane mod 16; its eight
// cells span the even rows in the low half-wave, odd in the high half.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_out_row(int thread, int cell) { return 2 * cell + ((thread & 31) >> 4); }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_out_col(int thread) { return 16 * (thread >> 5) + (thread & 15); }

// The T slab occupies words [0,128), followed by P. P's strict
// upper triangle is literal +0. A diagonal word can contain one
// live low half and a dead high half; never read it as a live cell.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr uint32_t gdn_causal_p_mask(unsigned word) {
    if (word < 128) return 0xffffffffu;
    const unsigned p = word - 128, row = p >> 3, col = 2 * (p & 7);
    return col > row ? 0u : col == row ? 0xffffu : 0xffffffffu;
}

}  // namespace strata::prefill
