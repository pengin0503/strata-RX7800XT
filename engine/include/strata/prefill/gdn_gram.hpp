// Native (interleaved-head) GDN prompt prep and scan, not the grouped q4lite mixer.
#pragma once
#include <cstdint>

namespace strata::prefill {

enum class GdnOnceRoute : int { other = -1, control = 0, once = 1 };
using GdnGramRoute = GdnOnceRoute;
struct GdnScanRoute {
    GdnOnceRoute direct_out = GdnOnceRoute::other;
    GdnOnceRoute causal_p = GdnOnceRoute::other;
};

// Called only from the H16/FP16 specialization. An explicit 0 requests a
// control receipt, distinct from an unset flag or an ineligible fallback.
inline GdnOnceRoute gdn_once_route(const char* opt, bool gfx1101_wave32, bool swizzle, bool split,
                                   int64_t rows, int hk, int hv) {
    if (!opt || !*opt || opt[1] || !gfx1101_wave32 || swizzle || split || rows < 2048 || hk != 16 || hv != 32)
        return GdnOnceRoute::other;
    return *opt == '1' ? GdnOnceRoute::once : *opt == '0' ? GdnOnceRoute::control : GdnOnceRoute::other;
}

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
