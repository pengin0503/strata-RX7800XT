// Native (interleaved-head) GDN prompt prep, not the grouped q4lite mixer.
#pragma once
#include <cstdint>

namespace strata::prefill {

enum class GdnGramRoute : int { other = -1, control = 0, once = 1 };

// Called only from the H16/FP16 specialization. An explicit 0 requests a
// control receipt, distinct from an unset flag or an ineligible fallback.
inline GdnGramRoute gdn_gram_route(const char* opt, bool gfx1101_wave32, bool swizzle, bool split,
                                   int64_t rows, int hk, int hv) {
    if (!opt || !*opt || opt[1] || !gfx1101_wave32 || swizzle || split || rows < 2048 || hk != 16 || hv != 32)
        return GdnGramRoute::other;
    return *opt == '1' ? GdnGramRoute::once : *opt == '0' ? GdnGramRoute::control : GdnGramRoute::other;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_gram_key(int block, int wave) { return 2 * block + wave; }
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int gdn_gram_value(int key, int pass) { return key + 16 * pass; }

}  // namespace strata::prefill
