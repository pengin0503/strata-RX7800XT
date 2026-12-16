// HIP prompt scorer scheduling. The score slab's pitch is an allocation
// bound, not the number of keys to load. The last live column (n_bid) is
// the incomplete "dead" key, even when the tail has weight zero.
#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#define STRATA_STRIPE_HD __host__ __device__
#else
#define STRATA_STRIPE_HD
#endif

namespace strata::kernels {
struct QsaScoreStripe {
    static constexpr int queries = 4, blocks = 128, waves = 8;
    static constexpr bool eligible(int64_t n, int64_t pitch, int64_t active) {
        return n >= 32 && n <= 256 && active >= 1025 && active <= pitch && pitch <= INT32_MAX - blocks;
    }
    static constexpr int groups(int n) { return (n + queries - 1) / queries; }
    static constexpr int stripes(int active) { return (active + blocks - 1) / blocks; }
    STRATA_STRIPE_HD static constexpr int rows(int n, int q0) {
        return n - q0 < queries ? n - q0 : queries;
    }
    STRATA_STRIPE_HD static constexpr int first(int x, int wave) { return x * blocks + wave; }
    STRATA_STRIPE_HD static constexpr int end(int x, int top) {
        return (x + 1) * blocks < top + 1 ? (x + 1) * blocks : top + 1;
    }
};
}  // namespace strata::kernels

#undef STRATA_STRIPE_HD
