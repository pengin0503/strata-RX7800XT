// Integer plan for contention-local grouping of compiler-independent MoE routes.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

constexpr int kRouteTile = 1024;
// Avoid taking the histogram scan on small pieces with little contention
// and too few CTAs to occupy the device; eight-route Swift needs >= 4K tokens.
constexpr int kRouteMinEntries = 32 * kRouteTile;
constexpr int kRouteMaxTiles = 128;
struct RouteTiles {
    int tiles = 0;
    int experts = 0;
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr int64_t first(int tile) const { return int64_t(tile) * kRouteTile; }
#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr int64_t stride() const { return first(tiles); }
    constexpr size_t bytes() const { return size_t(tiles) * experts * sizeof(int32_t); }
};

// Router row numbers are bounded by INT32_MAX on this path. Specialize
// the common eight-way routing rather than evaluate a 64-bit division
// for every emitted route.
template<int K = 0>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
constexpr int32_t route_source(int32_t route, int k) {
    const int div = (K > 0 ? K : k);
    if (div <= 0 || route < 0) return 0;
    return static_cast<int32_t>(static_cast<uint32_t>(route) / static_cast<uint32_t>(div));
}

constexpr RouteTiles route_tiles(int64_t n, int experts) {
    if (n < kRouteMinEntries || n > INT32_MAX || experts < 1 || experts > 512) return {};
    const int64_t want = (n + kRouteTile - 1) / kRouteTile;
    return {want > kRouteMaxTiles ? kRouteMaxTiles : static_cast<int>(want), experts};
}

}  // namespace strata::prefill
