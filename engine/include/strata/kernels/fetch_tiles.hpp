#pragma once

#include <cstdint>

namespace strata::kernels::fetch_tiles {

// Two coalesced 16-byte reads per lane. A block owns the same 8 KiB
// stripe in every missed expert. No runtime wide division or grid sync.
inline constexpr int threads = 256;
inline constexpr int vectors = threads * 2;
inline constexpr int bytes = vectors * 16;
inline constexpr int max_blocks = 60 * 4;

inline constexpr int blocks(int64_t blob_bytes) {
    if (blob_bytes <= 0 || blob_bytes > INT32_MAX || blob_bytes % bytes) return 0;
    const int tiles = static_cast<int>(blob_bytes / bytes);
    return tiles < max_blocks ? tiles : max_blocks;
}

// The plan already bounds n by both the pointer capacity and the staging
// capacity. src is never modified: even after lane 0 publishes resolved[k],
// another block can still be about to load src[k]. Only the next launch on
// this stream reads resolved. Shared with the host ownership/byte oracle.
template<class Vec, class Load>
#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
void copy_lane(const unsigned long long* src, int n, Vec* stage, int per,
               const unsigned long long* alternate, unsigned long long* resolved,
               int block, int grid, int lane, Load load) {
    static_assert(sizeof(Vec) == 16);
    for (int k = 0; k < n; ++k) {
        const auto alt = alternate ? alternate[k] : 0;
        const auto base = reinterpret_cast<unsigned long long>(stage);
        const auto address = alt ? alt : base + static_cast<unsigned long long>(k) * per * sizeof(Vec);
        Vec* dst = reinterpret_cast<Vec*>(address);
        const Vec* from = reinterpret_cast<const Vec*>(src[k]);
        for (int tile = block; tile < per / vectors; tile += grid) {
            const int off = tile * vectors + lane;
            const Vec lo = load(from + off);
            const Vec hi = load(from + off + threads);
            dst[off] = lo;
            dst[off + threads] = hi;
        }
        if (block == 0 && lane == 0) resolved[k] = address;
    }
}

} // namespace strata::kernels::fetch_tiles
