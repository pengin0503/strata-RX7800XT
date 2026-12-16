// Exact opt-in routes for Swift's native Prefill MoE metadata producers/readers.
#pragma once
#include <cstdint>
#include <cmath>

namespace strata::prefill {

inline int moe_metadata_mode(const char* flag) {
    if (!flag || !*flag || flag[1]) return -1;
    return *flag == '0' ? 0 : *flag == '1' ? 1 : -1;
}

// Lane l holds experts l+32*i. Pick the lowest *expert* for a tied,
// already rounded probability; lowest wave lane is not a valid tie-break.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
int moe_wave8_candidate(const float (&v)[8], float score, int lane) {
    int id = 256;
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (int i = 7; i >= 0; --i) if (v[i] == score) id = lane + 32*i;
    return id;
}

// Avoid a variable register index and a divergent wave write.
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void moe_wave8_remove(float (&v)[8], int id, int lane) {
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (int i = 0; i < 8; ++i) if (id == lane + 32*i) v[i] = -INFINITY;
}

inline bool moe_direct_ids_eligible(int64_t rows, int64_t capacity, int experts, int topk,
                                    bool gfx1101, bool mapped, bool fused, bool debug) {
    return gfx1101 && mapped && !fused && !debug && experts == 256 && topk == 8 &&
           rows > 0 && rows <= capacity && rows <= INT32_MAX / 8;
}

inline bool moe_combine_reuse_eligible(int64_t rows, int hidden, int topk,
                                      bool gfx1101, bool aligned, bool peer_sum, bool per_row_scale) {
    return gfx1101 && aligned && !peer_sum && !per_row_scale && hidden == 2048 && topk == 8 &&
           rows > 0 && rows <= INT32_MAX / 8;
}

}  // namespace strata::prefill
