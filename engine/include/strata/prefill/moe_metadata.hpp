// Exact opt-in routes for Swift's native Prefill MoE metadata producers/readers.
#pragma once
#include <cstdint>
#include <cstddef>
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

// The slot and src slabs start at the allocation's *original* stride.
// A later smaller chunk must leave room there for all trailing metadata.
inline bool moe_mapped_room(size_t capacity, size_t stride, size_t routes, size_t extra) {
    return stride >= routes && capacity >= extra && stride <= (capacity - extra) / 3;
}

inline bool moe_inverse_eligible(int64_t tokens, int64_t capacity, int experts, int topk,
                                 bool gfx1101, bool mapped, bool peer, bool cpu) {
    return gfx1101 && mapped && !peer && !cpu && experts == 256 && topk == 8 &&
           tokens > 0 && tokens <= INT32_MAX / 8 && tokens * 8 <= capacity;
}

// A permutation of n routes uses [0,n), so 65536 itself still fits.
inline bool moe_slot16(int64_t n) { return n > 0 && n <= 65536 && !(n & 1); }

template<bool Narrow>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__ __forceinline__
#else
inline
#endif
void moe_expand_slot(uint32_t bits, int32_t word, int32_t* slot, int32_t* src) {
    // Each route has exactly one destination. Adjacent routes in a
    // packed word belong to the same token at K=8.
    if constexpr (Narrow) {
        const int32_t a = int32_t(bits & 65535u), b = int32_t(bits >> 16);
        slot[2*word] = a;
        slot[2*word+1] = b;
        src[a] = word / 4;
        src[b] = word / 4;
    } else {
        slot[word] = int32_t(bits);
        src[bits] = word / 8;
    }
}

// The host row permutation temporarily holds token*8+rank. A group
// descriptor then holds group-local row*8+rank. Both must fit int32.
// Compact CSR admission already enforces Linux gfx1101 and single GPU.
inline bool moe_lm_weight_eligible(int64_t tokens, int64_t group_cap, int hidden, int topk,
                                    int experts, int compact_mode, bool aligned) {
    return compact_mode == 1 && aligned && hidden == 2048 && topk == 8 && experts == 256 &&
           tokens > 0 && tokens <= INT32_MAX / 8 && group_cap > 0 && group_cap <= INT32_MAX / 8;
}

inline bool moe_combine_reuse_eligible(int64_t rows, int hidden, int topk,
                                      bool gfx1101, bool aligned, bool peer_sum, bool per_row_scale) {
    return gfx1101 && aligned && !peer_sum && !per_row_scale && hidden == 2048 && topk == 8 &&
           rows > 0 && rows <= INT32_MAX / 8;
}

}  // namespace strata::prefill
