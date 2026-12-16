#pragma once

#include "strata/kernels/gfx_arch.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::kernels::mtp_q4_packed {

constexpr int width = 2048;
constexpr int blocks = width / 32;
constexpr int row_bytes = blocks * 18;

#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline bool better_id(float best, int32_t best_id, float value, int32_t id, int32_t none) {
    // Same choice as the probability reducer, independent of sum_exp.
    // In particular, -Inf can beat the empty sentinel and both zero
    // signs are ties (lower local/subset ID wins).
    return id >= 0 && id < none && value == value &&
           (best_id >= none || value > best || (value == best && id < best_id));
}

// During load reuse the final Q4 allocation to gather chunks of native weights.
// The common Q6_K source is *wider*: a whole-subset gather would overrun it.
inline int64_t gather_rows_per_chunk(int64_t rows, int64_t native_stride) {
    if (rows <= 0 || rows > INT32_MAX || native_stride <= 0) return 0;
    return std::min<int64_t>({4096, rows, rows * row_bytes / native_stride});
}

inline bool eligible(const char* flag, const char* arch, int wave, int64_t n, int64_t rows, int64_t native_stride) {
    return flag && std::strcmp(flag, "1") == 0 && gfx_arch_is(arch, "gfx1101") && wave == 32 && n == width &&
           gather_rows_per_chunk(rows, native_stride) > 0;
}

// Non-overlapping rows, no change of quantization. Each lane fetches two
// aligned uint4s (groups 0+1 and 2+3), then shares four scales with its peer.
inline void pack_row(const uint8_t* src, uint8_t* dst) {
    for (int k = 0; k < blocks; ++k) {
        const int g = k / 16, b = k % 16;
        const auto* w = src + k * 18;
        std::memcpy(dst + 1024 + (b * 4 + g) * 2, w, 2);
        for (int h = 0; h < 2; ++h) {
            const int lane = 2 * b + h;
            std::memcpy(dst + 16 * (32 * (g / 2) + lane) + 8 * (g % 2), w + 2 + 8 * h, 8);
        }
    }
}

// Packed subset only; must not be passed native ggml weights or a target head.
void project(const uint8_t* packed, const void* xq, float* y, int rows, int cols, void* stream);

// Preserve the fused head's 64 x 8 online-softmax chains exactly; only
// projection work is repartitioned. Short grids need a different stride.
constexpr int ordered_chain_width = 8;
constexpr int ordered_chains = 64 * ordered_chain_width;
constexpr int tile_rows = 8;
constexpr int tile_waves = 4;
constexpr unsigned ordered_blocks(int rows) {
    constexpr unsigned span = tile_rows * tile_waves;
    return (static_cast<unsigned>(rows) + span - 1u) / span;
}
constexpr bool ordered_shape(int rows, int cols) {
    return cols == 1 && rows >= ordered_chains && rows <= INT32_MAX - ordered_chains;
}
inline bool ordered_eligible(const char* flag, int rows, int cols) {
    return flag && std::strcmp(flag, "1") == 0 && ordered_shape(rows, cols);
}

// Null out_probs selects a dedicated winner-only reducer, not softmax.
void project_argmax_prob(const uint8_t* packed, const void* xq, int rows, int cols,
                         const int32_t* dvocab, void* scratch, int32_t* out_ids,
                         float* out_probs, void* stream);
// Single column; logits must hold rows floats disjoint from inputs/outputs.
void project_ordered_argmax_prob(const uint8_t* packed, const void* xq, int rows,
                                 const int32_t* dvocab, float* logits, int32_t* out_ids,
                                 float* out_probs, void* stream);

}  // namespace strata::kernels::mtp_q4_packed
