#pragma once

#include "strata/kernels/gfx_arch.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>

namespace strata::kernels::mtp_q4_packed {

constexpr int width = 2048;
constexpr int blocks = width / 32;
constexpr int row_bytes = blocks * 18;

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

}  // namespace strata::kernels::mtp_q4_packed
