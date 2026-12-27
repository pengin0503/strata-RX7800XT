#pragma once

#include "cuda_ffn_sm86.hpp"

#include <cstring>
#include <xmmintrin.h>

namespace strata::kfd::cuda_ffn {

// Four adjacent m16n8 fragments per CTA. Each lane owns two consecutive
// columns in each of two rows. Host tests exhaust the same address mapping.
struct MmaOutput {
#ifdef __CUDACC__
#define STRATA_MMA_HD __host__ __device__
#else
#define STRATA_MMA_HD
#endif
    STRATA_MMA_HD static constexpr int row(int tid, int mt, int half_tile) noexcept {
        return mt * 16 + ((tid >> 2) & 7) + half_tile * 8;
    }
    STRATA_MMA_HD static constexpr int column(int tid) noexcept {
        return (tid >> 5) * 8 + (tid & 3) * 2;
    }
    STRATA_MMA_HD static constexpr int shared_column(int row, int col) noexcept {
        return col ^ ((row & 3) << 3);
    }
#undef STRATA_MMA_HD
};

// One pinned H2D payload per chunk. H is a multiple of 256, so the scale
// array following the live rows stays aligned even for a one-row tail.
struct I8RelayChunk {
    int32_t rows, width;

    [[nodiscard]] size_t elements() const noexcept { return static_cast<size_t>(rows) * width; }
    [[nodiscard]] size_t bytes() const noexcept { return elements() + (elements() >> 5) * sizeof(float); }
    [[nodiscard]] float* scales(int8_t* data) const noexcept {
        return reinterpret_cast<float*>(data + elements());
    }

    // Only the K-quant dequantizer can consume the contiguous [row, block]
    // mirror directly. Any IQ3 projection needs [block, row], including
    // mixed pairs sharing their input with a K-quant projection.
    [[nodiscard]] bool stage(int8_t* dst, const int8_t* x, const float* sc,
                             int32_t total_rows, int32_t first, bool row_major,
                             uint32_t gate, uint32_t up) const noexcept {
        const auto iq3 = [](uint32_t qt) { return qt == kGgmlIq3Xxs || qt == kGgmlIq3S; };
        const int blocks = width >> 5;
        const size_t scale_bytes = (elements() >> 5) * sizeof(float);
        std::memcpy(dst, x + static_cast<size_t>(first) * width, elements());
        float* out = scales(dst);
        if (!row_major) {
            if (rows == total_rows) {
                std::memcpy(out, sc, scale_bytes);
            } else {
                for (int b = 0; b < blocks; ++b)
                    std::memcpy(out + b * rows, sc + static_cast<size_t>(b) * total_rows + first,
                                rows * sizeof(float));
            }
            return false;
        }
        sc += static_cast<size_t>(first) * blocks;
        const bool keep_rows = !iq3(gate) && !iq3(up);
        if (keep_rows || rows == 1) {
            std::memcpy(out, sc, scale_bytes);
            return keep_rows;
        }
        // Four adjacent rows per store. Width / 32 is a multiple of eight.
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            for (int b = 0; b < blocks; b += 4) {
                const float* p = sc + r * blocks + b;
                __m128 a = _mm_loadu_ps(p);
                __m128 c = _mm_loadu_ps(p + blocks);
                __m128 d = _mm_loadu_ps(p + 2 * blocks);
                __m128 e = _mm_loadu_ps(p + 3 * blocks);
                _MM_TRANSPOSE4_PS(a, c, d, e);
                float* q = out + b * rows + r;
                _mm_storeu_ps(q, a);
                _mm_storeu_ps(q + rows, c);
                _mm_storeu_ps(q + 2 * rows, d);
                _mm_storeu_ps(q + 3 * rows, e);
            }
        }
        for (; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) out[b * rows + r] = sc[r * blocks + b];
        return false;
    }
};

} // namespace strata::kfd::cuda_ffn
