#pragma once

#include "cuda_ffn_sm86.hpp"
#include "ampere_ffn_experiments.hpp"

#include <algorithm>
#include <cstring>
#include <xmmintrin.h>

namespace strata::kfd::cuda_ffn {

// The caller orders repacking and the final drain on the same CUDA stream.
// Only wait for a DMA before reusing its source slot, never while filling
// the other slot. Whole rows let Down read directly from the GGUF mapping.
template<class Wait, class Submit>
[[nodiscard]] bool stage_weight_upload(uint8_t* slots, size_t capacity, const uint8_t* src,
                                       size_t rows, size_t row_bytes, size_t stride,
                                       Wait wait, Submit submit, size_t row_group = 1) {
    if (!row_group || !rows || rows % row_group || !row_bytes ||
        row_bytes > capacity || (stride && stride < row_bytes)) return false;
    // Tile8's repack cannot span a submission boundary. The original callers
    // remain row-granular; GPU repacking requests complete eight-row groups.
    const size_t per_slot = (capacity / row_bytes / row_group) * row_group;
    if (!per_slot) return false;
    if (!stride) stride = row_bytes;
    size_t first = 0;
    for (int chunk = 0; first < rows; ++chunk) {
        const int s = chunk & 1;
        if (chunk >= 2 && !wait(s)) return false;
        const size_t count = std::min(per_slot, rows - first);
        uint8_t* dst = slots + s * capacity;
        if (stride == row_bytes)
            std::memcpy(dst, src + first * stride, count * row_bytes);
        else
            copy_weight_rows(dst, src + first * stride, count, row_bytes, stride);
        if (!submit(s, dst, first * row_bytes, count * row_bytes)) return false;
        first += count;
    }
    return true;
}

#ifdef __CUDACC__
#define STRATA_MMA_HD __host__ __device__
#else
#define STRATA_MMA_HD
#endif

// Combine Q5_K's fifth bit with all four nibbles at once. For Q4_K
// direct constant shifts avoid materializing a masked word on SM86.
template<bool Q5>
struct Tile8Codes {
    uint32_t bits;
    unsigned shift;

    STRATA_MMA_HD constexpr Tile8Codes(uint32_t lo, uint32_t hi, unsigned plane) noexcept
        : bits(lo), shift((plane & 1u) * 4) {
        if constexpr (Q5)
            bits = ((lo >> shift) & 0x0f0f0f0fu) | (((hi >> plane) & 0x01010101u) << 4);
    }
    STRATA_MMA_HD constexpr uint32_t operator[](unsigned i) const noexcept {
        if constexpr (Q5) return (bits >> (8 * i)) & 255u;
        return (bits >> (8 * i + shift)) & 15u;
    }
};

// Four adjacent m16n8 fragments per CTA. Each lane owns two consecutive
// columns in each of two rows. Host tests exhaust the same address mapping.
struct MmaOutput {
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

// The graph owns fixed pointers and a fixed kernel layout for one layer.
struct I8ReplayShape {
    int32_t rows{};
    bool out_f16{}, row_scales{};

    [[nodiscard]] constexpr bool matches(int32_t m, bool fp16, bool keep_rows, bool profile) const noexcept {
        return !profile && rows > 0 && rows == m && out_f16 == fp16 && row_scales == keep_rows;
    }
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
    static constexpr bool keep_rows_for(uint32_t gate, uint32_t up) noexcept {
        return ffn_quant::format(gate).uses_fp16() && ffn_quant::format(up).uses_fp16();
    }

    [[nodiscard]] bool stage(int8_t* dst, const int8_t* x, const float* sc,
                             int32_t total_rows, int32_t first, bool row_major,
                             uint32_t gate, uint32_t up) const noexcept {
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
        const bool keep_rows = keep_rows_for(gate, up);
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
