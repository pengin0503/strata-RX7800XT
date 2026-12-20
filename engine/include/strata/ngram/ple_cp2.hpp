// include/strata/ngram/ple_cp2.hpp
// Uniform 2-bit Centroid/Lloyd-Max Per-Layer Embedding (PLE) compression (v7.0 Axis 1 / Wave 12).
// Compresses Qwen4-35B-A3B's 20B PLE table from ~11.52 GB (Q4) / ~21.76 GB (Q8_0) down to ~5.44 GB in RAM
// (0 B SSD I/O during inference; fits cleanly alongside UD-IQ4_XS on 32 GB DDR5 hosts).
// Each row stores 4 FP32 centroids (16 B) + packed 2-bit indices (dim / 4 bytes) for ~0.2-0.3 us/tok Zen 5 decode.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::ngram {

struct PleCp2FileHeader {
    char     magic[4];    // "PLCP"
    uint32_t version;     // 1
    uint64_t n_vocab;     // number of rows
    uint32_t dim;         // elements per row
    uint32_t row_bytes;   // 16 + (dim + 3) / 4
};
static_assert(sizeof(PleCp2FileHeader) == 24, "PleCp2FileHeader must be 24 bytes");

struct PleCp2RowHeader {
    float centroids[4];   // sorted 4-level Lloyd-Max codebook for this row
};

constexpr size_t ple_cp2_row_bytes(size_t dim) noexcept {
    return (dim > (std::numeric_limits<size_t>::max)() - 3u)
               ? 0u
               : (sizeof(PleCp2RowHeader) + (dim + 3u) / 4u);
}

/// Quantize one FP32 PLE row into uniform 2-bit centroid format (4 iterations of 1-D Lloyd-Max k-means).
inline void ple_cp2_quantize_row(const float* src, size_t dim, uint8_t* dst) noexcept {
    if (src == nullptr || dst == nullptr || dim == 0) return;
    bool have_finite = false;
    double mn = 0.0, mx = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        if (!std::isfinite(src[i])) continue;
        const double v = static_cast<double>(src[i]);
        if (!have_finite) {
            mn = mx = v;
            have_finite = true;
        } else {
            mn = (std::min)(mn, v);
            mx = (std::max)(mx, v);
        }
    }
    PleCp2RowHeader hdr{};
    if (!have_finite) {
        std::memcpy(dst, &hdr, sizeof(hdr));
        std::memset(dst + sizeof(hdr), 0, (dim + 3u) / 4u);
        return;
    }
    const double span = mx - mn;
    for (int c = 0; c < 4; ++c) {
        hdr.centroids[c] = static_cast<float>(mn + span * (static_cast<double>(c) + 0.5) * 0.25);
    }
    // 4 fast Lloyd-Max refinement iterations
    for (int it = 0; it < 4; ++it) {
        double sum[4] = {0.0, 0.0, 0.0, 0.0};
        uint32_t cnt[4] = {0, 0, 0, 0};
        const double t0 = 0.5 * (static_cast<double>(hdr.centroids[0]) + static_cast<double>(hdr.centroids[1]));
        const double t1 = 0.5 * (static_cast<double>(hdr.centroids[1]) + static_cast<double>(hdr.centroids[2]));
        const double t2 = 0.5 * (static_cast<double>(hdr.centroids[2]) + static_cast<double>(hdr.centroids[3]));
        for (size_t i = 0; i < dim; ++i) {
            if (!std::isfinite(src[i])) continue;
            const double x = static_cast<double>(src[i]);
            const int b = (x >= t1) ? ((x >= t2) ? 3 : 2) : ((x >= t0) ? 1 : 0);
            sum[b] += x;
            ++cnt[b];
        }
        for (int c = 0; c < 4; ++c) {
            if (cnt[c] > 0) hdr.centroids[c] = static_cast<float>(sum[c] / static_cast<double>(cnt[c]));
        }
    }
    std::memcpy(dst, &hdr, sizeof(hdr));
    uint8_t* codes = dst + sizeof(hdr);
    const size_t n_code_bytes = (dim + 3u) / 4u;
    std::memset(codes, 0, n_code_bytes);
    const float t0 = 0.5f * (hdr.centroids[0] + hdr.centroids[1]);
    const float t1 = 0.5f * (hdr.centroids[1] + hdr.centroids[2]);
    const float t2 = 0.5f * (hdr.centroids[2] + hdr.centroids[3]);
    for (size_t i = 0; i < dim; ++i) {
        const float x = src[i];
        const uint8_t b = static_cast<uint8_t>((x >= t1) ? ((x >= t2) ? 3u : 2u) : ((x >= t0) ? 1u : 0u));
        codes[i >> 2] |= static_cast<uint8_t>(b << ((i & 3u) * 2u));
    }
}

/// Dequantize one CP 2-bit PLE row into FP32 (4x-unrolled 16-element branchless LUT decode for Zen 5).
/// Safe for null pointers, zero dim, and misaligned `src` or `dst`.
inline void ple_cp2_dequantize_row(const uint8_t* src, size_t dim, float* dst) noexcept {
    if (src == nullptr || dst == nullptr || dim == 0) return;
    PleCp2RowHeader hdr{};
    std::memcpy(&hdr, src, sizeof(hdr));
    const float c[4] = {hdr.centroids[0], hdr.centroids[1], hdr.centroids[2], hdr.centroids[3]};
    const uint8_t* codes = src + sizeof(hdr);

    // Fast path: 4-byte aligned FP32 destination (normal case).
    if ((reinterpret_cast<uintptr_t>(dst) & (alignof(float) - 1u)) == 0u) {
        size_t i = 0;
        // 4x unrolled loop: 4 code bytes -> 16 FP32 outputs per iteration.
        for (; i + 15u < dim; i += 16u) {
            const size_t bi = i >> 2;
            const uint8_t b0 = codes[bi + 0u];
            const uint8_t b1 = codes[bi + 1u];
            const uint8_t b2 = codes[bi + 2u];
            const uint8_t b3 = codes[bi + 3u];
            float* out = dst + i;
            out[0]  = c[(b0 >> 0) & 3u];
            out[1]  = c[(b0 >> 2) & 3u];
            out[2]  = c[(b0 >> 4) & 3u];
            out[3]  = c[(b0 >> 6) & 3u];
            out[4]  = c[(b1 >> 0) & 3u];
            out[5]  = c[(b1 >> 2) & 3u];
            out[6]  = c[(b1 >> 4) & 3u];
            out[7]  = c[(b1 >> 6) & 3u];
            out[8]  = c[(b2 >> 0) & 3u];
            out[9]  = c[(b2 >> 2) & 3u];
            out[10] = c[(b2 >> 4) & 3u];
            out[11] = c[(b2 >> 6) & 3u];
            out[12] = c[(b3 >> 0) & 3u];
            out[13] = c[(b3 >> 2) & 3u];
            out[14] = c[(b3 >> 4) & 3u];
            out[15] = c[(b3 >> 6) & 3u];
        }
        for (; i + 3u < dim; i += 4u) {
            const uint8_t byte = codes[i >> 2];
            dst[i + 0u] = c[(byte >> 0) & 3u];
            dst[i + 1u] = c[(byte >> 2) & 3u];
            dst[i + 2u] = c[(byte >> 4) & 3u];
            dst[i + 3u] = c[(byte >> 6) & 3u];
        }
        for (; i < dim; ++i) {
            const uint8_t byte = codes[i >> 2];
            dst[i] = c[(byte >> ((i & 3u) * 2u)) & 3u];
        }
        return;
    }

    // Misaligned destination fallback: stage through an aligned stack buffer to avoid UB.
    auto* dst_bytes = reinterpret_cast<uint8_t*>(dst);
    alignas(64) float tmp[16];
    size_t i = 0;
    for (; i + 15u < dim; i += 16u) {
        const size_t bi = i >> 2;
        const uint8_t b0 = codes[bi + 0u];
        const uint8_t b1 = codes[bi + 1u];
        const uint8_t b2 = codes[bi + 2u];
        const uint8_t b3 = codes[bi + 3u];
        tmp[0]  = c[(b0 >> 0) & 3u];
        tmp[1]  = c[(b0 >> 2) & 3u];
        tmp[2]  = c[(b0 >> 4) & 3u];
        tmp[3]  = c[(b0 >> 6) & 3u];
        tmp[4]  = c[(b1 >> 0) & 3u];
        tmp[5]  = c[(b1 >> 2) & 3u];
        tmp[6]  = c[(b1 >> 4) & 3u];
        tmp[7]  = c[(b1 >> 6) & 3u];
        tmp[8]  = c[(b2 >> 0) & 3u];
        tmp[9]  = c[(b2 >> 2) & 3u];
        tmp[10] = c[(b2 >> 4) & 3u];
        tmp[11] = c[(b2 >> 6) & 3u];
        tmp[12] = c[(b3 >> 0) & 3u];
        tmp[13] = c[(b3 >> 2) & 3u];
        tmp[14] = c[(b3 >> 4) & 3u];
        tmp[15] = c[(b3 >> 6) & 3u];
        std::memcpy(dst_bytes + i * sizeof(float), tmp, sizeof(tmp));
    }
    for (; i < dim; ++i) {
        const uint8_t byte = codes[i >> 2];
        const float val = c[(byte >> ((i & 3u) * 2u)) & 3u];
        std::memcpy(dst_bytes + i * sizeof(float), &val, sizeof(float));
    }
}

/// Bounds-checked table lookup + dequantization. On null/OOB/truncated table, zeros `dst` (if non-null) and returns false.
inline bool ple_cp2_dequantize_row_checked(const uint8_t* table, size_t table_bytes, uint64_t n_rows,
                                           size_t dim, uint64_t row_idx, float* dst) noexcept {
    if (dst == nullptr || dim == 0) return false;
    const size_t rb = ple_cp2_row_bytes(dim);
    if (table == nullptr || rb == 0 || row_idx >= n_rows) {
        std::memset(dst, 0, dim * sizeof(float));
        return false;
    }
    if (row_idx > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() / rb)) {
        std::memset(dst, 0, dim * sizeof(float));
        return false;
    }
    const size_t off = static_cast<size_t>(row_idx) * rb;
    if (off > table_bytes || rb > table_bytes - off) {
        std::memset(dst, 0, dim * sizeof(float));
        return false;
    }
    ple_cp2_dequantize_row(table + off, dim, dst);
    return true;
}

}  // namespace strata::ngram
