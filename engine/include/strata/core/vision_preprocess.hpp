// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/vision_preprocess.hpp
//
// Shared image sizing, self-contained Pillow-bicubic canvas preprocessing, and
// SVE1 embedding file writer/reader for Dynamic Vision Loan.
//
// Ported from XeStrata (commit 639d812 / a257b0f) as a standalone C++17 header
// whose includes resolve cleanly inside strata_repo without external image deps.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

#ifndef STRATA_CORE_VISION_OUT_DEFINED
#define STRATA_CORE_VISION_OUT_DEFINED
/// Vision encoder output: `rows` tokens of `dim` floats (`main`), plus optional DeepStack layers.
struct VisionOut {
    int64_t rows = 0;
    int64_t dim = 0;
    int64_t grid_h = 0;
    int64_t grid_w = 0;
    std::vector<float> main;
    std::vector<std::vector<float>> deepstack;
};
#endif

namespace vision_prep {

inline constexpr int32_t kSve1Magic = 0x31455653;  // "SVE1" little-endian

struct Size {
    int64_t w = 0;
    int64_t h = 0;
};

namespace detail {

constexpr int kPilPrecisionBits = 22;  // Pillow PRECISION_BITS = 32 - 8 - 2

inline bool checked_mul_i64(int64_t a, int64_t b, int64_t& out) noexcept {
    if (a < 0 || b < 0) return false;
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > (std::numeric_limits<int64_t>::max)() / b) return false;
    out = a * b;
    return true;
}

inline double pil_bicubic_filter(double x) noexcept {
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

struct PilAxisTaps {
    std::vector<int32_t> lo;
    std::vector<int32_t> n;
    std::vector<int32_t> k;
    int64_t stride = 0;
};

inline PilAxisTaps build_bicubic_taps(int64_t in_size, int64_t out_size) {
    constexpr double kSupport0 = 2.0;
    const double scale = static_cast<double>(in_size) / static_cast<double>(out_size);
    const double filterscale = (scale < 1.0) ? 1.0 : scale;
    const double support = kSupport0 * filterscale;
    if (!std::isfinite(support) || support < 0.0) return {};
    const double ceil_sup = std::ceil(support);
    if (ceil_sup > static_cast<double>(((std::numeric_limits<int64_t>::max)() - 1) / 2)) return {};
    const int64_t ksize = static_cast<int64_t>(ceil_sup) * 2 + 1;
    int64_t tap_elems = 0;
    if (!checked_mul_i64(out_size, ksize, tap_elems) ||
        static_cast<uint64_t>(tap_elems) > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
        return {};
    }

    PilAxisTaps t;
    t.lo.resize(static_cast<size_t>(out_size));
    t.n.resize(static_cast<size_t>(out_size));
    t.stride = ksize;
    t.k.assign(static_cast<size_t>(tap_elems), 0);

    std::vector<double> kk(static_cast<size_t>(ksize), 0.0);
    const double inv_fs = 1.0 / filterscale;
    for (int64_t xx = 0; xx < out_size; ++xx) {
        const double center = (static_cast<double>(xx) + 0.5) * scale;
        int64_t xmin = static_cast<int64_t>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int64_t xmax = static_cast<int64_t>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        const int64_t count = (std::max<int64_t>)(0, xmax - xmin);

        double ww = 0.0;
        for (int64_t x = 0; x < count; ++x) {
            const double w = pil_bicubic_filter((static_cast<double>(x + xmin) - center + 0.5) * inv_fs);
            kk[static_cast<size_t>(x)] = w;
            ww += w;
        }
        for (int64_t x = 0; x < count; ++x) {
            if (ww != 0.0) kk[static_cast<size_t>(x)] /= ww;
            const double v = kk[static_cast<size_t>(x)] * static_cast<double>(1 << kPilPrecisionBits);
            const int32_t q = static_cast<int32_t>(v < 0.0 ? (-0.5 + v) : (0.5 + v));
            t.k[static_cast<size_t>(xx * t.stride + x)] = q;
        }
        t.lo[static_cast<size_t>(xx)] = static_cast<int32_t>(xmin);
        t.n[static_cast<size_t>(xx)] = static_cast<int32_t>(count);
    }
    return t;
}

inline uint8_t pil_clip8(int64_t v) noexcept {
    const int64_t shifted = v >> kPilPrecisionBits;
    if (shifted <= 0) return 0;
    if (shifted >= 255) return 255;
    return static_cast<uint8_t>(shifted);
}

}  // namespace detail

/// Host Pillow-bicubic RGBA8 resizer (matches Pillow's 2-pass 8-bit fixed-point bicubic resampling).
inline std::vector<uint8_t> pillow_resize_bicubic_rgba8(const std::vector<uint8_t>& rgba, int64_t sw, int64_t sh,
                                                        int64_t dw, int64_t dh) {
    constexpr int64_t kMaxDim = (std::numeric_limits<int32_t>::max)();
    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 ||
        sw > kMaxDim || sh > kMaxDim || dw > kMaxDim || dh > kMaxDim) {
        return {};
    }
    int64_t src_px = 0, src_bytes = 0, horiz_px = 0, horiz_bytes = 0, dst_px = 0, dst_bytes = 0;
    if (!detail::checked_mul_i64(sw, sh, src_px) || !detail::checked_mul_i64(src_px, 4, src_bytes) ||
        !detail::checked_mul_i64(dw, sh, horiz_px) || !detail::checked_mul_i64(horiz_px, 4, horiz_bytes) ||
        !detail::checked_mul_i64(dw, dh, dst_px) || !detail::checked_mul_i64(dst_px, 4, dst_bytes)) {
        return {};
    }
    if (rgba.size() < static_cast<size_t>(src_bytes)) return {};
    if (sw == dw && sh == dh) {
        return std::vector<uint8_t>(rgba.begin(), rgba.begin() + static_cast<ptrdiff_t>(src_bytes));
    }

    constexpr int64_t kHalf = int64_t{1} << (detail::kPilPrecisionBits - 1);

    // Horizontal pass: sw x sh -> dw x sh (8-bit rounded & clipped, matching Pillow).
    std::vector<uint8_t> horiz(static_cast<size_t>(horiz_bytes), 0);
    if (sw == dw) {
        std::memcpy(horiz.data(), rgba.data(), horiz.size());
    } else {
        const detail::PilAxisTaps tx = detail::build_bicubic_taps(sw, dw);
        if (tx.k.empty()) return {};
        for (int64_t y = 0; y < sh; ++y) {
            const uint8_t* src_row = rgba.data() + static_cast<size_t>(y * sw * 4);
            uint8_t* dst_row = horiz.data() + static_cast<size_t>(y * dw * 4);
            for (int64_t x = 0; x < dw; ++x) {
                const int32_t lo = tx.lo[static_cast<size_t>(x)];
                const int32_t cnt = tx.n[static_cast<size_t>(x)];
                const int32_t* k = tx.k.data() + static_cast<size_t>(x * tx.stride);
                int64_t acc[4] = {kHalf, kHalf, kHalf, kHalf};
                for (int32_t i = 0; i < cnt; ++i) {
                    const uint8_t* px = src_row + static_cast<size_t>((lo + i) * 4);
                    const int64_t w = k[i];
                    acc[0] += static_cast<int64_t>(px[0]) * w;
                    acc[1] += static_cast<int64_t>(px[1]) * w;
                    acc[2] += static_cast<int64_t>(px[2]) * w;
                    acc[3] += static_cast<int64_t>(px[3]) * w;
                }
                uint8_t* out_px = dst_row + static_cast<size_t>(x * 4);
                for (int c = 0; c < 4; ++c) out_px[c] = detail::pil_clip8(acc[c]);
            }
        }
    }

    // Vertical pass: dw x sh -> dw x dh.
    if (sh == dh) return horiz;
    std::vector<uint8_t> out(static_cast<size_t>(dst_bytes), 0);
    const detail::PilAxisTaps ty = detail::build_bicubic_taps(sh, dh);
    if (ty.k.empty()) return {};
    for (int64_t y = 0; y < dh; ++y) {
        const int32_t lo = ty.lo[static_cast<size_t>(y)];
        const int32_t cnt = ty.n[static_cast<size_t>(y)];
        const int32_t* k = ty.k.data() + static_cast<size_t>(y * ty.stride);
        uint8_t* dst_row = out.data() + static_cast<size_t>(y * dw * 4);
        for (int64_t x = 0; x < dw; ++x) {
            int64_t acc[4] = {kHalf, kHalf, kHalf, kHalf};
            for (int32_t i = 0; i < cnt; ++i) {
                const uint8_t* px = horiz.data() + static_cast<size_t>(((lo + i) * dw + x) * 4);
                const int64_t w = k[i];
                acc[0] += static_cast<int64_t>(px[0]) * w;
                acc[1] += static_cast<int64_t>(px[1]) * w;
                acc[2] += static_cast<int64_t>(px[2]) * w;
                acc[3] += static_cast<int64_t>(px[3]) * w;
            }
            uint8_t* out_px = dst_row + static_cast<size_t>(x * 4);
            for (int c = 0; c < 4; ++c) out_px[c] = detail::pil_clip8(acc[c]);
        }
    }
    return out;
}

/// Dynamic aspect-preserving grid size aligned to `align = patch * merge`, clamped to `[min_tokens, max_tokens]`.
inline Size reader_size(int64_t width, int64_t height, int64_t align, int64_t min_tokens, int64_t max_tokens) {
    if (width <= 0 || height <= 0 || align <= 0) return {0, 0};
    int64_t patch_area = 0;
    if (!detail::checked_mul_i64(align, align, patch_area)) return {0, 0};
    int64_t min_pixels = 0;
    int64_t max_pixels = 0;
    if (!detail::checked_mul_i64((std::max<int64_t>)(0, min_tokens), patch_area, min_pixels) ||
        !detail::checked_mul_i64((std::max<int64_t>)(0, max_tokens), patch_area, max_pixels)) {
        return {0, 0};
    }
    const double max_q_d = static_cast<double>((std::numeric_limits<int64_t>::max)() / align);
    constexpr double kI64LimitD = 9223372036854775808.0;  // 2^63
    auto checked_scale = [align, max_q_d](double q_d, int64_t& out) -> bool {
        if (!std::isfinite(q_d) || q_d < 0.0 || q_d >= kI64LimitD || q_d > max_q_d) return false;
        return detail::checked_mul_i64(static_cast<int64_t>(q_d), align, out);
    };
    auto round_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::round(x / static_cast<double>(align)), out);
    };
    auto ceil_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::ceil(x / static_cast<double>(align)), out);
    };
    auto floor_by = [align, &checked_scale](double x, int64_t& out) -> bool {
        return checked_scale(std::floor(x / static_cast<double>(align)), out);
    };
    int64_t rw = 0;
    int64_t rh = 0;
    if (!round_by(static_cast<double>(width), rw) || !round_by(static_cast<double>(height), rh)) {
        return {0, 0};
    }
    int64_t w = (std::max<int64_t>)(align, rw);
    int64_t h = (std::max<int64_t>)(align, rh);
    int64_t area = 0;
    const bool area_ok = detail::checked_mul_i64(h, w, area);
    if (max_pixels > 0 && (!area_ok || area > max_pixels)) {
        const double beta = std::sqrt(static_cast<double>(height) * static_cast<double>(width) /
                                      static_cast<double>(max_pixels));
        if (!std::isfinite(beta) || !(beta > 0.0)) return {0, 0};
        int64_t fh = 0;
        int64_t fw = 0;
        if (!floor_by(static_cast<double>(height) / beta, fh) ||
            !floor_by(static_cast<double>(width) / beta, fw)) {
            return {0, 0};
        }
        h = (std::max<int64_t>)(align, fh);
        w = (std::max<int64_t>)(align, fw);
    } else if (min_pixels > 0 && area_ok && area < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) /
                                      (static_cast<double>(height) * static_cast<double>(width)));
        if (!std::isfinite(beta) || !(beta > 0.0)) return {0, 0};
        int64_t ch = 0;
        int64_t cw = 0;
        if (!ceil_by(static_cast<double>(height) * beta, ch) ||
            !ceil_by(static_cast<double>(width) * beta, cw)) {
            return {0, 0};
        }
        h = ch;
        w = cw;
    }
    return {w, h};
}

/// Scales RGBA8 to fit `size` with Pillow bicubic, centers on a black canvas, and returns planar RGB float in [-1, 1].
inline std::vector<float> picture_planes(const std::vector<uint8_t>& rgba, int64_t width, int64_t height,
                                         const Size& size) {
    if (width <= 0 || height <= 0 || size.w <= 0 || size.h <= 0) return {};
    int64_t in_px = 0, in_bytes = 0, out_px = 0, out_bytes = 0;
    if (!detail::checked_mul_i64(width, height, in_px) || !detail::checked_mul_i64(in_px, 4, in_bytes) ||
        !detail::checked_mul_i64(size.w, size.h, out_px) || !detail::checked_mul_i64(out_px, 4, out_bytes)) {
        return {};
    }
    if (rgba.size() < static_cast<size_t>(in_bytes)) return {};
    const float scale = (std::min)(static_cast<float>(size.w) / static_cast<float>(width),
                                 static_cast<float>(size.h) / static_cast<float>(height));
    const int64_t new_w = (std::max<int64_t>)(1, (std::min<int64_t>)(static_cast<int64_t>(std::ceil(static_cast<float>(width) * scale)), size.w));
    const int64_t new_h = (std::max<int64_t>)(1, (std::min<int64_t>)(static_cast<int64_t>(std::ceil(static_cast<float>(height) * scale)), size.h));
    const std::vector<uint8_t> resized = pillow_resize_bicubic_rgba8(rgba, width, height, new_w, new_h);
    if (resized.size() != static_cast<size_t>(new_w * new_h * 4)) return {};

    std::vector<uint8_t> canvas(static_cast<size_t>(out_bytes), 0);
    for (size_t i = 3; i < canvas.size(); i += 4) canvas[i] = 255;
    const int64_t ox = (size.w - new_w) / 2;
    const int64_t oy = (size.h - new_h) / 2;
    for (int64_t y = 0; y < new_h; ++y) {
        std::memcpy(canvas.data() + static_cast<size_t>((y + oy) * size.w + ox) * 4,
                    resized.data() + static_cast<size_t>(y * new_w) * 4, static_cast<size_t>(new_w) * 4);
    }
    const size_t plane = static_cast<size_t>(out_px);
    std::vector<float> out(plane * 3);
    for (size_t i = 0; i < plane; ++i) {
        out[i] = static_cast<float>(canvas[i * 4]) * (2.f / 255.f) - 1.f;
        out[plane + i] = static_cast<float>(canvas[i * 4 + 1]) * (2.f / 255.f) - 1.f;
        out[2 * plane + i] = static_cast<float>(canvas[i * 4 + 2]) * (2.f / 255.f) - 1.f;
    }
    return out;
}

/// Writes one SVE1 record (`{0x31455653, n, nx, ny, dim}` + `n * dim` float32) to `out_path`.
inline bool write_sve1_file(const std::string& out_path, const VisionOut& out, std::string& err) {
    constexpr int64_t kMaxI32 = (std::numeric_limits<int32_t>::max)();
    int64_t total_i64 = 0;
    if (out.rows < 0 || out.grid_w < 0 || out.grid_h < 0 || out.dim < 0 ||
        out.rows > kMaxI32 || out.grid_w > kMaxI32 || out.grid_h > kMaxI32 || out.dim > kMaxI32 ||
        !detail::checked_mul_i64(out.rows, out.dim, total_i64) ||
        static_cast<uint64_t>(total_i64) > static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) ||
        out.main.size() < static_cast<size_t>(total_i64)) {
        err = "invalid VisionOut payload dimensions";
        return false;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    std::FILE* f = std::fopen(out_path.c_str(), "wb");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (f == nullptr) {
        err = "cannot write " + out_path;
        return false;
    }
    const int32_t hdr[5] = {kSve1Magic, static_cast<int32_t>(out.rows), static_cast<int32_t>(out.grid_w),
                            static_cast<int32_t>(out.grid_h), static_cast<int32_t>(out.dim)};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1;
    if (ok && total_i64 > 0) {
        ok = std::fwrite(out.main.data(), sizeof(float), static_cast<size_t>(total_i64), f) ==
             static_cast<size_t>(total_i64);
    }
    const bool close_ok = (std::fclose(f) == 0);
    if (!ok || !close_ok) {
        err = "short write to " + out_path;
        return false;
    }
    return true;
}

/// Reads one SVE1 record (`{0x31455653, n, nx, ny, dim}` + `n * dim` float32) from `in_path`.
inline bool read_sve1_file(const std::string& in_path, VisionOut& out, std::string& err) {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    struct FileCloser {
        void operator()(std::FILE* file) const noexcept { std::fclose(file); }
    };
    std::unique_ptr<std::FILE, FileCloser> f(std::fopen(in_path.c_str(), "rb"));
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (!f) {
        err = "cannot read " + in_path;
        return false;
    }
    int32_t hdr[5] = {0, 0, 0, 0, 0};
    if (std::fread(hdr, sizeof hdr, 1, f.get()) != 1 || hdr[0] != kSve1Magic ||
        hdr[1] < 0 || hdr[2] < 0 || hdr[3] < 0 || hdr[4] < 0) {
        err = "invalid SVE1 header in " + in_path;
        return false;
    }
    constexpr size_t kMaxSve1Elements = size_t{256} * 1024u * 1024u;  // 256M float32 (~1 GiB)
    const size_t rows = static_cast<size_t>(hdr[1]);
    const size_t dim = static_cast<size_t>(hdr[4]);
    if (dim > 0 && rows > (std::numeric_limits<size_t>::max)() / dim) {
        err = "SVE1 payload size overflow in " + in_path;
        return false;
    }
    const size_t total = rows * dim;
    if (total > kMaxSve1Elements) {
        err = "SVE1 payload exceeds 256M elements limit in " + in_path;
        return false;
    }
    VisionOut tmp{};
    tmp.rows = hdr[1];
    tmp.grid_w = hdr[2];
    tmp.grid_h = hdr[3];
    tmp.dim = hdr[4];
    tmp.main.resize(total);
    bool ok = true;
    if (total > 0) {
        ok = std::fread(tmp.main.data(), sizeof(float), total, f.get()) == total;
    }
    if (!ok) {
        err = "short read from " + in_path;
        return false;
    }
    out = std::move(tmp);
    return true;
}

}  // namespace vision_prep
}  // namespace strata::core
