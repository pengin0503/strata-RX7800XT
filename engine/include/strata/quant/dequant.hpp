// include/strata/quant/dequant.hpp - one row of blocks -> floats (own-stack phase 2).
//
// For the host-side readers of a quantized tensor: the --mtp-q4 requantizer (Q8_0 and the draft head's format), the DeepSeek embedding rows.  The same
// arithmetic as ggml's `dequantize_row_*`, scalar; not a hot path.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "strata/quant/types.hpp"

namespace strata::quant {

/// True for the types dequant_row() handles: Q1_0, Q2_0, Q4_0/1, Q5_0/1, Q8_0/1/K, TQ1_0/2_0, MXFP4, NVFP4, Q2_K..Q6_K, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS.
bool can_dequant(Type t) noexcept;

/// n elements (a whole number of the type's blocks) of the row at `src` -> dst.  False (nothing written) for a type it does not handle.
bool dequant_row(Type t, const void* src, float* dst, int64_t n);

// A resolved CPU FP32 row decoder. Geometry and implementation are
// selected once per matrix, not for every row. Floats and signed I8/I16 (lossless in FP32) are accepted here
// in addition to dequant_row's historic quantized-only API. The half
// NaN policy lets a raw-storage caller preserve payload bits if required.
enum class HalfNanPolicy { Arithmetic, PreservePayload };
class PreparedF32RowDecoder {
public:
    explicit operator bool() const noexcept { return fn_ != nullptr; }
    size_t row_bytes() const noexcept { return row_bytes_; }
    int64_t elements() const noexcept { return elements_; }

    bool decode(const void* src, float* dst) const {
        if (!fn_ || !src || !dst) return false;
        fn_(src, dst, elements_);
        return true;
    }
    // Tightly packed complete rows, no source or destination padding. Check
    // both extents before the first write; per-block scales are independent.
    bool decode_rows(const void* src, size_t src_bytes, float* dst, size_t dst_count, size_t rows) const {
        if (!fn_ || !src || !dst || !rows || rows > src_bytes / row_bytes_ ||
            rows > dst_count / static_cast<size_t>(elements_) ||
            rows > uint64_t(std::numeric_limits<int64_t>::max()) / uint64_t(elements_) ||
            rows > (std::numeric_limits<size_t>::max() / sizeof(float)) / static_cast<size_t>(elements_))
            return false;
        fn_(src, dst, elements_ * static_cast<int64_t>(rows));
        return true;
    }
    // Decode padded physical rows directly into a strided FP32 destination.
    // Strides have explicit units; neither the input nor output needs final
    // padding. As for decode_rows, input/output storage must not overlap.
    bool decode_strided(const void* src,size_t src_bytes,size_t src_stride_bytes,
                        float* dst,size_t dst_count,size_t dst_stride_elements,size_t rows) const {
        if (!fn_ || !rows || !src || !dst) return false;
        const size_t width=static_cast<size_t>(elements_);
        if (src_stride_bytes==row_bytes_ && dst_stride_elements==width)
            return decode_rows(src,src_bytes,dst,dst_count,rows);
        const auto fits=[rows](size_t capacity,size_t stride,size_t active) {
            return capacity>=active && (rows==1 || (stride>=active && rows-1<=(capacity-active)/stride));
        };
        if (!fits(src_bytes,src_stride_bytes,row_bytes_) ||
            !fits(std::min(dst_count,std::numeric_limits<size_t>::max()/sizeof(float)),dst_stride_elements,width))
            return false;
        const auto* p=static_cast<const uint8_t*>(src);
        for (size_t i=0;i<rows;++i) fn_(p+i*src_stride_bytes,dst+i*dst_stride_elements,elements_);
        return true;
    }
private:
    using Fn = void (*)(const void*, float*, int64_t);
    Fn fn_ = nullptr;
    size_t row_bytes_ = 0;
    int64_t elements_ = 0;
    friend PreparedF32RowDecoder prepare_f32_row_decoder(Type, int64_t, HalfNanPolicy) noexcept;
};

PreparedF32RowDecoder prepare_f32_row_decoder(Type type, int64_t elements,
    HalfNanPolicy half_nan = HalfNanPolicy::Arithmetic) noexcept;

}  // namespace strata::quant
