#pragma once
#include <cstdint>
#include <cstddef>
namespace strata::kernels {
// True launch geometry limits: test before multiply, ceil without overflow.
constexpr int64_t positive_product(int64_t a, int64_t b) noexcept {
    return a > 0 && b > 0 && a <= INT64_MAX / b ? a * b : 0;
}
// Number of addressable bytes of a contiguous or strided row array.
// A zero return means invalid geometry or overflow, never a partially sized row.
constexpr std::size_t element_span_bytes(int64_t rows, int64_t width, int64_t stride,
                                         std::size_t elem_bytes) noexcept {
    if (rows <= 0 || width <= 0 || stride < 0 || !elem_bytes) return 0;
    const uint64_t limit = SIZE_MAX / elem_bytes;
    if (uint64_t(width) > limit || (stride && uint64_t(rows - 1) > (limit - uint64_t(width))/uint64_t(stride))) return 0;
    return std::size_t(uint64_t(rows-1)*uint64_t(stride)+uint64_t(width))*elem_bytes;
}
constexpr std::size_t contiguous_span_bytes(int64_t rows,int64_t width,std::size_t elem_bytes) noexcept {
    return element_span_bytes(rows,width,width,elem_bytes);
}
constexpr uint32_t element_grid(int64_t n, int64_t threads) noexcept {
    if (n <= 0 || threads <= 0) return 0;
    const int64_t blocks = (n - 1) / threads + 1;
    return blocks > INT32_MAX ? 0u : uint32_t(blocks);
}
constexpr bool vector_rows_usable(int64_t width, uint64_t src, uint64_t dst,
                                  uint32_t elems, uint32_t alignment) noexcept {
    return width > 0 && elems && alignment && src && dst &&
           width % elems == 0 && src % alignment == 0 && dst % alignment == 0;
}
} // namespace strata::kernels
