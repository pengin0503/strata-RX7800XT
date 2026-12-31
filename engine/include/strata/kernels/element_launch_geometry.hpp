#pragma once
#include <cstdint>
namespace strata::kernels {
// True launch geometry limits: test before multiply, ceil without overflow.
constexpr int64_t positive_product(int64_t a, int64_t b) noexcept {
    return a > 0 && b > 0 && a <= INT64_MAX / b ? a * b : 0;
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
