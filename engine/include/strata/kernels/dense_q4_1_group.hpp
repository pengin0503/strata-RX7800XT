#pragma once
#include <cstddef>
#include <cstdint>

namespace strata::kernels {
// Scale conversion and destination rounding are shared with the other group32
// expansions; the wire traversal is independently testable without a GPU.
template<class HalfLoad, class Store>
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
void dense_q4_1_group(const uint8_t* row, int group, HalfLoad half, Store store) {
    const uint8_t* block = row + std::size_t(group) * 20;
    const float d = half(block), minimum = half(block + 2);
    for (int j = 0; j < 16; ++j) {
        const auto q = block[4 + j];
        store(j,      (q & 15) * d + minimum);
        store(j + 16, (q >> 4) * d + minimum);
    }
}
} // namespace strata::kernels
