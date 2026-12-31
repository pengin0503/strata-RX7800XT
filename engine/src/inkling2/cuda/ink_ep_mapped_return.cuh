#pragma once
#include <cstddef>
#include <cuda_runtime.h>

namespace strata::ink {
// The mapped pinned source was written by another GPU's DMA and published
// through its completion event. Invalidate any prior-token cached lines.
__global__ void __launch_bounds__(256) k_ink_add_f32_mapped(
    float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) dst[i] += __ldcv(src + i);
}

} // namespace strata::ink
