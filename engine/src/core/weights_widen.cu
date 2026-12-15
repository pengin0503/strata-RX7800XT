// src/core/weights_widen.cu - R07: GPU FP16 -> FP32 scale widening for WeightTable::load.
//
// Compiled as HIP on ROCm (gfx1101 Wave32 via hip_backend.cmake) and as CUDA on NVIDIA.
// Uses `strata::kernels::f32_from_f16` (f16_bits.hpp) rather than `__half2float` so every
// one of the 65,536 uint16_t bit patterns (including subnormals and sNaN/qNaN payloads)
// is bit-identical to the host reference.
#include "strata/core/weights_widen.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::core {
namespace {

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256)
#endif
widen_f16_to_f32_vec4_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, uint64_t count) {
    const uint64_t n_vec = count >> 2;
    const uint2* __restrict__ src4 = reinterpret_cast<const uint2*>(src);
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_vec; i += stride) {
        const uint2 packed = src4[i];
        float4 out;
        out.x = strata::kernels::f32_from_f16((uint16_t) (packed.x & 0xFFFFu));
        out.y = strata::kernels::f32_from_f16((uint16_t) (packed.x >> 16));
        out.z = strata::kernels::f32_from_f16((uint16_t) (packed.y & 0xFFFFu));
        out.w = strata::kernels::f32_from_f16((uint16_t) (packed.y >> 16));
        dst4[i] = out;
    }
    const uint64_t tail_base = n_vec << 2;
    const uint64_t tid = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tail_base + tid < count) {
        dst[tail_base + tid] = strata::kernels::f32_from_f16(src[tail_base + tid]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256)
#endif
widen_f16_to_f32_scalar_kernel(float* __restrict__ dst, const uint16_t* __restrict__ src, uint64_t count) {
    const uint64_t stride = (uint64_t) gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        dst[i] = strata::kernels::f32_from_f16(src[i]);
    }
}

}  // namespace

cudaError_t launch_widen_f16_to_f32(float* dst, const uint16_t* src, uint64_t count, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    if (dst == nullptr || src == nullptr) return cudaErrorInvalidValue;
    constexpr uint32_t kThreads = 256;
    constexpr uint64_t kMaxBlocks = 65535;
    const bool vec4_aligned =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(src) & 7u) == 0);
    if (vec4_aligned && count >= 4) {
        const uint64_t n_vec = count >> 2;
        const uint32_t blocks = (uint32_t) std::min<uint64_t>((n_vec + kThreads - 1) / kThreads, kMaxBlocks);
        widen_f16_to_f32_vec4_kernel<<<blocks, kThreads, 0, stream>>>(dst, src, count);
    } else {
        const uint32_t blocks = (uint32_t) std::min<uint64_t>((count + kThreads - 1) / kThreads, kMaxBlocks);
        widen_f16_to_f32_scalar_kernel<<<blocks, kThreads, 0, stream>>>(dst, src, count);
    }
    return cudaGetLastError();
}

}  // namespace strata::core
