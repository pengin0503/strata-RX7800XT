// include/strata/core/weights_widen.hpp - GPU FP16 -> FP32 scale widening for WeightTable::load (R07).
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace strata::core {

/// Bit-exact FP16 -> FP32 widening on `stream`, matching `strata::kernels::f32_from_f16`
/// across all 65,536 uint16_t bit patterns (including subnormals and NaN payloads).
/// `dst` must be 4-byte aligned (16-byte alignment enables vectorized uint2 -> float4).
#if defined(STRATA_WEIGHT_STAGING_MOCK)
inline cudaError_t launch_widen_f16_to_f32(float* dst, const uint16_t* src, uint64_t count, cudaStream_t stream) {
    return staging_mock::enqueue_widen_f16(dst, src, count, stream);
}
#else
cudaError_t launch_widen_f16_to_f32(float* dst, const uint16_t* src, uint64_t count, cudaStream_t stream);
#endif

}  // namespace strata::core
