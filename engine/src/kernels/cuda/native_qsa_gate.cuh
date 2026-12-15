#pragma once

namespace strata::kernels {
// Preserve the FP32 store boundary when the result feeds a reduction.
__device__ __forceinline__ float qsa_gate_value(float value, float raw) {
    const float sigmoid = isfinite(raw) ? (1.0f / (1.0f + expf(-raw))) : (raw > 0.0f ? 1.0f : 0.0f);
    return __fmul_rn(value, sigmoid);
}
}  // namespace strata::kernels
