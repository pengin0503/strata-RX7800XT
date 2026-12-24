#include <hip/hip_runtime.h>

extern "C" __global__ void __launch_bounds__(256)
strata_kfd_axpy_f32_gfx1101(const float* __restrict__ x,
                            const float* __restrict__ y,
                            float* __restrict__ out,
                            float alpha,
                            int n) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        out[idx] = alpha * x[idx] + y[idx];
    }
}
