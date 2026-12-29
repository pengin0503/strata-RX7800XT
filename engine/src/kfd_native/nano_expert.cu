// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Offline builds only. See nano_expert_build.sh for both targets.
#if defined(__CUDACC__)
#define NANO_KERNEL extern "C" __global__ __launch_bounds__(32)
#define NANO_DEVICE __device__ __forceinline__
#elif defined(__AMDGCN__)
#define NANO_KERNEL extern "C" __attribute__((amdgpu_kernel))
#define NANO_DEVICE inline __attribute__((always_inline))
#else
#error "Expected freestanding amdgcn or CUDA device compiler"
#endif
#include "nano_expert.hpp"

using namespace strata::kfd::nano;

template<bool Up>
NANO_DEVICE void project(Args args) {
#if defined(__AMDGCN__)
    const unsigned row = __builtin_amdgcn_workgroup_id_x();
    const unsigned lane = __builtin_amdgcn_workitem_id_x();
#else
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
#endif
    if (row >= (Up ? 4096 : 768) || args.reserved || !block_bytes(args.type)) return;
    float sum = dot_lane<Up>(args, row, lane);
    for (unsigned step = 16; step; step /= 2) {
#if defined(__AMDGCN__)
        const auto bits = __builtin_bit_cast(unsigned, sum);
        const auto other = __builtin_amdgcn_ds_bpermute((lane ^ step)*4, bits);
        sum += __builtin_bit_cast(float, other);
#else
        sum += __shfl_xor_sync(0xffffffffu, sum, step);
#endif
    }
    if (lane == 0) args.output[row] = Up ? activate(sum) : sum;
}

NANO_KERNEL void nano_expert_up(Args args) { project<true>(args); }
NANO_KERNEL void nano_expert_down(Args args) { project<false>(args); }
