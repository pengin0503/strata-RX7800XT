#pragma once
// strata/kernels/fwht.cuh - Shared Wave32 Fast Walsh-Hadamard Transform (FWHT)
// and quad-broadcast device primitives (HIP Wave32 / Wave64 / CUDA + host reference).
//
// Built on strata/core/hip_wave32_primitives.cuh (zero raw __shfl_xor, zero mov_dpp,
// zero bound_ctrl=false/0).

#include "strata/core/hip_wave32_primitives.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::kernels {

inline constexpr float kFwhtNorm128 = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float kFwhtNorm256 = 0.0625f;               // 1 / sqrt(256)

#if defined(__CUDACC__) || defined(__HIPCC__)

// Wave32 XOR shuffle for FWHT butterfly stages (delegates to canonical wave32 primitive).
template <int Offset>
__device__ __forceinline__ float fwht_shfl_xor(float v) {
    return ::strata::core::wave32_shfl_xor_f32<Offset>(v);
}

// Broadcast lane `LaneInQuad` (0..3) across each 4-lane quad using DPP quad_perm on Wave32
// (bound_ctrl=true) and width-4 shuffle on Wave64 / CUDA.
template <int LaneInQuad>
__device__ __forceinline__ float quad_bcast_f32(float v) {
    static_assert(LaneInQuad >= 0 && LaneInQuad <= 3, "LaneInQuad must be in [0, 3]");
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32)
    constexpr int kCtrl = (LaneInQuad << 6) | (LaneInQuad << 4) | (LaneInQuad << 2) | LaneInQuad;
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), kCtrl, 0xF, 0xF, true));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl(v, LaneInQuad, 4);
#else
    return __shfl_sync(0xFFFFFFFFu, v, LaneInQuad, 4);
#endif
}

template <int Offset, int N>
__device__ __forceinline__ void fwht_stage_wave32(float v[N], int lane) {
    const bool upper = (lane & Offset) != 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float p = fwht_shfl_xor<Offset>(v[i]);
        v[i] = upper ? (p - v[i]) : (v[i] + p);
    }
}

// In-place 128-point normalized FWHT across a 32-lane wave (4 elements per lane).
// Bit-identical to IEEE scalar FWHT when compiled without fast-math.
__device__ __forceinline__ void fwht128_wave32_inplace(float v[4], int lane, float norm = kFwhtNorm128) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
    fwht_stage_wave32<1, 4>(v, lane);
    fwht_stage_wave32<2, 4>(v, lane);
    fwht_stage_wave32<4, 4>(v, lane);
    fwht_stage_wave32<8, 4>(v, lane);
    fwht_stage_wave32<16, 4>(v, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= norm;
    }
}

// In-place 256-point normalized FWHT across a 32-lane wave (8 elements per lane).
__device__ __forceinline__ void fwht256_wave32_inplace(float v[8], int lane, float norm = kFwhtNorm256) {
    // 8-point intra-lane FWHT (stages 1, 2, 4)
    const float s0 = v[0] + v[1], s1 = v[0] - v[1];
    const float s2 = v[2] + v[3], s3 = v[2] - v[3];
    const float s4 = v[4] + v[5], s5 = v[4] - v[5];
    const float s6 = v[6] + v[7], s7 = v[6] - v[7];

    const float t0 = s0 + s2, t1 = s1 + s3, t2 = s0 - s2, t3 = s1 - s3;
    const float t4 = s4 + s6, t5 = s5 + s7, t6 = s4 - s6, t7 = s5 - s7;

    v[0] = t0 + t4;
    v[1] = t1 + t5;
    v[2] = t2 + t6;
    v[3] = t3 + t7;
    v[4] = t0 - t4;
    v[5] = t1 - t5;
    v[6] = t2 - t6;
    v[7] = t3 - t7;

    fwht_stage_wave32<1, 8>(v, lane);
    fwht_stage_wave32<2, 8>(v, lane);
    fwht_stage_wave32<4, 8>(v, lane);
    fwht_stage_wave32<8, 8>(v, lane);
    fwht_stage_wave32<16, 8>(v, lane);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] *= norm;
    }
}

// Shared block-level 128-point FWHT kernel body (supports any multiple-of-32 blockDim.x,
// e.g. 32 threads = 1 wave/block or 128 threads = 4 waves/block).
__device__ __forceinline__ void fwht128_block_impl(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const std::size_t off = static_cast<std::size_t>(blk) * 128u + static_cast<std::size_t>(lane) * 4u;
    const float4 f = *reinterpret_cast<const float4*>(x + off);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht128_wave32_inplace(v, lane);
    *reinterpret_cast<float4*>(y + off) = make_float4(v[0], v[1], v[2], v[3]);
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

// Host-testable scalar reference FWHT for any power-of-two length n (e.g., 128 or 256).
inline void fwht_host_inplace(float* data, std::size_t n, bool normalize = true) {
    if (data == nullptr || n < 2u || (n & (n - 1u)) != 0u) return;
    for (std::size_t len = 1u; len < n; len <<= 1u) {
        const std::size_t step = len << 1u;
        for (std::size_t i = 0u; i < n; i += step) {
            for (std::size_t j = 0u; j < len; ++j) {
                const float u = data[i + j];
                const float w = data[i + j + len];
                data[i + j] = u + w;
                data[i + j + len] = u - w;
            }
        }
    }
    if (normalize) {
        const float norm = (n == 128u) ? kFwhtNorm128
                         : (n == 256u) ? kFwhtNorm256
                                       : (1.0f / std::sqrt(static_cast<float>(n)));
        for (std::size_t i = 0u; i < n; ++i) {
            data[i] *= norm;
        }
    }
}

}  // namespace strata::kernels
