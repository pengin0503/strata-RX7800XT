// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh}. Scope: contiguous weighted F32 RMSNorm.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_gr_norm.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kNormWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kNormWarpFullMask = 0xffffffffu;
#endif

__device__ __forceinline__ float norm_warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    value += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(value), __float_as_int(value), 0x76543210u, 0xfedcba98u, false, false));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x168, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x164, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x162, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x161, 0xF, 0xF, true));
    return value;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(kNormWarpFullMask, value, offset, 32);
    }
    return value;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS), (BS) <= 32 ? 16 : ((BS) <= 256 ? 4 : 1))
#else
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS))
#endif

__device__ __forceinline__ void norm_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Pinned block_reduce<SUM, BlockSize>: every warp repeats the final XOR
// reduction. There is no warp-0-only broadcast or downward-shuffle tree.
template<int BlockSize>
__device__ __forceinline__ float norm_block_scale(float partial, int n_cols, float epsilon) {
    partial = norm_warp_sum(partial);
    if constexpr (BlockSize > 32) {
        constexpr int kWarps = BlockSize / 32;
        __shared__ __align__(16) float sums[kWarps];
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        if (lane == 0) sums[tid >> 5] = partial;
        norm_lds_barrier();
        partial = (lane < kWarps) ? sums[lane] : 0.0f;
        partial = norm_warp_sum(partial);
    }
    const float denom = partial / float(n_cols) + epsilon;
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
}

__device__ __forceinline__ float norm_block_max(float local_max, float* wave_max, int k_warps) {
    local_max = strata::core::wave32_reduce_max_f32(local_max);
    if (k_warps <= 1) return local_max;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (lane == 0) wave_max[tid >> 5] = local_max;
    norm_lds_barrier();
    const float p = (lane < k_warps) ? wave_max[lane] : 0.0f;
    return strata::core::wave32_reduce_max_f32(p);
}

__device__ __forceinline__ bool norm_needs_scaling(float total, int n_cols, float eps) {
    return isinf(total) || (eps < FLT_MIN && total < FLT_MIN * float(n_cols));
}

template<int BlockSize>
__global__ void STRATA_GR_NORM_LAUNCH_BOUNDS(BlockSize) weighted_rms_norm(const float* input,
                                   const float* __restrict__ gamma,
                                   float* output, int n_cols, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const std::size_t row_offset = row * n_cols;
    input += row_offset;
    gamma += std::size_t(blockIdx.x) * n_cols;
    output += row_offset;
    // Cache up to 4 elements/thread in registers (covers all n_cols <= 4096 with BlockSize=1024 and
    // all n_cols < 1024 with BlockSize=256) to halve global reads of `input` while remaining bit-exact.
    constexpr int kRegCap = 4;
    float vals[kRegCap];
    float partial = 0.0f;
    const bool cached = (n_cols <= BlockSize * kRegCap);
    if (cached) {
#pragma unroll
        for (int r = 0; r < kRegCap; ++r) {
            if (r * BlockSize >= n_cols) break;
            const int col = tid + r * BlockSize;
            const float value = (col < n_cols) ? input[col] : 0.0f;
            vals[r] = value;
            partial += value * value;
        }
    } else {
        for (int col = tid; col < n_cols; col += BlockSize) {
            const float value = input[col];
            partial += value * value;
        }
    }

    const float scale = norm_block_scale<BlockSize>(partial, n_cols, epsilon);
    if (cached) {
#pragma unroll
        for (int r = 0; r < kRegCap; ++r) {
            if (r * BlockSize >= n_cols) break;
            const int col = tid + r * BlockSize;
            if (col < n_cols) output[col] = scale * vals[r] * __ldg(gamma + col);
        }
    } else {
        for (int col = tid; col < n_cols; col += BlockSize) {
            output[col] = scale * input[col] * __ldg(gamma + col);
        }
    }
}

inline bool shelf_norm_rope_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const int state = strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE");
    return state != 0;  // Default ON on gfx1101 / AMD HIP; =0 opts out
#else
    return strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE") == 1;
#endif
}

inline bool norm_vec4_enabled() {
    const int state = strata::common::detail::env_flag_tristate("STRATA_GR_NORM_VEC4");
    if (state >= 0) return state == 1;
    return shelf_norm_rope_enabled();
}

inline bool norm_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

template<int BlockSize>
__global__ void STRATA_GR_NORM_LAUNCH_BOUNDS(BlockSize) weighted_rms_norm_vec4(const float4* input4,
                                        const float4* __restrict__ gamma4,
                                        float4* output4, int n_cols4, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const std::size_t row_offset4 = row * n_cols4;
    input4 += row_offset4;
    gamma4 += std::size_t(blockIdx.x) * n_cols4;
    output4 += row_offset4;
    constexpr int kVecCap = 4;  // up to 4 float4/thread = 4096 cols at BlockSize=256, 512 at BlockSize=32
    float4 vals[kVecCap];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    const bool cached = (n_cols4 <= BlockSize * kVecCap);
    if (cached) {
#pragma unroll
        for (int r = 0; r < kVecCap; ++r) {
            if (r * BlockSize >= n_cols4) break;
            const int col4 = tid + r * BlockSize;
            const float4 v = (col4 < n_cols4) ? input4[col4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            vals[r] = v;
            sum0 = fmaf(v.x, v.x, sum0);
            sum1 = fmaf(v.y, v.y, sum1);
            sum0 = fmaf(v.z, v.z, sum0);
            sum1 = fmaf(v.w, v.w, sum1);
        }
    } else {
        for (int col4 = tid; col4 < n_cols4; col4 += BlockSize) {
            const float4 v = input4[col4];
            sum0 = fmaf(v.x, v.x, sum0);
            sum1 = fmaf(v.y, v.y, sum1);
            sum0 = fmaf(v.z, v.z, sum0);
            sum1 = fmaf(v.w, v.w, sum1);
        }
    }

    const int n_cols = n_cols4 * 4;
    float total = norm_warp_sum(sum0 + sum1);
    constexpr int kWarps = BlockSize / 32;
    __shared__ __align__(16) float wave_scratch[kWarps > 1 ? kWarps : 1];
    if constexpr (kWarps > 1) {
        const int lane = tid & 31;
        if (lane == 0) wave_scratch[tid >> 5] = total;
        norm_lds_barrier();
        total = norm_warp_sum(lane < kWarps ? wave_scratch[lane] : 0.0f);
    }
    float scale;
    if (__builtin_expect(norm_needs_scaling(total, n_cols, epsilon), 0)) {
        float local_max = 0.0f;
        for (int col4 = tid; col4 < n_cols4; col4 += BlockSize) {
            const float4 v = input4[col4];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        const float peak = fmaxf(norm_block_max(local_max, wave_scratch, kWarps), sqrtf(epsilon));
        if (isfinite(peak) && peak > 0.0f) {
            float s0 = 0.0f, s1 = 0.0f;
            const float inv_p = 1.0f / peak;
            for (int col4 = tid; col4 < n_cols4; col4 += BlockSize) {
                const float4 v = input4[col4];
                const float x0 = v.x * inv_p, x1 = v.y * inv_p, x2 = v.z * inv_p, x3 = v.w * inv_p;
                s0 = fmaf(x0, x0, s0); s1 = fmaf(x1, x1, s1);
                s0 = fmaf(x2, x2, s0); s1 = fmaf(x3, x3, s1);
            }
            float st = norm_warp_sum(s0 + s1);
            if constexpr (kWarps > 1) {
                const int lane = tid & 31;
                if (lane == 0) wave_scratch[tid >> 5] = st;
                norm_lds_barrier();
                st = norm_warp_sum(lane < kWarps ? wave_scratch[lane] : 0.0f);
            }
            const float sdenom = st / float(n_cols) + (epsilon * inv_p) * inv_p;
            scale = (sdenom > 0.0f && isfinite(sdenom)) ? (rsqrtf(sdenom) * inv_p) : 0.0f;
        } else {
            scale = 0.0f;
        }
    } else {
        const float denom = total / float(n_cols) + epsilon;
        scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
    }
    if (cached) {
#pragma unroll
        for (int r = 0; r < kVecCap; ++r) {
            if (r * BlockSize >= n_cols4) break;
            const int col4 = tid + r * BlockSize;
            if (col4 < n_cols4) {
                const float4 v = vals[r];
                const float4 g = __ldg(gamma4 + col4);
                output4[col4] = make_float4(scale * v.x * g.x, scale * v.y * g.y,
                                            scale * v.z * g.z, scale * v.w * g.w);
            }
        }
    } else {
        for (int col4 = tid; col4 < n_cols4; col4 += BlockSize) {
            const float4 v = input4[col4];
            const float4 g = __ldg(gamma4 + col4);
            output4[col4] = make_float4(scale * v.x * g.x, scale * v.y * g.y,
                                        scale * v.z * g.z, scale * v.w * g.w);
        }
    }
}

void check_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignof(float) != 0)
        throw std::invalid_argument("native GR RMSNorm requires non-null four-byte aligned pointers");
}

} // namespace

void native_gr_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                 int n_cols, int n_rows, float epsilon, void* stream) {
    native_gr_rms_norm_weighted_multi(input, gamma, output, n_cols, n_rows, 1, epsilon, stream);
}

void native_gr_rms_norm_weighted_multi(const float* input, const float* gamma, float* output,
                                       int n_cols, int n_rows, int n_tok, float epsilon, void* stream) {
    if (n_cols <= 0 || n_rows <= 0 || n_tok <= 0 || !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native GR RMSNorm requires positive dimensions and finite nonnegative epsilon");
    check_pointer(input);
    check_pointer(gamma);
    check_pointer(output);
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const std::size_t tok_stride = std::size_t(n_rows) * std::size_t(n_cols);
    const bool vec4_req = norm_vec4_enabled() && (n_cols & 3) == 0 && norm_aligned16(gamma);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const dim3 grid{unsigned(n_rows), unsigned(chunk), 1u};
        const float* in_ptr = input + std::size_t(t0) * tok_stride;
        float* out_ptr = output + std::size_t(t0) * tok_stride;
        if (vec4_req && norm_aligned16(in_ptr) && norm_aligned16(out_ptr)) {
            const int n_cols4 = n_cols >> 2;
            // Shelf rmsnorm_block_size adaptive Wave32 dispatch: zero LDS/barrier for n_cols <= 128
            if (n_cols4 <= 32) {
                weighted_rms_norm_vec4<32><<<grid, 32, 0, cuda_stream>>>(
                    reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
                    reinterpret_cast<float4*>(out_ptr), n_cols4, epsilon);
            } else if (n_cols4 <= 64) {
                weighted_rms_norm_vec4<64><<<grid, 64, 0, cuda_stream>>>(
                    reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
                    reinterpret_cast<float4*>(out_ptr), n_cols4, epsilon);
            } else if (n_cols4 <= 128) {
                weighted_rms_norm_vec4<128><<<grid, 128, 0, cuda_stream>>>(
                    reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
                    reinterpret_cast<float4*>(out_ptr), n_cols4, epsilon);
            } else {
                weighted_rms_norm_vec4<256><<<grid, 256, 0, cuda_stream>>>(
                    reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
                    reinterpret_cast<float4*>(out_ptr), n_cols4, epsilon);
            }
        } else if (n_cols < 1024)
            weighted_rms_norm<256><<<grid, 256, 0, cuda_stream>>>(in_ptr, gamma, out_ptr, n_cols, epsilon);
        else
            weighted_rms_norm<1024><<<grid, 1024, 0, cuda_stream>>>(in_ptr, gamma, out_ptr, n_cols, epsilon);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("native GR RMSNorm launch: ") + cudaGetErrorString(error));
    }
}

} // namespace strata::kernels
