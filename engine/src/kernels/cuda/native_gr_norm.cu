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

#include <cuda_runtime.h>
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
    value += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x168, 0xF, 0xF, false));
    value += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x164, 0xF, 0xF, false));
    value += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x162, 0xF, 0xF, false));
    value += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(value), 0x161, 0xF, 0xF, false));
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
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS), (BS) <= 256 ? 4 : 1)
#else
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS))
#endif

__device__ __forceinline__ void norm_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // WGP-safe lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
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

    // Pinned block_reduce<SUM,BlockSize>: every warp repeats the final XOR
    // reduction. There is no warp-0-only broadcast or downward-shuffle tree.
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    norm_lds_barrier();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = norm_warp_sum(partial);

    const float mean = partial / n_cols;
    const float denom = mean + epsilon;
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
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

inline bool norm_vec4_enabled() {
    const char* v = std::getenv("STRATA_GR_NORM_VEC4");
    if (v == nullptr || v[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes")) return true;
    return std::atoi(v) != 0;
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
    constexpr int kVecCap = 4;  // up to 4 float4/thread = 4096 cols at BlockSize=256
    float4 vals[kVecCap];
    float partial = 0.0f;
    const bool cached = (n_cols4 <= BlockSize * kVecCap);
    if (cached) {
#pragma unroll
        for (int r = 0; r < kVecCap; ++r) {
            if (r * BlockSize >= n_cols4) break;
            const int col4 = tid + r * BlockSize;
            const float4 v = (col4 < n_cols4) ? input4[col4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            vals[r] = v;
            partial = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, partial))));
        }
    } else {
        for (int col4 = tid; col4 < n_cols4; col4 += BlockSize) {
            const float4 v = input4[col4];
            partial = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, partial))));
        }
    }
    __shared__ float sums[32];
    partial = norm_warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    norm_lds_barrier();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = norm_warp_sum(partial);

    const float mean = partial / float(n_cols4 * 4);
    const float denom = mean + epsilon;
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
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
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const dim3 grid{unsigned(n_rows), unsigned(chunk), 1u};
        const float* in_ptr = input + std::size_t(t0) * tok_stride;
        float* out_ptr = output + std::size_t(t0) * tok_stride;
        const bool use_vec4 = norm_vec4_enabled() && (n_cols & 3) == 0 &&
                              norm_aligned16(in_ptr) && norm_aligned16(gamma) && norm_aligned16(out_ptr);
        if (use_vec4)
            weighted_rms_norm_vec4<256><<<grid, 256, 0, cuda_stream>>>(
                reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
                reinterpret_cast<float4*>(out_ptr), n_cols >> 2, epsilon);
        else if (n_cols < 1024)
            weighted_rms_norm<256><<<grid, 256, 0, cuda_stream>>>(in_ptr, gamma, out_ptr, n_cols, epsilon);
        else
            weighted_rms_norm<1024><<<grid, 1024, 0, cuda_stream>>>(in_ptr, gamma, out_ptr, n_cols, epsilon);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("native GR RMSNorm launch: ") + cudaGetErrorString(error));
    }
}

} // namespace strata::kernels
