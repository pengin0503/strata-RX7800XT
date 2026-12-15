// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh}. Scope: contiguous weighted F32 RMSNorm.
// Wave 2 Lane 4: gfx1101 Wave32 1-read/1-write float4 RMSNorm + fused rms_norm -> block_q8_1.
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
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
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

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_gr_norm RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#define STRATA_GR_NORM_DPP_WAVE32 1
#else
#define STRATA_GR_NORM_DPP_WAVE32 0
#endif

__device__ __forceinline__ float norm_warp_sum(float value) {
#if STRATA_GR_NORM_DPP_WAVE32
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

template <int O>
__device__ __forceinline__ float norm_wave32_xor_zero(float value) {
#if STRATA_GR_NORM_DPP_WAVE32
    static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x160 | O, 0xF, 0xF, true));
#else
    return __shfl_xor_sync(kNormWarpFullMask, value, O, 32);
#endif
}

__device__ __forceinline__ float norm_wave32_max_sub8(float value) {
    value = fmaxf(value, norm_wave32_xor_zero<4>(value));
    value = fmaxf(value, norm_wave32_xor_zero<2>(value));
    value = fmaxf(value, norm_wave32_xor_zero<1>(value));
    return value;
}

__device__ __forceinline__ float norm_wave32_sum_sub8(float value) {
    value += norm_wave32_xor_zero<4>(value);
    value += norm_wave32_xor_zero<2>(value);
    value += norm_wave32_xor_zero<1>(value);
    return value;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__gfx1101__)
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS), (BS) <= 256 ? 4 : 1)
#else
#define STRATA_GR_NORM_LAUNCH_BOUNDS(BS) __launch_bounds__((BS))
#endif

__device__ __forceinline__ void norm_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

struct alignas(4) NormBlockQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(NormBlockQ81) == 36, "NormBlockQ81 must match 36-byte block_q8_1 layout");

inline int norm_strtol_env(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline bool norm_is_gfx1101(int dev) {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int8_t> per_dev[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) dev;
    return false;
#endif
}

// STRATA_GFX11_ACT_SUPERFUSE: default ON on gfx1101 via lock-free std::atomic + std::strtol parser.
inline bool norm_act_superfuse_enabled() {
    static std::atomic<int> env_cache{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const int tri = strata::common::detail::env_flag_tristate("STRATA_GFX11_ACT_SUPERFUSE");
        if (tri >= 0) {
            env = tri;
        } else {
            const char* raw = std::getenv("STRATA_GFX11_ACT_SUPERFUSE");
            env = (raw != nullptr && raw[0] != '\0')
                      ? (norm_strtol_env("STRATA_GFX11_ACT_SUPERFUSE", 1) != 0 ? 1 : 0)
                      : -1;
        }
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return norm_is_gfx1101(dev);
}

inline bool norm_vec4_enabled() {
    const int state = strata::common::detail::env_flag_tristate("STRATA_GR_NORM_VEC4");
    if (state >= 0) return state == 1;
    const char* raw = std::getenv("STRATA_GR_NORM_VEC4");
    if (raw != nullptr && raw[0] != '\0') {
        return norm_strtol_env("STRATA_GR_NORM_VEC4", 0) != 0;
    }
    return norm_act_superfuse_enabled();
}

inline bool norm_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

inline bool norm_aligned4(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u;
}

// Pinned block_reduce<SUM, BlockSize>: every warp repeats the final XOR
// reduction. There is no warp-0-only broadcast or downward-shuffle tree.
template<int BlockSize>
__device__ __forceinline__ float norm_block_scale(float partial, int n_cols, float epsilon) {
    __shared__ __align__(16) float sums[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    partial = norm_warp_sum(partial);
    if (lane == 0) sums[tid >> 5] = partial;
    norm_lds_barrier();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = norm_warp_sum(partial);
    const float denom = partial / float(n_cols) + epsilon;
    return (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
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

    const float scale = norm_block_scale<BlockSize>(partial, n_cols4 * 4, epsilon);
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

// Wave 2 Lane 4: 1-read/1-write fused weighted RMSNorm -> block_q8_1 (36-byte {half2 ds; int8_t qs[32]}).
// Requires n_cols % 32 == 0 (n_cols4 % 8 == 0) so each 8-lane sub-group within a Wave32 owns 1 full
// 32-element block_q8_1 with zero LDS staging. When output4 == nullptr, skips FP32 output write entirely.
template<int BlockSize>
__global__ void STRATA_GR_NORM_LAUNCH_BOUNDS(BlockSize) weighted_rms_norm_q8_1_superfuse_kernel(
    const float4* __restrict__ input4, const float4* __restrict__ gamma4,
    float4* __restrict__ output4, NormBlockQ81* __restrict__ q8_1_out, int n_cols4, float epsilon) {
    static_assert(BlockSize % 32 == 0, "BlockSize must be a multiple of Wave32");
    const int tid = threadIdx.x;
    const int sub = tid & 7;
    const std::size_t row = std::size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const std::size_t row_offset4 = row * n_cols4;
    const std::size_t row_q8_blocks = row * std::size_t(n_cols4 >> 3);
    input4 += row_offset4;
    gamma4 += std::size_t(blockIdx.x) * n_cols4;
    if (output4 != nullptr) output4 += row_offset4;
    q8_1_out += row_q8_blocks;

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

    const float scale = norm_block_scale<BlockSize>(partial, n_cols4 * 4, epsilon);
    auto emit_q8_1 = [&](int col4, float4 v) {
        const bool active = col4 < n_cols4;
        float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (active) {
            const float4 g = __ldg(gamma4 + col4);
            y = make_float4(scale * v.x * g.x, scale * v.y * g.y,
                            scale * v.z * g.z, scale * v.w * g.w);
            if (output4 != nullptr) output4[col4] = y;
        }
        const float lmax = fmaxf(fmaxf(0.0f, fabsf(y.x)), fmaxf(fabsf(y.y), fmaxf(fabsf(y.z), fabsf(y.w))));
        const float lsum = (y.x + y.y) + (y.z + y.w);
        const float amax = norm_wave32_max_sub8(lmax);
        const float sum = norm_wave32_sum_sub8(lsum);
        if (!active) return;
        NormBlockQ81* blk = q8_1_out + (col4 >> 3);
        const float d = q8_1_finite(amax / 127.0f);
        if (sub == 0) blk->ds = q8_1_ds(d, sum);
        const uint32_t packed =
            (uint32_t) (uint8_t) q8_1_quant(y.x, d, amax) |
            ((uint32_t) (uint8_t) q8_1_quant(y.y, d, amax) << 8) |
            ((uint32_t) (uint8_t) q8_1_quant(y.z, d, amax) << 16) |
            ((uint32_t) (uint8_t) q8_1_quant(y.w, d, amax) << 24);
        __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
    };

    if (cached) {
#pragma unroll
        for (int r = 0; r < kVecCap; ++r) {
            if (r * BlockSize >= n_cols4) break;
            emit_q8_1(tid + r * BlockSize, vals[r]);
        }
    } else {
        for (int base = 0; base < n_cols4; base += BlockSize) {
            const int col4 = base + tid;
            const float4 v = (col4 < n_cols4) ? input4[col4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            emit_q8_1(col4, v);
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
        if (vec4_req && norm_aligned16(in_ptr) && norm_aligned16(out_ptr))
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

void native_gr_rms_norm_q8_1_superfuse(const float* input, const float* gamma, float* output,
                                       uint8_t* q8_1_blocks, int n_cols, int n_rows, int n_tok,
                                       float epsilon, void* stream) {
    if (n_cols <= 0 || (n_cols & 31) != 0 || n_rows <= 0 || n_tok <= 0 ||
        !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native GR RMSNorm Q8_1 superfuse requires n_cols multiple of 32 and positive dims");
    check_pointer(input);
    check_pointer(gamma);
    if (output != nullptr) check_pointer(output);
    if (q8_1_blocks == nullptr || !norm_aligned4(q8_1_blocks) || !norm_aligned16(input) ||
        !norm_aligned16(gamma) || (output != nullptr && !norm_aligned16(output)))
        throw std::invalid_argument("native GR RMSNorm Q8_1 superfuse requires 16B-aligned float buffers and 4B-aligned q8_1");
    const auto cuda_stream = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const std::size_t tok_stride = std::size_t(n_rows) * std::size_t(n_cols);
    const std::size_t tok_q8_blocks = std::size_t(n_rows) * std::size_t(n_cols >> 5);
    auto* q8_ptr = reinterpret_cast<NormBlockQ81*>(q8_1_blocks);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const dim3 grid{unsigned(n_rows), unsigned(chunk), 1u};
        const float* in_ptr = input + std::size_t(t0) * tok_stride;
        float* out_ptr = (output != nullptr) ? (output + std::size_t(t0) * tok_stride) : nullptr;
        NormBlockQ81* q8_tok = q8_ptr + std::size_t(t0) * tok_q8_blocks;
        weighted_rms_norm_q8_1_superfuse_kernel<256><<<grid, 256, 0, cuda_stream>>>(
            reinterpret_cast<const float4*>(in_ptr), reinterpret_cast<const float4*>(gamma),
            reinterpret_cast<float4*>(out_ptr), q8_tok, n_cols >> 2, epsilon);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("native GR RMSNorm Q8_1 superfuse launch: ") + cudaGetErrorString(error));
    }
}

} // namespace strata::kernels
