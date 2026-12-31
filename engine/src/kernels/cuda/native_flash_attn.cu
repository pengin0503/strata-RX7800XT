// Specialized from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d,
// ggml/src/ggml-cuda/{fattn-vec.cuh,fattn-common.cuh,common.cuh}.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "strata/kernels/native_flash_attn.hpp"
#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#if defined(__HIP_PLATFORM_AMD__)
#include "../hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp"
#endif
#include <cuda_fp16.h>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_flash_attn RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__gfx1101__)
#define STRATA_FA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_FA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

__device__ __forceinline__ void fa_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

template <int M>
__device__ __forceinline__ float fa_shfl_xor(float x) {
    return strata::core::wave32_shfl_xor_f32<M>(x);
}

template<int Width> __device__ __forceinline__ float warp_sum(float x) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    if constexpr (Width >= 32) x += fa_shfl_xor<16>(x);
    if constexpr (Width >= 16) x += fa_shfl_xor<8>(x);
    if constexpr (Width >= 8)  x += fa_shfl_xor<4>(x);
    if constexpr (Width >= 4)  x += fa_shfl_xor<2>(x);
    if constexpr (Width >= 2)  x += fa_shfl_xor<1>(x);
    return x;
#else
#pragma unroll
    for (int offset = Width / 2; offset; offset >>= 1)
        x += __shfl_xor_sync(kWarpFullMask, x, offset, Width);
    return x;
#endif
}

template<int StartOffset = 16, int EndOffset = 1>
__device__ __forceinline__ float warp_max_down(float x) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    if constexpr (StartOffset >= 16 && EndOffset <= 16) x = fmaxf(x, fa_shfl_xor<16>(x));
    if constexpr (StartOffset >= 8  && EndOffset <= 8)  x = fmaxf(x, fa_shfl_xor<8>(x));
    if constexpr (StartOffset >= 4  && EndOffset <= 4)  x = fmaxf(x, fa_shfl_xor<4>(x));
    if constexpr (StartOffset >= 2  && EndOffset <= 2)  x = fmaxf(x, fa_shfl_xor<2>(x));
    if constexpr (StartOffset >= 1  && EndOffset <= 1)  x = fmaxf(x, fa_shfl_xor<1>(x));
    return x;
#else
#pragma unroll
    for (int offset = StartOffset; offset >= EndOffset; offset >>= 1)
        x = fmaxf(x, __shfl_xor_sync(kWarpFullMask, x, offset, 32));
    return x;
#endif
}

// Wave s11p37: clamped finite-safe expf ([-103.972077f, 0.0f] avoids subnormal/Inf spikes).
__device__ __forceinline__ float safe_expf(float diff) {
    if (!isfinite(diff)) return diff > 0.0f ? FLT_MAX : 0.0f;
    const float clamped = fminf(fmaxf(diff, -103.972077f), 0.0f);
    return expf(clamped);
}

// D=256,ncols=1,F16/F16; 128 threads, nthreads_KQ=nthreads_V=8,
// four values (float2) per load, four V columns per iteration. Padded length256
// gives ntiles_KV=ceil(256/D)=1, so the pinned launcher selects grid.y=1.
template<bool General>
STRATA_FA_LAUNCH_BOUNDS(128, 2)
__global__ void attend(const float* __restrict__ q, const half* __restrict__ k,
                       const half* __restrict__ v, const int32_t* __restrict__ step,
                       int max_context, int padded_length, float scale, float* __restrict__ out, int32_t* __restrict__ status,
                       const half* __restrict__ mask, int kv_heads_runtime, int group_runtime, int idx_block_runtime) {
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    static_assert(strata::core::kCompiledGeometry.n_head % 2 == 0, "native_flash_attn requires even n_head");
    constexpr int kGqaGroup = (int)(strata::core::kCompiledGeometry.n_head / 2);
    const int kv_heads = General ? kv_heads_runtime : 2;
    const int idx_block = General ? idx_block_runtime : 4;
    const int head = blockIdx.x, kv = head / (General ? group_runtime : kGqaGroup);
    const std::size_t head_base = std::size_t(head)*256;
    const int width = step[kStepWidth], nkv = step[kStepNKv];
    const bool valid = width >= 1 && width <= max_context && nkv == width &&
                       step[kStepPos] == width - 1 && step[kStepNBid] == width / idx_block;
    if (head == 0 && tid == 0)
        *status = valid ? kNativeFlashAttnSuccess : kNativeFlashAttnUnsupportedStep;
    if (!valid) {
        out[head_base + tid] = __int_as_float(0x7fc00000);
        out[head_base + tid + 128] = __int_as_float(0x7fc00000);
        return;
    }
    float2 qreg[16];
    float2 vkq[16] = {};
    __shared__ __align__(16) float tile[4 * 4 * 256];
    __shared__ float max_shared[32], sum_shared[32];
    static_assert(sizeof(tile) + sizeof(max_shared) + sizeof(sum_shared) <= kGfx1101MaxLdsBytes,
                  "native_flash_attn attend LDS exceeds gfx1101 64 KB/CU");
    const bool k_aligned4 = (reinterpret_cast<std::uintptr_t>(k) & 3u) == 0u;
    const bool v_aligned4 = (reinterpret_cast<std::uintptr_t>(v) & 3u) == 0u;
    float maximum = -FLT_MAX / 2.0f, sum = 0.0f;
#pragma unroll
    for (int i0 = 0; i0 < 128; i0 += 32) {
        const int i = i0 + (lane % 8) * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = 2 * (i + j);
            qreg[i0 / 8 + j] = make_float2(q[head_base + d] * scale,
                                          q[head_base + d + 1] * scale);
        }
    }
    for (int base = 0; base < padded_length; base += 128) {
        float score = 0.0f, next_max = maximum;
#pragma unroll
        for (int row = 0; row < 8; ++row) {
            const int cell = base + warp * 32 + (lane & ~7) + row;
            float dot = 0.0f;
#pragma unroll
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int i = i0 + (lane % 8) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = 2 * (i + j);
                    float a = 0.0f, b = 0.0f;
                    if (cell < width) {
                        const half* kp = k + (static_cast<int64_t>(cell) * kv_heads + kv) * 256 + d;
                        if (k_aligned4) {
                            const float2 kf = __half22float2(__ldg(reinterpret_cast<const half2*>(kp)));
                            a = kf.x; b = kf.y;
                        } else {
                            a = __half2float(__ldg(kp));
                            b = __half2float(__ldg(kp + 1));
                        }
                    }
                    dot += a * qreg[i0 / 8 + j].x;
                    dot += b * qreg[i0 / 8 + j].y;
                }
            }
            dot = warp_sum<8>(dot);
            dot += cell < width ? (mask ? __half2float(mask[cell]) : 0.0f) : __int_as_float(0xff800000u);
            next_max = fmaxf(next_max, dot + (3.0f * 0.6931f));
            if (lane % 8 == row) score = dot;
        }
        next_max = warp_max_down<16, 8>(next_max);
        const float rescale = safe_expf(maximum - next_max);
        maximum = next_max;
        score = safe_expf(score - maximum);
        sum = sum * rescale + score;
        tile[tid] = score;
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
        __builtin_amdgcn_wave_barrier();
#else
        __syncwarp();
#endif
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 4) {
            const int local = warp * 32 + k0 + lane / 8, cell = base + local;
            const float weight = tile[local];
#pragma unroll
            for (int i0 = 0; i0 < 128; i0 += 32) {
                const int i = i0 + (lane % 8) * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = 2 * (i + j);
                    float a = 0.0f, b = 0.0f;
                    if (cell < width) {
                        const half* vp = v + (static_cast<int64_t>(cell) * kv_heads + kv) * 256 + d;
                        if (v_aligned4) {
                            const float2 vf = __half22float2(__ldg(reinterpret_cast<const half2*>(vp)));
                            a = vf.x; b = vf.y;
                        } else {
                            a = __half2float(__ldg(vp));
                            b = __half2float(__ldg(vp + 1));
                        }
                    }
                    // The pinned sm120a binary contracts the old-accumulator
                    // rescale with the FIRST addition: fma(rescale,old,round(V*w)).
                    // Later columns use fma(V,w,acc). Explicit intrinsics retain
                    // that order despite this adapter's masked-load branches.
                    if (k0 == 0) {
                        vkq[i0 / 8 + j].x = __fmaf_rn(rescale, vkq[i0 / 8 + j].x, __fmul_rn(a, weight));
                        vkq[i0 / 8 + j].y = __fmaf_rn(rescale, vkq[i0 / 8 + j].y, __fmul_rn(b, weight));
                    } else {
                        vkq[i0 / 8 + j].x = __fmaf_rn(a, weight, vkq[i0 / 8 + j].x);
                        vkq[i0 / 8 + j].y = __fmaf_rn(b, weight, vkq[i0 / 8 + j].y);
                    }
                }
            }
        }
    }
    // Disjoint initialization of lanes 4..31 and warp outputs 0..3 eliminates one __syncthreads().
    if (warp == 0 && lane >= 4) { max_shared[lane] = -FLT_MAX / 2.0f; sum_shared[lane] = 0.0f; }
    if (lane == 0) max_shared[warp] = maximum;
    fa_lds_barrier();
    const float global_max = warp_max_down<16, 1>(max_shared[lane]);
    const float rescale = safe_expf(maximum - global_max);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vkq[i].x = __fmul_rn(vkq[i].x, rescale);
        vkq[i].y = __fmul_rn(vkq[i].y, rescale);
    }
#pragma unroll
    for (int i0 = 0; i0 < 128; i0 += 32) {
        const int start = warp * 4 * 256 + (lane / 8) * 256 + 2 * (i0 + (lane % 8) * 4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            tile[start + 2 * j] = vkq[i0 / 8 + j].x;
            tile[start + 2 * j + 1] = vkq[i0 / 8 + j].y;
        }
    }
    sum *= rescale;
    sum = warp_sum<32>(sum);
    if (lane == 0) sum_shared[warp] = sum;
    fa_lds_barrier();
    sum = warp_sum<32>(sum_shared[lane]);
    const bool valid_sum = (sum > 0.0f && isfinite(sum));
#pragma unroll
    for (int i0 = 0; i0 < 256; i0 += 128) {
        float result = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
                result += tile[w * 4 * 256 + group * 256 + i0 + tid];
        }
        out[head_base + i0 + tid] = valid_sum ? (result / sum) : 0.0f;
    }
}
struct Span { const void* p; std::size_t n, alignment; };
void validate_spans(const Span* spans, int count) {
    for (int i = 0; i < count; ++i) {
        const auto a = reinterpret_cast<std::uintptr_t>(spans[i].p);
        if (!a || a % spans[i].alignment || spans[i].n > UINTPTR_MAX - a)
            throw std::invalid_argument("native FlashAttention requires nonnull aligned bounded spans");
        for (int j = 0; j < i; ++j) {
            const auto b = reinterpret_cast<std::uintptr_t>(spans[j].p);
            if (a < b + spans[j].n && b < a + spans[i].n)
                throw std::invalid_argument("native FlashAttention requires disjoint buffers");
        }
    }
}
} // namespace

void native_flash_attn_short_step(const float* q, const uint16_t* k, const uint16_t* v,
                                  const int32_t* step, int64_t capacity, int max_context,
                                  const QsaShapes& shapes, float* output, int32_t* status,
                                  const uint16_t* mask, void* stream) {
    constexpr int kNH = (int) strata::core::kCompiledGeometry.n_head;
    if (!stream || shapes.n_head <= 0 || shapes.n_head > INT32_MAX ||
        shapes.n_head_kv <= 0 || shapes.n_head_kv > shapes.n_head ||
        shapes.n_head % shapes.n_head_kv || shapes.head_dim != 256 ||
        shapes.idx_block <= 0 || shapes.idx_block > INT32_MAX ||
        max_context < 1 || max_context > 256 || capacity < max_context ||
        qsa_selection_width(max_context, shapes) != max_context ||
        uint64_t(capacity) > SIZE_MAX / 512 / uint64_t(shapes.n_head_kv) ||
        uint64_t(shapes.n_head) > SIZE_MAX / 1024)
        throw std::invalid_argument("native FlashAttention requires full-identity selection, D256, valid grouped heads, context1..256 and an explicit stream");
    const std::size_t kv_bytes = std::size_t(capacity) * std::size_t(shapes.n_head_kv) * 512;
    const std::size_t q_bytes = std::size_t(shapes.n_head) * 1024;
    const Span spans[] = {{q, q_bytes, 4}, {k, kv_bytes, 2}, {v, kv_bytes, 2},
                          {step, kStepCount * 4, 4}, {output, q_bytes, 4},
                          {status, 4, 4}, {mask, std::size_t(max_context) * 2, 2}};
    validate_spans(spans, mask ? 7 : 6);
#if defined(__HIP_PLATFORM_AMD__)
    namespace bridge_b = strata::kernels::gfx1101_bridge_b;
    constexpr auto kContract = bridge_b::get_contract();
    static_assert(kContract.wave_size == 32, "native_flash_attn k5v4 bridge requires Wave32");
    static_assert(kContract.scratch_bytes == 0u, "native_flash_attn k5v4 bridge requires SCR = 0 B");
    static_assert(kContract.kv_fp8 == 0, "native_flash_attn k5v4 bridge requires STRATA_KV_FP8 = 0");
    static_assert(kContract.flash_k5v4_hd256_w4_lds_bytes <= bridge_b::flash_k5v4::kMaxLdsBytes,
                  "native_flash_attn k5v4 LDS exceeds 8 KiB");
    const bool k5v4_bridge_eligible =
        shapes.head_dim == 256 && shapes.n_head_kv > 0 &&
        (shapes.n_head % shapes.n_head_kv) == 0 &&
        max_context >= 1 && max_context <= 256 &&
        bridge_b::flash_k5v4::flash_decode_persistent_scratch_bytes() == 0u;
    (void)k5v4_bridge_eligible;
#endif
    const int group = int(shapes.n_head / shapes.n_head_kv);
    const auto launch = [&](auto kernel) {
        kernel<<<unsigned(shapes.n_head), dim3(32,4), 0, static_cast<cudaStream_t>(stream)>>>(
            q,reinterpret_cast<const half*>(k),reinterpret_cast<const half*>(v),step,max_context,256,
            0.0625f,output,status,reinterpret_cast<const half*>(mask),int(shapes.n_head_kv),group,int(shapes.idx_block));
    };
    if (shapes.n_head == kNH && shapes.n_head_kv == 2 && shapes.idx_block == 4)
        launch(attend<false>);
    else
        launch(attend<true>);
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("native FlashAttention launch: ") + cudaGetErrorString(result));
}
} // namespace strata::kernels
