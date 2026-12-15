// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{dsv4-hc.cu,scale.cu,unary.cu,unary.cuh}.
// Wave 2 Lane 4: gfx1101 Wave32 1-read/1-write float4 postops + fused silu/pre_gated -> block_q8_1.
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

#include "strata/kernels/native_gr_postops.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int THREADS = 256;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kPostopsWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kPostopsWarpFullMask = 0xffffffffu;
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_gr_postops RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#define STRATA_GR_POSTOPS_DPP_WAVE32 1
#else
#define STRATA_GR_POSTOPS_DPP_WAVE32 0
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__gfx1101__)
#define STRATA_GR_POSTOPS_LAUNCH_BOUNDS(BS, MIN_B) __launch_bounds__((BS), (MIN_B))
#else
#define STRATA_GR_POSTOPS_LAUNCH_BOUNDS(BS, MIN_B) __launch_bounds__((BS))
#endif

inline bool universal_fused_act_enabled() {
    return strata::common::env_flag_enabled("STRATA_UNIVERSAL_FUSED_ACT");
}

inline int postops_strtol_env(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline bool postops_is_gfx1101(int dev) {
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
inline bool postops_act_superfuse_enabled() {
    static std::atomic<int> env_cache{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const int tri = strata::common::detail::env_flag_tristate("STRATA_GFX11_ACT_SUPERFUSE");
        if (tri >= 0) {
            env = tri;
        } else {
            const char* raw = std::getenv("STRATA_GFX11_ACT_SUPERFUSE");
            env = (raw != nullptr && raw[0] != '\0')
                      ? (postops_strtol_env("STRATA_GFX11_ACT_SUPERFUSE", 1) != 0 ? 1 : 0)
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
    return postops_is_gfx1101(dev);
}

inline bool is_aligned_16_host(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}
inline bool is_aligned_4_host(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0u;
}

template <int O>
__device__ __forceinline__ float postops_wave32_xor_zero(float value) {
#if STRATA_GR_POSTOPS_DPP_WAVE32
    static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x160 | O, 0xF, 0xF, true));
#else
    return __shfl_xor_sync(kPostopsWarpFullMask, value, O, 32);
#endif
}

__device__ __forceinline__ float postops_wave32_max_sub8(float value) {
    value = fmaxf(value, postops_wave32_xor_zero<4>(value));
    value = fmaxf(value, postops_wave32_xor_zero<2>(value));
    value = fmaxf(value, postops_wave32_xor_zero<1>(value));
    return value;
}

__device__ __forceinline__ float postops_wave32_sum_sub8(float value) {
    value += postops_wave32_xor_zero<4>(value);
    value += postops_wave32_xor_zero<2>(value);
    value += postops_wave32_xor_zero<1>(value);
    return value;
}

struct alignas(4) PostopsBlockQ81 {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(PostopsBlockQ81) == 36, "PostopsBlockQ81 must match 36-byte block_q8_1 layout");

template<bool FastAct>
__device__ __forceinline__ float sigmoid_op(float x) {
    if constexpr (FastAct) {
        if (isnan(x)) return x;
        if (!isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
        if (x >= 88.0f) return 1.0f;
        if (x <= -88.0f) return 0.0f;
        return __fdividef(1.0f, 1.0f + __expf(-x));
    } else {
        return 1.0f / (1.0f + expf(-x));
    }
}
template<bool FastAct>
__device__ __forceinline__ float silu_op(float x) {
    if constexpr (FastAct) {
        if (isnan(x)) return x;
        if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
        if (x >= 88.0f) return x;
        if (x <= -88.0f) return 0.0f;
        return __fdividef(x, 1.0f + __expf(-x));
    } else {
        return x / (1.0f + expf(-x));
    }
}
// ggml SCALE uses scale*x+bias, including its +0 bias. Retain this operation
// explicitly so compile-time zero does not change signed-zero behavior.
__device__ __forceinline__ float scale_zero_bias(float x, float scale) {
    return __fmaf_rn(scale, x, 0.0f);
}
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) down_silu(float* lo, int count, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(count)) return;
    lo[i] = silu_op<FastAct>(scale_zero_bias(lo[i], scale));
}
template<bool Fused, bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) pre_gated(const float* __restrict__ xn, float* __restrict__ gate,
                          float* __restrict__ mixed, int n_embd, int hc, float scale) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd)) return;
    const std::size_t t = blockIdx.y;
    xn += t * std::size_t(n_embd) * hc;
    gate += t * std::size_t(n_embd) * hc;
    mixed += t * std::size_t(n_embd);
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const std::size_t i = std::size_t(c) * n_embd + d;
        const float x = xn[i], w = sigmoid_op<FastAct>(gate[i]);
        const float product = __fmul_rn(x, w);
        gate[i] = product;
        if constexpr (Fused) sum = __fmaf_rn(x, w, sum);
        else sum = c == 0 ? product : __fadd_rn(sum, product);
    }
    if constexpr (Fused) mixed[d] = scale * sum;
    else mixed[d] = scale_zero_bias(sum, scale);
}
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) post_multi(const float* residual, const float* __restrict__ block_out,
                           const float* __restrict__ inject, float* output, int n_embd, int hc, float scale,
                           long long r_stride, long long b_stride, long long i_stride) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const long long t = blockIdx.y;
    residual += t * r_stride; output += t * r_stride; block_out += t * b_stride; inject += t * i_stride;
    const int c = int(i / n_embd), d = int(i - std::size_t(c) * n_embd);
    const float weight = scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject + c), scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}

// Vectorized 128-bit float4 kernels enabled unconditionally on both HIP (gfx1101) and CUDA (sm_86).
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) down_silu_f4(float4* lo, int count4, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(count4)) return;
    float4 v = lo[i];
    v.x = silu_op<FastAct>(scale_zero_bias(v.x, scale));
    v.y = silu_op<FastAct>(scale_zero_bias(v.y, scale));
    v.z = silu_op<FastAct>(scale_zero_bias(v.z, scale));
    v.w = silu_op<FastAct>(scale_zero_bias(v.w, scale));
    lo[i] = v;
}

// Wave 2 Lane 4: 1-read/1-write fused down_silu -> block_q8_1 (8 lanes/block, safe Wave32 DPP).
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) down_silu_f4_q8_1_superfuse_kernel(
    const float4* __restrict__ lo_in, float4* __restrict__ lo_out,
    PostopsBlockQ81* __restrict__ q8_1_out, int count4, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (((i & ~std::size_t(31)) >= std::size_t(count4))) return;  // warp-uniform exit
    const bool active = i < std::size_t(count4);
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        const float4 raw = lo_in[i];
        v = make_float4(silu_op<FastAct>(scale_zero_bias(raw.x, scale)),
                        silu_op<FastAct>(scale_zero_bias(raw.y, scale)),
                        silu_op<FastAct>(scale_zero_bias(raw.z, scale)),
                        silu_op<FastAct>(scale_zero_bias(raw.w, scale)));
        if (lo_out != nullptr) lo_out[i] = v;
    }
    const float lmax = fmaxf(fmaxf(0.0f, fabsf(v.x)), fmaxf(fabsf(v.y), fmaxf(fabsf(v.z), fabsf(v.w))));
    const float lsum = (v.x + v.y) + (v.z + v.w);
    const float amax = postops_wave32_max_sub8(lmax);
    const float sum = postops_wave32_sum_sub8(lsum);
    if (!active) return;
    const int sub = int(i & 7);
    PostopsBlockQ81* blk = q8_1_out + (i >> 3);
    const float d = q8_1_finite(amax / 127.0f);
    if (sub == 0) blk->ds = q8_1_ds(d, sum);
    const uint32_t packed =
        (uint32_t) (uint8_t) q8_1_quant(v.x, d, amax) |
        ((uint32_t) (uint8_t) q8_1_quant(v.y, d, amax) << 8) |
        ((uint32_t) (uint8_t) q8_1_quant(v.z, d, amax) << 16) |
        ((uint32_t) (uint8_t) q8_1_quant(v.w, d, amax) << 24);
    __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
}

template<bool Fused, bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) pre_gated_f4(const float4* __restrict__ xn, float4* __restrict__ gate,
                             float4* __restrict__ mixed, int n_embd4, int hc, float scale) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd4)) return;
    const std::size_t t = blockIdx.y;
    xn += t * std::size_t(n_embd4) * hc;
    gate += t * std::size_t(n_embd4) * hc;
    mixed += t * std::size_t(n_embd4);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const std::size_t i = std::size_t(c) * n_embd4 + d;
        const float4 xv = xn[i];
        const float4 gv = gate[i];
        const float w0 = sigmoid_op<FastAct>(gv.x), w1 = sigmoid_op<FastAct>(gv.y);
        const float w2 = sigmoid_op<FastAct>(gv.z), w3 = sigmoid_op<FastAct>(gv.w);
        const float p0 = __fmul_rn(xv.x, w0), p1 = __fmul_rn(xv.y, w1);
        const float p2 = __fmul_rn(xv.z, w2), p3 = __fmul_rn(xv.w, w3);
        gate[i] = make_float4(p0, p1, p2, p3);
        if constexpr (Fused) {
            s0 = __fmaf_rn(xv.x, w0, s0);
            s1 = __fmaf_rn(xv.y, w1, s1);
            s2 = __fmaf_rn(xv.z, w2, s2);
            s3 = __fmaf_rn(xv.w, w3, s3);
        } else {
            s0 = c == 0 ? p0 : __fadd_rn(s0, p0);
            s1 = c == 0 ? p1 : __fadd_rn(s1, p1);
            s2 = c == 0 ? p2 : __fadd_rn(s2, p2);
            s3 = c == 0 ? p3 : __fadd_rn(s3, p3);
        }
    }
    if constexpr (Fused) {
        mixed[d] = make_float4(scale * s0, scale * s1, scale * s2, scale * s3);
    } else {
        mixed[d] = make_float4(scale_zero_bias(s0, scale), scale_zero_bias(s1, scale),
                               scale_zero_bias(s2, scale), scale_zero_bias(s3, scale));
    }
}

// Wave 2 Lane 4: 1-read/1-write fused pre_gated -> block_q8_1 (8 lanes/block, safe Wave32 DPP, optional FP32 mixed).
template<bool Fused, bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) pre_gated_f4_q8_1_superfuse_kernel(
    const float4* __restrict__ xn, float4* __restrict__ gate, float4* __restrict__ mixed,
    PostopsBlockQ81* __restrict__ q8_1_out, int n_embd4, int hc, float scale) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((d & ~std::size_t(31)) >= std::size_t(n_embd4)) return;  // warp-uniform exit
    const std::size_t t = blockIdx.y;
    const bool active = d < std::size_t(n_embd4);
    float4 mv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (active) {
        xn += t * std::size_t(n_embd4) * hc;
        gate += t * std::size_t(n_embd4) * hc;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const std::size_t i = std::size_t(c) * n_embd4 + d;
            const float4 xv = xn[i];
            const float4 gv = gate[i];
            const float w0 = sigmoid_op<FastAct>(gv.x), w1 = sigmoid_op<FastAct>(gv.y);
            const float w2 = sigmoid_op<FastAct>(gv.z), w3 = sigmoid_op<FastAct>(gv.w);
            const float p0 = __fmul_rn(xv.x, w0), p1 = __fmul_rn(xv.y, w1);
            const float p2 = __fmul_rn(xv.z, w2), p3 = __fmul_rn(xv.w, w3);
            gate[i] = make_float4(p0, p1, p2, p3);
            if constexpr (Fused) {
                s0 = __fmaf_rn(xv.x, w0, s0);
                s1 = __fmaf_rn(xv.y, w1, s1);
                s2 = __fmaf_rn(xv.z, w2, s2);
                s3 = __fmaf_rn(xv.w, w3, s3);
            } else {
                s0 = c == 0 ? p0 : __fadd_rn(s0, p0);
                s1 = c == 0 ? p1 : __fadd_rn(s1, p1);
                s2 = c == 0 ? p2 : __fadd_rn(s2, p2);
                s3 = c == 0 ? p3 : __fadd_rn(s3, p3);
            }
        }
        if constexpr (Fused) {
            mv = make_float4(scale * s0, scale * s1, scale * s2, scale * s3);
        } else {
            mv = make_float4(scale_zero_bias(s0, scale), scale_zero_bias(s1, scale),
                             scale_zero_bias(s2, scale), scale_zero_bias(s3, scale));
        }
        if (mixed != nullptr) {
            mixed[t * std::size_t(n_embd4) + d] = mv;
        }
    }
    const float lmax = fmaxf(fmaxf(0.0f, fabsf(mv.x)), fmaxf(fabsf(mv.y), fmaxf(fabsf(mv.z), fabsf(mv.w))));
    const float lsum = (mv.x + mv.y) + (mv.z + mv.w);
    const float amax = postops_wave32_max_sub8(lmax);
    const float sum = postops_wave32_sum_sub8(lsum);
    if (!active) return;
    const int sub = int(d & 7);
    PostopsBlockQ81* blk = q8_1_out + t * std::size_t(n_embd4 >> 3) + (d >> 3);
    const float df = q8_1_finite(amax / 127.0f);
    if (sub == 0) blk->ds = q8_1_ds(df, sum);
    const uint32_t packed =
        (uint32_t) (uint8_t) q8_1_quant(mv.x, df, amax) |
        ((uint32_t) (uint8_t) q8_1_quant(mv.y, df, amax) << 8) |
        ((uint32_t) (uint8_t) q8_1_quant(mv.z, df, amax) << 16) |
        ((uint32_t) (uint8_t) q8_1_quant(mv.w, df, amax) << 24);
    __builtin_memcpy(blk->qs + sub * 4, &packed, 4);
}

// Vectorized 128-bit float4 post/post_multi: loops over c in 0..hc-1 so block_out[d] is read once
// and zero integer div/mod is executed per thread. Exact residual/output aliasing is preserved.
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) post_multi_f4(const float4* residual, const float4* __restrict__ block_out,
                              const float* __restrict__ inject, float4* output, int n_embd4, int hc, float scale,
                              long long r_stride4, long long b_stride4, long long i_stride) {
    const std::size_t d = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= std::size_t(n_embd4)) return;
    const long long t = blockIdx.y;
    residual += t * r_stride4;
    output += t * r_stride4;
    block_out += t * b_stride4;
    inject += t * i_stride;
    const float4 bv = block_out[d];
    if (hc == 4) {
        float w[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            w[c] = scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject + c), scale)), 2.0f);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const std::size_t i = std::size_t(c) * n_embd4 + d;
            const float4 rv = residual[i];
            output[i] = make_float4(__fmaf_rn(bv.x, w[c], rv.x),
                                    __fmaf_rn(bv.y, w[c], rv.y),
                                    __fmaf_rn(bv.z, w[c], rv.z),
                                    __fmaf_rn(bv.w, w[c], rv.w));
        }
        return;
    }
    for (int c = 0; c < hc; ++c) {
        const float weight = scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject + c), scale)), 2.0f);
        const std::size_t i = std::size_t(c) * n_embd4 + d;
        const float4 rv = residual[i];
        output[i] = make_float4(__fmaf_rn(bv.x, weight, rv.x),
                                __fmaf_rn(bv.y, weight, rv.y),
                                __fmaf_rn(bv.z, weight, rv.z),
                                __fmaf_rn(bv.w, weight, rv.w));
    }
}

void check_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignof(float))
        throw std::invalid_argument("native GR postops require non-null four-byte aligned pointers");
}
void check_shape(int n, int hc) {
    if (n <= 0 || hc <= 0 || std::uint64_t(n) * hc > std::uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("native GR postops require positive bounded dimensions");
}
unsigned blocks(std::size_t n) { return unsigned((n + THREADS - 1) / THREADS); }
void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("native GR postops launch: ") + cudaGetErrorString(error));
}

template<bool FastAct>
void launch_down_silu(float* lo, int hc_lr, float scale, cudaStream_t st) {
    if ((hc_lr & 3) == 0 && is_aligned_16_host(lo)) {
        const int count4 = hc_lr >> 2;
        down_silu_f4<FastAct><<<blocks(count4), THREADS, 0, st>>>(reinterpret_cast<float4*>(lo), count4, scale);
    } else {
        down_silu<FastAct><<<blocks(hc_lr), THREADS, 0, st>>>(lo, hc_lr, scale);
    }
    check_launch();
}

template<bool Fused, bool FastAct>
void launch_pre_gated(bool vec4, const float* xn, float* gate, float* mixed,
                      int n_embd, int hc, unsigned chunk, float scale, cudaStream_t st) {
    if (vec4) {
        const int n_embd4 = n_embd >> 2;
        pre_gated_f4<Fused, FastAct><<<dim3{blocks(n_embd4), chunk, 1u}, THREADS, 0, st>>>(
            reinterpret_cast<const float4*>(xn), reinterpret_cast<float4*>(gate),
            reinterpret_cast<float4*>(mixed), n_embd4, hc, scale);
    } else {
        pre_gated<Fused, FastAct><<<dim3{blocks(n_embd), chunk, 1u}, THREADS, 0, st>>>(
            xn, gate, mixed, n_embd, hc, scale);
    }
}

template<bool FastAct>
void launch_post_multi(bool vec4, const float* residual, const float* block_out, const float* inject,
                       float* output, int n_embd, int hc, unsigned chunk, float scale,
                       long long r_stride, long long b_stride, long long i_stride, cudaStream_t st) {
    if (vec4) {
        const int n_embd4 = n_embd >> 2;
        post_multi_f4<FastAct><<<dim3(blocks(n_embd4), chunk), THREADS, 0, st>>>(
            reinterpret_cast<const float4*>(residual), reinterpret_cast<const float4*>(block_out),
            inject, reinterpret_cast<float4*>(output), n_embd4, hc, scale,
            r_stride / 4, b_stride / 4, i_stride);
    } else {
        post_multi<FastAct><<<dim3(blocks(std::size_t(n_embd) * hc), chunk), THREADS, 0, st>>>(
            residual, block_out, inject, output, n_embd, hc, scale, r_stride, b_stride, i_stride);
    }
}
} // namespace

void native_gr_down_silu(float* lo, int hc_lr, int hc, void* stream) {
    check_shape(hc_lr, hc);
    check_pointer(lo);
    auto st = static_cast<cudaStream_t>(stream);
    if (universal_fused_act_enabled()) launch_down_silu<true>(lo, hc_lr, 1.0f / float(hc), st);
    else launch_down_silu<false>(lo, hc_lr, 1.0f / float(hc), st);
}

void native_gr_down_silu_q8_1_superfuse(const float* lo_in, float* lo_out, uint8_t* q8_1_blocks,
                                        int hc_lr, int hc, void* stream) {
    check_shape(hc_lr, hc);
    if ((hc_lr & 31) != 0 || !is_aligned_16_host(lo_in) ||
        (lo_out != nullptr && !is_aligned_16_host(lo_out)) ||
        q8_1_blocks == nullptr || !is_aligned_4_host(q8_1_blocks) || !postops_act_superfuse_enabled())
        throw std::invalid_argument("native_gr_down_silu_q8_1_superfuse requires 16B alignment, hc_lr%32==0, and superfuse");
    auto st = static_cast<cudaStream_t>(stream);
    const int count4 = hc_lr >> 2;
    const float scale = 1.0f / float(hc);
    if (universal_fused_act_enabled()) {
        down_silu_f4_q8_1_superfuse_kernel<true><<<blocks(count4), THREADS, 0, st>>>(
            reinterpret_cast<const float4*>(lo_in), reinterpret_cast<float4*>(lo_out),
            reinterpret_cast<PostopsBlockQ81*>(q8_1_blocks), count4, scale);
    } else {
        down_silu_f4_q8_1_superfuse_kernel<false><<<blocks(count4), THREADS, 0, st>>>(
            reinterpret_cast<const float4*>(lo_in), reinterpret_cast<float4*>(lo_out),
            reinterpret_cast<PostopsBlockQ81*>(q8_1_blocks), count4, scale);
    }
    check_launch();
}

void native_gr_pre_gated(const float* xn, float* gate, float* mixed,
                         int n_embd, int hc, bool fused_layer, void* stream) {
    native_gr_pre_gated_multi(xn, gate, mixed, n_embd, hc, 1, fused_layer, stream);
}
void native_gr_pre_gated_multi(const float* xn, float* gate, float* mixed,
                               int n_embd, int hc, int n_tok, bool fused_layer, void* stream) {
    if (n_tok <= 0)
        throw std::invalid_argument("native GR postops require positive n_tok");
    check_shape(n_embd, hc);
    check_pointer(xn); check_pointer(gate); check_pointer(mixed);
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const float scale = 1.0f / float(hc);
    const bool vec4 = (n_embd & 3) == 0 && is_aligned_16_host(xn) && is_aligned_16_host(gate) && is_aligned_16_host(mixed);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const unsigned chunk = unsigned((n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY);
        const std::size_t xg_off = std::size_t(t0) * std::size_t(n_embd) * std::size_t(hc);
        const std::size_t m_off = std::size_t(t0) * std::size_t(n_embd);
        if (fused_layer) {
            if (fast_act) launch_pre_gated<true, true>(vec4, xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, chunk, scale, st);
            else launch_pre_gated<true, false>(vec4, xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, chunk, scale, st);
        } else {
            if (fast_act) launch_pre_gated<false, true>(vec4, xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, chunk, scale, st);
            else launch_pre_gated<false, false>(vec4, xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, chunk, scale, st);
        }
        check_launch();
    }
}

void native_gr_pre_gated_q8_1_superfuse(const float* xn, float* gate, float* mixed, uint8_t* q8_1_blocks,
                                        int n_embd, int hc, int n_tok, bool fused_layer, void* stream) {
    if (n_tok <= 0 || (n_embd & 31) != 0)
        throw std::invalid_argument("native_gr_pre_gated_q8_1_superfuse requires positive n_tok and n_embd%32==0");
    check_shape(n_embd, hc);
    check_pointer(xn); check_pointer(gate);
    if (mixed != nullptr) check_pointer(mixed);
    if (q8_1_blocks == nullptr || !is_aligned_4_host(q8_1_blocks) || !is_aligned_16_host(xn) ||
        !is_aligned_16_host(gate) || (mixed != nullptr && !is_aligned_16_host(mixed)) ||
        !postops_act_superfuse_enabled())
        throw std::invalid_argument("native_gr_pre_gated_q8_1_superfuse requires 16B alignment and superfuse enabled");
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const float scale = 1.0f / float(hc);
    const int n_embd4 = n_embd >> 2;
    auto* q8_base = reinterpret_cast<PostopsBlockQ81*>(q8_1_blocks);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const unsigned chunk = unsigned((n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY);
        const std::size_t xg_off = std::size_t(t0) * std::size_t(n_embd) * std::size_t(hc);
        const std::size_t m_off = std::size_t(t0) * std::size_t(n_embd);
        const std::size_t q8_off = std::size_t(t0) * std::size_t(n_embd >> 5);
        const dim3 grid{blocks(n_embd4), chunk, 1u};
        const auto* xn4 = reinterpret_cast<const float4*>(xn + xg_off);
        auto* gate4 = reinterpret_cast<float4*>(gate + xg_off);
        auto* mixed4 = (mixed != nullptr) ? reinterpret_cast<float4*>(mixed + m_off) : nullptr;
        if (fused_layer) {
            if (fast_act)
                pre_gated_f4_q8_1_superfuse_kernel<true, true><<<grid, THREADS, 0, st>>>(xn4, gate4, mixed4, q8_base + q8_off, n_embd4, hc, scale);
            else
                pre_gated_f4_q8_1_superfuse_kernel<true, false><<<grid, THREADS, 0, st>>>(xn4, gate4, mixed4, q8_base + q8_off, n_embd4, hc, scale);
        } else {
            if (fast_act)
                pre_gated_f4_q8_1_superfuse_kernel<false, true><<<grid, THREADS, 0, st>>>(xn4, gate4, mixed4, q8_base + q8_off, n_embd4, hc, scale);
            else
                pre_gated_f4_q8_1_superfuse_kernel<false, false><<<grid, THREADS, 0, st>>>(xn4, gate4, mixed4, q8_base + q8_off, n_embd4, hc, scale);
        }
        check_launch();
    }
}

void native_gr_post(const float* residual, const float* block_out, const float* inject,
                    float* output, int n_embd, int hc, void* stream) {
    native_gr_post_multi(residual, block_out, inject, output, n_embd, hc, 1, stream);
}
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject,
                          float* output, int n_embd, int hc, int n_tok, void* stream) {
    if (n_tok <= 0)
        throw std::invalid_argument("native GR postops require positive n_tok");
    native_gr_post_multi(residual, block_out, inject, output, n_embd, hc, n_tok,
                         static_cast<long long>(n_embd) * hc, static_cast<long long>(n_embd),
                         static_cast<long long>(hc), stream);
}
void native_gr_post_multi(const float* residual, const float* block_out, const float* inject, float* output,
                          int n_embd, int hc, int n_tok, long long r_stride, long long b_stride, long long i_stride,
                          void* stream) {
    check_shape(n_embd, hc);
    check_pointer(residual); check_pointer(block_out); check_pointer(inject); check_pointer(output);
    if (n_tok < 1) return;
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const float scale = 1.0f / float(hc);
    const bool vec4 = (n_embd & 3) == 0 && (r_stride % 4 == 0) && (b_stride % 4 == 0) &&
        is_aligned_16_host(residual) && is_aligned_16_host(block_out) && is_aligned_16_host(output);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const unsigned chunk = unsigned((n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY);
        const long long r_off = static_cast<long long>(t0) * r_stride;
        const long long b_off = static_cast<long long>(t0) * b_stride;
        const long long i_off = static_cast<long long>(t0) * i_stride;
        if (fast_act)
            launch_post_multi<true>(vec4, residual + r_off, block_out + b_off, inject + i_off, output + r_off,
                                    n_embd, hc, chunk, scale, r_stride, b_stride, i_stride, st);
        else
            launch_post_multi<false>(vec4, residual + r_off, block_out + b_off, inject + i_off, output + r_off,
                                     n_embd, hc, chunk, scale, r_stride, b_stride, i_stride, st);
        check_launch();
    }
}
} // namespace strata::kernels
