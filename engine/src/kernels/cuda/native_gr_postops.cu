// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{dsv4-hc.cu,scale.cu,unary.cu,unary.cuh}.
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
#include "strata/kernels/element_launch_geometry.hpp"
#include <cuda_runtime.h>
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
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_GR_POSTOPS_LAUNCH_BOUNDS(BS, MIN_B) __launch_bounds__((BS), (MIN_B))
#else
#define STRATA_GR_POSTOPS_LAUNCH_BOUNDS(BS, MIN_B) __launch_bounds__((BS))
#endif

inline bool universal_fused_act_enabled() {
    return strata::common::env_flag_enabled("STRATA_UNIVERSAL_FUSED_ACT");
}
inline bool is_aligned_16_host(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}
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
        if (isnan(x)) return x;
        if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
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

// One column per thread, all HC streams: reload neither block_out nor
// channel quotient. With GainOnce, a cooperative CTA computes exactly HC
// sigmoid gains instead of width*HC. Original FMA and scale-zero rounding.
template<bool FastAct,bool Vec,bool GainOnce>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS,4)
post_fold(const float* residual,const float* block_out,const float* inject,float* output,
          int n_embd,int hc,float scale,long long r_stride,long long b_stride,long long i_stride) {
    const size_t d=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const long long tok=blockIdx.y;
    residual+=tok*r_stride; output+=tok*r_stride; block_out+=tok*b_stride; inject+=tok*i_stride;
    extern __shared__ __align__(16) float gains[];
    if constexpr(GainOnce) {
        for(int64_t c=threadIdx.x;c<hc;c+=blockDim.x)
            gains[c]=scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject+c),scale)),2.0f);
        __syncthreads();
    }
    if(d>=size_t(Vec?n_embd/4:n_embd)) return;
    if constexpr(Vec) {
        const float4 b=reinterpret_cast<const float4*>(block_out)[d];
        for(int c=0;c<hc;++c) {
            const float g=GainOnce?gains[c]:scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject+c),scale)),2.0f);
            const size_t i=size_t(c)*(n_embd/4)+d;
            const float4 r=reinterpret_cast<const float4*>(residual)[i];
            reinterpret_cast<float4*>(output)[i]=make_float4(__fmaf_rn(b.x,g,r.x),__fmaf_rn(b.y,g,r.y),
                                                             __fmaf_rn(b.z,g,r.z),__fmaf_rn(b.w,g,r.w));
        }
    } else {
        const float b=block_out[d];
        for(int c=0;c<hc;++c) {
            const float g=GainOnce?gains[c]:scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject+c),scale)),2.0f);
            const size_t i=size_t(c)*n_embd+d;
            output[i]=__fmaf_rn(b,g,residual[i]);
        }
    }
}

bool post_gain_once(int hc) {
    if (!strata::common::env_flag_enabled("STRATA_NATIVE_GR_POST_GAIN_ONCE")) return false;
    int dev=0,cap=0;
    return cudaGetDevice(&dev)==cudaSuccess &&
        cudaDeviceGetAttribute(&cap,cudaDevAttrMaxSharedMemoryPerBlock,dev)==cudaSuccess &&
        cap>0 && uint64_t(hc)*sizeof(float)<=uint64_t(cap);
}
void check_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignof(float))
        throw std::invalid_argument("native GR postops require non-null four-byte aligned pointers");
}
void check_shape(int n, int hc) {
    if (!contiguous_span_bytes(hc,n,sizeof(float)))
        throw std::invalid_argument("native GR postops require positive bounded dimensions");
}
void check_strided(const void* p,int64_t rows,int64_t width,int64_t stride) {
    const size_t bytes=element_span_bytes(rows,width,stride,sizeof(float));
    if (!bytes || bytes>UINTPTR_MAX-reinterpret_cast<uintptr_t>(p))
        throw std::invalid_argument("native GR postops span overflow");
}
unsigned blocks(std::size_t n) {
    const auto grid=n<=INT64_MAX?element_grid(int64_t(n),THREADS):0u;
    if(!grid) throw std::invalid_argument("native GR postops grid exceeds actual launch range");
    return grid;
}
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
                       long long r_stride, long long b_stride, long long i_stride, cudaStream_t st, bool gain_once, bool fold_scalar) {
    if (gain_once) {
        const size_t smem=size_t(hc)*sizeof(float);
        if(vec4) post_fold<FastAct,true,true><<<dim3(blocks(n_embd/4),chunk),THREADS,smem,st>>>(residual,block_out,inject,output,n_embd,hc,scale,r_stride,b_stride,i_stride);
        else post_fold<FastAct,false,true><<<dim3(blocks(n_embd),chunk),THREADS,smem,st>>>(residual,block_out,inject,output,n_embd,hc,scale,r_stride,b_stride,i_stride);
    } else if (!vec4 && fold_scalar) {
        post_fold<FastAct,false,false><<<dim3(blocks(n_embd),chunk),THREADS,0,st>>>(residual,block_out,inject,output,n_embd,hc,scale,r_stride,b_stride,i_stride);
    } else if (vec4) {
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
    if(hc_lr<=0 || hc<=0) throw std::invalid_argument("native GR down requires positive dimensions");
    check_pointer(lo); check_strided(lo,1,hc_lr,hc_lr);
    auto st = static_cast<cudaStream_t>(stream);
    if (universal_fused_act_enabled()) launch_down_silu<true>(lo, hc_lr, 1.0f / float(hc), st);
    else launch_down_silu<false>(lo, hc_lr, 1.0f / float(hc), st);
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
    const int64_t full=int64_t(n_embd)*hc;
    check_strided(xn,n_tok,full,full); check_strided(gate,n_tok,full,full);
    check_strided(mixed,n_tok,n_embd,n_embd);
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const float scale = 1.0f / float(hc);
    const bool vec4 = (n_embd & 3) == 0 && is_aligned_16_host(xn) && is_aligned_16_host(gate) && is_aligned_16_host(mixed);
    for (int64_t t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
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
    if (r_stride < 0 || b_stride < 0 || i_stride < 0)
        throw std::invalid_argument("native GR postops require non-negative strides");
    if (n_tok > 1) {
        const long long max_stride = std::numeric_limits<long long>::max() / static_cast<long long>(n_tok - 1);
        if (r_stride > max_stride || b_stride > max_stride || i_stride > max_stride)
            throw std::invalid_argument("native GR postops stride offset overflows");
    }
    const int64_t full=int64_t(n_embd)*hc;
    if(n_tok>1 && r_stride<full)
        throw std::invalid_argument("native GR postops output rows overlap");
    check_strided(residual,n_tok,full,r_stride); check_strided(output,n_tok,full,r_stride);
    check_strided(block_out,n_tok,n_embd,b_stride); check_strided(inject,n_tok,hc,i_stride);
    const bool fast_act = universal_fused_act_enabled();
    const bool gain_once=post_gain_once(hc);
    const bool fold_scalar=strata::common::env_flag_enabled("STRATA_NATIVE_GR_POST_SCALAR_FOLD");
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const float scale = 1.0f / float(hc);
    const bool vec4 = (n_embd & 3) == 0 && (r_stride % 4 == 0) && (b_stride % 4 == 0) &&
        is_aligned_16_host(residual) && is_aligned_16_host(block_out) && is_aligned_16_host(output);
    for (int64_t t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const unsigned chunk = unsigned((n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY);
        const long long r_off = static_cast<long long>(t0) * r_stride;
        const long long b_off = static_cast<long long>(t0) * b_stride;
        const long long i_off = static_cast<long long>(t0) * i_stride;
        if (fast_act)
            launch_post_multi<true>(vec4, residual + r_off, block_out + b_off, inject + i_off, output + r_off,
                                    n_embd, hc, chunk, scale, r_stride, b_stride, i_stride, st,gain_once,fold_scalar);
        else
            launch_post_multi<false>(vec4, residual + r_off, block_out + b_off, inject + i_off, output + r_off,
                                     n_embd, hc, chunk, scale, r_stride, b_stride, i_stride, st,gain_once,fold_scalar);
        check_launch();
    }
}
} // namespace strata::kernels
