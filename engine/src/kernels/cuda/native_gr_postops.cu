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
    const char* e = std::getenv("STRATA_UNIVERSAL_FUSED_ACT");
    if (e == nullptr || e[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(e, "1") || eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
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
    const float x = scale_zero_bias(lo[i], scale);
    lo[i] = silu_op<FastAct>(x);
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
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) post(const float* residual, const float* __restrict__ block_out,
                     const float* __restrict__ inject, float* output,
                     int n_embd, int hc, float scale) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const std::size_t t = blockIdx.y;
    residual += t * std::size_t(n_embd) * hc;
    block_out += t * std::size_t(n_embd);
    inject += t * std::size_t(hc);
    output += t * std::size_t(n_embd) * hc;
    const int c = int(i / n_embd), d = int(i % n_embd);
    const float weight = scale_zero_bias(sigmoid_op<FastAct>(scale_zero_bias(__ldg(inject + c), scale)), 2.0f);
    // Exact residual/output alias is supported; no other thread reads residual[i].
    output[i] = __fmaf_rn(block_out[d], weight, residual[i]);
}
// `post` for n tokens (blockIdx.y = token): the same expression per element
template<bool FastAct>
__global__ void STRATA_GR_POSTOPS_LAUNCH_BOUNDS(THREADS, 4) post_multi(const float* residual, const float* __restrict__ block_out,
                           const float* __restrict__ inject, float* output, int n_embd, int hc, float scale,
                           long long r_stride, long long b_stride, long long i_stride) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_embd) * hc) return;
    const long long t = blockIdx.y;
    residual += t * r_stride; output += t * r_stride; block_out += t * b_stride; inject += t * i_stride;
    const int c = int(i / n_embd), d = int(i % n_embd);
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
    const float x0 = scale_zero_bias(v.x, scale);
    const float x1 = scale_zero_bias(v.y, scale);
    const float x2 = scale_zero_bias(v.z, scale);
    const float x3 = scale_zero_bias(v.w, scale);
    v.x = silu_op<FastAct>(x0);
    v.y = silu_op<FastAct>(x1);
    v.z = silu_op<FastAct>(x2);
    v.w = silu_op<FastAct>(x3);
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
        const float p0 = __fmul_rn(xv.x, w0);
        const float p1 = __fmul_rn(xv.y, w1);
        const float p2 = __fmul_rn(xv.z, w2);
        const float p3 = __fmul_rn(xv.w, w3);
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
} // namespace

void native_gr_down_silu(float* lo, int hc_lr, int hc, void* stream) {
    check_shape(hc_lr, hc);
    check_pointer(lo);
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    if ((hc_lr & 3) == 0 && is_aligned_16_host(lo)) {
        const int count4 = hc_lr >> 2;
        if (fast_act)
            down_silu_f4<true><<<blocks(count4), THREADS, 0, st>>>(reinterpret_cast<float4*>(lo), count4, 1.0f / float(hc));
        else
            down_silu_f4<false><<<blocks(count4), THREADS, 0, st>>>(reinterpret_cast<float4*>(lo), count4, 1.0f / float(hc));
        check_launch();
        return;
    }
    if (fast_act)
        down_silu<true><<<blocks(hc_lr), THREADS, 0, st>>>(lo, hc_lr, 1.0f / float(hc));
    else
        down_silu<false><<<blocks(hc_lr), THREADS, 0, st>>>(lo, hc_lr, 1.0f / float(hc));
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
    const bool vec4 = (n_embd & 3) == 0 && is_aligned_16_host(xn) && is_aligned_16_host(gate) && is_aligned_16_host(mixed);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const std::size_t xg_off = std::size_t(t0) * std::size_t(n_embd) * std::size_t(hc);
        const std::size_t m_off = std::size_t(t0) * std::size_t(n_embd);
        if (vec4) {
            const int n_embd4 = n_embd >> 2;
            const dim3 grid4{blocks(n_embd4), unsigned(chunk), 1u};
            if (fused_layer) {
                if (fast_act)
                    pre_gated_f4<true, true><<<grid4, THREADS, 0, st>>>(
                        reinterpret_cast<const float4*>(xn + xg_off), reinterpret_cast<float4*>(gate + xg_off),
                        reinterpret_cast<float4*>(mixed + m_off), n_embd4, hc, 1.0f / float(hc));
                else
                    pre_gated_f4<true, false><<<grid4, THREADS, 0, st>>>(
                        reinterpret_cast<const float4*>(xn + xg_off), reinterpret_cast<float4*>(gate + xg_off),
                        reinterpret_cast<float4*>(mixed + m_off), n_embd4, hc, 1.0f / float(hc));
            } else {
                if (fast_act)
                    pre_gated_f4<false, true><<<grid4, THREADS, 0, st>>>(
                        reinterpret_cast<const float4*>(xn + xg_off), reinterpret_cast<float4*>(gate + xg_off),
                        reinterpret_cast<float4*>(mixed + m_off), n_embd4, hc, 1.0f / float(hc));
                else
                    pre_gated_f4<false, false><<<grid4, THREADS, 0, st>>>(
                        reinterpret_cast<const float4*>(xn + xg_off), reinterpret_cast<float4*>(gate + xg_off),
                        reinterpret_cast<float4*>(mixed + m_off), n_embd4, hc, 1.0f / float(hc));
            }
        } else {
            const dim3 grid{blocks(n_embd), unsigned(chunk), 1u};
            if (fused_layer) {
                if (fast_act)
                    pre_gated<true, true><<<grid, THREADS, 0, st>>>(xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, 1.0f / float(hc));
                else
                    pre_gated<true, false><<<grid, THREADS, 0, st>>>(xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, 1.0f / float(hc));
            } else {
                if (fast_act)
                    pre_gated<false, true><<<grid, THREADS, 0, st>>>(xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, 1.0f / float(hc));
                else
                    pre_gated<false, false><<<grid, THREADS, 0, st>>>(xn + xg_off, gate + xg_off, mixed + m_off, n_embd, hc, 1.0f / float(hc));
            }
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
    check_shape(n_embd, hc);
    check_pointer(residual); check_pointer(block_out); check_pointer(inject); check_pointer(output);
    const bool fast_act = universal_fused_act_enabled();
    auto st = static_cast<cudaStream_t>(stream);
    constexpr int kMaxGridY = 65535;
    const bool vec4 = (n_embd & 3) == 0 && is_aligned_16_host(residual) && is_aligned_16_host(block_out) && is_aligned_16_host(output);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const std::size_t r_off = std::size_t(t0) * std::size_t(n_embd) * std::size_t(hc);
        const std::size_t b_off = std::size_t(t0) * std::size_t(n_embd);
        const std::size_t i_off = std::size_t(t0) * std::size_t(hc);
        if (vec4) {
            const int n_embd4 = n_embd >> 2;
            const dim3 grid4{blocks(n_embd4), unsigned(chunk), 1u};
            if (fast_act)
                post_multi_f4<true><<<grid4, THREADS, 0, st>>>(
                    reinterpret_cast<const float4*>(residual + r_off), reinterpret_cast<const float4*>(block_out + b_off),
                    inject + i_off, reinterpret_cast<float4*>(output + r_off), n_embd4, hc, 1.0f / float(hc),
                    static_cast<long long>(n_embd4) * hc, static_cast<long long>(n_embd4), static_cast<long long>(hc));
            else
                post_multi_f4<false><<<grid4, THREADS, 0, st>>>(
                    reinterpret_cast<const float4*>(residual + r_off), reinterpret_cast<const float4*>(block_out + b_off),
                    inject + i_off, reinterpret_cast<float4*>(output + r_off), n_embd4, hc, 1.0f / float(hc),
                    static_cast<long long>(n_embd4) * hc, static_cast<long long>(n_embd4), static_cast<long long>(hc));
        } else {
            const dim3 grid{blocks(std::size_t(n_embd) * hc), unsigned(chunk), 1u};
            if (fast_act)
                post<true><<<grid, THREADS, 0, st>>>(residual + r_off, block_out + b_off, inject + i_off, output + r_off, n_embd, hc, 1.0f / float(hc));
            else
                post<false><<<grid, THREADS, 0, st>>>(residual + r_off, block_out + b_off, inject + i_off, output + r_off, n_embd, hc, 1.0f / float(hc));
        }
        check_launch();
    }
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
    const bool vec4 = (n_embd & 3) == 0 && (r_stride % 4 == 0) && (b_stride % 4 == 0) &&
        is_aligned_16_host(residual) && is_aligned_16_host(block_out) && is_aligned_16_host(output);
    for (int t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int chunk = (n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY;
        const long long r_off = static_cast<long long>(t0) * r_stride;
        const long long b_off = static_cast<long long>(t0) * b_stride;
        const long long i_off = static_cast<long long>(t0) * i_stride;
        if (vec4) {
            const int n_embd4 = n_embd >> 2;
            if (fast_act)
                post_multi_f4<true><<<dim3(blocks(n_embd4), unsigned(chunk)), THREADS, 0, st>>>(
                    reinterpret_cast<const float4*>(residual + r_off), reinterpret_cast<const float4*>(block_out + b_off),
                    inject + i_off, reinterpret_cast<float4*>(output + r_off), n_embd4, hc, 1.0f / float(hc),
                    r_stride / 4, b_stride / 4, i_stride);
            else
                post_multi_f4<false><<<dim3(blocks(n_embd4), unsigned(chunk)), THREADS, 0, st>>>(
                    reinterpret_cast<const float4*>(residual + r_off), reinterpret_cast<const float4*>(block_out + b_off),
                    inject + i_off, reinterpret_cast<float4*>(output + r_off), n_embd4, hc, 1.0f / float(hc),
                    r_stride / 4, b_stride / 4, i_stride);
        } else {
            if (fast_act)
                post_multi<true><<<dim3(blocks(std::size_t(n_embd) * hc), unsigned(chunk)), THREADS, 0, st>>>(
                    residual + r_off, block_out + b_off, inject + i_off, output + r_off, n_embd, hc, 1.0f / float(hc), r_stride, b_stride, i_stride);
            else
                post_multi<false><<<dim3(blocks(std::size_t(n_embd) * hc), unsigned(chunk)), THREADS, 0, st>>>(
                    residual + r_off, block_out + b_off, inject + i_off, output + r_off, n_embd, hc, 1.0f / float(hc), r_stride, b_stride, i_stride);
        }
        check_launch();
    }
}
} // namespace strata::kernels
