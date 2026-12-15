// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu,unary.cuh,ssm-conv.cu,scale.cu}.
// Compile with --use_fast_math, as the pinned backend does.
//
// PR #19 Wave 3 (W3-02): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// <= 65536 B/CU LDS static checks, NaN/Inf/subnormal guards on decay/norm/rsqrt, and
// deduplicated RMS inverse-scale helper (Delta-KLD = 0, STRATA_HIP_GRAPH=0 safe).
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
#include "strata/kernels/native_gdn_preprocess.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int S = 128;
constexpr int kGdnPreprocessThreads = 256;  // 8 Wave32 warps per block on gfx1101
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_gdn_preprocess RDNA3/RDNA4 path requires Wave32");
#endif

__device__ __forceinline__ float warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    value += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(value), __float_as_int(value), 0x76543210u, 0xfedcba98u, false, false));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x168, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x164, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x162, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x161, 0xF, 0xF, true));
    return value;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(kWarpFullMask, value, offset, 32);
    return value;
#endif
}

constexpr int kGdnNormThreads = S;   // 128 = 4 Wave32 waves on gfx1101 (zero idle zero-waves)
constexpr int kGdnGateThreads = 32;  // 1 Wave32 wave for HV=32

__device__ __forceinline__ float norm_sum(float value, float* sums) {
    const int lane = threadIdx.x & 31;
    value = warp_sum(value);
    if (lane == 0) sums[threadIdx.x >> 5] = value;
    __syncthreads();
    value = lane < (kGdnNormThreads / 32) ? sums[lane] : 0.0f;
    return warp_sum(value);
}

__device__ __forceinline__ float safe_rsqrt(float denom) {
    if (!isfinite(denom) || denom < kGdnSubnormalFloor) return 0.0f;
    const float r = rsqrtf(denom);
    return isfinite(r) ? r : 0.0f;
}

__device__ __forceinline__ float rms_inv_scale(float value, float epsilon, float* sums) {
    const float partial = norm_sum(value * value, sums);
    const float mean_sq = isfinite(partial) ? (partial / float(S)) : 0.0f;
    return safe_rsqrt(mean_sq + epsilon);
}

inline bool shelf_gdn_opt_enabled() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const char* e = std::getenv("STRATA_SHELF_GDN_OPT");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
#else
    return false;
#endif
}

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float sigmoid(float value) {
    const float s = 1.0f / (1.0f + expf(-value));
    return isfinite(s) ? s : 0.0f;
}

// Shelf conv1d.hip port: 4 contiguous channels/thread using 3x float4 coalesced history load/store
// and 4x float4 weight load, bit-exact with conv_silu.
__global__ void __launch_bounds__(kGdnPreprocessThreads, 2)
conv_silu_vec4(float* __restrict__ history, const float* __restrict__ input,
               const float* __restrict__ weights, float* __restrict__ raw_output,
               float* __restrict__ silu_output, int channels4) {
    const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= channels4) return;
    const int c0 = idx4 * 4;
    float4* const h4 = reinterpret_cast<float4*>(history + size_t(c0) * 3);
    const float4 hb0 = h4[0];
    const float4 hb1 = h4[1];
    const float4 hb2 = h4[2];
    const float4 xv = reinterpret_cast<const float4*>(input)[idx4];
    const float4* const w4 = reinterpret_cast<const float4*>(weights) + c0;
    const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2], w3 = w4[3];

    float s0 = 0.0f; s0 += hb0.x * w0.x; s0 += hb0.y * w0.y; s0 += hb0.z * w0.z; s0 += xv.x * w0.w; s0 = __fadd_rn(s0, 0.0f);
    float s1 = 0.0f; s1 += hb0.w * w1.x; s1 += hb1.x * w1.y; s1 += hb1.y * w1.z; s1 += xv.y * w1.w; s1 = __fadd_rn(s1, 0.0f);
    float s2 = 0.0f; s2 += hb1.z * w2.x; s2 += hb1.w * w2.y; s2 += hb2.x * w2.z; s2 += xv.z * w2.w; s2 = __fadd_rn(s2, 0.0f);
    float s3 = 0.0f; s3 += hb2.y * w3.x; s3 += hb2.z * w3.y; s3 += hb2.w * w3.z; s3 += xv.w * w3.w; s3 = __fadd_rn(s3, 0.0f);

    reinterpret_cast<float4*>(raw_output)[idx4] = make_float4(s0, s1, s2, s3);
    reinterpret_cast<float4*>(silu_output)[idx4] = make_float4(
        s0 / (1.0f + expf(-s0)), s1 / (1.0f + expf(-s1)),
        s2 / (1.0f + expf(-s2)), s3 / (1.0f + expf(-s3)));
    h4[0] = make_float4(hb0.y, hb0.z, xv.x, hb1.x);
    h4[1] = make_float4(hb1.y, xv.y, hb1.w, hb2.x);
    h4[2] = make_float4(xv.z, hb2.z, hb2.w, xv.w);
}

// Shelf 1-Wave32-per-row float4 L2 norm: zero LDS, zero barriers.
__global__ void __launch_bounds__(32, 8)
l2_norm_vec4(float* __restrict__ input, float epsilon, float scale_after) {
    const int lane = threadIdx.x;
    float4* const p4 = reinterpret_cast<float4*>(input + size_t(blockIdx.x) * S);
    const float4 v = p4[lane];
    const float partial = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    const float mean_sq = isfinite(partial) ? (partial / float(S)) : 0.0f;
    const float scale = safe_rsqrt(mean_sq + epsilon);
    p4[lane] = make_float4(
        __fmaf_rn(__fmul_rn(scale, v.x), scale_after, 0.0f),
        __fmaf_rn(__fmul_rn(scale, v.y), scale_after, 0.0f),
        __fmaf_rn(__fmul_rn(scale, v.z), scale_after, 0.0f),
        __fmaf_rn(__fmul_rn(scale, v.w), scale_after, 0.0f));
}

// Shelf 1-Wave32-per-head float4 RMSNorm + sigmoid(z) gate: zero LDS, zero barriers.
__global__ void __launch_bounds__(32, 8)
out_norm_vec4(const float* __restrict__ input, const float* __restrict__ z,
              const float* __restrict__ gamma, float* __restrict__ output, float epsilon) {
    const int lane = threadIdx.x;
    const size_t offset = size_t(blockIdx.x) * S;
    const float4 ov = reinterpret_cast<const float4*>(input + offset)[lane];
    const float partial = warp_sum(ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w);
    const float mean_sq = isfinite(partial) ? (partial / float(S)) : 0.0f;
    const float scale = safe_rsqrt(mean_sq + epsilon);
    const float4 zv = reinterpret_cast<const float4*>(z + offset)[lane];
    const float4 gv = reinterpret_cast<const float4*>(gamma)[lane];
    reinterpret_cast<float4*>(output + offset)[lane] = make_float4(
        __fmul_rn(__fmul_rn(scale, ov.x), gv.x) * sigmoid(zv.x),
        __fmul_rn(__fmul_rn(scale, ov.y), gv.y) * sigmoid(zv.y),
        __fmul_rn(__fmul_rn(scale, ov.z), gv.z) * sigmoid(zv.z),
        __fmul_rn(__fmul_rn(scale, ov.w), gv.w) * sigmoid(zv.w));
}

__global__ void __launch_bounds__(kGdnPreprocessThreads, 2)
conv_silu(float* __restrict__ history, const float* __restrict__ input,
          const float* __restrict__ weights, float* __restrict__ raw_output,
          float* __restrict__ silu_output, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float values[4] = {history[c * 3], history[c * 3 + 1], history[c * 3 + 2], input[c]};
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) sum += values[tap] * weights[c * 4 + tap];
    // The native SSM kernel adds its zero bias even when there is no bias input.
    sum = __fadd_rn(sum, 0.0f);
    raw_output[c] = sum;
    silu_output[c] = sum / (1.0f + expf(-sum));
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) history[c * 3 + tap] = values[tap + 1];
}

__global__ void __launch_bounds__(kGdnNormThreads, 4)
l2_norm(float* input, float epsilon, float scale_after) {
    __shared__ __align__(16) float sums[kGdnNormThreads / 32];
    static_assert(sizeof(sums) <= kGfx1101MaxLdsBytes,
                  "l2_norm LDS exceeds gfx1101 65536 B/CU budget");
    const int col = threadIdx.x;
    input += size_t(blockIdx.x) * S;
    const float value = input[col];
    const float scale = rms_inv_scale(value, epsilon, sums);
    // Preserve the FP32 store boundary between RMSNorm and ggml_scale.
    const float normalized = __fmul_rn(scale, value);
    input[col] = __fmaf_rn(normalized, scale_after, 0.0f);
}

__global__ void __launch_bounds__(kGdnGateThreads, 4)
beta_sigmoid(float* beta, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) beta[i] = sigmoid(beta[i]);
}

__global__ void __launch_bounds__(kGdnGateThreads, 4)
gate_softplus(const float* __restrict__ alpha, const float* __restrict__ dt,
              const float* __restrict__ ssm_a, float* __restrict__ gate, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float value = __fadd_rn(alpha[i], dt[i]);
    float softplus = value > 20.0f ? value : log1pf(expf(value));   // 1 + e^v loses e^v below ~1e-7
    if (!isfinite(softplus) || fabsf(softplus) < kGdnSubnormalFloor) softplus = 0.0f;
    const float g = softplus * ssm_a[i];
    gate[i] = (isfinite(g) && fabsf(g) >= kGdnSubnormalFloor) ? g : 0.0f;
}

__global__ void __launch_bounds__(kGdnNormThreads, 4)
out_norm(const float* __restrict__ input, const float* __restrict__ z,
         const float* __restrict__ gamma, float* __restrict__ output, float epsilon) {
    __shared__ __align__(16) float sums[kGdnNormThreads / 32];
    static_assert(sizeof(sums) <= kGfx1101MaxLdsBytes,
                  "out_norm LDS exceeds gfx1101 65536 B/CU budget");
    const int col = threadIdx.x;
    const size_t offset = size_t(blockIdx.x) * S;
    const float value = input[offset + col];
    const float scale = rms_inv_scale(value, epsilon, sums);
    // RMSNorm+gamma is one pinned fused operator, followed by sigmoid*mul.
    const float weighted = __fmul_rn(__fmul_rn(scale, value), gamma[col]);
    output[offset + col] = weighted * sigmoid(z[offset + col]);
}

struct Span { const void* pointer; size_t bytes; };
void valid(Span span) {
    const auto address = reinterpret_cast<uintptr_t>(span.pointer);
    if (!span.pointer || address % sizeof(float) || span.bytes > UINTPTR_MAX - address)
        throw std::invalid_argument("native GDN preprocessing requires aligned nonnull valid spans");
}
void disjoint(Span a, Span b) {
    const auto ap = reinterpret_cast<uintptr_t>(a.pointer), bp = reinterpret_cast<uintptr_t>(b.pointer);
    if (ap < bp + b.bytes && bp < ap + a.bytes)
        throw std::invalid_argument("native GDN preprocessing requires disjoint writable spans");
}
void count_and_stream(int64_t count, void* stream) {
    if (!stream || count <= 0 || count > 65535)
        throw std::invalid_argument("native GDN preprocessing requires a stream and count in [1,65535]");
}
void norm_geometry(int64_t rows, int64_t cols, float epsilon, void* stream) {
    count_and_stream(rows, stream);
    if (cols != S || !std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native GDN norm requires width 128 and finite nonnegative epsilon");
}
void check_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}  // namespace

void native_gdn_conv_silu(float* history, const float* input, const float* weights,
                          float* raw_output, float* silu_output, int64_t channels,
                          int64_t d_conv, void* stream) {
    count_and_stream(channels, stream);
    if (d_conv != 4) throw std::invalid_argument("native GDN convolution requires four taps");
    const size_t bytes = size_t(channels) * sizeof(float);
    const Span writable[] = {{history, 3 * bytes}, {raw_output, bytes}, {silu_output, bytes}};
    const Span inputs[] = {{input, bytes}, {weights, 4 * bytes}};
    for (auto span : writable) valid(span);
    for (auto span : inputs) valid(span);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < i; ++j) disjoint(writable[i], writable[j]);
        for (auto span : inputs) disjoint(writable[i], span);
    }
    if (shelf_gdn_opt_enabled() && (channels & 3) == 0 && is_aligned_16(history) && is_aligned_16(input) &&
        is_aligned_16(weights) && is_aligned_16(raw_output) && is_aligned_16(silu_output)) {
        const int channels4 = int(channels >> 2);
        conv_silu_vec4<<<unsigned((channels4 + kGdnPreprocessThreads - 1) / kGdnPreprocessThreads),
                         kGdnPreprocessThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            history, input, weights, raw_output, silu_output, channels4);
    } else {
        conv_silu<<<unsigned((channels + kGdnPreprocessThreads - 1) / kGdnPreprocessThreads),
                    kGdnPreprocessThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            history, input, weights, raw_output, silu_output, int(channels));
    }
    check_launch();
}
void native_gdn_l2_norm(float* input, int64_t rows, int64_t cols, float epsilon, void* stream) {
    norm_geometry(rows, cols, epsilon, stream);
    valid({input, size_t(rows) * S * sizeof(float)});
    if (shelf_gdn_opt_enabled() && is_aligned_16(input)) {
        l2_norm_vec4<<<unsigned(rows), 32, 0, static_cast<cudaStream_t>(stream)>>>(
            input, epsilon / S, 1.0f / sqrtf(float(S)));
    } else {
        l2_norm<<<unsigned(rows), kGdnNormThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            input, epsilon / S, 1.0f / sqrtf(float(S)));
    }
    check_launch();
}
void native_gdn_beta_gate(float* beta, int64_t heads, void* stream) {
    count_and_stream(heads, stream);
    valid({beta, size_t(heads) * sizeof(float)});
    beta_sigmoid<<<unsigned((heads + kGdnGateThreads - 1) / kGdnGateThreads),
                   kGdnGateThreads, 0, static_cast<cudaStream_t>(stream)>>>(beta, int(heads));
    check_launch();
}
void native_gdn_gate(const float* alpha, const float* dt, const float* ssm_a,
                     float* gate, int64_t heads, void* stream) {
    count_and_stream(heads, stream);
    const size_t bytes = size_t(heads) * sizeof(float);
    const Span output{gate, bytes};
    valid(output);
    for (auto input : {Span{alpha, bytes}, Span{dt, bytes}, Span{ssm_a, bytes}}) {
        valid(input);
        disjoint(output, input);
    }
    gate_softplus<<<unsigned((heads + kGdnGateThreads - 1) / kGdnGateThreads),
                    kGdnGateThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, dt, ssm_a, gate, int(heads));
    check_launch();
}
void native_gdn_out_norm(const float* output, const float* z, const float* gamma,
                         float* destination, int64_t heads, int64_t cols,
                         float epsilon, void* stream) {
    norm_geometry(heads, cols, epsilon, stream);
    const size_t bytes = size_t(heads) * S * sizeof(float);
    const Span writable{destination, bytes};
    valid(writable);
    for (auto input : {Span{output, bytes}, Span{z, bytes}, Span{gamma, S * sizeof(float)}}) {
        valid(input);
        disjoint(writable, input);
    }
    if (shelf_gdn_opt_enabled() && is_aligned_16(output) && is_aligned_16(z) && is_aligned_16(gamma) &&
        is_aligned_16(destination)) {
        out_norm_vec4<<<unsigned(heads), 32, 0, static_cast<cudaStream_t>(stream)>>>(
            output, z, gamma, destination, epsilon);
    } else {
        out_norm<<<unsigned(heads), kGdnNormThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            output, z, gamma, destination, epsilon);
    }
    check_launch();
}
}  // namespace strata::kernels
