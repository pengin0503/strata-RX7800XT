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
#include <limits>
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

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_gdn_preprocess RDNA3/RDNA4 path requires Wave32");
#endif

__device__ __forceinline__ float warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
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

__device__ __forceinline__ float sigmoid(float value) {
    const float s = 1.0f / (1.0f + expf(-value));
    return isfinite(s) ? s : 0.0f;
}

template<bool RAW>
__global__ void __launch_bounds__(kGdnPreprocessThreads, 2)
conv_silu(float* __restrict__ history, const float* __restrict__ input,
          const float* __restrict__ weights, float* __restrict__ raw_output,
          float* __restrict__ silu_output, int64_t channels) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float values[4] = {history[c * 3], history[c * 3 + 1], history[c * 3 + 2], input[c]};
    float sum = 0.0f;
#pragma unroll
    for (int tap = 0; tap < 4; ++tap) sum += values[tap] * weights[c * 4 + tap];
    // The native SSM kernel adds its zero bias even when there is no bias input.
    sum = __fadd_rn(sum, 0.0f);
    if constexpr (RAW) raw_output[c] = sum;
    silu_output[c] = isfinite(sum) ? (sum / (1.0f + expf(-sum))) : (isnan(sum) ? sum : (sum > 0.0f ? sum : 0.0f));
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
beta_sigmoid(float* beta, int64_t count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) beta[i] = sigmoid(beta[i]);
}

template<bool BETA>
__global__ void __launch_bounds__(kGdnGateThreads, 4)
gate_softplus(const float* __restrict__ alpha, const float* __restrict__ dt,
              const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t count,
              float* __restrict__ beta = nullptr) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if constexpr (BETA) beta[i] = sigmoid(beta[i]);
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
unsigned count_grid(int64_t count, int work_per_block, void* stream) {
    if (!stream || count <= 0)
        throw std::invalid_argument("native GDN preprocessing requires an ordered stream and positive count");
    const int64_t blocks = (count - 1) / work_per_block + 1;
    if (blocks > INT32_MAX)
        throw std::invalid_argument("native GDN preprocessing exceeds GPU X-grid capacity");
    return unsigned(blocks);
}
size_t span_bytes(int64_t count, size_t width) {
    if (count <= 0 || uint64_t(count) > SIZE_MAX / width)
        throw std::invalid_argument("native GDN preprocessing span size overflow");
    return size_t(count) * width;
}
void norm_geometry(int64_t rows, int64_t cols, float epsilon, void* stream) {
    count_grid(rows, 1, stream);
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
    const unsigned blocks = count_grid(channels, kGdnPreprocessThreads, stream);
    if (d_conv != 4) throw std::invalid_argument("native GDN convolution requires four taps");
    const size_t bytes = span_bytes(channels, sizeof(float));
    span_bytes(channels, 4 * sizeof(float));
    const Span writable[] = {{history, 3 * bytes}, {silu_output, bytes}, {raw_output, bytes}};
    const int n_writable = raw_output ? 3 : 2;
    const Span inputs[] = {{input, bytes}, {weights, 4 * bytes}};
    for (int i = 0; i < n_writable; ++i) valid(writable[i]);
    for (auto span : inputs) valid(span);
    for (int i = 0; i < n_writable; ++i) {
        for (int j = 0; j < i; ++j) disjoint(writable[i], writable[j]);
        for (auto span : inputs) disjoint(writable[i], span);
    }
    (raw_output ? conv_silu<true> : conv_silu<false>)<<<blocks,
                kGdnPreprocessThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        history, input, weights, raw_output, silu_output, channels);
    check_launch();
}
void native_gdn_l2_norm(float* input, int64_t rows, int64_t cols, float epsilon, void* stream) {
    norm_geometry(rows, cols, epsilon, stream);
    valid({input, span_bytes(rows, S * sizeof(float))});
    l2_norm<<<unsigned(rows), kGdnNormThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        input, epsilon / S, 1.0f / sqrtf(float(S)));
    check_launch();
}
void native_gdn_beta_gate(float* beta, int64_t heads, void* stream) {
    const unsigned blocks = count_grid(heads, kGdnGateThreads, stream);
    valid({beta, span_bytes(heads, sizeof(float))});
    beta_sigmoid<<<blocks, kGdnGateThreads, 0, static_cast<cudaStream_t>(stream)>>>(beta, heads);
    check_launch();
}
void native_gdn_gate(const float* alpha, const float* dt, const float* ssm_a,
                     float* gate, int64_t heads, void* stream) {
    const unsigned blocks = count_grid(heads, kGdnGateThreads, stream);
    const size_t bytes = span_bytes(heads, sizeof(float));
    const Span output{gate, bytes};
    valid(output);
    for (auto input : {Span{alpha, bytes}, Span{dt, bytes}, Span{ssm_a, bytes}}) {
        valid(input);
        disjoint(output, input);
    }
    gate_softplus<false><<<blocks, kGdnGateThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, dt, ssm_a, gate, heads);
    check_launch();
}
bool native_gdn_preprocess_fusion_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("STRATA_NATIVE_GDN_PREPROCESS_FUSE");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return enabled;
}
void native_gdn_beta_and_gate(float* beta, const float* alpha, const float* dt,
                              const float* ssm_a, float* gate, int64_t heads, void* stream) {
    const unsigned blocks = count_grid(heads, kGdnGateThreads, stream);
    const size_t bytes = span_bytes(heads, sizeof(float));
    const Span b{beta, bytes}, g{gate, bytes};
    valid(b); valid(g); disjoint(b, g);
    for (auto input : {Span{alpha, bytes}, Span{dt, bytes}, Span{ssm_a, bytes}}) {
        valid(input); disjoint(b, input); disjoint(g, input);
    }
    gate_softplus<true><<<blocks, kGdnGateThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, dt, ssm_a, gate, heads, beta);
    check_launch();
}
void native_gdn_out_norm(const float* output, const float* z, const float* gamma,
                         float* destination, int64_t heads, int64_t cols,
                         float epsilon, void* stream) {
    norm_geometry(heads, cols, epsilon, stream);
    const size_t bytes = span_bytes(heads, S * sizeof(float));
    const Span writable{destination, bytes};
    valid(writable);
    for (auto input : {Span{output, bytes}, Span{z, bytes}, Span{gamma, S * sizeof(float)}}) {
        valid(input);
        disjoint(writable, input);
    }
    out_norm<<<unsigned(heads), kGdnNormThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        output, z, gamma, destination, epsilon);
    check_launch();
}
}  // namespace strata::kernels
