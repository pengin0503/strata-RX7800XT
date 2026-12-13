// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu}.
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

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
static_assert(N == strata::core::kCompiledGeometry.n_embd && H == strata::core::kCompiledGeometry.hc, "native_ple_postops is compiled for core/geometry.hpp");
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_ple_postops requires gfx1101 Wave32");
#endif
__device__ __forceinline__ float warp_sum(float x) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    x += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210u, 0xfedcba98u, false, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x168, 0xF, 0xF, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x164, 0xF, 0xF, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x162, 0xF, 0xF, false));
    x += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x161, 0xF, 0xF, false));
    return x;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffull, x, offset, 32);
    return x;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
#endif
}
__device__ __forceinline__ void ple_lds_barrier() {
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
template<bool FastAct>
__device__ __forceinline__ float silu_ple_op(float x) {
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
__global__ void __launch_bounds__(512, 2) gate_kernel(const float* key, const float* query, float* gate, float scale) {
    // SUM_ROWS selects 512 threads for four rows on the target GPU. Preserve
    // its eight partial lanes (or more when N > 4096) and materialized MUL rounding (never a dot FMA).
    constexpr int kLanes = (N > 4096) ? ((N + 511) / 512) : 8;
    float sums[kLanes] = {};
    const size_t row_off = size_t(blockIdx.x) * N;
#pragma unroll
    for (int j = 0; j < kLanes; ++j) {
        const int d = threadIdx.x + j * 512;
        const float p = d < N ? __fmul_rn(key[row_off + d], query[row_off + d]) : 0.0f;
        sums[j] += p;
    }
    float sum = 0;
#pragma unroll
    for (int j = 0; j < kLanes; ++j) sum += sums[j];
    __shared__ float partials[32];
    sum = warp_sum(sum);
    const int lane = threadIdx.x & 31;
    if (!lane) partials[threadIdx.x >> 5] = sum;
    ple_lds_barrier();
    if (threadIdx.x < 32) {
        sum = lane < 16 ? partials[lane] : 0.0f;
        sum = warp_sum(sum);
        if (threadIdx.x == 0) {
            const float s = __fmaf_rn(scale, sum, 0.0f); // ggml SCALE's zero bias
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = float((s > 0.0f) - (s < 0.0f));
            gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
        }
    }
}
__global__ void __launch_bounds__(256, 4) broadcast_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) gated[i] = __fmul_rn(value[i % N], gate[i / N]);
}
__global__ void __launch_bounds__(256, 4) broadcast_vec4_kernel(const float4* __restrict__ value4, const float* __restrict__ gate, float4* __restrict__ gated4) {
    constexpr int N4 = (N >= 4) ? (N / 4) : 1, D4 = (D >= 4) ? (D / 4) : 1;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 < D4) {
        const float4 v = value4[i4 % N4];
        const float g = __ldg(gate + (i4 / N4));
        gated4[i4] = make_float4(__fmul_rn(v.x, g), __fmul_rn(v.y, g), __fmul_rn(v.z, g), __fmul_rn(v.w, g));
    }
}
template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_kernel(const float* __restrict__ history, const float* __restrict__ normalized,
                                    const uint16_t* __restrict__ weights, const float* hidden,
                                    const float* __restrict__ gated, float* __restrict__ conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0;
    uint16_t w_taps[4];
    if ((reinterpret_cast<uintptr_t>(weights) & 7u) == 0u) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(weights) + c);
        w_taps[0] = (uint16_t) (w2.x & 0xffffu);
        w_taps[1] = (uint16_t) (w2.x >> 16);
        w_taps[2] = (uint16_t) (w2.y & 0xffffu);
        w_taps[3] = (uint16_t) (w2.y >> 16);
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) w_taps[k] = weights[size_t(c) * 4 + k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[size_t(c) * HISTORY + 3 * k];
        const float w = __half2float(__ushort_as_half(w_taps[k]));
        const float term = __fmul_rn(x, w);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = silu_ple_op<FastAct>(sum);
    conv[c] = activation;
    // Exact hidden/result alias is safe: each thread owns one element.
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}
// ---- the batch: T tokens, the same arithmetic per element as the kernels above
// weighted_rms_norm (native_gr_norm.cu) with the gamma row repeating every H rows (one token's H groups)
__global__ void __launch_bounds__(1024, 1) rms_rep_kernel(const float* input, const float* __restrict__ gamma,
                               float* output) {
    constexpr int BlockSize = 1024;             // native_gr_rms_norm_weighted's choice for 2560 columns
    constexpr int kRegs = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float vals[kRegs];
    float partial = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        const float value = col < N ? input[col] : 0.0f;
        vals[r] = value;
        partial += value * value;
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / N;
    const float denom = mean + NG_RMS_EPS;
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        if (col < N) output[col] = scale * vals[r] * __ldg(gamma + col);
    }
}
// rms_rep_kernel with the column count as a RUN-TIME divisor, as weighted_rms_norm<1024> (native_gr_rms_norm_weighted,
// the per-token path) divides: under --use_fast_math a division by the constant N may become a multiplication by its
// rounded reciprocal, which is not bitwise the run-time division.
__global__ void __launch_bounds__(1024, 1) rms_rep_rt_kernel(const float* input, const float* __restrict__ gamma,
                                  float* output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int kRegCap = 4;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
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
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = (lane < BlockSize / 32) ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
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
        for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * __ldg(gamma + col);
    }
}
__global__ void __launch_bounds__(256, 4) broadcast_batch_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i % D;
    gated[i] = __fmul_rn(value[t * N + d % N], gate[t * H + d / N]);
}
__global__ void __launch_bounds__(256, 4) broadcast_batch_vec4_kernel(const float4* __restrict__ value4, const float* __restrict__ gate, float4* __restrict__ gated4, int T) {
    constexpr int N4 = (N >= 4) ? (N / 4) : 1, D4 = (D >= 4) ? (D / 4) : 1;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 >= size_t(T) * D4) return;
    const size_t t = i4 / D4, d4 = i4 % D4;
    const float4 v = value4[t * N4 + d4 % N4];
    const float g = __ldg(gate + (t * H + d4 / N4));
    gated4[i4] = make_float4(__fmul_rn(v.x, g), __fmul_rn(v.y, g), __fmul_rn(v.z, g), __fmul_rn(v.w, g));
}
// the dilated conv (taps 9, 6, 3 tokens back and this one) and the residual; a tap before the chunk reads the history
template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_batch_kernel(const float* __restrict__ history, const float* __restrict__ normalized, const uint16_t* __restrict__ weights,
                                           float* __restrict__ hidden, const float* __restrict__ gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i % D);
    float sum = 0;
    uint16_t w_taps[4];
    if ((reinterpret_cast<uintptr_t>(weights) & 7u) == 0u) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(weights) + c);
        w_taps[0] = (uint16_t) (w2.x & 0xffffu);
        w_taps[1] = (uint16_t) (w2.x >> 16);
        w_taps[2] = (uint16_t) (w2.y & 0xffffu);
        w_taps[3] = (uint16_t) (w2.y >> 16);
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) w_taps[k] = weights[c * 4 + k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;             // the token this tap reads (k == 3: this one)
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float wk = __half2float(__ushort_as_half(w_taps[k]));
        const float term = __fmul_rn(x, wk);
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = silu_ple_op<FastAct>(sum);
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}
// the history after the chunk: the last nine normalized rows (older ones from the history when T < 9)
__global__ void __launch_bounds__(256, 4) history_batch_kernel(float* __restrict__ history, const float* __restrict__ normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

// history_batch_kernel that also writes the history after each of the T tokens (`snap`, T x 9 x 10240): pure copies,
// the values T history advances (ple_history_advance) leave
__global__ void __launch_bounds__(256, 4) history_batch_snap_kernel(float* __restrict__ history, const float* __restrict__ normalized, int T, float* __restrict__ snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;      // after t + 1 advances row r holds token p, or an older row
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    native_gr_rms_norm_weighted(projected_key,w.norm_key,b.key,N,H,NG_RMS_EPS,stream);
    native_gr_rms_norm_weighted(hidden,w.norm_query,b.query,N,H,NG_RMS_EPS,stream);
    auto st = static_cast<cudaStream_t>(stream);
    gate_kernel<<<H,512,0,st>>>(b.key,b.query,b.gate,1.0f / std::sqrt(float(N)));
    if ((N & 3) == 0 && (D & 3) == 0 && ((reinterpret_cast<uintptr_t>(value) | reinterpret_cast<uintptr_t>(b.gated)) & 15u) == 0u) {
        broadcast_vec4_kernel<<<unsigned((D / 4 + 255) / 256), 256, 0, st>>>(
            reinterpret_cast<const float4*>(value), b.gate, reinterpret_cast<float4*>(b.gated));
    } else {
        broadcast_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(value, b.gate, b.gated);
    }
    launch_check();
    native_gr_rms_norm_weighted(b.gated, w.norm_conv, b.normalized, N, H, NG_RMS_EPS, stream);
    if (universal_fused_act_enabled())
        conv_residual_kernel<true><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    else
        conv_residual_kernel<false><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops batch: null input or empty batch");
    if (size_t(T) * H > std::numeric_limits<unsigned>::max() ||
        (size_t(T) * D + 255) / 256 > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("native PLE postops batch: batch size overflows grid dimensions");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key);
    rms_rep_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    if ((N & 3) == 0 && (D & 3) == 0 && ((reinterpret_cast<uintptr_t>(value) | reinterpret_cast<uintptr_t>(gated)) & 15u) == 0u) {
        const unsigned blocks4 = unsigned((size_t(T) * (D / 4) + 255) / 256);
        broadcast_batch_vec4_kernel<<<blocks4, 256, 0, st>>>(
            reinterpret_cast<const float4*>(value), gate, reinterpret_cast<float4*>(gated), T);
    } else {
        broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    }
    rms_rep_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm);
    if (universal_fused_act_enabled())
        conv_residual_batch_kernel<true><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    else
        conv_residual_batch_kernel<false><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate || !snap ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops batch (snapshots): null input or empty batch");
    if (size_t(T) * H > std::numeric_limits<unsigned>::max() ||
        (size_t(T) * D + 255) / 256 > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("native PLE postops batch (snapshots): batch size overflows grid dimensions");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(key, w.norm_key, key, N, NG_RMS_EPS);
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    if ((N & 3) == 0 && (D & 3) == 0 && ((reinterpret_cast<uintptr_t>(value) | reinterpret_cast<uintptr_t>(gated)) & 15u) == 0u) {
        const unsigned blocks4 = unsigned((size_t(T) * (D / 4) + 255) / 256);
        broadcast_batch_vec4_kernel<<<blocks4, 256, 0, st>>>(
            reinterpret_cast<const float4*>(value), gate, reinterpret_cast<float4*>(gated), T);
    } else {
        broadcast_batch_kernel<<<blocks, 256, 0, st>>>(value, gate, gated, T);
    }
    rms_rep_rt_kernel<<<rows, 1024, 0, st>>>(gated, w.norm_conv, query_norm, N, NG_RMS_EPS);
    if (universal_fused_act_enabled())
        conv_residual_batch_kernel<true><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    else
        conv_residual_batch_kernel<false><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_snap_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, snap);
    launch_check();
}
} // namespace strata::kernels
