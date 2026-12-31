// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu}.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 64-bit 1M-context row indexing, NaN-safe norm/gate, and unified norm kernel (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction,
// including without limitation the rights to use, copy, modify, merge, publish, distribute,
// sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions: The above copyright notice and this
// permission notice shall be included in all copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_qsa.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

#include "native_qsa_gate.cuh"

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_qsa RDNA3/RDNA4 path requires Wave32");
#endif
#if defined(__gfx1101__)
#define STRATA_QSA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_QSA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

__device__ __forceinline__ float warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    value += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(value), __float_as_int(value), 0x76543210u, 0xfedcba98u, false, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x168, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x164, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x162, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x161, 0xF, 0xF, true));
    return value;
#else
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(kWarpFullMask, value, offset, 32);
    return value;
#endif
}

template <int BlockSize, bool Grouped, bool CacheRow = false>
STRATA_QSA_LAUNCH_BOUNDS(BlockSize, BlockSize <= 256 ? 2 : 1)
__global__ void norm_kernel(const float* input, const float* __restrict__ gamma, float* output,
                            int n_cols, int groups, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t cols = std::size_t(n_cols);
    const std::size_t row_offset = std::size_t(blockIdx.x) * cols;
    input += row_offset;
    output += row_offset;
    if constexpr (Grouped) gamma += std::size_t(blockIdx.x % unsigned(groups)) * cols;
    float partial = 0.0f;
    float cached = 0.0f;
    if constexpr (CacheRow) {
        if (std::size_t(tid) < cols) {
            cached = input[tid];
            partial += cached * cached;
        }
    } else {
        for (std::size_t col = std::size_t(tid); col < cols; col += BlockSize) {
            const float x = input[col];
            partial += x * x;
        }
    }
    __shared__ __align__(16) float sums[32];
    static_assert(sizeof(sums) <= kGfx1101MaxLdsBytes, "native_qsa norm_kernel LDS exceeds gfx1101 64 KB/CU");
    partial = warp_sum(partial);
    if constexpr (BlockSize > 32) {
        const int lane = tid & 31;
        if (lane == 0) sums[tid >> 5] = partial;
        // All reads of input precede this barrier, allowing exact in-place use.
        __syncthreads();
        partial = warp_sum(lane < (BlockSize / 32) ? sums[lane] : 0.0f);
    }
    const float denom = (isfinite(partial) && partial >= 0.0f) ? (partial / n_cols + epsilon) : epsilon;
    const float scale = denom > 0.0f ? rsqrtf(denom) : 0.0f;
    if constexpr (CacheRow) {
        if (std::size_t(tid) < cols) output[tid] = scale * cached * gamma[tid];
    } else {
        for (std::size_t col = std::size_t(tid); col < cols; col += BlockSize)
            output[col] = scale * input[col] * gamma[col];
    }
}

STRATA_QSA_LAUNCH_BOUNDS(256, 2)
__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,
                     int n_head, int head_dim) {
    const std::size_t dim = std::size_t(head_dim), total = std::size_t(n_head) * dim;
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::size_t head = i / dim, channel = i % dim;
    const float raw = q_full[head * 2 * dim + dim + channel];
    output[i] = qsa_gate_value(attn[i], raw);
}

STRATA_QSA_LAUNCH_BOUNDS(256, 2)
__global__ void gate4(const float* attn, const float* __restrict__ q_full, float* output,
                      int n_head, int head_dim) {
    const std::size_t dim = std::size_t(head_dim)/4, total = std::size_t(n_head)*dim;
    const std::size_t i = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i >= total) return;
    const float4 a = reinterpret_cast<const float4*>(attn)[i];
    const float4 r = reinterpret_cast<const float4*>(q_full)[(i/dim)*2*dim+dim+i%dim];
    reinterpret_cast<float4*>(output)[i] = make_float4(qsa_gate_value(a.x,r.x),qsa_gate_value(a.y,r.y),
                                                     qsa_gate_value(a.z,r.z),qsa_gate_value(a.w,r.w));
}
bool opt_in(const char* name) {
    const char* v = std::getenv(name); return v && std::strcmp(v,"1") == 0;
}
std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 ||
        std::uint64_t(cols) * std::uint64_t(rows) > std::uint64_t(SIZE_MAX / sizeof(float)))
        throw std::invalid_argument("native QSA requires positive bounded dimensions");
    return std::size_t(cols) * std::size_t(rows);
}
bool valid(const void* ptr, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return ptr && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes,
             float* output, void* stream) {
    if (!stream || !valid(input, in_bytes) || !valid(weight, weight_bytes) || !valid(output, in_bytes) ||
        overlap(input, in_bytes, weight, weight_bytes) || overlap(output, in_bytes, weight, weight_bytes) ||
        (input != output && overlap(input, in_bytes, output, in_bytes)))
        throw std::invalid_argument("native QSA requires a stream, aligned spans, and disjoint buffers or exact input/output alias");
}
void check_launch() {
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("native QSA launch: ") + cudaGetErrorString(result));
}

template <bool Grouped>
void launch_norm(const float* input, const float* gamma, float* output,
                 int n_cols, int groups, int n_rows, float epsilon, void* stream) {
    if (Grouped && groups < 1) throw std::invalid_argument("native QSA requires positive bounded dimensions");
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
    const std::size_t gamma_bytes = elements(n_cols, Grouped ? groups : 1) * 4;
    buffers(input, count * 4, gamma, gamma_bytes, output, stream);
    const auto st = static_cast<cudaStream_t>(stream);
    const bool cache_row = opt_in("STRATA_NATIVE_QSA_NORM_REG_CACHE");
    if (cache_row && n_cols <= 256)
        norm_kernel<256, Grouped, true><<<unsigned(n_rows), 256, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
    else if (cache_row && n_cols == 1024)
        norm_kernel<1024, Grouped, true><<<unsigned(n_rows), 1024, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
    else if (n_cols < 1024)
        norm_kernel<256, Grouped><<<unsigned(n_rows), 256, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
    else
        norm_kernel<1024, Grouped><<<unsigned(n_rows), 1024, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
    check_launch();
}
} // namespace

void native_qsa_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream) {
    launch_norm<false>(input, gamma, output, n_cols, 1, n_rows, epsilon, stream);
}
void native_qsa_rms_norm_grouped(const float* input, const float* gamma, float* output,
                                 int n_cols, int groups, int n_rows, float epsilon, void* stream) {
    launch_norm<true>(input, gamma, output, n_cols, groups, n_rows, epsilon, stream);
}
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream) {
    const auto count = elements(head_dim, n_head);
    const bool vector = opt_in("STRATA_NATIVE_QSA_GATE_VECTOR4");
    const bool vec = vector && head_dim % 4 == 0 &&
        ((reinterpret_cast<std::uintptr_t>(attn)|reinterpret_cast<std::uintptr_t>(q_full)|
          reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0;
    const std::size_t grid = ((vec ? count/4 : count)-1)/256+1;
    if (count > SIZE_MAX/8 || grid > INT32_MAX)
        throw std::invalid_argument("native QSA gate span/grid exceeds representable size");
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    if (vec)
        gate4<<<unsigned(grid),256,0,static_cast<cudaStream_t>(stream)>>>(attn,q_full,output,n_head,head_dim);
    else
        gate<<<unsigned(grid),256,0,static_cast<cudaStream_t>(stream)>>>(attn,q_full,output,n_head,head_dim);
    check_launch();
}
} // namespace strata::kernels
