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
#include <limits>
#include <stdexcept>
#include <string>

#include "strata/core/hip_wave32_primitives.cuh"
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
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_qsa RDNA3/RDNA4 path requires Wave32");
#endif
#if defined(__gfx1101__)
#define STRATA_QSA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_QSA_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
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
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(kWarpFullMask, value, offset, 32);
    return value;
#endif
}

template <int BlockSize, bool Grouped>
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
    for (std::size_t col = std::size_t(tid); col < cols; col += BlockSize) {
        const float x = input[col];
        partial += x * x;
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
    for (std::size_t col = std::size_t(tid); col < cols; col += BlockSize)
        output[col] = scale * input[col] * gamma[col];
}

// Lane 16 (Shelf Wave32 RMSNorm + vectorized gate port to RDNA3 gfx1101): default ON on HIP, opt-out via STRATA_SHELF_KV_FUSE=0.
bool shelf_kv_fuse_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_SHELF_KV_FUSE");
        if (e == nullptr || e[0] == '\0') {
            v = 1;
        } else {
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            v = (end != e && parsed == 0) ? 0 : 1;
        }
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
#else
    return false;
#endif
}

// Shelf qsa_decode_prep_kernel Wave32 single-wave RMSNorm: 32 threads x VecPerLane float4s (128 or 256 cols).
// Zero LDS, zero barriers, zero second global read of `input`, 128-bit coalesced global_load_b128 / store_b128.
template <int VecPerLane, bool Grouped>
STRATA_QSA_LAUNCH_BOUNDS(32, 8)
__global__ void norm_kernel_w32_vec4(const float* input, const float* __restrict__ gamma, float* output,
                                     int n_cols, int groups, float epsilon) {
    const int lane = (int) threadIdx.x;
    const std::size_t cols4 = std::size_t(n_cols) >> 2;
    const std::size_t row_off4 = std::size_t(blockIdx.x) * cols4;
    const float4* in4 = reinterpret_cast<const float4*>(input) + row_off4;
    float4* out4 = reinterpret_cast<float4*>(output) + row_off4;
    const float4* g4 = reinterpret_cast<const float4*>(gamma) +
                       (Grouped ? (std::size_t(blockIdx.x % unsigned(groups)) * cols4) : 0u);
    float4 x[VecPerLane];
    float partial = 0.0f;
#pragma unroll
    for (int k = 0; k < VecPerLane; ++k) {
        const float4 v = __ldg(in4 + k * 32 + lane);
        x[k] = v;
        const float s0 = __fmaf_rn(v.z, v.z, v.x * v.x);
        const float s1 = __fmaf_rn(v.w, v.w, v.y * v.y);
        partial += (s0 + s1);
    }
    partial = warp_sum(partial);
    const float denom = (isfinite(partial) && partial >= 0.0f) ? (partial / n_cols + epsilon) : epsilon;
    const float scale = denom > 0.0f ? rsqrtf(denom) : 0.0f;
#pragma unroll
    for (int k = 0; k < VecPerLane; ++k) {
        const float4 gw = __ldg(g4 + k * 32 + lane);
        const float4 v = x[k];
        out4[k * 32 + lane] = make_float4(scale * v.x * gw.x, scale * v.y * gw.y,
                                          scale * v.z * gw.z, scale * v.w * gw.w);
    }
}

// Vectorized float4 RMSNorm for wide rows (n_cols >= 512, n_cols % 4 == 0) using STRATA_HIP_LDS_BARRIER().
template <int BlockSize, bool Grouped>
STRATA_QSA_LAUNCH_BOUNDS(BlockSize, BlockSize <= 256 ? 2 : 1)
__global__ void norm_kernel_vec4(const float* input, const float* __restrict__ gamma, float* output,
                                 int n_cols, int groups, float epsilon) {
    const int tid = (int) threadIdx.x;
    const std::size_t cols4 = std::size_t(n_cols) >> 2;
    const std::size_t row_off4 = std::size_t(blockIdx.x) * cols4;
    const float4* in4 = reinterpret_cast<const float4*>(input) + row_off4;
    float4* out4 = reinterpret_cast<float4*>(output) + row_off4;
    const float4* g4 = reinterpret_cast<const float4*>(gamma) +
                       (Grouped ? (std::size_t(blockIdx.x % unsigned(groups)) * cols4) : 0u);
    float partial = 0.0f;
    for (std::size_t c = std::size_t(tid); c < cols4; c += BlockSize) {
        const float4 v = __ldg(in4 + c);
        const float s0 = __fmaf_rn(v.z, v.z, v.x * v.x);
        const float s1 = __fmaf_rn(v.w, v.w, v.y * v.y);
        partial += (s0 + s1);
    }
    __shared__ __align__(16) float sums[32];
    partial = warp_sum(partial);
    if constexpr (BlockSize > 32) {
        const int lane = tid & 31;
        if (lane == 0) sums[tid >> 5] = partial;
        STRATA_HIP_LDS_BARRIER();
        partial = warp_sum(lane < (BlockSize / 32) ? sums[lane] : 0.0f);
    }
    const float denom = (isfinite(partial) && partial >= 0.0f) ? (partial / n_cols + epsilon) : epsilon;
    const float scale = denom > 0.0f ? rsqrtf(denom) : 0.0f;
    for (std::size_t c = std::size_t(tid); c < cols4; c += BlockSize) {
        const float4 v = __ldg(in4 + c);
        const float4 gw = __ldg(g4 + c);
        out4[c] = make_float4(scale * v.x * gw.x, scale * v.y * gw.y,
                              scale * v.z * gw.z, scale * v.w * gw.w);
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

// Vectorized 128-bit float4 gate apply (bit-exact Delta-KLD = 0.0, 4x fewer memory transactions).
STRATA_QSA_LAUNCH_BOUNDS(256, 2)
__global__ void gate_vec4(const float* attn, const float* __restrict__ q_full, float* output,
                          int n_head, int head_dim) {
    const std::size_t dim4 = std::size_t(head_dim) >> 2;
    const std::size_t total4 = std::size_t(n_head) * dim4;
    const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total4) return;
    const std::size_t head = idx / dim4;
    const std::size_t ch4 = idx - head * dim4;
    const float4 a = __ldg(reinterpret_cast<const float4*>(attn) + idx);
    const float4 g = __ldg(reinterpret_cast<const float4*>(q_full) + (head * 2 * dim4 + dim4 + ch4));
    reinterpret_cast<float4*>(output)[idx] = make_float4(
        qsa_gate_value(a.x, g.x), qsa_gate_value(a.y, g.y),
        qsa_gate_value(a.z, g.z), qsa_gate_value(a.w, g.w));
}

std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 ||
        std::uint64_t(cols) * std::uint64_t(rows) > std::uint64_t(std::numeric_limits<int>::max()))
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
    const std::size_t gamma_bytes = std::size_t(n_cols) * (Grouped ? std::size_t(groups) : std::size_t(1)) * 4;
    buffers(input, count * 4, gamma, gamma_bytes, output, stream);
    const auto st = static_cast<cudaStream_t>(stream);
    const bool align16 =
        (((reinterpret_cast<std::uintptr_t>(input) | reinterpret_cast<std::uintptr_t>(gamma) |
           reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0u);
    if (shelf_kv_fuse_enabled() && align16 && (n_cols & 3) == 0) {
        if (n_cols == 128) {
            norm_kernel_w32_vec4<1, Grouped><<<unsigned(n_rows), 32, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
            check_launch();
            return;
        }
        if (n_cols == 256) {
            norm_kernel_w32_vec4<2, Grouped><<<unsigned(n_rows), 32, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
            check_launch();
            return;
        }
        if (n_cols >= 512) {
            norm_kernel_vec4<256, Grouped><<<unsigned(n_rows), 256, 0, st>>>(input, gamma, output, n_cols, groups, epsilon);
            check_launch();
            return;
        }
    }
    if (n_cols < 1024)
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
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    const bool align16 =
        (((reinterpret_cast<std::uintptr_t>(attn) | reinterpret_cast<std::uintptr_t>(q_full) |
           reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0u);
    if (shelf_kv_fuse_enabled() && align16 && (head_dim & 3) == 0) {
        const std::size_t total4 = count >> 2;
        gate_vec4<<<unsigned((total4 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output, n_head, head_dim);
        check_launch();
        return;
    }
    gate<<<unsigned((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output, n_head, head_dim);
    check_launch();
}
} // namespace strata::kernels
