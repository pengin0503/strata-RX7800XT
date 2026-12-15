// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp; ggml/src/ggml-cuda/{set-rows.cu,norm.cu,rope.cu}.
// RX 7800 XT (gfx1101, Wave32, 60 CUs) exclusive: 128-thread (4 Wave32) exact D-width blocks,
// pure Wave32 DPP reductions, STRATA_HIP_LDS_BARRIER(), and 128-bit float4 tail staging (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/qsa_batch_check.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, R = 4, ROT = 64, THREADS = D;  // 4 full Wave32 wavefronts, zero idle threads
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && R == strata::core::kCompiledGeometry.idx_block && ROT == strata::core::kCompiledGeometry.n_rot,
              "native_qsa_indexer is compiled for core/geometry.hpp");
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
static_assert(sizeof(float) * (D + THREADS / 32) <= kGfx1101MaxLdsBytes, "native_qsa_indexer LDS exceeds gfx1101 64 KB/CU");
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_qsa_indexer gfx1101 path requires Wave32");
#endif

__device__ __forceinline__ float warp_sum(float x) {
    return strata::core::wave32_reduce_sum_f32(x);
}

__device__ __forceinline__ void norm_scale_store(float mean, const float* __restrict__ gamma, float epsilon,
                                                 float* values, float* partials, int d) {
    float square_sum = warp_sum(mean * mean);
    const int lane = d & 31;
    if (lane == 0) partials[d >> 5] = square_sum;
    STRATA_HIP_LDS_BARRIER();
    const float total_sq = (partials[0] + partials[1]) + (partials[2] + partials[3]);
    const float scale = rsqrtf(total_sq / D + epsilon);
    values[d] = scale * mean * __ldg(gamma + d);
    STRATA_HIP_LDS_BARRIER();
}

// TAB (#280, STRATA_ROPE_TABLE=1): the angles from the session's float64 table.
template <bool TAB>
__device__ __forceinline__ float pooled_value(const float* values, int d, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt) {
    float y = values[d];
    if (d < ROT) {
        const int pair = d & (ROT / 2 - 1);
        float c, s;
        const int eff_pos = zero_pos ? 0 : mrope_pos(mtab, rope_pos, pair);
        if (!(TAB && rope_tab_cs(rt, eff_pos, pair, c, s))) {
            const float theta_extrap = eff_pos * powf(theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
        }
        const float a = values[pair], z = values[pair + ROT / 2];
        y = d < ROT / 2 ? a * c - z * s : a * s + z * c;
    }
    return y;
}

template <bool TAB>
__device__ __forceinline__ void append_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                        int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
                        float corr_low, float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt) {
    __shared__ __align__(16) float values[D];
    __shared__ __align__(16) float partials[THREADS / 32];
    const int d = threadIdx.x;
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = __ldg(pos_dev + int64_t(step_idx) * int64_t(pos_stride));
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + std::size_t(step_idx) * D;
            const int slot = pos & (R - 1);
            const float incoming = __half2float(__float2half_rn(__ldg(raw_step + d)));
            if (slot < R - 1) tail[std::size_t(slot) * D + d] = incoming;
            if (pos == 0 || slot == R - 1) {
                float sum = pos == 0 ? incoming : tail[d];
#pragma unroll
                for (int j = 1; j < R; ++j)
                    sum = __fadd_rn(sum, pos == 0 || j == R - 1 ? incoming : tail[std::size_t(j) * D + d]);
                const float mean = __fmaf_rn(0.25f, sum, 0.0f);
                norm_scale_store(mean, gamma, epsilon, values, partials, d);
                const int64_t b = int64_t(pos) / R;
                const int64_t rope_pos64 = pos == 0 ? 0 : int64_t(pos_base) + int64_t(R) * b;
                const int rope_pos = static_cast<int>(rope_pos64);
                const float y = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low,
                                                  corr_high, ext_factor, mscale, mtab, pos == 0, rt);
                pooled[std::size_t(b) * D + d] = y;
                if (pos == 0) dead[d] = y;
                else pooled[std::size_t(b + 1) * D + d] = dead[d];
                if (d == 0 && pos != 0) *block_pos = rope_pos;
            }
        }
        if (n_steps > 1) __syncthreads();
    }
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS, 4) append(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                        int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
                        float corr_low, float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_body<TAB>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos, max_cells,
                     theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS, 4) append_layers(const float* __restrict__ raw0, long long raw_stride, const int32_t* __restrict__ pos_dev,
                              int pos_stride, int n_steps, int pos_base, float epsilon, QsaIndexerLayers L, int max_cells,
                              float theta_scale, float freq_scale, float corr_low, float corr_high, float ext_factor,
                              float mscale, const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = blockIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        const float* src = L.tail_src[i];
        if ((((uintptr_t) tail | (uintptr_t) src) & 15u) == 0) {
            constexpr int kVec4 = ((R - 1) * D) / 4;  // 96 float4s
            if (threadIdx.x < kVec4) {
                reinterpret_cast<float4*>(tail)[threadIdx.x] = __ldg(reinterpret_cast<const float4*>(src) + threadIdx.x);
            }
        } else {
            for (int j = threadIdx.x; j < (R - 1) * D; j += THREADS) tail[j] = src[j];
        }
        __syncthreads();
    }
    append_body<TAB>(raw0 + int64_t(i) * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon, tail,
                     L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low, corr_high,
                     ext_factor, mscale, mtab, rt);
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS, 4) append_first(const float* __restrict__ raw, const float* __restrict__ gamma, float epsilon,
                             float* __restrict__ dead, float* __restrict__ pooled, float theta_scale,
                             float freq_scale, float corr_low, float corr_high, float ext_factor, float mscale,
                             const int32_t* __restrict__ mtab, RopeTab rt) {
    const int d = threadIdx.x;
    __shared__ __align__(16) float values[D];
    __shared__ __align__(16) float partials[THREADS / 32];
    const float incoming = __half2float(__float2half_rn(__ldg(raw + d)));
    float sum = incoming;
#pragma unroll
    for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, incoming);
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    norm_scale_store(mean, gamma, epsilon, values, partials, d);
    const float y = pooled_value<TAB>(values, d, 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale,
                                      mtab, true, rt);
    pooled[d] = y;
    dead[d] = y;
}

template <bool TAB>
__global__ void __launch_bounds__(THREADS, 4) append_blocks(const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, const float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt) {
    const int64_t b = first_block + int64_t(blockIdx.x);
    const int d = threadIdx.x;
    __shared__ __align__(16) float values[D];
    __shared__ __align__(16) float partials[THREADS / 32];
    auto key = [&](int j) -> float {
        const int64_t cell = b * R + j;
        return cell >= p0 ? __half2float(__float2half_rn(__ldg(raw + std::size_t(cell - p0) * D + d)))
                          : __ldg(tail + std::size_t(j) * D + d);
    };
    float sum = key(0);
#pragma unroll
    for (int j = 1; j < R; ++j) sum = __fadd_rn(sum, key(j));
    const float mean = __fmaf_rn(0.25f, sum, 0.0f);
    norm_scale_store(mean, gamma, epsilon, values, partials, d);
    const int64_t rope_pos64 = int64_t(pos_base) + int64_t(R) * b;
    const int rope_pos = static_cast<int>(rope_pos64);
    pooled[std::size_t(b) * D + d] = pooled_value<TAB>(values, d, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                                       ext_factor, mscale, mtab, false, rt);
    if (b == last_block) {
        pooled[std::size_t(b + 1) * D + d] = __ldg(dead + d);
        if (d == 0) *block_pos = rope_pos;
    }
}

__global__ void __launch_bounds__(D, 4) append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    const int64_t last = p0 + n - 1;
    const int64_t cell = last - ((last % R) - s + R) % R;
    if (cell < p0) return;
    tail[std::size_t(s) * D + d] = __half2float(__float2half_rn(__ldg(raw + std::size_t(cell - p0) * D + d)));
}

// Lane 16 (Shelf QSA key cache fusion port to RDNA3 gfx1101): default ON on HIP, opt-out via STRATA_SHELF_KV_FUSE=0.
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

// Shelf qsa_decode_prep_kernel / qsa_key_cache_blocks_kernel Wave32 port:
// 1 Wave32 (32 threads) owns all D=128 elements via strided-by-32 register layout (l, l+32, l+64, l+96).
// - Zero LDS (0 B) and zero barriers (SIMT lockstep across all n_steps).
// - RoPE pair (l, l+32) resides in the same lane's registers -> 2x fewer trig/powf/table lookups.
// - Bit-exact to the 128-thread path: 4-wave sum tree (p0 + p1) + (p2 + p3) is preserved identically.
__device__ __forceinline__ void norm_scale_w32(float m0, float m1, float m2, float m3,
                                               const float* __restrict__ gamma, float epsilon, int l,
                                               float& v0, float& v1, float& v2, float& v3) {
    const float p0 = warp_sum(m0 * m0);
    const float p1 = warp_sum(m1 * m1);
    const float p2 = warp_sum(m2 * m2);
    const float p3 = warp_sum(m3 * m3);
    const float total_sq = (p0 + p1) + (p2 + p3);
    const float scale = rsqrtf(total_sq / D + epsilon);
    v0 = scale * m0 * __ldg(gamma + l);
    v1 = scale * m1 * __ldg(gamma + l + 32);
    v2 = scale * m2 * __ldg(gamma + l + 64);
    v3 = scale * m3 * __ldg(gamma + l + 96);
}

template <bool TAB>
__device__ __forceinline__ void rope_pair_w32(float v0, float v1, int l, int rope_pos, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int32_t* mtab, bool zero_pos,
                                              const RopeTab& rt, float& y0, float& y1) {
    float c, s;
    const int eff_pos = zero_pos ? 0 : mrope_pos(mtab, rope_pos, l);
    if (!(TAB && rope_tab_cs(rt, eff_pos, l, c, s))) {
        const float theta_extrap = eff_pos * powf(theta_scale, float(l));
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, l, c, s);
    }
    y0 = v0 * c - v1 * s;
    y1 = v0 * s + v1 * c;
}

template <bool TAB>
__device__ __forceinline__ void append_w32_body(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                        int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
                        float corr_low, float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, const RopeTab& rt) {
    const int l = (int) threadIdx.x;  // 0..31
    for (int step_idx = 0; step_idx < n_steps; ++step_idx) {
        const int pos = __ldg(pos_dev + int64_t(step_idx) * int64_t(pos_stride));
        if (pos >= 0 && pos < max_cells) {
            const float* raw_step = raw + std::size_t(step_idx) * D;
            const int slot = pos & (R - 1);
            const float in0 = __half2float(__float2half_rn(__ldg(raw_step + l)));
            const float in1 = __half2float(__float2half_rn(__ldg(raw_step + l + 32)));
            const float in2 = __half2float(__float2half_rn(__ldg(raw_step + l + 64)));
            const float in3 = __half2float(__float2half_rn(__ldg(raw_step + l + 96)));
            if (slot < R - 1) {
                float* tdst = tail + std::size_t(slot) * D;
                tdst[l] = in0;
                tdst[l + 32] = in1;
                tdst[l + 64] = in2;
                tdst[l + 96] = in3;
            }
            if (pos == 0 || slot == R - 1) {
                float s0 = pos == 0 ? in0 : tail[l];
                float s1 = pos == 0 ? in1 : tail[l + 32];
                float s2 = pos == 0 ? in2 : tail[l + 64];
                float s3 = pos == 0 ? in3 : tail[l + 96];
#pragma unroll
                for (int j = 1; j < R; ++j) {
                    const float* tsrc = tail + std::size_t(j) * D;
                    s0 = __fadd_rn(s0, pos == 0 || j == R - 1 ? in0 : tsrc[l]);
                    s1 = __fadd_rn(s1, pos == 0 || j == R - 1 ? in1 : tsrc[l + 32]);
                    s2 = __fadd_rn(s2, pos == 0 || j == R - 1 ? in2 : tsrc[l + 64]);
                    s3 = __fadd_rn(s3, pos == 0 || j == R - 1 ? in3 : tsrc[l + 96]);
                }
                const float m0 = __fmaf_rn(0.25f, s0, 0.0f);
                const float m1 = __fmaf_rn(0.25f, s1, 0.0f);
                const float m2 = __fmaf_rn(0.25f, s2, 0.0f);
                const float m3 = __fmaf_rn(0.25f, s3, 0.0f);
                float v0, v1, v2, v3;
                norm_scale_w32(m0, m1, m2, m3, gamma, epsilon, l, v0, v1, v2, v3);
                const int64_t b = int64_t(pos) / R;
                const int64_t rope_pos64 = pos == 0 ? 0 : int64_t(pos_base) + int64_t(R) * b;
                const int rope_pos = static_cast<int>(rope_pos64);
                float y0, y1;
                rope_pair_w32<TAB>(v0, v1, l, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                                   ext_factor, mscale, mtab, pos == 0, rt, y0, y1);
                float* pdst = pooled + std::size_t(b) * D;
                pdst[l] = y0;
                pdst[l + 32] = y1;
                pdst[l + 64] = v2;
                pdst[l + 96] = v3;
                if (pos == 0) {
                    dead[l] = y0;
                    dead[l + 32] = y1;
                    dead[l + 64] = v2;
                    dead[l + 96] = v3;
                } else {
                    float* pnext = pooled + std::size_t(b + 1) * D;
                    pnext[l] = dead[l];
                    pnext[l + 32] = dead[l + 32];
                    pnext[l + 64] = dead[l + 64];
                    pnext[l + 96] = dead[l + 96];
                    if (l == 0) *block_pos = rope_pos;
                }
            }
        }
    }
}

template <bool TAB>
__global__ void __launch_bounds__(32, 8) append_w32(const float* __restrict__ raw, const int32_t* __restrict__ pos_dev,
                        int pos_stride, int n_steps, int pos_base, const float* __restrict__ gamma, float epsilon,
                        float* __restrict__ tail, float* __restrict__ dead, float* __restrict__ pooled,
                        int32_t* __restrict__ block_pos, int max_cells, float theta_scale, float freq_scale,
                        float corr_low, float corr_high, float ext_factor, float mscale,
                        const int32_t* __restrict__ mtab, RopeTab rt) {
    append_w32_body<TAB>(raw, pos_dev, pos_stride, n_steps, pos_base, gamma, epsilon, tail, dead, pooled, block_pos,
                         max_cells, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt);
}

template <bool TAB>
__global__ void __launch_bounds__(32, 8) append_layers_w32(const float* __restrict__ raw0, long long raw_stride,
                              const int32_t* __restrict__ pos_dev, int pos_stride, int n_steps, int pos_base,
                              float epsilon, QsaIndexerLayers L, int max_cells, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt) {
    const int i = (int) blockIdx.x;
    const int l = (int) threadIdx.x;
    float* tail = L.tail[i];
    if (L.tail_src[i] != nullptr) {
        const float* src = L.tail_src[i];
        if ((((uintptr_t) tail | (uintptr_t) src) & 15u) == 0) {
            constexpr int kVec4 = ((R - 1) * D) / 4;  // 96 float4s = 3 x 32
#pragma unroll
            for (int j = l; j < kVec4; j += 32) {
                reinterpret_cast<float4*>(tail)[j] = __ldg(reinterpret_cast<const float4*>(src) + j);
            }
        } else {
            for (int j = l; j < (R - 1) * D; j += 32) tail[j] = src[j];
        }
        __syncthreads();
    }
    append_w32_body<TAB>(raw0 + int64_t(i) * raw_stride, pos_dev, pos_stride, n_steps, pos_base, L.gamma[i], epsilon,
                         tail, L.dead[i], L.pooled[i], L.block_pos[i], max_cells, theta_scale, freq_scale, corr_low,
                         corr_high, ext_factor, mscale, mtab, rt);
}

// Single-launch Shelf qsa_key_cache_blocks_kernel port: fuses append_first + append_blocks + append_tail into 1 launch
// with 1 Wave32 (32 threads) per completed block, 0 B LDS, 0 barriers, and race-free tail update in CTA 0.
template <bool TAB>
__global__ void __launch_bounds__(32, 8) append_batch_shelf_fused_w32(
                              const float* __restrict__ raw, int64_t n, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, float* __restrict__ tail,
                              float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt) {
    const int l = (int) threadIdx.x;  // 0..31
    auto write_dead_from_raw0 = [&](float& y0, float& y1, float& v2, float& v3) {
        const float in0 = __half2float(__float2half_rn(__ldg(raw + l)));
        const float in1 = __half2float(__float2half_rn(__ldg(raw + l + 32)));
        const float in2 = __half2float(__float2half_rn(__ldg(raw + l + 64)));
        const float in3 = __half2float(__float2half_rn(__ldg(raw + l + 96)));
        float s0 = in0, s1 = in1, s2 = in2, s3 = in3;
#pragma unroll
        for (int j = 1; j < R; ++j) {
            s0 = __fadd_rn(s0, in0);
            s1 = __fadd_rn(s1, in1);
            s2 = __fadd_rn(s2, in2);
            s3 = __fadd_rn(s3, in3);
        }
        float v0, v1;
        norm_scale_w32(__fmaf_rn(0.25f, s0, 0.0f), __fmaf_rn(0.25f, s1, 0.0f),
                       __fmaf_rn(0.25f, s2, 0.0f), __fmaf_rn(0.25f, s3, 0.0f),
                       gamma, epsilon, l, v0, v1, v2, v3);
        rope_pair_w32<TAB>(v0, v1, l, 0, theta_scale, freq_scale, corr_low, corr_high,
                           ext_factor, mscale, mtab, true, rt, y0, y1);
        dead[l] = y0;
        dead[l + 32] = y1;
        dead[l + 64] = v2;
        dead[l + 96] = v3;
    };
    auto update_tail = [&]() {
        const int64_t last = p0 + n - 1;
#pragma unroll
        for (int s = 0; s < R - 1; ++s) {
            const int64_t cell = last - ((last % R) - s + R) % R;
            if (cell >= p0) {
                const float* rsrc = raw + std::size_t(cell - p0) * D;
                float* tdst = tail + std::size_t(s) * D;
                tdst[l] = __half2float(__float2half_rn(__ldg(rsrc + l)));
                tdst[l + 32] = __half2float(__float2half_rn(__ldg(rsrc + l + 32)));
                tdst[l + 64] = __half2float(__float2half_rn(__ldg(rsrc + l + 64)));
                tdst[l + 96] = __half2float(__float2half_rn(__ldg(rsrc + l + 96)));
            }
        }
    };

    if (last_block < first_block) {
        if (blockIdx.x == 0) {
            if (p0 == 0) {
                float y0, y1, v2, v3;
                write_dead_from_raw0(y0, y1, v2, v3);
                pooled[l] = y0;
                pooled[l + 32] = y1;
                pooled[l + 64] = v2;
                pooled[l + 96] = v3;
            }
            update_tail();
        }
        return;
    }

    const int64_t b = first_block + int64_t(blockIdx.x);
    auto load_key4 = [&](int j, float& k0, float& k1, float& k2, float& k3) {
        const int64_t cell = b * R + j;
        if (cell >= p0) {
            const float* rsrc = raw + std::size_t(cell - p0) * D;
            k0 = __half2float(__float2half_rn(__ldg(rsrc + l)));
            k1 = __half2float(__float2half_rn(__ldg(rsrc + l + 32)));
            k2 = __half2float(__float2half_rn(__ldg(rsrc + l + 64)));
            k3 = __half2float(__float2half_rn(__ldg(rsrc + l + 96)));
        } else {
            const float* tsrc = tail + std::size_t(j) * D;
            k0 = __ldg(tsrc + l);
            k1 = __ldg(tsrc + l + 32);
            k2 = __ldg(tsrc + l + 64);
            k3 = __ldg(tsrc + l + 96);
        }
    };

    float s0, s1, s2, s3;
    load_key4(0, s0, s1, s2, s3);
#pragma unroll
    for (int j = 1; j < R; ++j) {
        float k0, k1, k2, k3;
        load_key4(j, k0, k1, k2, k3);
        s0 = __fadd_rn(s0, k0);
        s1 = __fadd_rn(s1, k1);
        s2 = __fadd_rn(s2, k2);
        s3 = __fadd_rn(s3, k3);
    }
    // CTA 0 is the only CTA that may read `tail` (when p0 % R != 0); now that all reads finished, update `tail` safely.
    if (blockIdx.x == 0) update_tail();

    float v0, v1, v2, v3;
    norm_scale_w32(__fmaf_rn(0.25f, s0, 0.0f), __fmaf_rn(0.25f, s1, 0.0f),
                   __fmaf_rn(0.25f, s2, 0.0f), __fmaf_rn(0.25f, s3, 0.0f),
                   gamma, epsilon, l, v0, v1, v2, v3);
    const int64_t rope_pos64 = int64_t(pos_base) + int64_t(R) * b;
    const int rope_pos = static_cast<int>(rope_pos64);
    float y0, y1;
    rope_pair_w32<TAB>(v0, v1, l, rope_pos, theta_scale, freq_scale, corr_low, corr_high,
                       ext_factor, mscale, mtab, false, rt, y0, y1);
    float* pdst = pooled + std::size_t(b) * D;
    pdst[l] = y0;
    pdst[l + 32] = y1;
    pdst[l + 64] = v2;
    pdst[l + 96] = v3;
    if (b == last_block) {
        float* pnext = pooled + std::size_t(b + 1) * D;
        if (p0 == 0) {
            float dy0, dy1, dv2, dv3;
            write_dead_from_raw0(dy0, dy1, dv2, dv3);
            pnext[l] = dy0;
            pnext[l + 32] = dy1;
            pnext[l + 64] = dv2;
            pnext[l + 96] = dv3;
        } else {
            pnext[l] = __ldg(dead + l);
            pnext[l + 32] = __ldg(dead + l + 32);
            pnext[l + 64] = __ldg(dead + l + 64);
            pnext[l + 96] = __ldg(dead + l + 96);
        }
        if (l == 0) *block_pos = rope_pos;
    }
}

struct Span { const void* p; std::size_t n; };
struct IndexerRopeCtx { float theta_scale; RopeKernelArgs k; RopeTab rt; const int32_t* mtab; cudaStream_t st; };
IndexerRopeCtx make_rope_ctx(const RopeScaling& scaling, void* stream) {
    return {powf((float) scaling.freq_base, -2.0f / ROT), scaling.kernel_args(ROT),
            rope_table_for(scaling), mrope_table(), static_cast<cudaStream_t>(stream)};
}
#define STRATA_DISPATCH_TAB(HAS_TAB, KERNEL, GRID, BLOCK, ST, ...) \
    do { if (HAS_TAB) KERNEL<true><<<GRID, BLOCK, 0, ST>>>(__VA_ARGS__); \
         else KERNEL<false><<<GRID, BLOCK, 0, ST>>>(__VA_ARGS__); } while (0)
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p)
        throw std::invalid_argument("native QSA indexer requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
void validate_indexer_params(void* stream, const QsaShapes& s, int64_t max_cells, int32_t pos_base,
                             float epsilon, const RopeScaling& scaling, const char* msg) {
    if (!stream || s.idx_dim != D || s.idx_block != R || s.n_rot != ROT ||
        max_cells < 1 || max_cells > INT32_MAX || pos_base < 0 || pos_base % R ||
        int64_t(pos_base) + max_cells > INT32_MAX || !std::isfinite(epsilon) || epsilon <= 0.0f ||
        rope_scaling_invalid(scaling) != nullptr)
        throw std::invalid_argument(msg);
}
void validate_indexer_spans(const float* raw, const int32_t* pos_dev, int pos_stride, int n_steps,
                            const float* gamma, const float* tail, const float* dead, const float* pooled,
                            const int32_t* block_pos, int64_t max_cells) {
    const std::size_t pos_span = (n_steps == 1 || pos_stride <= 0) ? 4 : (std::size_t(n_steps - 1) * std::size_t(pos_stride) + 1) * 4;
    const Span spans[7] = {
        {raw, std::size_t(n_steps) * D * 4}, {pos_dev, pos_span}, {gamma, D * 4},
        {tail, (R - 1) * D * 4}, {dead, D * 4}, {pooled, std::size_t(max_cells / R + 1) * D * 4}, {block_pos, 4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i)
        for (int j = i + 1; j < 7; ++j)
            if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
}
void check_cuda_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace

void native_qsa_indexer_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_indexer_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_qsa_indexer_append_steps(const float* raw, const int32_t* relative_pos_device,
                                     int pos_stride, int n_steps, int32_t pos_base,
                                     const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                                     const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0) return;
    validate_indexer_params(stream, s, max_cells, pos_base, epsilon, scaling,
        "native QSA indexer requires fixed geometry, aligned position base, positive capacity/epsilon, valid frequency/scaling and explicit stream");
    validate_indexer_spans(raw, relative_pos_device, pos_stride, n_steps, gamma, b.tail, b.dead, b.pooled, b.block_pos, max_cells);
    const auto ctx = make_rope_ctx(scaling, stream);
    if (shelf_kv_fuse_enabled()) {
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_w32, 1, 32, ctx.st, raw, relative_pos_device, pos_stride, n_steps, pos_base,
            gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, int(max_cells), ctx.theta_scale, ctx.k.freq_scale,
            ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt);
        check_cuda_launch();
        return;
    }
    STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append, 1, THREADS, ctx.st, raw, relative_pos_device, pos_stride, n_steps, pos_base,
        gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, int(max_cells), ctx.theta_scale, ctx.k.freq_scale,
        ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt);
    check_cuda_launch();
}

void native_qsa_indexer_append_steps_layers(const float* raw0, int64_t raw_stride, const int32_t* relative_pos_device,
                                            int pos_stride, int n_steps, int32_t pos_base, float epsilon,
                                            const QsaIndexerLayers& layers, int n_layers, const QsaShapes& s,
                                            int64_t max_cells, const RopeScaling& scaling, void* stream) {
    if (n_steps <= 0 || n_layers <= 0) return;
    if (n_layers > QsaIndexerLayers::kMax)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    validate_indexer_params(stream, s, max_cells, pos_base, epsilon, scaling,
        "native QSA indexer (layers): bad geometry, layer count or parameters");
    for (int i = 0; i < n_layers; ++i)
        validate_indexer_spans(raw0 + std::size_t(i) * std::size_t(raw_stride), relative_pos_device, pos_stride,
                               n_steps, layers.gamma[i], layers.tail[i], layers.dead[i], layers.pooled[i],
                               layers.block_pos[i], max_cells);
    const auto ctx = make_rope_ctx(scaling, stream);
    if (shelf_kv_fuse_enabled()) {
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_layers_w32, n_layers, 32, ctx.st, raw0, (long long) raw_stride,
            relative_pos_device, pos_stride, n_steps, pos_base, epsilon, layers, int(max_cells), ctx.theta_scale,
            ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt);
        check_cuda_launch();
        return;
    }
    STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_layers, n_layers, THREADS, ctx.st, raw0, (long long) raw_stride,
        relative_pos_device, pos_stride, n_steps, pos_base, epsilon, layers, int(max_cells), ctx.theta_scale,
        ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt);
    check_cuda_launch();
}

void native_qsa_indexer_append(const float* raw, const int32_t* relative_pos_device, int32_t pos_base,
                               const float* gamma, float epsilon, const QsaIndexerBuffers& b,
                               const QsaShapes& s, int64_t max_cells, const RopeScaling& scaling, void* stream) {
    native_qsa_indexer_append_steps(raw, relative_pos_device, 0, 1, pos_base, gamma, epsilon, b, s, max_cells, scaling, stream);
}

void native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream) {
    if (n <= 0) return;
    {
        QsaBatchArgs ca;
        ca.has_stream = stream != nullptr;
        ca.idx_dim = s.idx_dim; ca.idx_block = s.idx_block; ca.n_rot = s.n_rot;
        ca.want_dim = D; ca.want_block = R; ca.want_rot = ROT;
        ca.n = n; ca.p0 = p0; ca.max_cells = max_cells; ca.pos_base = pos_base; ca.epsilon = epsilon;
        ca.rope_problem = rope_scaling_invalid(scaling);
        const std::string why = qsa_batch_problem(ca);
        if (!why.empty()) throw std::invalid_argument(why);
    }
    const auto ctx = make_rope_ctx(scaling, stream);
    const int64_t first = p0 <= R - 1 ? 0 : (p0 - (R - 1) + R - 1) / R;
    const int64_t hi = p0 + n - 1 >= R - 1 ? (p0 + n - 1 - (R - 1)) / R : -1;
    if (shelf_kv_fuse_enabled()) {
        const unsigned grid_blocks = hi >= first ? unsigned(hi - first + 1) : 1u;
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_batch_shelf_fused_w32, grid_blocks, 32, ctx.st,
            raw, n, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, first, hi,
            ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor,
            ctx.k.attn_factor, ctx.mtab, ctx.rt);
        check_cuda_launch();
        return;
    }
    if (p0 == 0)
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_first, 1, THREADS, ctx.st, raw, gamma, epsilon, b.dead, b.pooled,
            ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor,
            ctx.k.attn_factor, ctx.mtab, ctx.rt);
    if (hi >= first)
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_blocks, unsigned(hi - first + 1), THREADS, ctx.st, raw, n, p0, pos_base,
            gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, first, hi, ctx.theta_scale, ctx.k.freq_scale,
            ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt);
    append_tail<<<R - 1, D, 0, ctx.st>>>(raw, n, p0, b.tail);
    check_cuda_launch();
}
} // namespace strata::kernels
