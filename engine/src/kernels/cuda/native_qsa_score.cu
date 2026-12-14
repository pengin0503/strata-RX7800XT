// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{mmf.cuh,mma.cuh,unary.cu,binbcast.cu}.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 100%-lane-active HIP row-parallel scalar_score_kernel (LDS-staged query + 128-bit float4 single-pass),
// 64-bit 1M-context block/cell indexing, and NaN-safe ReLU + shared head-score emitter (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_qsa_score.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int D = 128, HEADS = 4, R = 4, ROWS = 32, WARPS = 2, STRIDE = 36, COMBINE = 68, kHipScoreThreads = 128;
static_assert(D == strata::core::kCompiledGeometry.idx_key_dim && HEADS == strata::core::kCompiledGeometry.idx_q_heads && R == strata::core::kCompiledGeometry.idx_block,
              "native_qsa_score is compiled for core/geometry.hpp");
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_qsa_score RDNA3/RDNA4 path requires Wave32");
#endif
#if defined(__gfx1101__)
#define STRATA_SCORE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_SCORE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

__device__ __forceinline__ float relu_nan_safe(float v) { return (isfinite(v) && v > 0.0f) ? v : 0.0f; }

__device__ __forceinline__ void emit_row_score(const float h[HEADS], const float* __restrict__ bias,
                                               int64_t row, int64_t full, int n, float* __restrict__ cells) {
    float sum = __fadd_rn(__fadd_rn(__fadd_rn(h[0], h[1]), h[2]), h[3]);
    if (bias) sum = __fadd_rn(sum, bias[row]);
    sum = __fadd_rn(sum, row == full && (n % R) ? 1e9f : 0.0f);
    sum = __fadd_rn(sum, 0.0f);
    const int64_t base = row * R, end = (row + 1) * R, n64 = int64_t(n);
    for (int64_t i = base; i < n64 && i < end; ++i) cells[i] = sum;
}

struct TileA { uint32_t x[4]; };
struct TileB { uint32_t x[2]; };
struct TileC { float x[4] = {0.0f, 0.0f, 0.0f, 0.0f}; };
#if !defined(__HIPCC__)
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
__device__ __forceinline__ void load_a(TileA& a, const float* p) {
    const float* src = p + (threadIdx.x % 16) * STRIDE + (threadIdx.x / 16) * 4;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3]) : "l"(src));
}
__device__ __forceinline__ void load_b(TileB& b, const float* p) {
    const float* src = p + (threadIdx.x % 8) * STRIDE + ((threadIdx.x / 8) * 4) % 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.b16 {%0,%1}, [%2];"
        : "=r"(b.x[0]), "=r"(b.x[1]) : "l"(src));
}
__device__ __forceinline__ void mma(TileC& c, const TileA& a, const TileB& b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]));
}
#endif
__global__ STRATA_SCORE_LAUNCH_BOUNDS(64, 1) void score_kernel(
        const float* __restrict__ pooled, const float* __restrict__ query,
        const float* __restrict__ bias, const int32_t* __restrict__ step,
        int max_cells, float* __restrict__ cells) {
    const int n = step[kStepNKv], full = step[kStepNBid];
    if (n < 1 || n > max_cells || step[kStepPos] != n - 1 || full != n / R ||
        step[kStepWidth] != (n < 2051 ? n : 2051)) return;
    const int64_t row0 = int64_t(blockIdx.x) * ROWS;
    if (row0 > full) return;
    const int lane = threadIdx.x, warp = threadIdx.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if (warp != 0) return;
    const int64_t row = row0 + lane;
    if (row > full) return;
    float h[HEADS];
    for (int j = 0; j < HEADS; ++j) {
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc = fmaf(pooled[std::size_t(row) * D + d], query[std::size_t(j) * D + d], acc);
        h[j] = relu_nan_safe(acc);
    }
    emit_row_score(h, bias, row, full, n, cells);
#else
    __shared__ __align__(16) float shared[WARPS * 16 * STRIDE];
    static_assert(sizeof(shared) <= kGfx1101MaxLdsBytes, "score_kernel LDS exceeds 64 KB/CU");
    float* tile = shared + warp * 16 * STRIDE;
    TileC c[2];
    for (int col = warp * 32 + lane; col < D; col += WARPS * 32) {
        TileA a[2][4];
#pragma unroll
        for (int ia = 0; ia < 2; ++ia) {
            __syncwarp(kWarpFullMask);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int64_t row = row0 + ia * 16 + i;
                tile[i * STRIDE + lane] = row <= full ? pooled[std::size_t(row) * D + col] : 0.0f;
            }
            __syncwarp(kWarpFullMask);
#pragma unroll
            for (int k = 0; k < 4; ++k) load_a(a[ia][k], tile + k * 8);
        }
        __syncwarp(kWarpFullMask);
#pragma unroll
        for (int h = 0; h < 8; ++h) tile[h * STRIDE + lane] = h < HEADS ? query[std::size_t(h) * D + col] : 0.0f;
        __syncwarp(kWarpFullMask);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            TileB b; load_b(b, tile + k * 8);
#pragma unroll
            for (int ia = 0; ia < 2; ++ia) mma(c[ia], a[ia][k], b);
        }
    }
    __syncthreads();
#pragma unroll
    for (int ia = 0; ia < 2; ++ia)
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int i = warp * ROWS + ia * 16 + (l / 2) * 8 + lane / 4;
            shared[((lane % 4) * 2 + l % 2) * COMBINE + i] = c[ia].x[l];
        }
    __syncthreads();
    if (warp == 0) {
        const int64_t row = row0 + lane;
        if (row > full) return;
        float h[HEADS];
#pragma unroll
        for (int j = 0; j < HEADS; ++j)
            h[j] = relu_nan_safe(__fadd_rn(__fadd_rn(0.0f, shared[j * COMBINE + lane]), shared[j * COMBINE + ROWS + lane]));
        emit_row_score(h, bias, row, full, n, cells);
    }
#endif
}
#else
// gfx1101 Wave32 row-parallel F32 score kernel:
// Stages query[4][128] (2 KiB LDS) once per 128-thread WG via 128-bit float4 loads (1 float4/thread),
// then streams each row of `pooled` ONCE via 128-bit float4 loads across all 4 heads in exact __fmaf_rn order (Delta-KLD = 0).
__global__ STRATA_SCORE_LAUNCH_BOUNDS(kHipScoreThreads, 4) void scalar_score_kernel(
        const float* __restrict__ pooled, const float* __restrict__ query,
        const float* __restrict__ bias, const int32_t* __restrict__ step,
        int max_cells, float* __restrict__ cells) {
    const int n = step[kStepNKv], full = step[kStepNBid];
    if (n < 1 || n > max_cells || step[kStepPos] != n - 1 || full != n / R ||
        step[kStepWidth] != (n < 2051 ? n : 2051)) return;
    const int64_t row0 = int64_t(blockIdx.x) * kHipScoreThreads;
    if (row0 > full) return;

    __shared__ __align__(16) float s_query[HEADS * D];
    static_assert(sizeof(s_query) <= kGfx1101MaxLdsBytes, "scalar_score_kernel LDS exceeds gfx1101 64 KB/CU");

    const int tid = static_cast<int>(threadIdx.x);
    if ((reinterpret_cast<std::uintptr_t>(query) & 15u) == 0u) {
        // HEADS * D / 4 == 128 == kHipScoreThreads: 1 coalesced 128-bit float4 load per thread.
        reinterpret_cast<float4*>(s_query)[tid] = __ldg(reinterpret_cast<const float4*>(query) + tid);
    } else {
        for (int i = tid; i < HEADS * D; i += kHipScoreThreads) s_query[i] = __ldg(query + i);
    }
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(__gfx1153__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // GFX11 lgkmcnt(0): s_query LDS write only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif

    const int64_t row = row0 + int64_t(tid);
    if (row > full) return;
    const float* p_row = pooled + std::size_t(row) * D;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const float4* q0 = reinterpret_cast<const float4*>(s_query + 0 * D);
    const float4* q1 = reinterpret_cast<const float4*>(s_query + 1 * D);
    const float4* q2 = reinterpret_cast<const float4*>(s_query + 2 * D);
    const float4* q3 = reinterpret_cast<const float4*>(s_query + 3 * D);
    if ((reinterpret_cast<std::uintptr_t>(p_row) & 15u) == 0u) {
        const float4* p4 = reinterpret_cast<const float4*>(p_row);
#pragma unroll 4
        for (int d4 = 0; d4 < D / 4; ++d4) {
            const float4 pv = __ldg(p4 + d4);
            const float4 qv0 = q0[d4];
            const float4 qv1 = q1[d4];
            const float4 qv2 = q2[d4];
            const float4 qv3 = q3[d4];
            acc0 = __fmaf_rn(pv.w, qv0.w, __fmaf_rn(pv.z, qv0.z, __fmaf_rn(pv.y, qv0.y, __fmaf_rn(pv.x, qv0.x, acc0))));
            acc1 = __fmaf_rn(pv.w, qv1.w, __fmaf_rn(pv.z, qv1.z, __fmaf_rn(pv.y, qv1.y, __fmaf_rn(pv.x, qv1.x, acc1))));
            acc2 = __fmaf_rn(pv.w, qv2.w, __fmaf_rn(pv.z, qv2.z, __fmaf_rn(pv.y, qv2.y, __fmaf_rn(pv.x, qv2.x, acc2))));
            acc3 = __fmaf_rn(pv.w, qv3.w, __fmaf_rn(pv.z, qv3.z, __fmaf_rn(pv.y, qv3.y, __fmaf_rn(pv.x, qv3.x, acc3))));
        }
    } else {
#pragma unroll 8
        for (int d = 0; d < D; ++d) {
            const float pv = __ldg(p_row + d);
            acc0 = __fmaf_rn(pv, s_query[0 * D + d], acc0);
            acc1 = __fmaf_rn(pv, s_query[1 * D + d], acc1);
            acc2 = __fmaf_rn(pv, s_query[2 * D + d], acc2);
            acc3 = __fmaf_rn(pv, s_query[3 * D + d], acc3);
        }
    }
    const float h[HEADS] = {relu_nan_safe(acc0), relu_nan_safe(acc1), relu_nan_safe(acc2), relu_nan_safe(acc3)};
    emit_row_score(h, bias, row, full, n, cells);
}
#endif

struct Span { const void* p; std::size_t n; };
void validate(Span s) {
    const auto p = reinterpret_cast<std::uintptr_t>(s.p);
    if (!p || p % 4 || s.n > UINTPTR_MAX - p) throw std::invalid_argument("native QSA score requires aligned bounded spans");
}
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.p), y = reinterpret_cast<std::uintptr_t>(b.p);
    return x < y + b.n && y < x + a.n;
}
} // namespace

void native_qsa_score_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_qsa_score_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_qsa_score(const float* pooled, const float* query, const float* bias,
                      const QsaShapes& s, const int32_t* step, int64_t max_blocks, int64_t max_cells,
                      float* cells, void* stream) {
    if (!stream || s.idx_dim != D || s.idx_n_head != HEADS || s.idx_block != R || s.idx_top_k != 2048 ||
        max_cells < 1 || max_cells > INT32_MAX - 3 || max_blocks != max_cells / R + 1)
        throw std::invalid_argument("native QSA score requires 128dim/4heads/4cells/2048budget, exact capacities and explicit stream");
    const Span spans[] = {{pooled, std::size_t(max_blocks) * D * 4}, {query, HEADS * D * 4},
        {step, kStepCount * 4}, {cells, std::size_t(max_cells) * 4}, {bias, bias ? std::size_t(max_blocks) * 4 : 0}};
    const int count = bias ? 5 : 4;
    for (int i = 0; i < count; ++i) validate(spans[i]);
    for (int i = 0; i < count; ++i)
        for (int j = i + 1; j < count; ++j)
            if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA score spans overlap");
#if defined(__HIPCC__)
    scalar_score_kernel<<<unsigned((max_blocks + kHipScoreThreads - 1) / kHipScoreThreads), kHipScoreThreads, 0,
                          static_cast<cudaStream_t>(stream)>>>(pooled, query, bias, step, int(max_cells), cells);
#else
    score_kernel<<<unsigned((max_blocks + ROWS - 1) / ROWS), dim3(32, WARPS), 0, static_cast<cudaStream_t>(stream)>>>(
        pooled, query, bias, step, int(max_cells), cells);
#endif
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace strata::kernels
