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
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>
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
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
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

#if defined(__HIPCC__) && defined(__linux__)
#include "swift_qsa_index.cuh"
#endif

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

template <bool TAB, bool FUSE_TAIL = false>
__global__ void __launch_bounds__(THREADS, 4) append_blocks(const float* __restrict__ raw, int64_t p0, int pos_base,
                              const float* __restrict__ gamma, float epsilon, float* __restrict__ tail,
                              const float* __restrict__ dead, float* __restrict__ pooled, int32_t* __restrict__ block_pos,
                              int64_t first_block, int64_t last_block, float theta_scale, float freq_scale,
                              float corr_low, float corr_high, float ext_factor, float mscale,
                              const int32_t* __restrict__ mtab, RopeTab rt, QsaTailWritePlan tail_plan) {
    const int64_t b = first_block + int64_t(blockIdx.x);
    const int d = threadIdx.x;
    __shared__ __align__(16) float values[D];
    __shared__ __align__(16) float partials[THREADS / 32];
    auto key = [&](int j) -> float {
        const int64_t cell = b * R + j;
        const float v = cell >= p0 ? __half2float(__float2half_rn(__ldg(raw + std::size_t(cell - p0) * D + d)))
                                   : __ldg(tail + std::size_t(j) * D + d);
        if constexpr (FUSE_TAIL) {
            if (j < R - 1 && b == tail_plan.owner && (tail_plan.reuse_mask & (1u << j)))
                tail[std::size_t(j) * D + d] = v;
        }
        return v;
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
    if constexpr (FUSE_TAIL) {
        if (b == tail_plan.owner) {
#pragma unroll
            for (int j = 0; j < R - 1; ++j) {
                const int src = tail_plan.src[j];
                if (src >= 0 && !(tail_plan.reuse_mask & (1u << j)))
                    tail[std::size_t(j) * D + d] = __half2float(__float2half_rn(__ldg(raw + std::size_t(src) * D + d)));
            }
        }
    }
}

__global__ void __launch_bounds__(D, 4) append_tail(const float* __restrict__ raw, int64_t n, int64_t p0, float* __restrict__ tail) {
    const int s = blockIdx.x, d = threadIdx.x;
    const int64_t last = p0 + n - 1;
    const int64_t cell = last - ((last % R) - s + R) % R;
    if (cell < p0) return;
    tail[std::size_t(s) * D + d] = __half2float(__float2half_rn(__ldg(raw + std::size_t(cell - p0) * D + d)));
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
    if (n_steps > 1 && pos_stride < 0)
        throw std::invalid_argument("native QSA indexer: negative pos_stride");
    const std::size_t pos_span = (n_steps == 1 || pos_stride == 0) ? 4 : (std::size_t(n_steps - 1) * std::size_t(pos_stride) + 1) * 4;
    const Span spans[7] = {
        {raw, std::size_t(n_steps) * D * 4}, {pos_dev, pos_span}, {gamma, D * 4},
        {tail, (R - 1) * D * 4}, {dead, D * 4}, {pooled, std::size_t(max_cells / R + 1) * D * 4}, {block_pos, 4}};
    for (const auto& span : spans) validate(span);
    for (int i = 0; i < 7; ++i)
        for (int j = i + 1; j < 7; ++j)
            if (overlaps(spans[i], spans[j])) throw std::invalid_argument("native QSA indexer buffers overlap");
}
#if defined(__HIPCC__) && defined(__linux__)
bool tail_fusion_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    static std::atomic<int> capable[64]{};
    int v = capable[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1101") ? 1 : -1;
        capable[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

bool tail_fusion_spans(const float* raw, const float* gamma, const QsaIndexerBuffers& b, int64_t n, int64_t max_cells) {
    const Span spans[] = {{raw, std::size_t(n) * D * 4}, {gamma, D * 4}, {b.tail, (R - 1) * D * 4}, {b.dead, D * 4},
                          {b.pooled, std::size_t(max_cells / R + 1) * D * 4}, {b.block_pos, 4}};
    for (const auto& span : spans) {
        const auto p = reinterpret_cast<std::uintptr_t>(span.p);
        if (!p || p % 4 || span.n > UINTPTR_MAX - p) return false;
    }
    for (std::size_t i = 0; i < std::size(spans); ++i)
        for (std::size_t j = i + 1; j < std::size(spans); ++j)
            if (overlaps(spans[i], spans[j])) return false;
    return true;
}
#endif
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
    if (n_layers > QsaIndexerLayers::kMax || raw_stride < 0 || !raw0)
        throw std::invalid_argument("native QSA indexer (layers): bad geometry, layer count or parameters");
    validate_indexer_params(stream, s, max_cells, pos_base, epsilon, scaling,
        "native QSA indexer (layers): bad geometry, layer count or parameters");
    for (int i = 0; i < n_layers; ++i) {
        validate_indexer_spans(raw0 + std::size_t(i) * std::size_t(raw_stride), relative_pos_device, pos_stride,
                               n_steps, layers.gamma[i], layers.tail[i], layers.dead[i], layers.pooled[i],
                               layers.block_pos[i], max_cells);
        if (layers.tail_src[i] != nullptr) {
            const Span src_span{layers.tail_src[i], (R - 1) * D * 4};
            const Span dst_span{layers.tail[i], (R - 1) * D * 4};
            validate(src_span);
            if (layers.tail_src[i] != layers.tail[i] && overlaps(src_span, dst_span))
                throw std::invalid_argument("native QSA indexer (layers): tail_src overlaps tail");
        }
    }
    const auto ctx = make_rope_ctx(scaling, stream);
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

bool native_qsa_indexer_append_batch(const float* raw, int64_t n, int64_t p0, int32_t pos_base, const float* gamma,
                                     float epsilon, const QsaIndexerBuffers& b, const QsaShapes& s, int64_t max_cells,
                                     const RopeScaling& scaling, void* stream, int64_t layer, bool swift_wave) {
    if (n <= 0) return false;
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
#if defined(__HIPCC__) && defined(__linux__)
    if (swift_wave && hi >= first && layer >= 0 && layer < 40 && layer % 4 == 3 &&
        strata::core::kCompiledGeometry.n_embd == 2048 && strata::core::kCompiledGeometry.n_layers == 40 &&
        s.n_head == 16 && s.n_head_kv == 2 && s.head_dim == 256 && s.idx_n_head == 4 && s.idx_top_k == 2048 &&
        tail_fusion_device() && tail_fusion_spans(raw, gamma, b, n, max_cells)) {
        const auto plan = qsa_tail_write_plan(p0, n);
        if (plan.owner >= first && plan.owner <= hi) {
            const auto grid = unsigned((hi - first + 4) / 4);
            STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_swift_wave, grid, 128, ctx.st,
                raw, p0, pos_base, gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, first, hi, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt, plan);
            check_cuda_launch();
            return true;
        }
    }
#else
    (void) swift_wave;
#endif
    if (p0 == 0) {
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_first, 1, THREADS, ctx.st, raw, gamma, epsilon, b.dead, b.pooled,
            ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor,
            ctx.k.attn_factor, ctx.mtab, ctx.rt);
        check_cuda_launch();
    }
#if defined(__HIPCC__) && defined(__linux__)
    int mode = -1;
    const char* opt = std::getenv("STRATA_PF_QSA_INDEX_TAIL");
    if (hi >= first && opt && (opt[0] == '0' || opt[0] == '1') && !opt[1] &&
        layer >= 0 && layer < 40 && layer % 4 == 3 &&
        strata::core::kCompiledGeometry.n_embd == 2048 && strata::core::kCompiledGeometry.n_layers == 40 &&
        tail_fusion_device() && tail_fusion_spans(raw, gamma, b, n, max_cells))
        mode = opt[0] - '0';
    const auto receipt = [&](int mode_used, unsigned reused) {
        std::fprintf(stderr, "strata prefill: QSA indexer tail mode=%d layer=%lld pos=%lld rows=%lld reuse=%u\n",
                     mode_used, (long long) layer, (long long) p0, (long long) n, reused);
    };
    if (mode == 1) {
        const auto plan = qsa_tail_write_plan(p0, n);
        if (plan.owner >= first && plan.owner <= hi) {
            const unsigned grid = unsigned(hi - first + 1);
            const auto launch = [&]<bool TAB>() {
                append_blocks<TAB, true><<<grid, THREADS, 0, ctx.st>>>(raw, p0, pos_base, gamma, epsilon,
                    b.tail, b.dead, b.pooled, b.block_pos, first, hi, ctx.theta_scale, ctx.k.freq_scale,
                    ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt, plan);
            };
            if (ctx.rt.cos) launch.template operator()<true>(); else launch.template operator()<false>();
            check_cuda_launch();
            receipt(1, unsigned(__builtin_popcount(plan.reuse_mask)));
            return true;
        }
    }
#else
    (void) layer;
#endif
    if (hi >= first) {
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, append_blocks, unsigned(hi - first + 1), THREADS, ctx.st, raw, p0, pos_base,
            gamma, epsilon, b.tail, b.dead, b.pooled, b.block_pos, first, hi, ctx.theta_scale, ctx.k.freq_scale,
            ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, ctx.mtab, ctx.rt, QsaTailWritePlan{});
        check_cuda_launch();
    }
    append_tail<<<R - 1, D, 0, ctx.st>>>(raw, n, p0, b.tail);
    check_cuda_launch();
#if defined(__HIPCC__) && defined(__linux__)
    if (mode == 0) receipt(0, 0);
#endif
    return false;
}
} // namespace strata::kernels
