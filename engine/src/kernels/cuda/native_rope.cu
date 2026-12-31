// Numerical contract: pinned ggml/src/ggml-cuda/rope.cu, rope_multi/rope_yarn.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 64-bit 1M-context row/pair indexing, deduplicated warp_sum, rope_cs & dispatch helpers (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_rope.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/mrope.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>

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
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_rope RDNA3/RDNA4 path requires Wave32");
#endif
#if defined(__gfx1101__)
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_xor_sync(kWarpFullMask, v, offset, 32);
    return v;
#endif
}

__device__ __forceinline__ void rope_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

template <bool TAB>
__device__ __forceinline__ void rope_cs(int pos, int pair, float theta_scale, float freq_scale,
                                        float corr_low, float corr_high, float ext_factor, float mscale,
                                        const int32_t* mtab, const RopeTab& rt, float& c, float& s) {
    const int eff_pos = mrope_pos(mtab, pos, pair);
    if (!(TAB && rope_tab_cs(rt, eff_pos, pair, c, s))) {
        const float theta_extrap = eff_pos * powf(theta_scale, float(pair));
        rope_scaled_angle(theta_extrap, freq_scale, corr_low, corr_high, ext_factor, mscale, pair, c, s);
    }
}

bool valid_span(const void* p, std::size_t bytes) {
    return reinterpret_cast<std::uintptr_t>(p) <= std::numeric_limits<std::uintptr_t>::max() - bytes;
}
bool overlaps(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < an : x - y < bn;
}
void check_cuda_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
#define STRATA_DISPATCH_TAB(HAS_TAB, KERNEL, GRID, BLOCK, ST, ...) \
    do { if (HAS_TAB) KERNEL<true><<<GRID, BLOCK, 0, ST>>>(__VA_ARGS__); \
         else KERNEL<false><<<GRID, BLOCK, 0, ST>>>(__VA_ARGS__); } while (0)

template <bool TAB>
STRATA_ROPE_LAUNCH_BOUNDS(128, 2)
__global__ void apply(const float* x, float* out, int rows, int width,
                      int n_rot, float theta_scale, float freq_scale, float corr_low, float corr_high,
                      float ext_factor, float mscale, const int* positions, const int32_t* mtab, RopeTab rt) {
    const int64_t row = int64_t(blockIdx.y);
    const int64_t pair = int64_t(blockIdx.x) * blockDim.x + int64_t(threadIdx.x);
    if (row >= rows || pair >= width / 2) return;
    const std::size_t start = std::size_t(row) * std::size_t(width);
    if (pair >= n_rot / 2) {
        if (x != out) {
            const std::size_t idx = start + std::size_t(2 * pair);
            if (((reinterpret_cast<std::uintptr_t>(x + idx) | reinterpret_cast<std::uintptr_t>(out + idx)) & 7u) == 0u) {
                *reinterpret_cast<float2*>(out + idx) = *reinterpret_cast<const float2*>(x + idx);
            } else {
                out[idx] = x[idx];
                out[idx + 1] = x[idx + 1];
            }
        }
        return;
    }
    float c, s;
    rope_cs<TAB>(positions[row], int(pair), theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c, s);
    const std::size_t p = std::size_t(pair), half = std::size_t(n_rot / 2);
    const float a = x[start + p], b = x[start + p + half];
    out[start + p] = a * c - b * s;
    out[start + p + half] = a * s + b * c;
}

template <bool TAB, int BlockSize>
STRATA_ROPE_LAUNCH_BOUNDS(BlockSize, BlockSize == 128 ? 4 : 2)
__global__ void norm_rope_kernel(const float* x, int in_stride, const float* __restrict__ gamma, float* out,
                                 int n_cols, int n_rot, float epsilon, float theta_scale,
                                 float freq_scale, float corr_low, float corr_high,
                                 float ext_factor, float mscale, const int* positions,
                                 const int32_t* mtab, RopeTab rt, int position_pitch) {
    static_assert(BlockSize == 128 || BlockSize == 256, "norm_rope_kernel supports head_dim 128 or 256");
    constexpr int kWarps = BlockSize / 32;
    const int tid = threadIdx.x;
    const int64_t row = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int64_t position_row = int64_t(blockIdx.y) * position_pitch + blockIdx.x;
    const float* in_row = x + std::size_t(row) * std::size_t(in_stride);
    float* out_row = out + std::size_t(row) * std::size_t(n_cols);
    const int half_rot = n_rot >> 1;
    const float x_tid = (tid < n_cols) ? in_row[tid] : 0.0f;
    const float x_hi = (tid < half_rot) ? in_row[tid + half_rot] : 0.0f;
    float partial = x_tid * x_tid;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Round the square before the first wave reduction, as in norm_kernel's loop.
    asm("" : "+v"(partial));
#endif
    __shared__ __align__(16) float sums[kWarps];
    static_assert(sizeof(sums) <= kGfx1101MaxLdsBytes, "norm_rope_kernel LDS exceeds gfx1101 64 KB/CU");
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    rope_lds_barrier();
    // Bit-identical warp_sum tree reduction matching native_qsa.cu norm_kernel<256> (zero-padded warps are +0.0f)
    partial = warp_sum(lane < kWarps ? sums[lane] : 0.0f);
    const float denom = (isfinite(partial) && partial >= 0.0f) ? (partial / n_cols + epsilon) : epsilon;
    const float scale = denom > 0.0f ? rsqrtf(denom) : 0.0f;
    if (tid >= n_rot && tid < n_cols) {
        out_row[tid] = (scale * x_tid) * __ldg(gamma + tid);
    } else if (tid < half_rot) {
        const int pair = tid;
        float a = (scale * x_tid) * __ldg(gamma + pair);
        float b = (scale * x_hi) * __ldg(gamma + pair + half_rot);
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        asm volatile("mov.f32 %0, %1;" : "=f"(a) : "f"(a));
        asm volatile("mov.f32 %0, %1;" : "=f"(b) : "f"(b));
#endif
        float c, s;
        rope_cs<TAB>(positions[position_row], pair, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c, s);
        float bs = b * s, bc = b * c;
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
        asm volatile("mov.f32 %0, %1;" : "=f"(bs) : "f"(bs));
        asm volatile("mov.f32 %0, %1;" : "=f"(bc) : "f"(bc));
#endif
        out_row[pair] = fmaf(a, c, -bs);
#if defined(__HIP_DEVICE_COMPILE__)
        out_row[pair + half_rot] = fmaf(b, c, a * s);
#else
        out_row[pair + half_rot] = fmaf(a, s, bc);
#endif
    }
}

constexpr int kMropeDevices = 64;
std::atomic<const int32_t*> mrope_tab[kMropeDevices] = {};
int mrope_dev() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMropeDevices) return -1;
    return d;
}
struct RopeReg { RopeTab tab; RopeScaling scaling; };
std::mutex& rope_tab_mutex() { static std::mutex mu; return mu; }
RopeReg rope_tab[kMropeDevices] = {};
bool same_scaling(const RopeScaling& a, const RopeScaling& b) {
    return a.type == b.type && a.freq_base == b.freq_base && a.factor == b.factor && a.freq_scale_in == b.freq_scale_in &&
           a.orig_ctx == b.orig_ctx && a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor &&
           a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}
struct RopeLaunchCtx { float theta_scale; RopeKernelArgs k; RopeTab rt; const int32_t* mtab; cudaStream_t st; };
RopeLaunchCtx make_rope_ctx(const RopeScaling& scaling, int n_rot, void* stream) {
    const auto *mtab = mrope_table();
    if (mtab && n_rot != 64)
        throw std::invalid_argument("registered multimodal position table has a 64-channel rotation layout");
    return {powf((float) scaling.freq_base, -2.0f / n_rot), scaling.kernel_args(n_rot),
            n_rot == 64 ? rope_table_for(scaling) : RopeTab{}, mtab, static_cast<cudaStream_t>(stream)};
}
} // namespace

void mrope_table_set(const int32_t* device_table) {
    const int d = mrope_dev();
    if (d < 0) throw std::runtime_error("cannot register multimodal positions without a supported current GPU");
    mrope_tab[d].store(device_table, std::memory_order_relaxed);
}
const int32_t* mrope_table() {
    const int d = mrope_dev();
    return d < 0 ? nullptr : mrope_tab[d].load(std::memory_order_relaxed);
}
void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling) {
    const int d = mrope_dev();
    if (d < 0) throw std::runtime_error("cannot register rotary table without a supported current GPU");
    if ((cos_tab == nullptr) != (sin_tab == nullptr) || (cos_tab && max_pos <= 0))
        throw std::invalid_argument("rotary table requires cosine and sine with positive position count");
    std::lock_guard<std::mutex> lk(rope_tab_mutex());
    rope_tab[d] = RopeReg{RopeTab{cos_tab, sin_tab, max_pos}, scaling};
}
void rope_table_release(const float* cos_tab) {
    std::lock_guard<std::mutex> lk(rope_tab_mutex());
    for (RopeReg& r : rope_tab)
        if (cos_tab != nullptr && r.tab.cos == cos_tab) r = RopeReg{};
}
RopeTab rope_table_for(const RopeScaling& scaling) {
    if (!rope_table_requested(std::getenv("STRATA_ROPE_TABLE"))) return {};
    const int d = mrope_dev();
    if (d < 0) return {};
    std::lock_guard<std::mutex> lk(rope_tab_mutex());
    const RopeReg& r = rope_tab[d];
    return r.tab.cos != nullptr && same_scaling(r.scaling, scaling) ? r.tab : RopeTab{};
}
void native_rope_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_rope_enabled() { return enabled.load(std::memory_order_relaxed); }
bool native_norm_rope_usable(int head_dim, int n_rot) {
    // Wave s11p37: cache STRATA_NO_NORM_ROPE (0 dynamic toggles; STRATA_ROPE_TABLE stays dynamic).
    const bool s_disabled = []() {
        const char* off = std::getenv("STRATA_NO_NORM_ROPE");
        return off != nullptr && off[0] != '\0' && off[0] != '0';
    }();
    if (s_disabled) return false;
#if defined(__HIPCC__)
    const bool on = strata::core::resolve_fusion_flag("STRATA_NORM_ROPE", /*fallback_mega_fuse=*/true);
#else
    const bool on = true;
#endif
    return on && (head_dim == 128 || head_dim == 256) && n_rot == 64;
}

void native_rope_apply(const float* x, float* out, int rows, int head_dim,
                       int n_rot, const RopeScaling& scaling, const int* positions, void* stream) {
    if (!x || !out || !positions || !stream || rows < 1 ||
        !native_text_rope_shape(head_dim, n_rot) || rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(x) % 4 || reinterpret_cast<std::uintptr_t>(out) % 4 ||
        reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native RoPE requires aligned F32 rows, positive even width/rotation, valid base/scaling and explicit stream");
    const std::size_t bytes = std::size_t(rows) * std::size_t(head_dim) * sizeof(float);
    const std::size_t pos_bytes = std::size_t(rows) * sizeof(int);
    if (!valid_span(x, bytes) || !valid_span(out, bytes) || !valid_span(positions, pos_bytes) ||
        (x != out && overlaps(x, bytes, out, bytes)) ||
        overlaps(positions, pos_bytes, out, bytes) || overlaps(positions, pos_bytes, x, bytes))
        throw std::invalid_argument("native RoPE buffers partially overlap");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    const unsigned threads = (x == out && n_rot == 64 && native_norm_rope_usable(head_dim, n_rot)) ? 32u : 128u;
    const unsigned blocks = threads == 32u ? 1u : unsigned((head_dim / 2 + 127) / 128);
    for (int offset = 0; offset < rows;) {
        const int chunk = rope_row_chunk(rows - offset);
        const dim3 grid(blocks, unsigned(chunk));
        const std::size_t start = std::size_t(offset) * head_dim;
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply, grid, threads, ctx.st,
            x + start, out + start, chunk, head_dim, n_rot, ctx.theta_scale,
            ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
            positions + offset, ctx.mtab, ctx.rt);
        check_cuda_launch();
        offset += chunk;
    }
}

void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out,
                              int rows, int head_dim, int n_rot, float epsilon,
                              const RopeScaling& scaling, const int* positions, void* stream,
                              RopePositionLayout layout) {
    if (!x || !gamma || !out || !positions || !stream || !layout.valid(rows) ||
        (head_dim != 128 && head_dim != 256) || in_stride < head_dim || n_rot != 64 ||
        !std::isfinite(epsilon) || epsilon < 0.0f || rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(x) % 4 || reinterpret_cast<std::uintptr_t>(gamma) % 4 ||
        reinterpret_cast<std::uintptr_t>(out) % 4 || reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native_qsa_rms_norm_rope: invalid arguments");
    const std::size_t x_bytes = (std::size_t(rows - 1) * std::size_t(in_stride) + std::size_t(head_dim)) * sizeof(float);
    const std::size_t out_bytes = std::size_t(rows) * std::size_t(head_dim) * sizeof(float);
    const std::size_t gamma_bytes = std::size_t(head_dim) * sizeof(float);
    const std::size_t pos_bytes = layout.position_count(rows) * sizeof(int);
    if (reinterpret_cast<std::uintptr_t>(x) > std::numeric_limits<std::uintptr_t>::max() - x_bytes ||
        reinterpret_cast<std::uintptr_t>(out) > std::numeric_limits<std::uintptr_t>::max() - out_bytes ||
        reinterpret_cast<std::uintptr_t>(gamma) > std::numeric_limits<std::uintptr_t>::max() - gamma_bytes ||
        reinterpret_cast<std::uintptr_t>(positions) > std::numeric_limits<std::uintptr_t>::max() - pos_bytes ||
        ((x != out || in_stride != head_dim) && overlaps(x, x_bytes, out, out_bytes)) ||
        overlaps(gamma, gamma_bytes, out, out_bytes) || overlaps(positions, pos_bytes, out, out_bytes))
        throw std::invalid_argument("native_qsa_rms_norm_rope: invalid or overlapping buffer spans");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    // X covers one token's heads. Dense windows keep a single grid row.
    const int width = layout.heads ? layout.heads : rows;
    const int tokens = rows / width;
    for (int offset = 0; offset < tokens;) {
        const int chunk = rope_row_chunk(tokens - offset);
        const dim3 grid(width, chunk);
        const std::size_t row = std::size_t(offset) * width;
        const float* xb = x + row * in_stride;
        float* ob = out + row * head_dim;
        const int* pb = positions + std::size_t(offset) * layout.pitch;
        if (head_dim == 128) {
            if (ctx.rt.cos != nullptr) {
                norm_rope_kernel<true, 128><<<grid, 128, 0, ctx.st>>>(
                    xb, in_stride, gamma, ob, head_dim, n_rot, epsilon, ctx.theta_scale,
                    ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                    pb, ctx.mtab, ctx.rt, layout.pitch);
            } else {
                norm_rope_kernel<false, 128><<<grid, 128, 0, ctx.st>>>(
                    xb, in_stride, gamma, ob, head_dim, n_rot, epsilon, ctx.theta_scale,
                    ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                    pb, ctx.mtab, ctx.rt, layout.pitch);
            }
        } else {
            if (ctx.rt.cos != nullptr) {
                norm_rope_kernel<true, 256><<<grid, 256, 0, ctx.st>>>(
                    xb, in_stride, gamma, ob, head_dim, n_rot, epsilon, ctx.theta_scale,
                    ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                    pb, ctx.mtab, ctx.rt, layout.pitch);
            } else {
                norm_rope_kernel<false, 256><<<grid, 256, 0, ctx.st>>>(
                    xb, in_stride, gamma, ob, head_dim, n_rot, epsilon, ctx.theta_scale,
                    ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                    pb, ctx.mtab, ctx.rt, layout.pitch);
            }
        }
        check_cuda_launch();
        offset += chunk;
    }
}
} // namespace strata::kernels
