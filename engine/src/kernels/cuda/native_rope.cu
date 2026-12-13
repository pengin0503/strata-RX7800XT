// Numerical contract: pinned ggml/src/ggml-cuda/rope.cu, rope_multi/rope_yarn.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 64-bit 1M-context row/pair indexing, deduplicated warp_sum, rope_cs & dispatch helpers (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_rope.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/kernels/mrope.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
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
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_rope RDNA3/RDNA4 path requires Wave32");
#endif
#if defined(__gfx1101__)
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), 1)
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    return v;
#else
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        v += __shfl_xor_sync(kWarpFullMask, v, offset, 32);
    return v;
#endif
}

__device__ __forceinline__ void rope_lds_barrier() {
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
                                 const int32_t* mtab, RopeTab rt) {
    static_assert(BlockSize == 128 || BlockSize == 256, "norm_rope_kernel supports head_dim 128 or 256");
    constexpr int kWarps = BlockSize / 32;
    const int tid = threadIdx.x;
    const int64_t row = int64_t(blockIdx.x);
    const float* in_row = x + std::size_t(row) * std::size_t(in_stride);
    float* out_row = out + std::size_t(row) * std::size_t(n_cols);
    const int half_rot = n_rot >> 1;
    const float x_tid = (tid < n_cols) ? in_row[tid] : 0.0f;
    const float x_hi = (tid < half_rot) ? in_row[tid + half_rot] : 0.0f;
    float partial = x_tid * x_tid;
    __shared__ float sums[kWarps];
    static_assert(sizeof(sums) <= kGfx1101MaxLdsBytes, "norm_rope_kernel LDS exceeds gfx1101 64 KB/CU");
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    rope_lds_barrier();
    // Fixed-order warp sum for deterministic HIP Wave32 / CUDA parity (exact: zero-padded warps are +0.0f)
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) total += sums[w];
    partial = total;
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
        rope_cs<TAB>(positions[row], pair, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c, s);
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
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMropeDevices) d = 0;
    return d;
}
struct RopeReg { RopeTab tab; RopeScaling scaling; };
RopeReg rope_tab[kMropeDevices] = {};
bool same_scaling(const RopeScaling& a, const RopeScaling& b) {
    return a.type == b.type && a.freq_base == b.freq_base && a.factor == b.factor && a.freq_scale_in == b.freq_scale_in &&
           a.orig_ctx == b.orig_ctx && a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor &&
           a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}
bool rope_table_enabled() {
    const char* e = std::getenv("STRATA_ROPE_TABLE");
    return e != nullptr && e[0] == '1';
}
struct RopeLaunchCtx { float theta_scale; RopeKernelArgs k; RopeTab rt; const int32_t* mtab; cudaStream_t st; };
RopeLaunchCtx make_rope_ctx(const RopeScaling& scaling, int n_rot, void* stream) {
    return {powf((float) scaling.freq_base, -2.0f / n_rot), scaling.kernel_args(n_rot),
            rope_table_for(scaling), mrope_table(), static_cast<cudaStream_t>(stream)};
}
} // namespace

void mrope_table_set(const int32_t* device_table) { mrope_tab[mrope_dev()].store(device_table, std::memory_order_relaxed); }
const int32_t* mrope_table() { return mrope_tab[mrope_dev()].load(std::memory_order_relaxed); }
void rope_table_set(const float* cos_tab, const float* sin_tab, int max_pos, const RopeScaling& scaling) {
    rope_tab[mrope_dev()] = RopeReg{RopeTab{cos_tab, sin_tab, max_pos}, scaling};
}
void rope_table_release(const float* cos_tab) {
    for (RopeReg& r : rope_tab)
        if (cos_tab != nullptr && r.tab.cos == cos_tab) r = RopeReg{};
}
RopeTab rope_table_for(const RopeScaling& scaling) {
    if (!rope_table_enabled()) return {};
    const RopeReg& r = rope_tab[mrope_dev()];
    return r.tab.cos != nullptr && same_scaling(r.scaling, scaling) ? r.tab : RopeTab{};
}
void native_rope_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_rope_enabled() { return enabled.load(std::memory_order_relaxed); }
bool native_norm_rope_usable(int head_dim, int n_rot) {
    const char* off = std::getenv("STRATA_NO_NORM_ROPE");
    if (off != nullptr && off[0] != '\0' && off[0] != '0') return false;
#if defined(__HIPCC__)
    const bool on = strata::core::resolve_fusion_flag("STRATA_NORM_ROPE", /*fallback_mega_fuse=*/true);
#else
    const bool on = true;
#endif
    return on && (head_dim == 128 || head_dim == 256) && n_rot == 64;
}

void native_rope_apply(const float* x, float* out, int rows, int head_dim,
                       int n_rot, const RopeScaling& scaling, const int* positions, void* stream) {
    if (!x || !out || !positions || !stream || rows < 1 || rows > 65535 ||
        (head_dim != 128 && head_dim != 256) || n_rot != 64 || rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(x) % 4 || reinterpret_cast<std::uintptr_t>(out) % 4 ||
        reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native RoPE requires aligned F32 rows, width 128/256, rotation 64, valid base/scaling and explicit stream");
    const std::size_t bytes = std::size_t(rows) * std::size_t(head_dim) * sizeof(float);
    const std::size_t pos_bytes = std::size_t(rows) * sizeof(int);
    if ((x != out && overlaps(x, bytes, out, bytes)) ||
        overlaps(positions, pos_bytes, out, bytes) || overlaps(positions, pos_bytes, x, bytes))
        throw std::invalid_argument("native RoPE buffers partially overlap");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    const unsigned threads = (x == out && n_rot == 64 && native_norm_rope_usable(head_dim, n_rot)) ? 32u : 128u;
    const dim3 grid(threads == 32u ? 1u : unsigned((head_dim / 2 + 127) / 128), unsigned(rows));
    STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply, grid, threads, ctx.st, x, out, rows, head_dim, n_rot, ctx.theta_scale,
        ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
        positions, ctx.mtab, ctx.rt);
    check_cuda_launch();
}

void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out,
                              int rows, int head_dim, int n_rot, float epsilon,
                              const RopeScaling& scaling, const int* positions, void* stream) {
    if (!x || !gamma || !out || !positions || !stream || rows < 1 || rows > 65535 ||
        (head_dim != 128 && head_dim != 256) || in_stride < head_dim || n_rot != 64 ||
        !std::isfinite(epsilon) || epsilon < 0.0f || rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(x) % 4 || reinterpret_cast<std::uintptr_t>(gamma) % 4 ||
        reinterpret_cast<std::uintptr_t>(out) % 4 || reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native_qsa_rms_norm_rope: invalid arguments");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    if (head_dim == 128) {
        if (ctx.rt.cos != nullptr) {
            norm_rope_kernel<true, 128><<<unsigned(rows), 128, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt);
        } else {
            norm_rope_kernel<false, 128><<<unsigned(rows), 128, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt);
        }
    } else {
        if (ctx.rt.cos != nullptr) {
            norm_rope_kernel<true, 256><<<unsigned(rows), 256, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt);
        } else {
            norm_rope_kernel<false, 256><<<unsigned(rows), 256, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt);
        }
    }
    check_cuda_launch();
}
} // namespace strata::kernels
