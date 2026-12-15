// Numerical contract: pinned ggml/src/ggml-cuda/rope.cu, rope_multi/rope_yarn.
// PR #19 Wave 3 (W3-03) + Wave 2 Lane 4: ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 1-read/1-write float4 RoPE + fused rope+scale under STRATA_GFX11_ACT_SUPERFUSE (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_rope.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/gfx_arch.hpp"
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
#if defined(__gfx1101__) || defined(__HIP_PLATFORM_AMD__)
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

inline int rope_strtol_env(const char* name, int default_val) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return (end != v) ? static_cast<int>(parsed) : default_val;
}

inline bool rope_is_gfx1101(int dev) {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int8_t> per_dev[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) dev;
    return false;
#endif
}

// STRATA_GFX11_ACT_SUPERFUSE: default ON on gfx1101 via lock-free std::atomic + std::strtol parser.
inline bool rope_act_superfuse_enabled() {
    static std::atomic<int> env_cache{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const int tri = strata::common::detail::env_flag_tristate("STRATA_GFX11_ACT_SUPERFUSE");
        if (tri >= 0) {
            env = tri;
        } else {
            const char* raw = std::getenv("STRATA_GFX11_ACT_SUPERFUSE");
            env = (raw != nullptr && raw[0] != '\0')
                      ? (rope_strtol_env("STRATA_GFX11_ACT_SUPERFUSE", 1) != 0 ? 1 : 0)
                      : -1;
        }
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return rope_is_gfx1101(dev);
}

inline bool rope_aligned16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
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

// Wave 2 Lane 4: 1-Wave32-per-row 16B float4 vectorized RoPE (n_rot == 64, 16B-aligned x/out, bit-exact).
template <bool TAB>
STRATA_ROPE_LAUNCH_BOUNDS(128, 4)
__global__ void apply_vec4(const float* x, float* out, int rows, int width,
                           int n_rot, float theta_scale, float freq_scale, float corr_low, float corr_high,
                           float ext_factor, float mscale, const int* positions, const int32_t* mtab, RopeTab rt) {
    const int lane = int(threadIdx.x & 31);
    const int64_t row = int64_t(blockIdx.x) * int64_t(blockDim.x >> 5) + int64_t(threadIdx.x >> 5);
    if (row >= rows) return;
    const std::size_t start = std::size_t(row) * std::size_t(width);
    const int half = n_rot >> 1;  // 32
    float c, s;
    rope_cs<TAB>(positions[row], lane, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c, s);
    const float a = x[start + std::size_t(lane)];
    const float b = x[start + std::size_t(lane + half)];
    out[start + std::size_t(lane)] = a * c - b * s;
    out[start + std::size_t(lane + half)] = a * s + b * c;
    if (x != out && width > n_rot) {
        const float4* src4 = reinterpret_cast<const float4*>(x + start + std::size_t(n_rot));
        float4* dst4 = reinterpret_cast<float4*>(out + start + std::size_t(n_rot));
        const int tail4 = (width - n_rot) >> 2;
        for (int i = lane; i < tail4; i += 32) {
            dst4[i] = src4[i];
        }
    }
}

// Wave 2 Lane 4: 1-read/1-write fused RoPE + post-scale (eliminates standalone scale_inplace launch & VRAM roundtrip).
template <bool TAB>
STRATA_ROPE_LAUNCH_BOUNDS(128, 4)
__global__ void apply_rope_scale_vec4(const float* x, float* out, int rows, int width,
                                      int n_rot, float out_scale, float theta_scale, float freq_scale,
                                      float corr_low, float corr_high, float ext_factor, float mscale,
                                      const int* positions, const int32_t* mtab, RopeTab rt) {
    const int lane = int(threadIdx.x & 31);
    const int64_t row = int64_t(blockIdx.x) * int64_t(blockDim.x >> 5) + int64_t(threadIdx.x >> 5);
    if (row >= rows) return;
    const std::size_t start = std::size_t(row) * std::size_t(width);
    const int half = n_rot >> 1;  // 32
    float c, s;
    rope_cs<TAB>(positions[row], lane, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c, s);
    const float a = x[start + std::size_t(lane)];
    const float b = x[start + std::size_t(lane + half)];
    out[start + std::size_t(lane)] = (a * c - b * s) * out_scale;
    out[start + std::size_t(lane + half)] = (a * s + b * c) * out_scale;
    if (width > n_rot) {
        const float4* src4 = reinterpret_cast<const float4*>(x + start + std::size_t(n_rot));
        float4* dst4 = reinterpret_cast<float4*>(out + start + std::size_t(n_rot));
        const int tail4 = (width - n_rot) >> 2;
        for (int i = lane; i < tail4; i += 32) {
            float4 v = src4[i];
            v.x *= out_scale;
            v.y *= out_scale;
            v.z *= out_scale;
            v.w *= out_scale;
            dst4[i] = v;
        }
    }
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
    return rope_strtol_env("STRATA_ROPE_TABLE", 0) == 1;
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
    if (rope_strtol_env("STRATA_NO_NORM_ROPE", 0) != 0) return false;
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
    if (rope_act_superfuse_enabled() && rope_aligned16(x) && rope_aligned16(out)) {
        constexpr unsigned kThreads = 128u;  // 4 Wave32s = 4 rows/CTA
        const dim3 grid(unsigned((rows + 3) / 4));
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply_vec4, grid, kThreads, ctx.st, x, out, rows, head_dim, n_rot,
            ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
            positions, ctx.mtab, ctx.rt);
    } else {
        const unsigned threads = (x == out && n_rot == 64 && native_norm_rope_usable(head_dim, n_rot)) ? 32u : 128u;
        const dim3 grid(threads == 32u ? 1u : unsigned((head_dim / 2 + 127) / 128), unsigned(rows));
        STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply, grid, threads, ctx.st, x, out, rows, head_dim, n_rot, ctx.theta_scale,
            ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
            positions, ctx.mtab, ctx.rt);
    }
    check_cuda_launch();
}

void native_rope_apply_scale(const float* x, float* out, int rows, int head_dim,
                             int n_rot, float out_scale, const RopeScaling& scaling,
                             const int* positions, void* stream) {
    if (!x || !out || !positions || !stream || rows < 1 || rows > 65535 ||
        (head_dim != 128 && head_dim != 256) || n_rot != 64 || !std::isfinite(out_scale) ||
        rope_scaling_invalid(scaling) != nullptr ||
        !rope_aligned16(x) || !rope_aligned16(out) || reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native_rope_apply_scale requires 16B-aligned F32 rows, width 128/256, rotation 64, finite scale");
    const std::size_t bytes = std::size_t(rows) * std::size_t(head_dim) * sizeof(float);
    const std::size_t pos_bytes = std::size_t(rows) * sizeof(int);
    if ((x != out && overlaps(x, bytes, out, bytes)) ||
        overlaps(positions, pos_bytes, out, bytes) || overlaps(positions, pos_bytes, x, bytes))
        throw std::invalid_argument("native_rope_apply_scale buffers partially overlap");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    constexpr unsigned kThreads = 128u;  // 4 Wave32s = 4 rows/CTA
    const dim3 grid(unsigned((rows + 3) / 4));
    STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply_rope_scale_vec4, grid, kThreads, ctx.st, x, out, rows, head_dim,
        n_rot, out_scale, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high,
        ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt);
    check_cuda_launch();
}

void native_qsa_rms_norm_rope(const float* x, int in_stride, const float* gamma, float* out,
                              int rows, int head_dim, int n_rot, float epsilon,
                              const RopeScaling& scaling, const int* positions, void* stream,
                              RopePositionLayout layout) {
    if (!x || !gamma || !out || !positions || !stream || !layout.valid(rows) || rows > 65535 ||
        (head_dim != 128 && head_dim != 256) || in_stride < head_dim || n_rot != 64 ||
        !std::isfinite(epsilon) || epsilon < 0.0f || rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(x) % 4 || reinterpret_cast<std::uintptr_t>(gamma) % 4 ||
        reinterpret_cast<std::uintptr_t>(out) % 4 || reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native_qsa_rms_norm_rope: invalid arguments");
    const auto ctx = make_rope_ctx(scaling, n_rot, stream);
    // X covers one token's heads. Dense windows keep a single grid row.
    const int width = layout.heads ? layout.heads : rows;
    const dim3 grid(width, rows / width);
    if (head_dim == 128) {
        if (ctx.rt.cos != nullptr) {
            norm_rope_kernel<true, 128><<<grid, 128, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt, layout.pitch);
        } else {
            norm_rope_kernel<false, 128><<<grid, 128, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt, layout.pitch);
        }
    } else {
        if (ctx.rt.cos != nullptr) {
            norm_rope_kernel<true, 256><<<grid, 256, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt, layout.pitch);
        } else {
            norm_rope_kernel<false, 256><<<grid, 256, 0, ctx.st>>>(
                x, in_stride, gamma, out, head_dim, n_rot, epsilon, ctx.theta_scale,
                ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
                positions, ctx.mtab, ctx.rt, layout.pitch);
        }
    }
    check_cuda_launch();
}
} // namespace strata::kernels
