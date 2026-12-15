// Numerical contract: pinned ggml/src/ggml-cuda/rope.cu, rope_multi/rope_yarn.
// PR #19 Wave 3 (W3-03): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// 64-bit 1M-context row/pair indexing, deduplicated warp_sum, rope_cs & dispatch helpers (Delta-KLD = 0).
// MIT License - Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy of this software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.

#include "strata/kernels/native_rope.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/common/rdna3_wave32_primitives.hpp"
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

__device__ __forceinline__ float wave32_xor8_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#if STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12
    return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x168, 0xF, 0xF, false));
#else
    const int lane = static_cast<int>(threadIdx.x & 31u);
    return __int_as_float(__builtin_amdgcn_ds_bpermute((lane ^ 8) << 2, __float_as_int(v)));
#endif
#else
    return __shfl_xor_sync(kWarpFullMask, v, 8, 32);
#endif
}

inline bool shelf_norm_rope_enabled() noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE") != 0;
#else
    return strata::common::detail::env_flag_tristate("STRATA_SHELF_NORM_ROPE") == 1;
#endif
}

inline bool rope_aligned16(const void* p) noexcept {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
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

// Shelf Wave32 float4 standalone RoPE (n_rot == 64, HeadDim in {128, 256}, 16B aligned):
// 1 Wave32 per row, 128-bit float4 loads/stores, zero LDS/barriers, DPP/bpermute lane^8 exchange.
template <bool TAB, int HeadDim>
STRATA_ROPE_LAUNCH_BOUNDS(32, 16)
__global__ void apply_shelf_wave32_kernel(const float* x, float* out, int rows,
                                          float theta_scale, float freq_scale, float corr_low, float corr_high,
                                          float ext_factor, float mscale, const int* positions,
                                          const int32_t* mtab, RopeTab rt) {
    static_assert(HeadDim == 128 || HeadDim == 256, "apply_shelf_wave32_kernel supports HeadDim 128 or 256");
    const int64_t row = int64_t(blockIdx.y);
    if (row >= rows) return;
    const int lane = threadIdx.x;  // 0..31
    const std::size_t start4 = std::size_t(row) * std::size_t(HeadDim >> 2);
    const float4* x4 = reinterpret_cast<const float4*>(x) + start4;
    float4* out4 = reinterpret_cast<float4*>(out) + start4;

    const float4 v0 = x4[lane];
    const float4 p0 = make_float4(wave32_xor8_f32(v0.x), wave32_xor8_f32(v0.y),
                                  wave32_xor8_f32(v0.z), wave32_xor8_f32(v0.w));
    if (lane < 16) {
        const int pos = positions[row];
        const bool is_hi = (lane >= 8);
        const int base_pair = (lane & 7) << 2;
        const float4 a = is_hi ? p0 : v0;
        const float4 b = is_hi ? v0 : p0;
        float c0, s0, c1, s1, c2, s2, c3, s3;
        rope_cs<TAB>(pos, base_pair + 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c0, s0);
        rope_cs<TAB>(pos, base_pair + 1, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c1, s1);
        rope_cs<TAB>(pos, base_pair + 2, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c2, s2);
        rope_cs<TAB>(pos, base_pair + 3, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c3, s3);
        if (!is_hi) {
            out4[lane] = make_float4(fmaf(a.x, c0, -(b.x * s0)), fmaf(a.y, c1, -(b.y * s1)),
                                     fmaf(a.z, c2, -(b.z * s2)), fmaf(a.w, c3, -(b.w * s3)));
        } else {
            out4[lane] = make_float4(fmaf(b.x, c0, a.x * s0), fmaf(b.y, c1, a.y * s1),
                                     fmaf(b.z, c2, a.z * s2), fmaf(b.w, c3, a.w * s3));
        }
    } else if (x != out) {
        out4[lane] = v0;
    }
    if constexpr (HeadDim == 256) {
        if (x != out) out4[lane + 32] = x4[lane + 32];
    }
}

// Shelf Wave32 float4 fused RMSNorm + RoPE (n_rot == 64, HeadDim in {128, 256}, 16B aligned):
// 1 Wave32 (32 threads) per head, 128-bit float4 loads/stores, dual-FMA accumulators,
// zero LDS, zero s_barrier, register-only DPP/bpermute (lane^8) exchange for (a, b).
template <bool TAB, int HeadDim>
STRATA_ROPE_LAUNCH_BOUNDS(32, 16)
__global__ void norm_rope_shelf_wave32_kernel(const float* x, int in_stride, const float* __restrict__ gamma,
                                              float* out, float epsilon, float theta_scale,
                                              float freq_scale, float corr_low, float corr_high,
                                              float ext_factor, float mscale, const int* positions,
                                              const int32_t* mtab, RopeTab rt, int position_pitch) {
    static_assert(HeadDim == 128 || HeadDim == 256, "norm_rope_shelf_wave32_kernel supports HeadDim 128 or 256");
    const int lane = threadIdx.x;  // 0..31
    const int64_t row = int64_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const int64_t position_row = int64_t(blockIdx.y) * position_pitch + blockIdx.x;
    const float4* in4 = reinterpret_cast<const float4*>(x + std::size_t(row) * std::size_t(in_stride));
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* out4 = reinterpret_cast<float4*>(out + std::size_t(row) * std::size_t(HeadDim));

    const float4 v0 = in4[lane];
    float sum0 = fmaf(v0.x, v0.x, fmaf(v0.z, v0.z, 0.0f));
    float sum1 = fmaf(v0.y, v0.y, fmaf(v0.w, v0.w, 0.0f));
    float4 v1{};
    if constexpr (HeadDim == 256) {
        v1 = in4[lane + 32];
        sum0 = fmaf(v1.x, v1.x, sum0);
        sum1 = fmaf(v1.y, v1.y, sum1);
        sum0 = fmaf(v1.z, v1.z, sum0);
        sum1 = fmaf(v1.w, v1.w, sum1);
    }
    const float total = warp_sum(sum0 + sum1);
    const float denom = (isfinite(total) && total >= 0.0f) ? (total / float(HeadDim) + epsilon) : epsilon;
    const float scale = denom > 0.0f ? rsqrtf(denom) : 0.0f;

    const float4 gm0 = __ldg(g4 + lane);
    const float4 n0 = make_float4((scale * v0.x) * gm0.x, (scale * v0.y) * gm0.y,
                                  (scale * v0.z) * gm0.z, (scale * v0.w) * gm0.w);
    const float4 p0 = make_float4(wave32_xor8_f32(n0.x), wave32_xor8_f32(n0.y),
                                  wave32_xor8_f32(n0.z), wave32_xor8_f32(n0.w));
    if (lane < 16) {
        const int pos = positions[position_row];
        const bool is_hi = (lane >= 8);
        const int base_pair = (lane & 7) << 2;
        const float4 a = is_hi ? p0 : n0;
        const float4 b = is_hi ? n0 : p0;
        float c0, s0, c1, s1, c2, s2, c3, s3;
        rope_cs<TAB>(pos, base_pair + 0, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c0, s0);
        rope_cs<TAB>(pos, base_pair + 1, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c1, s1);
        rope_cs<TAB>(pos, base_pair + 2, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c2, s2);
        rope_cs<TAB>(pos, base_pair + 3, theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale, mtab, rt, c3, s3);
        if (!is_hi) {
            out4[lane] = make_float4(fmaf(a.x, c0, -(b.x * s0)), fmaf(a.y, c1, -(b.y * s1)),
                                     fmaf(a.z, c2, -(b.z * s2)), fmaf(a.w, c3, -(b.w * s3)));
        } else {
            out4[lane] = make_float4(fmaf(b.x, c0, a.x * s0), fmaf(b.y, c1, a.y * s1),
                                     fmaf(b.z, c2, a.z * s2), fmaf(b.w, c3, a.w * s3));
        }
    } else {
        out4[lane] = n0;
    }
    if constexpr (HeadDim == 256) {
        const float4 gm1 = __ldg(g4 + lane + 32);
        out4[lane + 32] = make_float4((scale * v1.x) * gm1.x, (scale * v1.y) * gm1.y,
                                      (scale * v1.z) * gm1.z, (scale * v1.w) * gm1.w);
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
    const int explicit_nr = strata::common::detail::env_flag_tristate("STRATA_NORM_ROPE");
    const bool on = (explicit_nr >= 0) ? (explicit_nr == 1)
                                       : (shelf_norm_rope_enabled() || strata::core::decode_mega_fuse_enabled());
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
    if (shelf_norm_rope_enabled() && x != out && rope_aligned16(x) && rope_aligned16(out)) {
        const dim3 grid(1u, unsigned(rows));
        if (head_dim == 128) {
            if (ctx.rt.cos != nullptr)
                apply_shelf_wave32_kernel<true, 128><<<grid, 32, 0, ctx.st>>>(
                    x, out, rows, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high,
                    ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt);
            else
                apply_shelf_wave32_kernel<false, 128><<<grid, 32, 0, ctx.st>>>(
                    x, out, rows, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high,
                    ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt);
        } else {
            if (ctx.rt.cos != nullptr)
                apply_shelf_wave32_kernel<true, 256><<<grid, 32, 0, ctx.st>>>(
                    x, out, rows, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high,
                    ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt);
            else
                apply_shelf_wave32_kernel<false, 256><<<grid, 32, 0, ctx.st>>>(
                    x, out, rows, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high,
                    ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt);
        }
        check_cuda_launch();
        return;
    }
    const unsigned threads = (x == out && n_rot == 64 && native_norm_rope_usable(head_dim, n_rot)) ? 32u : 128u;
    const dim3 grid(threads == 32u ? 1u : unsigned((head_dim / 2 + 127) / 128), unsigned(rows));
    STRATA_DISPATCH_TAB(ctx.rt.cos != nullptr, apply, grid, threads, ctx.st, x, out, rows, head_dim, n_rot, ctx.theta_scale,
        ctx.k.freq_scale, ctx.k.corr_low, ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor,
        positions, ctx.mtab, ctx.rt);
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
    if (shelf_norm_rope_enabled() && (in_stride & 3) == 0 &&
        rope_aligned16(x) && rope_aligned16(gamma) && rope_aligned16(out)) {
        if (head_dim == 128) {
            if (ctx.rt.cos != nullptr)
                norm_rope_shelf_wave32_kernel<true, 128><<<grid, 32, 0, ctx.st>>>(
                    x, in_stride, gamma, out, epsilon, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low,
                    ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt, layout.pitch);
            else
                norm_rope_shelf_wave32_kernel<false, 128><<<grid, 32, 0, ctx.st>>>(
                    x, in_stride, gamma, out, epsilon, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low,
                    ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt, layout.pitch);
        } else {
            if (ctx.rt.cos != nullptr)
                norm_rope_shelf_wave32_kernel<true, 256><<<grid, 32, 0, ctx.st>>>(
                    x, in_stride, gamma, out, epsilon, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low,
                    ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt, layout.pitch);
            else
                norm_rope_shelf_wave32_kernel<false, 256><<<grid, 32, 0, ctx.st>>>(
                    x, in_stride, gamma, out, epsilon, ctx.theta_scale, ctx.k.freq_scale, ctx.k.corr_low,
                    ctx.k.corr_high, ctx.k.ext_factor, ctx.k.attn_factor, positions, ctx.mtab, ctx.rt, layout.pitch);
        }
        check_cuda_launch();
        return;
    }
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
