// engine/src/inkling2/hip/ink_hip_common.hip.h
// Multi-Gen AMD ROCm/HIP Primitives for Inkling-2-Mini (RDNA4 gfx120x, RDNA3/3.5 gfx110x/1103/1150/1151, RDNA2 gfx103x).
// MIT License - Copyright (c) 2026 Niko1221 and the Strata contributors.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata/core/device_error_exit.hpp"
#include "strata/hip_uma_guard.hpp"
#if __has_include("strata/core/hip_wave32_primitives.cuh")
#include "strata/core/hip_wave32_primitives.cuh"
#else
#include "../../../include/strata/core/hip_wave32_primitives.cuh"
#endif
#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#endif
#if __has_include("strata/gfx1101/wave32_dpp.cuh")
#include "strata/gfx1101/wave32_dpp.cuh"
#else
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#endif
#if __has_include("strata/gfx1101/quant_cvt.cuh")
#include "strata/gfx1101/quant_cvt.cuh"
#else
#include "../../../include/strata/gfx1101/quant_cvt.cuh"
#endif
#if __has_include("strata/gfx1101/wmma_tile.cuh")
#include "strata/gfx1101/wmma_tile.cuh"
#else
#include "../../../include/strata/gfx1101/wmma_tile.cuh"
#endif
#if __has_include("strata/kernels/bf16_bits.hpp")
#include "strata/kernels/bf16_bits.hpp"
#else
#include "../../../include/strata/kernels/bf16_bits.hpp"
#endif
#if __has_include("strata/quant/scalar_codecs.hpp")
#include "strata/quant/scalar_codecs.hpp"
#else
#include "../../../include/strata/quant/scalar_codecs.hpp"
#endif
#if __has_include("strata/platform/host_helpers.hpp")
#include "strata/platform/host_helpers.hpp"
#else
#include "../../../include/strata/platform/host_helpers.hpp"
#endif

// ---- Compile-time architecture guards (strictly zero WMMA intrinsics on RDNA2 gfx103x!) ----
#if defined(__gfx1200__) || defined(__gfx1201__)
#define INK_GFX12 1
#else
#define INK_GFX12 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define INK_GFX11 1
#else
#define INK_GFX11 0
#endif

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__)
#define INK_RDNA2 1
#else
#define INK_RDNA2 0
#endif

#if INK_GFX12 || INK_GFX11
#define INK_HAS_WMMA 1
#else
#define INK_HAS_WMMA 0
#endif

#if INK_RDNA2 || defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__)
#define INK_HAS_SDOT4 1
#else
#define INK_HAS_SDOT4 0
#endif

#define INK_HCK(expr)                                                                                                  \
    do {                                                                                                               \
        hipError_t _e = (expr);                                                                                        \
        if (_e != hipSuccess) {                                                                                        \
            char _what[256];                                                                                           \
            std::snprintf(_what, sizeof(_what), "[ink-hip] HIP error %d at %s:%d", (int)_e, __FILE__, __LINE__);       \
            strata::core::exit_device_error(_what, hipGetErrorString(_e));                                             \
        }                                                                                                              \
    } while (0)

namespace strata::inkling2::hip {

using half_t = _Float16;
typedef _Float16 hv2 __attribute__((ext_vector_type(2)));
typedef _Float16 hv8 __attribute__((ext_vector_type(8)));
typedef _Float16 hv16 __attribute__((ext_vector_type(16)));
typedef short bf8 __attribute__((ext_vector_type(8)));
typedef short bf16v __attribute__((ext_vector_type(16)));
typedef float fv8 __attribute__((ext_vector_type(8)));
typedef int iv2 __attribute__((ext_vector_type(2)));
typedef int iv4 __attribute__((ext_vector_type(4)));
typedef int iv8 __attribute__((ext_vector_type(8)));

// ---- Opt-in switches of the MayaInk-AMD port (M-A load batching, M-B unembed block preload), default OFF ----
// Dynamically queried (zero static caching) with exact "1" matching so runtime/test env toggles take effect immediately.
inline bool ink_ma_loadbatch() noexcept {
    return strata::platform::parse_env_int("STRATA_INK_MA_LOADBATCH", 0) == 1;
}
inline bool ink_mb_preload() noexcept {
    return strata::platform::parse_env_int("STRATA_INK_MB_PRELOAD", 0) == 1;
}

// ---- Fast LDS barrier (delegated to strata::core::hip_lds_barrier) ----
__device__ __forceinline__ void sync_lds() {
    strata::core::hip_lds_barrier();
}

// ---- Wave32 DPP reductions (delegated to strata::core / strata::gfx1101::wave32, KLD=0 ascending order) ----
__device__ __forceinline__ float wave32_sum(float v) {
    return strata::core::wave32_reduce_sum_f32_asc(v);
}

__device__ __forceinline__ float wave32_max(float v) {
#if INK_GFX11
    return strata::gfx1101::wave32::reduce_max_f32<strata::gfx1101::wave32::ReduceOrder::Asc>(v);
#else
    return strata::core::wave32_reduce_max_f32(v);
#endif
}

// ---- Packed FP16 / BF16 / INT8 dot primitives ----
__device__ __forceinline__ uint32_t h2_pack(float a, float b) {
    const hv2 h = {(half_t)a, (half_t)b};
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ void h2_unpack(uint32_t w, float& a, float& b) {
    const hv2 h = __builtin_bit_cast(hv2, w);
    a = (float)h[0];
    b = (float)h[1];
}

__device__ __forceinline__ uint32_t h2_splat(float f) {
    const hv2 h = {(half_t)f, (half_t)f};
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ uint32_t h2_sub(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(hv2, a) - __builtin_bit_cast(hv2, b));
}

__device__ __forceinline__ uint32_t h2_mul(uint32_t a, uint32_t b) {
    return __builtin_bit_cast(uint32_t, __builtin_bit_cast(hv2, a) * __builtin_bit_cast(hv2, b));
}

__device__ __forceinline__ float fdot2_f32(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hv2, a), __builtin_bit_cast(hv2, b), c, false);
}

__device__ __forceinline__ int sdot4_i32(int a, int b, int c) {
#if INK_HAS_SDOT4
    return __builtin_amdgcn_sdot4(a, b, c, false);
#elif INK_GFX12
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return strata::gfx1101::cvt::sudot4_safe(a, b, c);
#endif
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return strata::kernels::f32_from_bf16(b);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    return strata::kernels::bf16_from_f32(f);
}

__device__ __forceinline__ int pack4_i8(int a, int b, int c, int d) {
    return static_cast<int>((static_cast<uint32_t>(a & 0xFF)) |
                            (static_cast<uint32_t>(b & 0xFF) << 8) |
                            (static_cast<uint32_t>(c & 0xFF) << 16) |
                            (static_cast<uint32_t>(d & 0xFF) << 24));
}

__device__ __forceinline__ int clamp_i8(float x) {
    const int v = __float2int_rn(x);
    return v < -127 ? -127 : (v > 127 ? 127 : v);
}

// ---- Exact SF4 (E2M1 NVFP4) register LUTs ----
// Standard E2M1 nibbles 0..15 -> {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
// Exact 2x integer representation fits in signed int8 [-12, +12] with ZERO rounding error!
//   w_exact = 0.5f * sf4_e2m1_i8_x2(nib) * f8_e4m3_to_f32(blk_scale) * outer_scale
__device__ __forceinline__ int8_t sf4_e2m1_i8_x2(uint32_t nib) {
    return strata::quant::kMxfp4E2M1Lut2xInt8[nib & 15u];
}

__device__ __forceinline__ half_t sf4_e2m1_f16(uint32_t nib) {
    // Exact FP16 bit patterns for {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}
    static constexpr uint16_t kLut[16] = {
        0x0000u, 0x3800u, 0x3C00u, 0x3E00u, 0x4000u, 0x4200u, 0x4400u, 0x4600u,
        0x8000u, 0xB800u, 0xBC00u, 0xBE00u, 0xC000u, 0xC200u, 0xC400u, 0xC600u
    };
    return __builtin_bit_cast(half_t, kLut[nib & 15u]);
}

__device__ __forceinline__ float sf4_e2m1_f32(uint32_t nib) {
    return strata::gfx1101::cvt::e2m1_decode_f32(static_cast<uint8_t>(nib));
}

// ---- Exact F8_E4M3FN & UE8M0 decoders (delegated to strata::gfx1101::cvt; 0x7F/0xFF guarded to 0.0f) ----
__device__ __forceinline__ float e4m3fn_to_f32(uint8_t b) {
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return strata::gfx1101::cvt::fp8_e4m3fn_to_f32(b);
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn(float x) {
    return strata::gfx1101::cvt::f32_to_fp8_e4m3fn(x);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return strata::gfx1101::cvt::e8m0_to_f32_safe(e);
}

// ---- SITU(beta=4.0, lb=25.0) double-softcapped MoE activation ----
// Wave s11p68: delegate sigmoid to strata::src_common::safe_sigmoid_80_fast (fixes unclamped __expf overflow/NaN).
__device__ __forceinline__ float situ_f32(float g, float u, float beta = 4.0f, float lb = 25.0f) {
    if (!isfinite(g) || !isfinite(u)) return 0.0f;
    const float sig = ::strata::src_common::safe_sigmoid_80_fast(g);
    const float g_act = beta * tanhf(g / beta) * sig;
    const float u_act = lb * tanhf(u / lb);
    return g_act * u_act;
}

// ---- Multi-Gen WMMA Wrappers (strictly guarded — zero WMMA builtins compiled on RDNA2!) ----
__device__ __forceinline__ fv8 fv8_zero() { return fv8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ iv8 iv8_zero() { return iv8{0, 0, 0, 0, 0, 0, 0, 0}; }

#if INK_GFX12
using wmma_h_t = hv8;
using wmma_bf_t = bf8;
__device__ __forceinline__ wmma_h_t wmma_ld_h(const half_t* p, int hi) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + hi * 8);
    return __builtin_bit_cast(hv8, v);
}
__device__ __forceinline__ fv8 wmma_f16(wmma_h_t a, wmma_h_t b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ wmma_bf_t wmma_ld_bf(const uint16_t* p, int hi) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + hi * 8);
    return __builtin_bit_cast(bf8, v);
}
__device__ __forceinline__ fv8 wmma_bf16(wmma_bf_t a, wmma_bf_t b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
// RDNA4 2x-rate INT8 WMMA: 16x16x32 iu8 (iv4 = 16 int8 per half-wave!) and 16x16x16 iu8 (iv2 = 8 int8 per half-wave)
__device__ __forceinline__ iv4 wmma_ld_i8_k32(const int8_t* p, int hi) {
    const uint4 v = *reinterpret_cast<const uint4*>(p + hi * 16);
    return __builtin_bit_cast(iv4, v);
}
__device__ __forceinline__ iv8 wmma_i8_k32(iv4 a, iv4 b, iv8 c) {
#if __has_builtin(__builtin_amdgcn_wmma_i32_16x16x32_iu8_w32_gfx12)
    return __builtin_amdgcn_wmma_i32_16x16x32_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    const iv2 a0 = {a[0], a[1]}, a1 = {a[2], a[3]};
    const iv2 b0 = {b[0], b[1]}, b1 = {b[2], b[3]};
    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);
#endif
}
__device__ __forceinline__ iv2 wmma_ld_i8_k16(const int8_t* p, int hi) {
    const uint2 v = *reinterpret_cast<const uint2*>(p + hi * 8);
    return __builtin_bit_cast(iv2, v);
}
__device__ __forceinline__ iv8 wmma_i8_k16(iv2 a, iv2 b, iv8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
__device__ __forceinline__ int wmma_acc_m(int r, int lane) { return strata::gfx1101::wmma::wmma_d_row(r, lane); }
__device__ __forceinline__ int wmma_acc_n(int r, int lane) { (void)r; return strata::gfx1101::wmma::wmma_d_col(lane); }
#elif INK_GFX11
using wmma_h_t = hv16;
using wmma_bf_t = bf16v;
__device__ __forceinline__ wmma_h_t wmma_ld_h(const half_t* p, int /*hi*/) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(hv16, v);
}
__device__ __forceinline__ fv8 wmma_f16(wmma_h_t a, wmma_h_t b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
__device__ __forceinline__ wmma_bf_t wmma_ld_bf(const uint16_t* p, int /*hi*/) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    typedef unsigned u32x8 __attribute__((ext_vector_type(8)));
    const u32x8 v = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(bf16v, v);
}
__device__ __forceinline__ fv8 wmma_bf16(wmma_bf_t a, wmma_bf_t b, fv8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ iv4 wmma_ld_i8_k16_g11(const int8_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    return __builtin_bit_cast(iv4, v);
}
__device__ __forceinline__ iv8 wmma_i8_k16_g11(iv4 a, iv4 b, iv8 c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
__device__ __forceinline__ int wmma_acc_m(int r, int lane) { return strata::gfx1101::wmma::wmma_d_row(r, lane); }
__device__ __forceinline__ int wmma_acc_n(int r, int lane) { (void)r; return strata::gfx1101::wmma::wmma_d_col(lane); }
#endif

}  // namespace strata::inkling2::hip
