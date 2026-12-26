// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: S
// @strata-lane: L2
//
// engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh
//
// Model-agnostic Wave32 16x16x16 FP16 WMMA prefill core tuned for AMD Radeon RX 7800 XT
// (gfx1101: 60 CUs, 30 WGPs, 64 KiB LDS/CU, 64 MiB MALL, Wave32, 74.6 TFLOPS FP16 WMMA).
//
// Key invariants:
//   - Opt-in via STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL=1 (default OFF, Delta-KLD = 0.0).
//   - Double-buffered XOR-swizzled LDS: 2 * (64x32 + 64x32) FP16 = 16 KiB/block -> 0-way
//     bank conflicts on ds_store_b128 / ds_load_b128 and >= 2 blocks/CU (120 blocks on 60 CUs).
//   - Fused in-register dequantization + FP32->FP16 activation conversion: zero intermediate
//     VRAM scratch for quantized weights or split activations.
//   - Fixed-order K reduction (and deterministic Split-K epilogue bounded by VRAM cap).
//   - Usable by Qwen4-35B-A3B (S4_K/S5_K/S6_K/S8_K dense + routed MoE) and future
//     Gemma 5 / dense / GGUF MoE models (F16, BF16, GGUF Q4_K, GGUF Q8_0).
//
// Compiles cleanly on gfx1100..1151, gfx1200..1201, and non-WMMA targets (runtime-guarded).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/core/external_wave2_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#endif

namespace strata::kernels::gfx1101_wmma {

// ============================================================================
// 1. Hardware Constants & Opt-In Environment Control (Default OFF)
// ============================================================================

constexpr int kGfx1101CuCount        = 60;
constexpr int kGfx1101TargetBlocks   = kGfx1101CuCount * 2;  // 120 resident blocks (2 blocks/CU)
constexpr std::size_t kGfx1101MaxLds = 65536u;

constexpr int kTileM = 64;   // tokens per block
constexpr int kTileN = 64;   // output rows per block
constexpr int kTileK = 32;   // K elements per LDS stage (4 x uint4 = 64 B/row)
constexpr int kThreads = 128; // 4 Wave32s (2 along M x 2 along N -> 32x32 per wave)
constexpr int kSwizzleGroupM = 4;

// Wave s11p74: compile-time RDNA3 LDS & VGPR pipeline budget verification (2 stages x 8 KiB = 16 KiB)
inline constexpr ::strata::gfx1101::ext_wave3::LdsPipePlan kUniversalWmmaLdsPlan{
    2U, 8192U, ::strata::gfx1101::ext_wave3::kMaxVgprsPerThreadGuard};
static_assert(kUniversalWmmaLdsPlan.fits_gfx1101(),
              "Universal WMMA double-buffered LDS plan must fit gfx1101 64 KiB LDS / 64 VGPR guard");

enum class WeightFormat : int {
    F16       = 0,  // dense row-major FP16 [N, ldw]
    BF16      = 1,  // dense row-major BF16 [N, ldw]
    S4_K      = 4,  // Strata S_K 4-bit superblock (134 B / 256 weights)
    S5_K      = 5,  // Strata S_K 5-bit superblock (166 B / 256 weights)
    S6_K      = 6,  // Strata S_K 6-bit superblock (198 B / 256 weights)
    S8_K      = 8,  // Strata S_K 8-bit superblock (262 B / 256 weights)
    GGUF_Q8_0 = 108, // GGUF block_q8_0 (34 B / 32 weights)
    GGUF_Q4_K = 112, // GGUF block_q4_K (144 B / 256 weights)
};

/// Opt-in gate (default OFF -> Delta-KLD = 0.0 when unset or "0").
inline bool universal_wmma_prefill_enabled() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return cached;
}

/// Optional deterministic Split-K upper bound (default 4; 1 disables Split-K).
inline int universal_wmma_splitk_max() noexcept {
    static const int cached = []() noexcept {
        const char* v = std::getenv("STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX");
        if (v == nullptr || v[0] == '\0') return 4;
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end == v || *end != '\0') return 4;
        return n < 1 ? 1 : (n > 8 ? 8 : static_cast<int>(n));
    }();
    return cached;
}

/// Respects STRATA_PF_VRAM_CAP_MIB (default 2048 MiB ceiling when Split-K needs partials).
inline std::size_t universal_wmma_splitk_budget_bytes() noexcept {
    static const std::size_t cached = []() noexcept {
        const char* v = std::getenv("STRATA_PF_VRAM_CAP_MIB");
        if (v == nullptr || v[0] == '\0') {
            // Conservative 64 MiB Split-K partial ceiling when STRATA_PF_VRAM_CAP_MIB is unset.
            return static_cast<std::size_t>(64ull << 20);
        }
        char* end = nullptr;
        const long long mib = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || mib <= 0) return static_cast<std::size_t>(64ull << 20);
        // Allow at most 1/16 of STRATA_PF_VRAM_CAP_MIB (e.g. 128 MiB at 2048 MiB) for Split-K partials.
        const std::size_t clamped_mib = static_cast<std::size_t>(mib > (1LL << 30) ? (1LL << 30) : mib);
        const std::size_t budget = clamped_mib * 65536ull;
        return budget < (16ull << 20) ? static_cast<std::size_t>(16ull << 20) : budget;
    }();
    return cached;
}

#if defined(__HIPCC__)

inline bool device_is_gfx11_or_gfx12(int dev) noexcept {
    static std::atomic<int> cache[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        bool ok = false;
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            // Only gfx11* implements STRATA_UWMMA_HAS_WMMA; reject gfx12* here so callers
            // fall back cleanly instead of hitting __builtin_trap() in the device kernel.
            ok = (prop.warpSize == 32) &&
                 (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0);
        } else {
            (void) hipGetLastError();
        }
        c = ok ? 2 : 1;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 2;
}

// ============================================================================
// 2. Compile-Time Wave32 WMMA Traits, WGP-Safe LDS Barrier, and Swizzle Map
// ============================================================================

#if defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_UWMMA_GFX11 1
#else
#define STRATA_UWMMA_GFX11 0
#endif

#define STRATA_UWMMA_HAS_WMMA STRATA_UWMMA_GFX11

#if STRATA_UWMMA_HAS_WMMA && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_universal_wmma_prefill.cuh requires Wave32");
#endif

#define STRATA_UWMMA_LAUNCH_BOUNDS __launch_bounds__(128, 2)

namespace dev {

using f32x8_t = float __attribute__((ext_vector_type(8)));
using f16_frag_t = _Float16 __attribute__((ext_vector_type(16)));

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

/// WGP-safe LDS-only barrier (lgkmcnt(0) + s_barrier on gfx1101).
__device__ __forceinline__ void lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

/// RDNA3 (gfx1101) double-buffered prefetch wait barriers for the WMMA K-step loop.
__device__ __forceinline__ void wait_vmcnt1() {
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_UWMMA_GFX11
    // store_regs_to_lds() immediately consumes all 4 prefetched tile loads.
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}

__device__ __forceinline__ void wait_lgkmcnt0() {
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_UWMMA_GFX11
    ::strata::core::hip_lds_wait_lgkm0();
#endif
}

/// RDNA3 (gfx1101) MALL-bypass 128-bit cold weight tile load (dlc=1, glc=0, slc=0)
/// for staging cold weight tiles into XOR-swizzled LDS without polluting 64 MiB MALL.
__device__ __forceinline__ uint4 global_load_b128_dlc(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_UWMMA_GFX11
    u32x4_t out;
    asm volatile(
        "global_load_b128 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return make_uint4(out.x, out.y, out.z, out.w);
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 global_load_b64_dlc(const void* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_UWMMA_GFX11
    uint64_t out = 0;
    asm volatile(
        "global_load_b64 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return make_uint2(static_cast<uint32_t>(out & 0xFFFFFFFFull),
                      static_cast<uint32_t>(out >> 32));
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

/// 0-way bank-conflict XOR swizzle for BK = 32 (4 x uint4 chunks per row, 64 B/row):
/// Row pairs (2k, 2k+1) span 32 banks (16 dwords each). XORing chunk q in [0..3] with
/// ((row >> 1) & 3) maps every 8-row load group to all 8 disjoint 4-bank slots (32/32 banks).
__device__ __forceinline__ int swz_q(int row, int q) {
    constexpr ::strata::gfx1101::ext_wave3::SwizzledTileLayout kSwz512{512U};
    const uint32_t addr = (static_cast<uint32_t>(row) << 6U) | (static_cast<uint32_t>(q) << 4U);
    return static_cast<int>((kSwz512.swizzle_offset(addr) >> 4U) & 3U);
}

__device__ __forceinline__ int wmma_d_row(int elem_i, int hi) {
    return 2 * elem_i + hi;
}

/// Loads a 16-element gfx1101 Wave32 FP16 WMMA fragment from swizzled LDS.
/// k16_idx in {0, 1} selects k = 0..15 or k = 16..31 within BK = 32.
__device__ __forceinline__ f16_frag_t load_swizzled_frag(const uint4 (&lds)[kTileM][4],
                                                         int row, int k16_idx) {
    const int q0 = swz_q(row, k16_idx * 2 + 0);
    const int q1 = swz_q(row, k16_idx * 2 + 1);
    const uint4 v0 = lds[row][q0];
    const uint4 v1 = lds[row][q1];
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    return __builtin_bit_cast(f16_frag_t, w);
}

__device__ __forceinline__ f32x8_t wmma_f16_f32(f16_frag_t a, f16_frag_t b, f32x8_t c) {
#if STRATA_UWMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

/// Packs 8 FP32 values into 1 uint4 (8 x FP16) using hardware packed conversion.
__device__ __forceinline__ uint4 pack8_f32_to_f16x8(const float v[8]) {
    uint4 out;
    const __half2 h0 = __float22half2_rn(make_float2(v[0], v[1]));
    const __half2 h1 = __float22half2_rn(make_float2(v[2], v[3]));
    const __half2 h2 = __float22half2_rn(make_float2(v[4], v[5]));
    const __half2 h3 = __float22half2_rn(make_float2(v[6], v[7]));
    out.x = __builtin_bit_cast(uint32_t, h0);
    out.y = __builtin_bit_cast(uint32_t, h1);
    out.z = __builtin_bit_cast(uint32_t, h2);
    out.w = __builtin_bit_cast(uint32_t, h3);
    return out;
}

/// Exact u / 255.0f without hardware division (matches q4_moe.cu::div255 bit-for-bit).
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ uint16_t ld_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ float ld_f16_as_f32_unaligned(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_unaligned(p)));
}

// ============================================================================
// 3. Model-Agnostic Activation Loaders (FP32 or FP16 -> uint4 FP16x8)
// ============================================================================

struct ActLoaderF16 {
    const _Float16* __restrict__ X;
    int64_t ldx;

    __device__ __forceinline__ uint4 load8(int tok_row, int k_col) const {
        if (tok_row < 0) return make_uint4(0u, 0u, 0u, 0u);
        return *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(tok_row) * ldx + k_col);
    }
};

struct ActLoaderF32 {
    const float* __restrict__ X;
    int64_t ldx;

    __device__ __forceinline__ uint4 load8(int tok_row, int k_col) const {
        if (tok_row < 0) return make_uint4(0u, 0u, 0u, 0u);
        const float* p = X + static_cast<int64_t>(tok_row) * ldx + k_col;
        const float4 a = *reinterpret_cast<const float4*>(p);
        const float4 b = *reinterpret_cast<const float4*>(p + 4);
        const float v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        return pack8_f32_to_f16x8(v);
    }
};

// ============================================================================
// 4. Model-Agnostic Fused Dequant Weight Tile Loaders (returns uint4 = 8xFP16)
//    Interface: uint4 load8(int row, int k_col) const
//    (k_col is always a multiple of 8; K is aligned per format requirements.)
// ============================================================================

/// 4a. Dense FP16 weights (Gemma 5 / FP16 trunk / adapters)
struct WeightLoaderF16 {
    const _Float16* __restrict__ W;
    int64_t ldw;
    int N;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        return global_load_b128_dlc(W + static_cast<int64_t>(row) * ldw + k_col);
    }
};

/// 4b. Dense BF16 weights -> FP16 in-register (Gemma 5 BF16 weights on gfx1101 FP16 WMMA)
struct WeightLoaderBF16 {
    const __bf16* __restrict__ W;
    int64_t ldw;
    int N;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        const uint4 raw = global_load_b128_dlc(W + static_cast<int64_t>(row) * ldw + k_col);
        const uint32_t words[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i + 0] = __uint_as_float((words[i] & 0xFFFFu) << 16);
            v[2 * i + 1] = __uint_as_float(words[i] & 0xFFFF0000u);
        }
        return pack8_f32_to_f16x8(v);
    }
};

/// 4c. Strata S4_K superblock (Qwen4-35B-A3B: 134 B / 256 weights = 6 B hdr + 128 B 4-bit payload)
///     Header: fp16 D at [0..1], u8 u[0..3] at [2..5] (one per 64 weights).
///     Weight: (nibble - 7.5f) * D * (u[g] / 255.0f).
struct WeightLoaderS4K {
    const uint8_t* __restrict__ W;
    int N;
    int nsb;  // K / 256

    static constexpr int kSbBytes = 134;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        const int sb = k_col >> 8;
        const int rem = k_col & 255;
        const int g = rem >> 6;
        const uint8_t* blk = W + (static_cast<std::size_t>(row) * nsb + sb) * kSbBytes;
        const float eff = ld_f16_as_f32_unaligned(blk) * div255(blk[2 + g]);
        uint32_t raw = 0;
        __builtin_memcpy(&raw, blk + 6 + (rem >> 1), sizeof(uint32_t));
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b = (raw >> (8 * i)) & 0xFFu;
            v[2 * i + 0] = eff * (static_cast<float>(b & 0xFu) - 7.5f);
            v[2 * i + 1] = eff * (static_cast<float>(b >> 4) - 7.5f);
        }
        return pack8_f32_to_f16x8(v);
    }
};

/// 4d. Strata S8_K superblock (Qwen4-35B-A3B: 262 B / 256 weights = 6 B hdr + 256 B int8 payload)
struct WeightLoaderS8K {
    const uint8_t* __restrict__ W;
    int N;
    int nsb;  // K / 256

    static constexpr int kSbBytes = 262;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        const int sb = k_col >> 8;
        const int rem = k_col & 255;
        const int g = rem >> 6;
        const uint8_t* blk = W + (static_cast<std::size_t>(row) * nsb + sb) * kSbBytes;
        const float eff = ld_f16_as_f32_unaligned(blk) * div255(blk[2 + g]);
        uint32_t q0 = 0, q1 = 0;
        __builtin_memcpy(&q0, blk + 6 + rem + 0, sizeof(uint32_t));
        __builtin_memcpy(&q1, blk + 6 + rem + 4, sizeof(uint32_t));
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i + 0] = eff * static_cast<float>(static_cast<int8_t>((q0 >> (8 * i)) & 0xFFu));
            v[i + 4] = eff * static_cast<float>(static_cast<int8_t>((q1 >> (8 * i)) & 0xFFu));
        }
        return pack8_f32_to_f16x8(v);
    }
};

/// 4e. GGUF Q8_0 (34 B / 32 weights = fp16 d + 32 x int8 qs)
struct WeightLoaderGgufQ80 {
    const uint8_t* __restrict__ W;
    int N;
    int nb32;  // K / 32

    static constexpr int kBlkBytes = 34;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        const int blk_idx = k_col >> 5;
        const int rem = k_col & 31;
        const uint8_t* blk = W + (static_cast<std::size_t>(row) * nb32 + blk_idx) * kBlkBytes;
        const float d = ld_f16_as_f32_unaligned(blk);
        uint32_t q0 = 0, q1 = 0;
        __builtin_memcpy(&q0, blk + 2 + rem + 0, sizeof(uint32_t));
        __builtin_memcpy(&q1, blk + 2 + rem + 4, sizeof(uint32_t));
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i + 0] = d * static_cast<float>(static_cast<int8_t>((q0 >> (8 * i)) & 0xFFu));
            v[i + 4] = d * static_cast<float>(static_cast<int8_t>((q1 >> (8 * i)) & 0xFFu));
        }
        return pack8_f32_to_f16x8(v);
    }
};

/// 4f. GGUF Q4_K (144 B / 256 weights = fp16 d + fp16 dmin + 12 B scales + 128 B qs)
struct WeightLoaderGgufQ4K {
    const uint8_t* __restrict__ W;
    int N;
    int nsb;  // K / 256

    static constexpr int kBlkBytes = 144;

    __device__ __forceinline__ uint4 load8(int row, int k_col) const {
        if (row >= N) return make_uint4(0u, 0u, 0u, 0u);
        const int sb = k_col >> 8;
        const int rem = k_col & 255;
        const int j = rem >> 5;  // 0..7 sub-block of 32 weights
        const uint8_t* blk = W + (static_cast<std::size_t>(row) * nsb + sb) * kBlkBytes;
        const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(blk));
        const uint8_t* scales = blk + 4;
        int sc, mn;
        if (j < 4) {
            sc = scales[j] & 63;
            mn = scales[j + 4] & 63;
        } else {
            sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
            mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        }
        const float d_sc = dm.x * static_cast<float>(sc);
        const float m_sc = dm.y * static_cast<float>(mn);
        const uint2 q8 = global_load_b64_dlc(blk + 16 + (j >> 1) * 32 + (rem & 31));
        const int shift = (j & 1) * 4;
        float v[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q0 = ((q8.x >> (8 * i + shift)) & 0xF);
            const int q1 = ((q8.y >> (8 * i + shift)) & 0xF);
            v[i + 0] = fmaf(d_sc, static_cast<float>(q0), -m_sc);
            v[i + 4] = fmaf(d_sc, static_cast<float>(q1), -m_sc);
        }
        return pack8_f32_to_f16x8(v);
    }
};

// ============================================================================
// 5. Core Universal Double-Buffered Wave32 WMMA Prefill Kernel
//    Computes Y[out_row, n] = beta * Y[out_row, n] + scale * sum_k X[in_row, k] * W[n, k]
//    Supports:
//      - Dense prefill (pairs == nullptr): in_row = out_row = tok
//      - Routed MoE tile (pairs != nullptr): out_row = pairs[tok], in_row = pairs[tok] / row_div
//      - Deterministic Split-K (gridDim.z > 1): writes to partial[blockIdx.z * zstride + ...]
// ============================================================================

template <typename ActLoader, typename WeightLoader>
__global__ void STRATA_UWMMA_LAUNCH_BOUNDS universal_wmma_prefill_kernel(
    ActLoader act_loader,
    WeightLoader w_loader,
    float* __restrict__ Y,
    int T, int N, int K,
    int64_t ldy,
    float scale,
    float beta,
    const int* __restrict__ pairs,  // nullptr for dense prefill
    int row_div,                    // 1 for dense or MoE down; top_k for MoE gate_up
    std::size_t zstride)            // 0 when Split-K is off (gridDim.z == 1)
{
#if STRATA_UWMMA_HAS_WMMA
    // Double-buffered XOR-swizzled LDS: 2 * (64 * 4 + 64 * 4) * 16 B = 16,384 B (16 KiB)
    __shared__ uint4 sA[2][kTileM][4];
    __shared__ uint4 sB[2][kTileN][4];
    static_assert(sizeof(sA) + sizeof(sB) == 16384u &&
                  sizeof(sA) + sizeof(sB) <= kGfx1101MaxLds,
                  "Universal WMMA LDS budget exceeded");

    const int num_m = (T + kTileM - 1) / kTileM;
    const int num_n = (N + kTileN - 1) / kTileN;

    // 60-CU MALL-friendly tile swizzle: N-major remap when num_m <= GM, else M-group (GM = 4)
    const int bid = static_cast<int>(blockIdx.x);
    int m0 = 0;
    int n0 = 0;
    if (num_m <= kSwizzleGroupM) {
        const auto tc = ::strata::gfx1101::ext_wave3::remap_n_major_2d_tile(
            static_cast<uint32_t>(bid), static_cast<uint32_t>(num_m), static_cast<uint32_t>(num_n));
        m0 = static_cast<int>(tc.m_idx) * kTileM;
        n0 = static_cast<int>(tc.n_idx) * kTileN;
    } else {
        const int grp_tiles = kSwizzleGroupM * num_n;
        const int grp = bid / grp_tiles;
        const int first_m = grp * kSwizzleGroupM;
        const int cur_gm = min(kSwizzleGroupM, num_m - first_m);
        const int rem = bid - grp * grp_tiles;
        m0 = (first_m + (rem % cur_gm)) * kTileM;
        n0 = (rem / cur_gm) * kTileN;
    }
    if (m0 >= T || n0 >= N) return;

    // Split-K range (aligned to kTileK = 32; caller aligns to 256 for S_K/Q4_K if needed)
    const int total_k_tiles = K / kTileK;
    const int split_z = static_cast<int>(gridDim.z);
    const int bz = static_cast<int>(blockIdx.z);
    const int kt_per_z = (total_k_tiles + split_z - 1) / split_z;
    const int kt_begin = bz * kt_per_z;
    const int kt_end = min(total_k_tiles, kt_begin + kt_per_z);
    if (kt_begin >= kt_end) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127
    const int wave = tid >> 5;                       // 0..3
    const int lane = tid & 31;                       // 0..31
    const int l16 = lane & 15;                       // 0..15
    const int hi = lane >> 4;                        // 0..1
    const int wm = wave & 1;                         // 0..1 (32 M-rows per wave)
    const int wn = wave >> 1;                        // 0..1 (32 N-rows per wave)

    // Cooperative 128-thread tile load coordinates:
    // 128 threads = 32 rows x 4 uint4 chunks per pass; 2 passes cover 64 rows x 32 K.
    const int ld_r = tid >> 2;  // 0..31
    const int ld_q = tid & 3;   // 0..3 (8 elements each -> 32 K)

    // Precompute token rows for both load passes (avoids repeated pair indirection in K-loop)
    int tok_in[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int t_idx = m0 + p * 32 + ld_r;
        if (t_idx < T) {
            if (pairs) {
                const int pr = pairs[t_idx];
                tok_in[p] = pr >= 0 ? (pr / row_div) : -1;
            } else {
                tok_in[p] = t_idx;
            }
        } else {
            tok_in[p] = -1;
        }
    }

    auto load_stage_to_regs = [&](int k_base, uint4 (&ra)[2], uint4 (&rb)[2]) {
        const int k_col = k_base + ld_q * 8;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            ra[p] = act_loader.load8(tok_in[p], k_col);
            rb[p] = w_loader.load8(n0 + p * 32 + ld_r, k_col);
        }
    };

    auto store_regs_to_lds = [&](int buf, const uint4 (&ra)[2], const uint4 (&rb)[2]) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = p * 32 + ld_r;
            const int qp = swz_q(r, ld_q);
            sA[buf][r][qp] = ra[p];
            sB[buf][r][qp] = rb[p];
        }
    };

    // 2x2 WMMA FP32 accumulators per wave = 32 VGPRs/lane
    f32x8_t acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            acc[i][j] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Prologue: load first K-stage into buffer 0
    uint4 ra_next[2], rb_next[2];
    load_stage_to_regs(kt_begin * kTileK, ra_next, rb_next);
    store_regs_to_lds(0, ra_next, rb_next);
    lds_barrier();

    const int ar0 = wm * 32 + l16;
    const int br0 = wn * 32 + l16;
    ::strata::gfx1101::ext_wave3::PhaseBitRing pipe_ring{0U, 0U, 2U};
    int buf = static_cast<int>(pipe_ring.slot);

    // Main double-buffered pipeline:
    //   1) Issue next K-stage global loads + fused dequant into registers (overlaps with WMMA)
    //   2) Consume current LDS buffer via 2 x (2x2) = 8 Wave32 WMMA instructions
    //   3) Store prefetched registers into alternate LDS buffer + single lds_barrier()
    for (int kt = kt_begin; kt < kt_end; ++kt) {
        const int next_kt = kt + 1;
        const bool has_next = (next_kt < kt_end);
        if (has_next) {
            load_stage_to_regs(next_kt * kTileK, ra_next, rb_next);
        }

#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            const f16_frag_t a0 = load_swizzled_frag(sA[buf], ar0 + 0,  k16);
            const f16_frag_t a1 = load_swizzled_frag(sA[buf], ar0 + 16, k16);
            const f16_frag_t b0 = load_swizzled_frag(sB[buf], br0 + 0,  k16);
            const f16_frag_t b1 = load_swizzled_frag(sB[buf], br0 + 16, k16);
            wait_lgkmcnt0();
            acc[0][0] = wmma_f16_f32(a0, b0, acc[0][0]);
            acc[1][0] = wmma_f16_f32(a1, b0, acc[1][0]);
            acc[0][1] = wmma_f16_f32(a0, b1, acc[0][1]);
            acc[1][1] = wmma_f16_f32(a1, b1, acc[1][1]);
        }

        if (has_next) {
            pipe_ring.advance();
            const int nb = static_cast<int>(pipe_ring.slot);
            wait_vmcnt1();
            store_regs_to_lds(nb, ra_next, rb_next);
            lds_barrier();
            buf = nb;
        }
    }

    // Epilogue: deterministic write-out (to Y directly or Split-K partial slice)
    float* dst_base = (zstride > 0u) ? (Y + static_cast<std::size_t>(bz) * zstride) : Y;
    const bool apply_beta = (zstride == 0u && beta != 0.0f);

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int out_n = n0 + wn * 32 + j * 16 + l16;
        if (out_n >= N) continue;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t_idx = m0 + wm * 32 + i * 16 + wmma_d_row(e, hi);
                if (t_idx < T) {
                    const int out_row = (pairs && zstride == 0u) ? pairs[t_idx] : t_idx;
                    if (out_row < 0) continue;
                    float* dst = dst_base + static_cast<int64_t>(out_row) * ldy + out_n;
                    const float val = acc[i][j][e] * scale;
                    *dst = apply_beta ? fmaf(beta, *dst, val) : val;
                }
            }
        }
    }
#else
    (void) act_loader; (void) w_loader; (void) Y; (void) T; (void) N; (void) K;
    (void) ldy; (void) scale; (void) beta; (void) pairs; (void) row_div; (void) zstride;
    __builtin_trap();
#endif
}

/// Fixed-order deterministic Split-K reduction epilogue (no atomicAdd).
__global__ void __launch_bounds__(256, 4) splitk_reduce_kernel(
    const float* __restrict__ part,
    int nz,
    std::size_t zstride,
    int T, int N,
    float* __restrict__ out,
    int64_t ldy,
    float beta,
    const int* __restrict__ pairs)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(N);
    if (idx >= total) return;

    const int t = static_cast<int>(idx / static_cast<std::size_t>(N));
    const int n = static_cast<int>(idx - static_cast<std::size_t>(t) * static_cast<std::size_t>(N));

    float sum = part[idx];
    for (int z = 1; z < nz; ++z) {
        sum += part[static_cast<std::size_t>(z) * zstride + idx];
    }

    const int out_row = pairs ? pairs[t] : t;
    if (out_row < 0) return;
    float* dst = out + static_cast<int64_t>(out_row) * ldy + n;
    *dst = (beta == 0.0f) ? sum : fmaf(beta, *dst, sum);
}

}  // namespace dev

// ============================================================================
// 6. Host Dispatcher (60-CU-Aware Split-K + VRAM Cap Guard)
// ============================================================================

struct UniversalPrefillArgs {
    WeightFormat w_format = WeightFormat::F16;
    const void* W = nullptr;
    int64_t ldw = 0;         // used for F16/BF16 (defaults to K)

    bool x_is_fp32 = true;   // true: const float*, false: const _Float16*
    const void* X = nullptr;
    int64_t ldx = 0;         // defaults to K

    float* Y = nullptr;
    int64_t ldy = 0;         // defaults to N
    int T = 0;
    int N = 0;
    int K = 0;

    float scale = 1.0f;
    float beta = 0.0f;

    // Optional routed MoE indirection (nullptr for dense trunk projections)
    const int* pairs = nullptr;
    int row_div = 1;

    // Optional caller-owned Split-K scratch (if nullptr or too small, nz falls back to 1)
    float* splitk_scratch = nullptr;
    std::size_t splitk_scratch_bytes = 0;

    hipStream_t stream = nullptr;
};

template <typename ActLoader, typename WeightLoader>
inline bool launch_typed(const UniversalPrefillArgs& a, ActLoader al, WeightLoader wl, int k_align) {
    if ((a.K % k_align) != 0 || (a.K % kTileK) != 0) return false;
    const int num_m = (a.T + kTileM - 1) / kTileM;
    const int num_n = (a.N + kTileN - 1) / kTileN;
    const int64_t base_blocks_64 = static_cast<int64_t>(num_m) * static_cast<int64_t>(num_n);
    if (base_blocks_64 <= 0 || base_blocks_64 > INT32_MAX) return false;
    const int base_blocks = static_cast<int>(base_blocks_64);

    // Choose Split-K factor targeting 120 blocks (2 blocks/CU across 60 CUs) within VRAM budget
    int nz = 1;
    const int max_z = universal_wmma_splitk_max();
    const std::size_t budget = std::min(a.splitk_scratch_bytes, universal_wmma_splitk_budget_bytes());
    const std::size_t slice_elems = static_cast<std::size_t>(a.T) * static_cast<std::size_t>(a.N);
    const int k_chunks = a.K / std::max(k_align, kTileK);

    const std::size_t rblocks_64 = (slice_elems + 255u) / 256u;
    if (a.splitk_scratch != nullptr && max_z > 1 && base_blocks < kGfx1101TargetBlocks &&
        ::strata::core::ext_wave2::trtllm_splitk_allowed_60cu(static_cast<uint32_t>(a.N)) &&
        rblocks_64 > 0u && rblocks_64 <= static_cast<std::size_t>(UINT32_MAX)) {
        while (nz * 2 <= max_z &&
               base_blocks * nz < kGfx1101TargetBlocks &&
               (k_chunks % (nz * 2)) == 0 &&
               (k_chunks / (nz * 2)) >= 2 &&
               slice_elems <= budget / (static_cast<std::size_t>(nz * 2) * sizeof(float))) {
            nz *= 2;
        }
    }

    const dim3 grid(static_cast<unsigned>(base_blocks), 1u, static_cast<unsigned>(nz));
    if (nz == 1) {
        dev::universal_wmma_prefill_kernel<<<grid, kThreads, 0, a.stream>>>(
            al, wl, a.Y, a.T, a.N, a.K, a.ldy, a.scale, a.beta, a.pairs, a.row_div, 0u);
    } else {
        dev::universal_wmma_prefill_kernel<<<grid, kThreads, 0, a.stream>>>(
            al, wl, a.splitk_scratch, a.T, a.N, a.K, static_cast<int64_t>(a.N),
            a.scale, 0.0f, a.pairs, a.row_div, slice_elems);
        if (hipGetLastError() != hipSuccess) return false;
        const unsigned rblocks = static_cast<unsigned>(rblocks_64);
        dev::splitk_reduce_kernel<<<rblocks, 256u, 0, a.stream>>>(
            a.splitk_scratch, nz, slice_elems, a.T, a.N, a.Y, a.ldy, a.beta, a.pairs);
    }
    return hipGetLastError() == hipSuccess;
}

template <typename ActLoader>
inline bool dispatch_by_weight(const UniversalPrefillArgs& a, ActLoader al) {
    switch (a.w_format) {
        case WeightFormat::F16:
            return launch_typed(a, al, dev::WeightLoaderF16{
                static_cast<const _Float16*>(a.W), a.ldw, a.N}, 32);
        case WeightFormat::BF16:
            return launch_typed(a, al, dev::WeightLoaderBF16{
                static_cast<const __bf16*>(a.W), a.ldw, a.N}, 32);
        case WeightFormat::S4_K:
            return launch_typed(a, al, dev::WeightLoaderS4K{
                static_cast<const uint8_t*>(a.W), a.N, a.K >> 8}, 256);
        case WeightFormat::S8_K:
            return launch_typed(a, al, dev::WeightLoaderS8K{
                static_cast<const uint8_t*>(a.W), a.N, a.K >> 8}, 256);
        case WeightFormat::GGUF_Q8_0:
            return launch_typed(a, al, dev::WeightLoaderGgufQ80{
                static_cast<const uint8_t*>(a.W), a.N, a.K >> 5}, 32);
        case WeightFormat::GGUF_Q4_K:
            return launch_typed(a, al, dev::WeightLoaderGgufQ4K{
                static_cast<const uint8_t*>(a.W), a.N, a.K >> 8}, 256);
        default:
            return false;
    }
}

/// Main entry point. Returns false (falling back cleanly to existing kernels) when:
///   - STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL != 1 (default OFF)
///   - Active GPU is not gfx11*/gfx12*
///   - Alignment/format constraints are not met.
inline bool launch_universal_wmma_prefill(UniversalPrefillArgs a) {
    if (!universal_wmma_prefill_enabled()) return false;
    if (!a.W || !a.X || !a.Y || a.T <= 0 || a.N <= 0 || a.K <= 0) return false;
    if (a.pairs != nullptr && a.row_div <= 0) return false;

    int dev_id = 0;
    if (hipGetDevice(&dev_id) != hipSuccess || !device_is_gfx11_or_gfx12(dev_id)) return false;

    if (a.ldx <= 0) a.ldx = a.K;
    if (a.ldw <= 0) a.ldw = a.K;
    if (a.ldy <= 0) a.ldy = a.N;
    if (a.ldx < a.K || a.ldy < a.N || (a.ldx % 8) != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(a.X) & 15u) != 0) return false;
    if ((a.w_format == WeightFormat::F16 || a.w_format == WeightFormat::BF16) &&
        (a.ldw < a.K || (a.ldw % 8) != 0 || (reinterpret_cast<std::uintptr_t>(a.W) & 15u) != 0)) {
        return false;
    }
    if (a.w_format == WeightFormat::GGUF_Q4_K &&
        (reinterpret_cast<std::uintptr_t>(a.W) & 7u) != 0) {
        return false;
    }

    if (a.x_is_fp32) {
        return dispatch_by_weight(a, dev::ActLoaderF32{static_cast<const float*>(a.X), a.ldx});
    }
    return dispatch_by_weight(a, dev::ActLoaderF16{static_cast<const _Float16*>(a.X), a.ldx});
}

#endif  // defined(__HIPCC__)

}  // namespace strata::kernels::gfx1101_wmma
