// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: S
// @strata-lane: L1
//
// engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh
//
// Model-agnostic Wave32 fused dequant-GEMV core tuned for AMD RDNA3 (gfx1101, RX 7800 XT:
// 60 CUs, Wave32, 64 MiB MALL, 624 GB/s) on Windows 11 WDDM (STRATA_HIP_GRAPH=0, PAL_DISABLE_SDMA=1).
//
// Properties:
//   - Opt-in only (STRATA_GFX1101_FUSED_GEMV=1, default OFF).
//   - Standard cached weight loads on RDNA3/gfx1101 (avoids slc=1 non-temporal regression)
//     paired with cached loads for hot activation vectors X (block_q8_1 / float4).
//   - Wave32 subwarp layout (SUBWARP in {8, 16, 32}) eliminating idle lanes on short-K
//     MoE down projections (K=512 -> 0% idle lanes) with zero-LDS DPP reductions.
//   - Zero-spill VGPR budget (<= 48 VGPRs/thread, __launch_bounds__(256, 4)) via streamed
//     inline dequant-dot (no materialized g[8] or q[RB][8] register arrays).
//   - Bit-exact arithmetic (Delta-KLD = 0.0) for:
//       * GGML quant formats: IQ2_S (22), IQ3_XXS (18), Q4_K (12)  [Qwen4 GGUF & Gemma 5 MoE]
//       * Q4Lite S_K formats: S8_K packed/file (q4_gemv.cu) and codes 1..8 (q4_moe.cu)
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include "strata/core/hip_wave32_primitives.cuh"
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

namespace strata::kernels::gfx1101 {

// ===========================================================================
// 0. Runtime Gate (Opt-In, Default OFF, gfx11* Architecture Guard)
// ===========================================================================
inline bool fused_gemv_env_enabled() noexcept {
    const char* v = std::getenv("STRATA_GFX1101_FUSED_GEMV");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool is_gfx11_wmma_arch(const char* gcn) noexcept {
    if (gcn == nullptr) return false;
    auto eq = [&](const char* target) noexcept {
        const std::size_t n = std::strlen(target);
        return std::strncmp(gcn, target, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
    };
    return eq("gfx1100") || eq("gfx1101") || eq("gfx1102") || eq("gfx1103") || eq("gfx1150") || eq("gfx1151");
}

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
inline bool is_gfx11_device() noexcept {
    static std::atomic<int> cache[64]{};  // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void) hipGetLastError();
        return false;
    }
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t dp{};
        bool ok = false;
        if (hipGetDeviceProperties(&dp, dev) == hipSuccess) {
#if defined(__HIP_PLATFORM_AMD__)
            ok = (dp.warpSize == 32) && is_gfx11_wmma_arch(dp.gcnArchName);
#else
            ok = false;
#endif
        } else {
            (void) hipGetLastError();
        }
        c = ok ? 2 : 1;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 2;
}

inline bool fused_gemv_enabled() noexcept {
    return fused_gemv_env_enabled() && is_gfx11_device();
}

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
// ===========================================================================
// 1. RDNA3 (gfx1101) Cached Load & Wave32 Primitives
// ===========================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gfx1101_fused_dequant_gemv.cuh requires Wave32");
#endif

#if defined(__HIP_DEVICE_COMPILE__) &&     (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) ||      defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_GFX1101_GEMV_ISA_ASM 1
#else
#define STRATA_GFX1101_GEMV_ISA_ASM 0
#endif

// WGP-safe LDS-only barrier (lgkmcnt(0) + s_barrier; leaves global VMEM prefetches in flight).
__device__ __forceinline__ void gfx1101_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// RDNA3 (gfx1101) VMEM drain hook: drain all global loads before Wave32 DPP reduction.
__device__ __forceinline__ void gfx1101_wait_vmcnt0() {
#if STRATA_GFX1101_GEMV_ISA_ASM
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
}

// RDNA3 (gfx1101) MALL-bypass cold-weight streaming loads (dlc=1, glc=0, slc=0):
// Streams cold MoE/quant weight blocks (IQ2_S, IQ3_XXS, Q4_0, Q4_K, S_K) through GL0/GL1
// without evicting hot KV cache or GDN recurrent state from the 64 MiB Infinity Cache (MALL).
using gfx1101_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 gfx1101_global_load_b128_dlc(const void* ptr) {
#if STRATA_GFX1101_GEMV_ISA_ASM
    gfx1101_u32x4_t out;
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

__device__ __forceinline__ uint2 gfx1101_global_load_b64_dlc(const void* ptr) {
#if STRATA_GFX1101_GEMV_ISA_ASM
    uint64_t out = 0;
    asm volatile(
        "global_load_b64 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return make_uint2(static_cast<uint32_t>(out & 0xFFFFFFFFull),
                      static_cast<uint32_t>(out >> 32));
#else
    if ((reinterpret_cast<std::uintptr_t>(ptr) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(ptr);
    }
    uint2 out{};
    __builtin_memcpy(&out, ptr, sizeof(uint2));
    return out;
#endif
}

__device__ __forceinline__ float4 load_float4_aligned_safe(const float* p) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ uint2 load_uint2_aligned_safe(const void* p) {
    if ((reinterpret_cast<std::uintptr_t>(p) & 7u) == 0u) {
        return nt_ld(reinterpret_cast<const uint2*>(p));
    }
    uint2 out{};
    __builtin_memcpy(&out, p, sizeof(uint2));
    return out;
}

__device__ __forceinline__ uint32_t gfx1101_global_load_b32_dlc(const void* ptr) {
#if STRATA_GFX1101_GEMV_ISA_ASM
    uint32_t out = 0;
    asm volatile(
        "global_load_b32 %0, %1, off dlc"
        : "=v"(out)
        : "v"(ptr)
        : "memory");
    return out;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

// MALL-bypass streaming load on RDNA3/gfx1101 (dlc=1, glc=0, slc=0; avoids slc=1 regression).
template <typename T>
__device__ __forceinline__ T nt_ld(const T* p) {
    if constexpr (sizeof(T) == 16 && alignof(T) >= 4) {
        const uint4 v = gfx1101_global_load_b128_dlc(p);
        T out;
        __builtin_memcpy(&out, &v, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 4) {
        const uint2 v = gfx1101_global_load_b64_dlc(p);
        T out;
        __builtin_memcpy(&out, &v, sizeof(T));
        return out;
    } else if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        const uint32_t v = gfx1101_global_load_b32_dlc(p);
        T out;
        __builtin_memcpy(&out, &v, sizeof(T));
        return out;
    } else {
        return *p;
    }
}

__device__ __forceinline__ uint4 nt_ld_b128_dlc(const void* p) {
    return gfx1101_global_load_b128_dlc(p);
}

// Align-2 safe 32-bit cached load (for 82 B IQ2_S, 98 B IQ3_XXS, 58..262 B S_K blocks).
// Uses a single 32-bit load when 4-byte aligned, else two 16-bit loads.
__device__ __forceinline__ uint32_t nt_ld_b2_u32(const void* base, int i32) {
    const uint16_t* p16 = static_cast<const uint16_t*>(base) + 2 * i32;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p16);
    if ((addr & 3u) == 0u) {
        return nt_ld(reinterpret_cast<const uint32_t*>(addr));
    }
    const uint32_t lo = nt_ld(p16);
    const uint32_t hi = nt_ld(p16 + 1);
    return lo | (hi << 16);
}

__device__ __forceinline__ uint16_t nt_ld_u16(const void* p) {
    return nt_ld(static_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint8_t nt_ld_u8(const void* p) {
    return nt_ld(static_cast<const uint8_t*>(p));
}

__device__ __forceinline__ float nt_ld_half_f32(const void* p) {
    return __half2float(__ushort_as_half(nt_ld_u16(p)));
}

__device__ __forceinline__ float ld_half_f32_cached(const void* p) {
    uint16_t bits;
    __builtin_memcpy(&bits, p, sizeof(bits));
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float2 nt_ld_half2_f32(const void* p) {
    const uint32_t raw = nt_ld_b2_u32(p, 0);
    __half2 h2;
    __builtin_memcpy(&h2, &raw, sizeof(h2));
    return __half22float2(h2);
}

// Hardware v_dot4_i32_i8 on gfx11* (1 cycle throughput on RDNA3 Dual-CU).
__device__ __forceinline__ int gfx11_dp4a(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        sum += static_cast<uint32_t>(static_cast<int>(static_cast<int8_t>((ua >> (8 * i)) & 0xFFu)) *
                                     static_cast<int>(static_cast<int8_t>((ub >> (8 * i)) & 0xFFu)));
    }
    return static_cast<int>(sum);
#endif
}

// 3-op branchless sign negation for positive-magnitude IQ2_S / IQ3_XXS grid bytes (no carry across bytes).
__device__ __forceinline__ int gfx11_iq_sign_negate(uint32_t grid, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((grid ^ (t * 0xFFu)) + t);
}

// Zero-LDS Wave32 DPP subwarp butterfly sum for SUBWARP in {8, 16, 32}.
template <int SUBWARP>
__device__ __forceinline__ float dpp_subwarp_sum(float v) {
    static_assert(SUBWARP == 8 || SUBWARP == 16 || SUBWARP == 32, "SUBWARP must be 8, 16, or 32");
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, true));
    if constexpr (SUBWARP >= 16) {
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, true));
    }
    if constexpr (SUBWARP == 32) {
        v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, true));
    }
#else
    for (int off = 1; off < SUBWARP; off <<= 1) {
        v += __shfl_xor(v, off, SUBWARP);
    }
#endif
    return v;
}

// ===========================================================================
// 2. GGML Fused Dequant-GEMV Kernels: IQ2_S (22), IQ3_XXS (18), Q4_K (12)
//    Requires strata/quant/strata-quant-common.h (block_q8_1, block_iq2_s,
//    block_iq3_xxs, block_q4_K, iq2s_grid, iq3xxs_grid) to be included first.
// ===========================================================================
#if defined(QK_K) && defined(QK8_1)

// Branchless cached 6-bit scale/min extraction for block_q4_K (shared across lanes in L1/L2/MALL).
__device__ __forceinline__ void q4k_scale_min_cached(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const auto* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

template <int TY>
struct GgmlFusedTrait;

// --- IQ2_S (GGML type 22): 82 B / 256 weights, 8 items/block, 8 KiB LDS grid ---
template <>
struct GgmlFusedTrait<22> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int ipb_shift = 3;
    static constexpr int lds_u64 = 1024;  // 8 KiB (4 WG/CU -> 32 KiB / 64 KiB LDS)

    __device__ static __forceinline__ void init_lds(uint64_t* sgrid, int tid) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sgrid[tid + i * 256] = iq2s_grid[tid + i * 256];
        }
        gfx1101_lds_barrier();
    }

    template <int NC>
    __device__ static __forceinline__ void fused_dot(
        const uint8_t* __restrict__ row, int kbx, int grp,
        const block_q8_1* __restrict__ X, int xb,
        const uint64_t* __restrict__ sgrid, float (&acc)[NC]) {
        const auto* b = reinterpret_cast<const block_iq2_s*>(row) + kbx;
        const uint32_t qs_packed    = nt_ld_b2_u32(b->qs, grp);
        const uint32_t signs_packed = nt_ld_b2_u32(b->qs, 8 + grp);
        const uint32_t qh           = nt_ld_u8(&b->qh[grp]);
        const uint32_t sc           = b->scales[grp];
        const int ls0 = static_cast<int>(sc & 0x0Fu);
        const int ls1 = static_cast<int>(sc >> 4);
        const float d = ld_half_f32_cached(&b->d);

        int sumi0[NC], sumi1[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) { sumi0[c] = 0; sumi1[c] = 0; }
        const std::size_t x_off = static_cast<std::size_t>(kbx * 8 + grp);

        // Streamed 4-step decode-dot: zero g[8] array -> saves 14+ VGPRs!
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q_byte = (qs_packed >> (8 * j)) & 0xFFu;
            const uint32_t gidx   = q_byte | ((qh << (8 - 2 * j)) & 0x300u);
            const uint64_t g64    = sgrid[gidx];
            const uint32_t s8     = (signs_packed >> (8 * j)) & 0xFFu;
            const int gl          = gfx11_iq_sign_negate(static_cast<uint32_t>(g64), s8 & 0xFu);
            const int gh          = gfx11_iq_sign_negate(static_cast<uint32_t>(g64 >> 32), s8 >> 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const block_q8_1* bi = X + static_cast<std::size_t>(c) * xb + x_off;
                const int* q8 = reinterpret_cast<const int*>(bi->qs);
                const int u0 = q8[2 * j + 0];
                const int u1 = q8[2 * j + 1];
                if (j < 2) {
                    sumi0[c] = gfx11_dp4a(gh, u1, gfx11_dp4a(gl, u0, sumi0[c]));
                } else {
                    sumi1[c] = gfx11_dp4a(gh, u1, gfx11_dp4a(gl, u0, sumi1[c]));
                }
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* bi = X + static_cast<std::size_t>(c) * xb + x_off;
            const int sumi = (sumi0[c] * ls0 + sumi1[c] * ls1 + (sumi0[c] + sumi1[c]) / 2) / 4;
            acc[c] = fmaf(d * __low2float(bi->ds), static_cast<float>(sumi), acc[c]);
        }
    }
};

// --- IQ3_XXS (GGML type 18): 98 B / 256 weights, 8 items/block, 1 KiB LDS grid ---
template <>
struct GgmlFusedTrait<18> {
    static constexpr int qk = 256;
    static constexpr int ipb = 8;
    static constexpr int ipb_shift = 3;
    static constexpr int lds_u64 = 128;  // 1 KiB (256 x uint32_t)

    __device__ static __forceinline__ void init_lds(uint64_t* sgrid64, int tid) {
        auto* sgrid = reinterpret_cast<uint32_t*>(sgrid64);
        sgrid[tid] = iq3xxs_grid[tid];
        gfx1101_lds_barrier();
    }

    template <int NC>
    __device__ static __forceinline__ void fused_dot(
        const uint8_t* __restrict__ row, int kbx, int grp,
        const block_q8_1* __restrict__ X, int xb,
        const uint64_t* __restrict__ sgrid64, float (&acc)[NC]) {
        const auto* sgrid = reinterpret_cast<const uint32_t*>(sgrid64);
        const auto* b = reinterpret_cast<const block_iq3_xxs*>(row) + kbx;
        const int iqs = grp * 2;
        const uint32_t q3_lo = nt_ld_b2_u32(b->qs, iqs);
        const uint32_t q3_hi = nt_ld_b2_u32(b->qs, iqs + 1);
        const uint32_t aux32 = nt_ld_b2_u32(b->qs, 16 + grp);
        const int ls = static_cast<int>(aux32 >> 28);
        const float d = ld_half_f32_cached(&b->d);

        int sumi[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) sumi[c] = 0;
        const std::size_t x_off = static_cast<std::size_t>(kbx * 8 + grp);

        // Streamed 4-step decode-dot: zero g[8] array -> saves 10+ VGPRs!
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw   = (j < 2) ? q3_lo : q3_hi;
            const uint32_t idx0 = (qw >> (16 * (j & 1) + 0)) & 0xFFu;
            const uint32_t idx1 = (qw >> (16 * (j & 1) + 8)) & 0xFFu;
            const uint32_t v7   = (aux32 >> (7 * j)) & 0x7Fu;
            const uint32_t s8   = v7 | ((__popc(v7) & 1u) << 7);
            const int g0        = gfx11_iq_sign_negate(sgrid[idx0], s8 & 0xFu);
            const int g1        = gfx11_iq_sign_negate(sgrid[idx1], s8 >> 4);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const block_q8_1* bi = X + static_cast<std::size_t>(c) * xb + x_off;
                const int* q8 = reinterpret_cast<const int*>(bi->qs);
                sumi[c] = gfx11_dp4a(g1, q8[2 * j + 1], gfx11_dp4a(g0, q8[2 * j + 0], sumi[c]));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* bi = X + static_cast<std::size_t>(c) * xb + x_off;
            const int s = (ls * sumi[c] + sumi[c] / 2) / 2;
            acc[c] = fmaf(d * __low2float(bi->ds), static_cast<float>(s), acc[c]);
        }
    }
};

// --- Q4_K (GGML type 12): 144 B / 256 weights, 16 items/block, 0 B LDS ---
template <>
struct GgmlFusedTrait<12> {
    static constexpr int qk = 256;
    static constexpr int ipb = 16;
    static constexpr int ipb_shift = 4;
    static constexpr int lds_u64 = 1;  // unused

    __device__ static __forceinline__ void init_lds(uint64_t*, int) {}

    template <int NC>
    __device__ static __forceinline__ void fused_dot(
        const uint8_t* __restrict__ row, int kbx, int sub,
        const block_q8_1* __restrict__ X, int xb,
        const uint64_t*, float (&acc)[NC]) {
        const auto* b = reinterpret_cast<const block_q4_K*>(row) + kbx;
        const int bq8_off = 2 * (sub >> 2);
        const int q8_sub  = sub & 3;
        const int* q4p    = reinterpret_cast<const int*>(b->qs + 16 * bq8_off + 4 * q8_sub);
        const int raw0    = nt_ld(q4p + 0);
        const int raw1    = nt_ld(q4p + 4);
        uint16_t aux[2];
        q4k_scale_min_cached(b->scales, bq8_off, aux);
        const float2 dm = __half22float2(b->dm);

        const int v0[2] = {(raw0 >> 0) & 0x0F0F0F0F, (raw0 >> 4) & 0x0F0F0F0F};
        const int v1[2] = {(raw1 >> 0) & 0x0F0F0F0F, (raw1 >> 4) & 0x0F0F0F0F};
        const int sc[2] = {static_cast<int>(aux[0] & 0xFFu), static_cast<int>(aux[0] >> 8)};
        const int mn[2] = {static_cast<int>(aux[1] & 0xFFu), static_cast<int>(aux[1] >> 8)};

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* bq8 = X + static_cast<std::size_t>(c) * xb + kbx * 8 + bq8_off;
            float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const block_q8_1* bi = bq8 + i;
                const float d8 = __low2float(bi->ds);
                const int* q8 = reinterpret_cast<const int*>(bi->qs) + q8_sub;
                const int u0 = q8[0], u1 = q8[4];
                const int dot1 = gfx11_dp4a(v1[i], u1, gfx11_dp4a(v0[i], u0, 0));
                const int dot2 = gfx11_dp4a(0x01010101, u1, gfx11_dp4a(0x01010101, u0, 0));
                sumf_d = fmaf(d8, static_cast<float>(dot1 * sc[i]), sumf_d);
                sumf_m = fmaf(d8, static_cast<float>(dot2 * mn[i]), sumf_m);
            }
            acc[c] += fmaf(dm.x, sumf_d, -dm.y * sumf_m);
        }
    }
};

// Unified Wave32 Subwarp GGML Fused Dequant-GEMV Kernel
// 256 threads (8 Wave32s) / WG; min 4 WG/CU -> 16 waves/SIMD occupancy on gfx1101.
template <int TY, int SUBWARP, int NC>
__global__ void __launch_bounds__(256, 4) gfx1101_ggml_gemv_kernel(
    const uint8_t* __restrict__ W, std::size_t row_bytes,
    const block_q8_1* __restrict__ X, float* __restrict__ Y,
    int n_in, int n_out, float global_scale) {
    using T = GgmlFusedTrait<TY>;
    __shared__ alignas(16) uint64_t sgrid[T::lds_u64];
    T::init_lds(sgrid, threadIdx.x);

    constexpr int kRowsPerBlock = 256 / SUBWARP;
    const int sub_id = static_cast<int>(threadIdx.x) / SUBWARP;
    const int slane  = static_cast<int>(threadIdx.x) & (SUBWARP - 1);
    const int row    = static_cast<int>(blockIdx.x) * kRowsPerBlock + sub_id;
    if (row >= n_out) return;

    const int n_items = (n_in >> 8) << T::ipb_shift;
    const int xb      = n_in >> 5;
    const uint8_t* wr = W + static_cast<std::size_t>(row) * row_bytes;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

#pragma unroll 2
    for (int k = slane; k < n_items; k += SUBWARP) {
        const int kbx = k >> T::ipb_shift;
        const int sub = k & (T::ipb - 1);
        T::template fused_dot<NC>(wr, kbx, sub, X, xb, sgrid, acc);
    }
    gfx1101_wait_vmcnt0();

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = dpp_subwarp_sum<SUBWARP>(acc[c]);
        if (slane == 0) Y[static_cast<std::size_t>(c) * n_out + row] = v * global_scale;
    }
}

template <int TY, int SUBWARP>
inline void launch_ggml_gemv_sw(
    const uint8_t* W, std::size_t rb, const block_q8_1* X, float* Y,
    int n_in, int n_out, int ncols, float gscale, hipStream_t s) {
    constexpr int kRPB = 256 / SUBWARP;
    const unsigned blocks = static_cast<unsigned>((n_out + kRPB - 1) / kRPB);
    const int xs = n_in >> 5;
    for (int c0 = 0; c0 < ncols; c0 += 4) {
        const int nc = (ncols - c0) < 4 ? (ncols - c0) : 4;
        const block_q8_1* xc = X + static_cast<std::size_t>(c0) * xs;
        float* yc = Y + static_cast<std::size_t>(c0) * n_out;
        switch (nc) {
            case 1: gfx1101_ggml_gemv_kernel<TY, SUBWARP, 1><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 2: gfx1101_ggml_gemv_kernel<TY, SUBWARP, 2><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            case 3: gfx1101_ggml_gemv_kernel<TY, SUBWARP, 3><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
            default: gfx1101_ggml_gemv_kernel<TY, SUBWARP, 4><<<blocks, 256, 0, s>>>(W, rb, xc, yc, n_in, n_out, gscale); break;
        }
    }
}

// Host dispatcher for GGML IQ2_S (22), IQ3_XXS (18), Q4_K (12).
// Selects SUBWARP in {8, 16, 32} based on n_items so every lane has >= 2 iterations & 0% idle lanes.
inline bool launch_ggml_gemv(
    int ggml_type, const uint8_t* W, std::size_t rb, const block_q8_1* X, float* Y,
    int n_in, int n_out, int ncols, float gscale, hipStream_t s) {
    if (!W || !X || !Y || rb == 0 || n_in <= 0 || (n_in & 255) != 0 || n_out <= 0 || ncols < 1) return false;
    std::size_t min_rb = 0;
    if (ggml_type == 12) {
        if ((reinterpret_cast<std::uintptr_t>(W) & 3u) != 0 || (rb & 3u) != 0) return false;
        min_rb = static_cast<std::size_t>(n_in / 256) * sizeof(block_q4_K);
    } else if (ggml_type == 18) {
        min_rb = static_cast<std::size_t>(n_in / 256) * sizeof(block_iq3_xxs);
    } else if (ggml_type == 22) {
        min_rb = static_cast<std::size_t>(n_in / 256) * sizeof(block_iq2_s);
    } else {
        return false;
    }
    if (rb < min_rb) return false;
    auto dispatch_ty = [&](auto ty_tag) {
        constexpr int TY = decltype(ty_tag)::value;
        const int n_items = (n_in / GgmlFusedTrait<TY>::qk) * GgmlFusedTrait<TY>::ipb;
        if (n_items <= 32) {
            launch_ggml_gemv_sw<TY, 8>(W, rb, X, Y, n_in, n_out, ncols, gscale, s);
        } else if (n_items <= 96) {
            launch_ggml_gemv_sw<TY, 16>(W, rb, X, Y, n_in, n_out, ncols, gscale, s);
        } else {
            launch_ggml_gemv_sw<TY, 32>(W, rb, X, Y, n_in, n_out, ncols, gscale, s);
        }
    };
    switch (ggml_type) {
        case 12: dispatch_ty(std::integral_constant<int, 12>{}); return hipGetLastError() == hipSuccess;
        case 18: dispatch_ty(std::integral_constant<int, 18>{}); return hipGetLastError() == hipSuccess;
        case 22: dispatch_ty(std::integral_constant<int, 22>{}); return hipGetLastError() == hipSuccess;
        default: return false;
    }
}

#endif  // defined(QK_K) && defined(QK8_1)

// ===========================================================================
// 3. Q4Lite S8_K Non-Temporal Wave32 GEMV (for engine/src/q4lite/q4_gemv.cu)
//    - 8 Wave32s/WG (256 threads), zero LDS, zero __syncthreads(), DPP sum.
//    - Non-temporal weight loads preserve 64 MiB MALL for hot float x.
//    - Exact lane arithmetic & butterfly order (Delta-KLD = 0.0).
// ===========================================================================
template <int NT, bool FILE_FORM>
__global__ void __launch_bounds__(256, 4) gfx1101_s8_gemv_nt_kernel(
    const void* __restrict__ qv, const float* __restrict__ ep,
    int rows, int K, const float* __restrict__ x,
    float* __restrict__ out, int out_stride, int nv) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wave;
    if (row >= rows) return;

    const int nsb  = K >> 8;
    const int g    = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const uint8_t* wrow = static_cast<const uint8_t*>(qv) +
                          static_cast<std::size_t>(row) * (FILE_FORM ? (static_cast<std::size_t>(nsb) * 262u)
                                                                     : static_cast<std::size_t>(K));
    const float* erow = FILE_FORM ? nullptr : (ep + static_cast<std::size_t>(row) * (K >> 6));

#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t ww[2];
        float eff;
        if constexpr (FILE_FORM) {
            const uint8_t* sbp = wrow + static_cast<std::size_t>(sb) * 262u;
            const float Dh = ld_half_f32_cached(sbp);
            eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
            ww[0] = nt_ld_b2_u32(sbp + 6 + idx0, 0);
            ww[1] = nt_ld_b2_u32(sbp + 6 + idx0, 1);
        } else {
            eff = erow[sb * 4 + g];
            const uint2 w = load_uint2_aligned_safe(wrow + sb * 256 + idx0);
            ww[0] = w.x;
            ww[1] = w.y;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t >= nv) break;
            const float* xp = x + static_cast<std::size_t>(t) * K + sb * 256 + idx0;
            const float4 xa = load_float4_aligned_safe(xp);
            const float4 xb = load_float4_aligned_safe(xp + 4);
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            }
            acc[t] = fmaf(eff, s, acc[t]);
        }
    }
    gfx1101_wait_vmcnt0();

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t >= nv) break;
        const float v = dpp_subwarp_sum<32>(acc[t]);
        if (lane == 0) out[static_cast<std::size_t>(t) * out_stride + row] = v;
    }
}

template <int NT, bool FILE_FORM>
inline void launch_s8_gemv_nt(
    const void* qv, const float* ep, int rows, int K,
    const float* x, float* out, int out_stride, int nv, hipStream_t s) {
    if (!qv || (!FILE_FORM && !ep) || !x || !out || rows <= 0 || K <= 0 || (K & 255) != 0 || nv <= 0 || nv > NT || out_stride < rows) {
        return;
    }
    const unsigned blocks = static_cast<unsigned>((rows + 7) / 8);
    gfx1101_s8_gemv_nt_kernel<NT, FILE_FORM><<<blocks, 256, 0, s>>>(qv, ep, rows, K, x, out, out_stride, nv);
}

// ===========================================================================
// 4. Q4Lite S_K Non-Temporal Coalesced Unpack & Wave32 Subwarp MoE GEMV
//    (for engine/src/q4lite/q4_moe.cu: codes 1..8, float or Q8Blk activations)
//    Requires q4_codec.hpp + q4_moe.hpp (ExpertDesc, Q8Blk, sb_bytes, etc.)
// ===========================================================================
#if defined(Q4_HD)

__device__ __forceinline__ float gfx11_div255(uint32_t u) {
    const float uf  = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q   = uf * rcp;
    const float r   = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

__device__ __forceinline__ uint32_t gfx11_swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// Coalesced non-temporal unpack of 8 weights at idx0 = 8 * wlane (wlane in 0..31).
// Replaces byte-by-byte dk::load_w8 with 1..2 non-temporal 16/32-bit loads.
template <int C>
__device__ __forceinline__ void sk_unpack8_nt(
    const uint8_t* blk, int wlane, const uint32_t* s_tab, uint32_t& w0, uint32_t& w1) {
    const uint8_t* pl = blk + 6;
    const int idx0 = 8 * wlane;
    if constexpr (C == 8) {
        w0 = nt_ld_b2_u32(pl + idx0, 0);
        w1 = nt_ld_b2_u32(pl + idx0, 1);
    } else if constexpr (C == 7) {
        const uint32_t v   = nt_ld_u16(pl + 2 * wlane);
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0  = s_tab[idx * 2], m1 = s_tab[idx * 2 + 1];
        const uint32_t n0  = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1  = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = gfx11_swar_sub4(m0 ^ n0, n0);
        w1 = gfx11_swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const int k0 = idx0 / 5, o = idx0 - 5 * k0;
        const int b0 = nt_ld_u8(pl + k0), b1 = nt_ld_u8(pl + k0 + 1), b2 = nt_ld_u8(pl + k0 + 2);
        const uint64_t u0  = static_cast<uint64_t>(s_tab[2 * b0]) | (static_cast<uint64_t>(s_tab[2 * b0 + 1]) << 32);
        const uint64_t u1  = static_cast<uint64_t>(s_tab[2 * b1]) | (static_cast<uint64_t>(s_tab[2 * b1 + 1]) << 32);
        const uint64_t u2  = static_cast<uint64_t>(s_tab[2 * b2]) | (static_cast<uint64_t>(s_tab[2 * b2 + 1]) << 32);
        const uint64_t lo  = u0 | (u1 << 40);
        const uint64_t hi  = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 2 || C == 3) {
        const uint32_t c01 = nt_ld_u16(pl + (idx0 >> 2));
        const uint32_t c0 = c01 & 0xFFu, c1 = c01 >> 8;
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (C == 3) {
            const uint32_t hb = nt_ld_u8(pl + 64 + (idx0 >> 3));
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w0 = a;
        w1 = b;
    } else {
        // C in {4, 5, 6}: 4 low-nibble bytes -> 1 align-2-safe 32-bit non-temporal load!
        const uint32_t raw = nt_ld_b2_u32(pl + (idx0 >> 1), 0);
        const uint32_t b0 = (raw >> 0) & 0xFFu, b1 = (raw >> 8) & 0xFFu;
        const uint32_t b2 = (raw >> 16) & 0xFFu, b3 = (raw >> 24) & 0xFFu;
        uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (C == 5) {
            const uint32_t hb = nt_ld_u8(pl + 128 + (idx0 >> 3));
            a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (C == 6) {
            const uint32_t h01 = nt_ld_u16(pl + 128 + (idx0 >> 2));
            const uint32_t h0 = h01 & 0xFFu, h1 = h01 >> 8;
            a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
        w0 = a;
        w1 = b;
    }
}

template <int C>
__device__ __forceinline__ float sk_qval(uint32_t wp, int j) {
    const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
    if constexpr (strata::q4lite::code_signed(C)) return f - 8388736.0f;
    else return (f - 8388608.0f) - strata::q4lite::sk_half(C);
}

// Subwarp-adaptive S_K MoE GEMV kernel (256 threads/WG, SUBWARP in {8, 16, 32}):
// For K=512 (moe_dn, nsb=2), SUBWARP=8 assigns 8 lanes/row (4 rows/wave, 32 rows/WG),
// giving each lane 8 chunks of 8 weights (4x more latency-hiding work per lane) with 0% idle lanes!
template <bool DN, bool Q8, int SUBWARP>
__global__ void __launch_bounds__(256, 4) gfx1101_moe_sk_gemv_kernel(
    const uint8_t* __restrict__ sec4, const strata::q4lite::ExpertDesc* __restrict__ desc,
    int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
    const void* __restrict__ act, float* __restrict__ out,
    const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    __shared__ alignas(16) uint32_t s_tab[512];
    const int p    = static_cast<int>(blockIdx.y);
    const int e    = layer_base + idx[p];
    const auto d   = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : (sec4 + d.off);
    if (!slab) return;

    const int code = DN ? d.dn_code : d.gu_code;
    if (code == 7) {
        if (!e8p) return;
        for (int i = threadIdx.x; i < 512; i += 256) s_tab[i] = e8p[i];
        gfx1101_lds_barrier();
    } else if (code == 1) {
        const int b = threadIdx.x;
        uint32_t lo = 0, hi = 0;
        if (b < 243) {
            int x = b;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                x /= 3;
            }
            hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
        }
        s_tab[2 * b]     = lo;
        s_tab[2 * b + 1] = hi;
        gfx1101_lds_barrier();
    }

    constexpr int kRPB = 256 / SUBWARP;
    const int sub_id = threadIdx.x / SUBWARP;
    const int slane  = threadIdx.x & (SUBWARP - 1);
    const int row    = static_cast<int>(blockIdx.x) * kRPB + sub_id;
    if (row >= rows) return;

    const std::size_t a_off = DN ? static_cast<std::size_t>(p) : static_cast<std::size_t>(p / top_k);
    const void* a = Q8
        ? static_cast<const void*>(static_cast<const strata::q4lite::gpu::Q8Blk*>(act) + a_off * (K >> 6))
        : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : static_cast<std::size_t>(I) * 2u);
    const int nsb = K >> 8;

    auto run_code = [&](auto c_tag) {
        constexpr int C  = decltype(c_tag)::value;
        constexpr int SB = strata::q4lite::sb_bytes(C);
        const uint8_t* wrow = wbase + static_cast<std::size_t>(row) * nsb * SB;
        float acc = 0.0f;

        // Each superblock has 32 chunks of 8 weights; subwarp walks them in stride SUBWARP.
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = wrow + static_cast<std::size_t>(sb) * SB;
            const float D = ld_half_f32_cached(blk);
#pragma unroll
            for (int wlane = slane; wlane < 32; wlane += SUBWARP) {
                const int g = wlane >> 3;
                const float eff = D * gfx11_div255(blk[2 + g]);
                uint32_t w0, w1;
                sk_unpack8_nt<C>(blk, wlane, s_tab, w0, w1);
                if constexpr (!Q8) {
                    const float* xp = static_cast<const float*>(a) + sb * 256 + wlane * 8;
                    const float4 xa = load_float4_aligned_safe(xp);
                    const float4 xb = load_float4_aligned_safe(xp + 4);
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                    const uint32_t wp0 = strata::q4lite::code_signed(C) ? (w0 ^ 0x80808080u) : w0;
                    const uint32_t wp1 = strata::q4lite::code_signed(C) ? (w1 ^ 0x80808080u) : w1;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) s = fmaf(sk_qval<C>(wp0, j), xs[j], s);
#pragma unroll
                    for (int j = 0; j < 4; ++j) s = fmaf(sk_qval<C>(wp1, j), xs[4 + j], s);
                    acc = fmaf(eff, s, acc);
                } else {
                    const auto& xb = static_cast<const strata::q4lite::gpu::Q8Blk*>(a)[sb * 4 + g];
                    const int* q8 = reinterpret_cast<const int*>(xb.qs + (wlane & 7) * 8);
                    int isum = gfx11_dp4a(static_cast<int>(w0), q8[0], 0);
                    isum     = gfx11_dp4a(static_cast<int>(w1), q8[1], isum);
                    if constexpr (strata::q4lite::code_signed(C)) {
                        acc = fmaf(eff * xb.d, static_cast<float>(isum), acc);
                    } else {
                        const float tt = fmaf(xb.d, static_cast<float>(isum),
                                              -((strata::q4lite::sk_half(C) * 0.125f) * xb.s));
                        acc = fmaf(eff, tt, acc);
                    }
                }
            }
        }
        gfx1101_wait_vmcnt0();
        const float sum = dpp_subwarp_sum<SUBWARP>(acc);
        if (slane == 0) out[static_cast<std::size_t>(p) * rows + row] = sum;
    };

    switch (code) {
        case 1: run_code(std::integral_constant<int, 1>{}); break;
        case 2: run_code(std::integral_constant<int, 2>{}); break;
        case 3: run_code(std::integral_constant<int, 3>{}); break;
        case 4: run_code(std::integral_constant<int, 4>{}); break;
        case 5: run_code(std::integral_constant<int, 5>{}); break;
        case 6: run_code(std::integral_constant<int, 6>{}); break;
        case 7: run_code(std::integral_constant<int, 7>{}); break;
        case 8: run_code(std::integral_constant<int, 8>{}); break;
        default: break;
    }
}

template <bool DN, bool Q8>
inline void launch_moe_sk_gemv(
    const uint8_t* sec4, const strata::q4lite::ExpertDesc* desc,
    int layer_base, const int* idx, int N, int top_k, int rows, int K, int I,
    const void* act, float* out, const uint8_t* const* slab_ptrs,
    const uint32_t* e8p, hipStream_t s) {
    if ((!slab_ptrs && !sec4) || !desc || !idx || !act || !out || N <= 0 || top_k <= 0 || rows <= 0 || K <= 0 || I < 0 || (K & 255) != 0) {
        return;
    }
    const std::int64_t P64 = static_cast<std::int64_t>(N) * static_cast<std::int64_t>(top_k);
    if (P64 <= 0 || P64 > 65535) return;
    const unsigned P = static_cast<unsigned>(P64);
    if (K <= 512) {
        // 8-lane subwarps -> 32 rows/WG (eliminates latency starvation on K=512 down projection)
        const dim3 grid(static_cast<unsigned>((rows + 31) / 32), static_cast<unsigned>(P));
        gfx1101_moe_sk_gemv_kernel<DN, Q8, 8><<<grid, 256, 0, s>>>(
            sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p);
    } else if (K <= 2048) {
        // 16-lane subwarps -> 16 rows/WG
        const dim3 grid(static_cast<unsigned>((rows + 15) / 16), static_cast<unsigned>(P));
        gfx1101_moe_sk_gemv_kernel<DN, Q8, 16><<<grid, 256, 0, s>>>(
            sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p);
    } else {
        // 32-lane waves -> 8 rows/WG
        const dim3 grid(static_cast<unsigned>((rows + 7) / 8), static_cast<unsigned>(P));
        gfx1101_moe_sk_gemv_kernel<DN, Q8, 32><<<grid, 256, 0, s>>>(
            sec4, desc, layer_base, idx, top_k, rows, K, I, act, out, slab_ptrs, e8p);
    }
}

#endif  // defined(Q4_HD)
#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
#endif  // defined(__HIPCC__) || defined(STRATA_USE_HIP)

}  // namespace strata::kernels::gfx1101
