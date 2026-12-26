// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh
// Model-agnostic AMD RDNA3 (gfx1101 / Wave32) traits for:
//   1. Chunk-parallel linear-state attention updates (Gated DeltaNet / Mamba-2 SSD / GLA)
//   2. INT8 block-indexer scoring with rigorous error-bound enclosure (QSA / CSA2 / Top-K block sparse)
//
// Opt-in default OFF (`STRATA_GFX1101_HYBRID_TRAITS=1`). When disabled, callers execute
// their existing default kernels unchanged (Delta-KLD = 0.0).
#pragma once

#include <atomic>
#include <cmath>
#include <cstddef>
#include "strata/core/hip_wave32_primitives.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_HYB_HD     __host__ __device__
#define STRATA_HYB_D      __device__ __forceinline__
#define STRATA_HYB_ISA_HD __host__ __device__ __forceinline__
#else
#define STRATA_HYB_HD
#define STRATA_HYB_D      inline
#define STRATA_HYB_ISA_HD inline
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_GFX11_WMMA_PASS 1
#else
#define STRATA_GFX11_WMMA_PASS 0
#endif

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_GFX11_12_DOT4_PASS 1
#else
#define STRATA_GFX11_12_DOT4_PASS 0
#endif

namespace strata::kernels::hip::hybrid_attn {

// ============================================================================
// Opt-in Default-OFF Runtime Gate & Exact Architecture Verification
// ============================================================================

inline bool hybrid_attn_traits_env_enabled(const char* env_val) noexcept {
    return env_val != nullptr && env_val[0] == '1' && env_val[1] == '\0';
}

inline bool hybrid_attn_traits_enabled() noexcept {
    static const bool cached = hybrid_attn_traits_env_enabled(std::getenv("STRATA_GFX1101_HYBRID_TRAITS"));
    return cached;
}

/// Exact match on `hipDeviceProp_t::gcnArchName` (handles ":sramecc-:xnack-" suffixes).
inline bool arch_name_is(const char* gcn, const char* target) noexcept {
    if (gcn == nullptr || target == nullptr) return false;
    const std::size_t n = std::strlen(target);
    return std::strncmp(gcn, target, n) == 0 && (gcn[n] == '\0' || gcn[n] == ':');
}

/// Matches the exact compile-time WMMA device-pass list (avoids prefix traps like gfx1152).
inline bool arch_supports_gfx11_wmma(const char* gcn) noexcept {
    return arch_name_is(gcn, "gfx1100") || arch_name_is(gcn, "gfx1101") ||
           arch_name_is(gcn, "gfx1102") || arch_name_is(gcn, "gfx1103") ||
           arch_name_is(gcn, "gfx1150") || arch_name_is(gcn, "gfx1151");
}

inline bool arch_supports_gfx1101_dot4(const char* gcn) noexcept {
    return arch_supports_gfx11_wmma(gcn) ||
           arch_name_is(gcn, "gfx1200") || arch_name_is(gcn, "gfx1201");
}

struct HybridAttnGateConfig {
    bool enabled = false;  // Opt-in default OFF
};

inline HybridAttnGateConfig hybrid_attn_gate_from_env() noexcept {
    HybridAttnGateConfig cfg{};
    cfg.enabled = hybrid_attn_traits_enabled();
    return cfg;
}

inline bool should_dispatch_gfx1101_traits(const HybridAttnGateConfig& cfg,
                                           const char* gcn_arch_name,
                                           int warp_size = 32) noexcept {
    return cfg.enabled && warp_size == 32 && arch_supports_gfx11_wmma(gcn_arch_name);
}

#if defined(__HIPCC__)
inline bool hybrid_attn_device_supported(int dev) noexcept {
    static std::atomic<int> cache[64]{};  // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        bool ok = false;
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
#if defined(__HIP_PLATFORM_AMD__)
            ok = (prop.warpSize == 32) && arch_supports_gfx11_wmma(prop.gcnArchName);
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
#endif

// ============================================================================
// Hardware Constants & Wave32 Primitives for gfx1101 (RDNA3, RX 7800 XT)
// ============================================================================

namespace hw {

inline constexpr int         kWaveSize       = 32;
inline constexpr uint32_t    kWaveMask       = 0xffffffffu;
inline constexpr std::size_t kMaxLdsBytes    = 65536u;  // 64 KiB per CU on gfx1101
inline constexpr int         kWmmaTileM      = 16;
inline constexpr int         kWmmaTileN      = 16;
inline constexpr int         kWmmaTileK      = 16;
inline constexpr int         kLdsPadHalfs    = 8;       // 16 B padding avoids LDS bank conflicts

// ---- RDNA3 (__GFX11__) Inline ISA Helpers with Bit-Accurate C++20 Host Fallbacks ----

/// 16-byte aligned 128-bit load payload portable across HIP device and C++20 host.
struct alignas(16) Rdna3Load128 {
    uint32_t w0 = 0u;
    uint32_t w1 = 0u;
    uint32_t w2 = 0u;
    uint32_t w3 = 0u;

    STRATA_HYB_ISA_HD constexpr bool operator==(const Rdna3Load128& rhs) const noexcept {
        return w0 == rhs.w0 && w1 == rhs.w1 && w2 == rhs.w2 && w3 == rhs.w3;
    }

    STRATA_HYB_ISA_HD constexpr bool operator!=(const Rdna3Load128& rhs) const noexcept {
        return !(*this == rhs);
    }
};

static_assert(sizeof(Rdna3Load128) == 16u, "Rdna3Load128 must be exactly 16 bytes");
static_assert(alignof(Rdna3Load128) == 16u, "Rdna3Load128 must be 16-byte aligned");

/// Fast RDNA3 reciprocal square root (`v_rsq_f32`) with IEEE-754 C++20 host fallback.
/// Clamps input to `fmaxf(x, 1e-30f)` to guard against zero, negative, or NaN arguments.
STRATA_HYB_ISA_HD float rdna3_rsq_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    const float safe_x = fmaxf(x, 1e-30f);
    float out = 0.0f;
    __asm__("v_rsq_f32 %0, %1" : "=v"(out) : "v"(safe_x));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(fmaxf(x, 1e-30f));
#else
    return 1.0f / std::sqrt(fmaxf(x, 1e-30f));
#endif
}

/// Fast RDNA3 turns-normalized sine/cosine (`v_sin_f32` / `v_cos_f32`) for RoPE /
/// positional encodings, scaling radians by `1 / (2 * pi) = 0.15915494309189533577f`.
/// Reduces `turns` to `[0, 1)` before `v_sin_f32`/`v_cos_f32` and guards non-finite inputs.
/// Falls back to `sincosf` on non-GFX11 device and `std::sin`/`std::cos` on C++20 host.
STRATA_HYB_ISA_HD void rdna3_sincos_rad_f32(float rad, float& s, float& c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if (!isfinite(rad)) {
        s = 0.0f;
        c = 1.0f;
        return;
    }
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    float turns = rad * kInvTwoPi;
    turns = turns - floorf(turns);
    float sv = 0.0f;
    float cv = 0.0f;
    __asm__("v_sin_f32 %0, %1" : "=v"(sv) : "v"(turns));
    __asm__("v_cos_f32 %0, %1" : "=v"(cv) : "v"(turns));
    s = sv;
    c = cv;
#elif defined(__HIP_DEVICE_COMPILE__)
    if (!isfinite(rad)) {
        s = 0.0f;
        c = 1.0f;
        return;
    }
    sincosf(rad, &s, &c);
#else
    if (!std::isfinite(rad)) {
        s = 0.0f;
        c = 1.0f;
        return;
    }
    s = std::sin(rad);
    c = std::cos(rad);
#endif
}

/// Fast RDNA3 base-2 exponential (`v_exp_f32`) for online-softmax and log-decay gates.
/// Falls back to `exp2f` on non-GFX11 device and `std::exp2` on C++20 host.
STRATA_HYB_ISA_HD float rdna3_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    float out = 0.0f;
    __asm__("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
    return out;
#elif defined(__HIP_DEVICE_COMPILE__)
    return exp2f(x);
#else
    return std::exp2(x);
#endif
}

/// 128-bit global load with RDNA3 `dlc` (MALL-bypass, `dlc=1, glc=0, slc=0`) for cold
/// KV/weight streaming without evicting hot state from the 64 MiB Infinity Cache (MALL).
STRATA_HYB_ISA_HD Rdna3Load128 rdna3_global_load_b128_dlc(const void* ptr) noexcept {
    Rdna3Load128 out{};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    using v4u32_t = uint32_t __attribute__((ext_vector_type(4)));
    v4u32_t raw{};
    __asm__ volatile("global_load_b128 %0, %1, off dlc"
                     : "=v"(raw)
                     : "v"(ptr)
                     : "memory");
    out.w0 = raw[0];
    out.w1 = raw[1];
    out.w2 = raw[2];
    out.w3 = raw[3];
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&out, ptr, sizeof(Rdna3Load128));
#else
    std::memcpy(&out, ptr, sizeof(Rdna3Load128));
#endif
    return out;
}

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32,
              "gfx1101_hybrid_attn_traits.cuh requires Wave32 compilation");
#endif

// Vector types matching LLVM AMDGCN WMMA ABI (avoids hip float4 scratch staging)
using f16_t = _Float16;
using h16_v = _Float16 __attribute__((ext_vector_type(16)));
using h8_v  = _Float16 __attribute__((ext_vector_type(8)));
using h2_v  = _Float16 __attribute__((ext_vector_type(2)));
using f8_v  = float __attribute__((ext_vector_type(8)));
using f4_v  = float __attribute__((ext_vector_type(4)));

STRATA_HYB_D float bitcast_u32_f32(uint32_t bits) noexcept {
    float f = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &bits, sizeof(float));
#else
    std::memcpy(&f, &bits, sizeof(float));
#endif
    return f;
}

STRATA_HYB_D uint32_t bitcast_f32_u32(float f) noexcept {
    uint32_t bits = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&bits, &f, sizeof(float));
#else
    std::memcpy(&bits, &f, sizeof(float));
#endif
    return bits;
}

STRATA_HYB_D float pos_inf_f32() noexcept { return bitcast_u32_f32(0x7f800000u); }
STRATA_HYB_D float neg_inf_f32() noexcept { return bitcast_u32_f32(0xff800000u); }

// ---- LDS-only synchronization (keeps global VMEM prefetches in flight on gfx11) ----

STRATA_HYB_D void lds_wait() noexcept {
#if STRATA_GFX11_WMMA_PASS
    ::strata::core::hip_lds_wait_lgkm0();
#endif
}

STRATA_HYB_D void lds_barrier() noexcept {
    STRATA_HIP_LDS_BARRIER();
}

STRATA_HYB_D void consume_prefetch(unsigned v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" :: "v"(v));
#else
    (void) v;
#endif
}

template <typename T>
STRATA_HYB_D void force_sgpr_recompute(T*& ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __asm__ volatile("" : "+s"(ptr));
#else
    (void) ptr;
#endif
}

// ---- Wave32 WMMA 16x16x16 FP16->FP32 & Zero-LDS Accumulator Repacking ----

STRATA_HYB_D f8_v wmma_f32_16x16x16_f16(h16_v a, h16_v b, f8_v c) noexcept {
#if STRATA_GFX11_WMMA_PASS
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b; (void) c;
    __builtin_trap();
#endif
}

struct WmmaPermSel {
    unsigned even;
    unsigned odd;
};

STRATA_HYB_D WmmaPermSel wmma_perm_sel(int half_wave) noexcept {
    return half_wave ? WmmaPermSel{0x01000504u, 0x03020706u}
                     : WmmaPermSel{0x05040100u, 0x07060302u};
}

/// Converts a Wave32 FP32 WMMA accumulator (lane l: rows 2v+(l>>4), col l&15)
/// into a 16-element FP16 B-operand fragment in registers (zero LDS traffic).
STRATA_HYB_D h16_v wmma_acc_to_b(f8_v x, WmmaPermSel sel) noexcept {
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const h2_v pair = {static_cast<f16_t>(x[2 * m]), static_cast<f16_t>(x[2 * m + 1])};
        const unsigned own = __builtin_bit_cast(unsigned, pair);
#if STRATA_GFX11_WMMA_PASS
        const unsigned other = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210u, 0xfedcba98u, false, false);
        wd[2 * m]     = __builtin_amdgcn_perm(other, own, sel.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, sel.odd);
#else
        (void) sel;
        wd[2 * m]     = own;
        wd[2 * m + 1] = own;
#endif
    }
    return __builtin_bit_cast(h16_v, wd);
}

/// Loads 16 contiguous FP16 elements (32 B, 16-byte aligned) from LDS into a WMMA fragment.
STRATA_HYB_D h16_v lds_load_h16(const f16_t* p) noexcept {
    uint4 ab[2];
    __builtin_memcpy(&ab[0], p, sizeof(uint4));
    __builtin_memcpy(&ab[1], p + 8, sizeof(uint4));
    return __builtin_bit_cast(h16_v, ab);
}

// ---- Wave32 Signed 4xINT8 Dot Product (v_dot4_i32_iu8 on gfx1101) ----

/// Signed 4-byte dot product: `c + sum_{i=0..3} int8(a[i]) * int8(b[i])`.
/// IMPORTANT (gfx1101 / RDNA3): Always lowers through `__builtin_amdgcn_sudot4(true, a, true, b, c, false)`
/// -> `v_dot4_i32_iu8 ... neg_lo:[1,1,0]`. Never uses raw inline asm `v_dot4_i32_i8` (ROCm#6126).
STRATA_HYB_D int32_t dot4_i32_i8(int32_t a, int32_t b, int32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    int32_t sum = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t sa = static_cast<int32_t>(static_cast<int8_t>((ua >> (i * 8)) & 0xffu));
        const int32_t sb = static_cast<int32_t>(static_cast<int8_t>((ub >> (i * 8)) & 0xffu));
        sum += sa * sb;
    }
    return sum;
#endif
}

STRATA_HYB_D int32_t abs_sum_i8x4(int32_t packed) noexcept {
    const uint32_t u = static_cast<uint32_t>(packed);
#if defined(__HIP_DEVICE_COMPILE__)
    // Branchless SWAR abs (exact for all int8_t in [-128, 127]) + 1-cycle v_sad_u8
    const uint32_t sign_bit = (u & 0x80808080u) >> 7;
    const uint32_t abs_u8   = (u ^ (sign_bit * 0xFFu)) + sign_bit;
    return static_cast<int32_t>(__builtin_amdgcn_sad_u8(abs_u8, 0u, 0u));
#else
    int32_t s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int32_t v = static_cast<int32_t>(static_cast<int8_t>((u >> (i * 8)) & 0xffu));
        s += (v < 0) ? -v : v;
    }
    return s;
#endif
}

STRATA_HYB_D int32_t load_i8x4_safe(const int8_t* ptr) noexcept {
    int32_t v = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&v, ptr, sizeof(int32_t));
#else
    std::memcpy(&v, ptr, sizeof(int32_t));
#endif
    return v;
}

// ---- Pure Wave32 DPP Collective Reductions & Prefix Scans (gfx1101) ----

template <int Off, bool ZeroOutOfBounds = false>
STRATA_HYB_D int32_t wave32_dpp_xor_i32(int32_t v) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16,
                  "wave32_dpp_xor_i32 requires power-of-two offset in {1,2,4,8,16}");
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    if constexpr (ZeroOutOfBounds) {
        if constexpr (Off == 16) {
            return static_cast<int32_t>(
                __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, true));
        } else {
            return __builtin_amdgcn_update_dpp(0, v, 0x160 | Off, 0xF, 0xF, true);
        }
    } else {
        if constexpr (Off == 16) {
            return static_cast<int32_t>(
                __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false));
        } else {
            return __builtin_amdgcn_update_dpp(v, v, 0x160 | Off, 0xF, 0xF, false);
        }
    }
#else
    return __shfl_xor(v, Off, kWaveSize);
#endif
}

template <int Off, bool ZeroOutOfBounds = false>
STRATA_HYB_D float wave32_dpp_xor_f32(float v) noexcept {
    return __builtin_bit_cast(
        float, wave32_dpp_xor_i32<Off, ZeroOutOfBounds>(__builtin_bit_cast(int32_t, v)));
}

template <int Width = kWaveSize>
STRATA_HYB_D int32_t wave_sum_i32(int32_t v) noexcept {
    if constexpr (Width >= 32) v += wave32_dpp_xor_i32<16, true>(v);
    if constexpr (Width >= 16) v += wave32_dpp_xor_i32<8, true>(v);
    if constexpr (Width >= 8)  v += wave32_dpp_xor_i32<4, true>(v);
    if constexpr (Width >= 4)  v += wave32_dpp_xor_i32<2, true>(v);
    if constexpr (Width >= 2)  v += wave32_dpp_xor_i32<1, true>(v);
    return v;
}

template <int Width = kWaveSize>
STRATA_HYB_D float wave_sum_f32(float v) noexcept {
    if constexpr (Width >= 32) v += wave32_dpp_xor_f32<16, true>(v);
    if constexpr (Width >= 16) v += wave32_dpp_xor_f32<8, true>(v);
    if constexpr (Width >= 8)  v += wave32_dpp_xor_f32<4, true>(v);
    if constexpr (Width >= 4)  v += wave32_dpp_xor_f32<2, true>(v);
    if constexpr (Width >= 2)  v += wave32_dpp_xor_f32<1, true>(v);
    return v;
}

template <int Width = kWaveSize>
STRATA_HYB_D float wave_max_f32(float v) noexcept {
    if constexpr (Width >= 32) v = fmaxf(v, wave32_dpp_xor_f32<16>(v));
    if constexpr (Width >= 16) v = fmaxf(v, wave32_dpp_xor_f32<8>(v));
    if constexpr (Width >= 8)  v = fmaxf(v, wave32_dpp_xor_f32<4>(v));
    if constexpr (Width >= 4)  v = fmaxf(v, wave32_dpp_xor_f32<2>(v));
    if constexpr (Width >= 2)  v = fmaxf(v, wave32_dpp_xor_f32<1>(v));
    return v;
}

template <int Width = kWaveSize>
STRATA_HYB_D float wave_inclusive_prefix_sum_f32(float v, int lane) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__))
    if constexpr (Width >= 2) {
        const float t = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int32_t, v), 0x111, 0xF, 0xF, true));
        if constexpr (Width < 16) { if ((lane & (Width - 1)) >= 1) v += t; } else { v += t; }
    }
    if constexpr (Width >= 4) {
        const float t = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int32_t, v), 0x112, 0xF, 0xF, true));
        if constexpr (Width < 16) { if ((lane & (Width - 1)) >= 2) v += t; } else { v += t; }
    }
    if constexpr (Width >= 8) {
        const float t = __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int32_t, v), 0x114, 0xF, 0xF, true));
        if constexpr (Width < 16) { if ((lane & (Width - 1)) >= 4) v += t; } else { v += t; }
    }
    if constexpr (Width >= 16) {
        v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int32_t, v), 0x118, 0xF, 0xF, true));
    }
    if constexpr (Width > 16) {
        const int32_t vb = __builtin_bit_cast(int32_t, v);
        const float carry = __builtin_bit_cast(
            float, __builtin_amdgcn_permlanex16(vb, vb, 0xffffffffu, 0xffffffffu, false, false));
        if (lane >= 16) v += carry;
    } else {
        (void) lane;
    }
#else
    for (int off = 1; off < Width; off <<= 1) {
        const float t = __shfl_up(v, off, Width);
        if ((lane & (Width - 1)) >= off) v += t;
    }
#endif
    return v;
}

STRATA_HYB_D bool is_finite_f32(float x) noexcept {
    return (bitcast_f32_u32(x) & 0x7f800000u) != 0x7f800000u;
}

STRATA_HYB_D uint32_t order_key_f32(float s) noexcept {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = bitcast_f32_u32(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

}  // namespace hw

using hw::Rdna3Load128;
using hw::rdna3_rsq_f32;
using hw::rdna3_sincos_rad_f32;
using hw::rdna3_exp2_f32;
using hw::rdna3_global_load_b128_dlc;

// ============================================================================
// PART 1: Model-Agnostic Chunk-Parallel Linear-State Update Traits
//         Supports Gated DeltaNet (GDN), Mamba-2 (SSD), and GLA on gfx1101
// ============================================================================

/// Head-pairing policies decoupling value-head -> key-head mapping from Qwen4 HF order.
template <int KeyHeads, int ValHeads>
struct ContiguousGqaHeadMap {
    static_assert(KeyHeads > 0 && ValHeads > 0 && (ValHeads % KeyHeads == 0),
                  "ValHeads must be an integer multiple of KeyHeads");
    static constexpr int kVpk = ValHeads / KeyHeads;
    STRATA_HYB_HD static constexpr int key_head_of(int vh) noexcept { return vh / kVpk; }
    STRATA_HYB_HD static constexpr int val_head_of(int qh, int j) noexcept { return qh * kVpk + j; }
};

template <int KeyHeads, int ValHeads>
struct InterleavedHeadMap {
    static_assert(KeyHeads > 0 && ValHeads > 0 && (ValHeads % KeyHeads == 0),
                  "ValHeads must be an integer multiple of KeyHeads");
    static constexpr int kVpk = ValHeads / KeyHeads;
    STRATA_HYB_HD static constexpr int key_head_of(int vh) noexcept { return vh % KeyHeads; }
    STRATA_HYB_HD static constexpr int val_head_of(int qh, int j) noexcept { return j * KeyHeads + qh; }
};

template <int Heads>
struct IdentityHeadMap {
    static constexpr int kVpk = 1;
    STRATA_HYB_HD static constexpr int key_head_of(int vh) noexcept { return vh; }
    STRATA_HYB_HD static constexpr int val_head_of(int qh, int) noexcept { return qh; }
};

/// Linear-state recurrence update policies.
struct GatedDeltaNetRule {
    static constexpr bool kUsesWyInverse  = true;   // T = (I + A)^-1
    static constexpr bool kUsesDeltaSub   = true;   // y = beta * (v - exp(g) * (K S0))
    static constexpr bool kUsesBetaScale  = true;
};

struct Mamba2SsdRule {
    static constexpr bool kUsesWyInverse  = false;  // T = I (no WY solve)
    static constexpr bool kUsesDeltaSub   = false;  // y = dt * v (pure decay + outer product)
    static constexpr bool kUsesBetaScale  = true;   // beta slot carries dt_t
};

struct GlaRule {
    static constexpr bool kUsesWyInverse  = false;  // T = I
    static constexpr bool kUsesDeltaSub   = false;  // y = v
    static constexpr bool kUsesBetaScale  = false;
};

/// Model-agnostic strided tensor view (replaces Qwen4-specific packed `C = 2*HK*S + HV*S` offsets).
struct LinearStateIOView {
    const float* q = nullptr;          // [T, q_row_stride], head offset qh * q_head_stride
    const float* k = nullptr;          // [T, k_row_stride], head offset qh * k_head_stride
    const float* v = nullptr;          // [T, v_row_stride], head offset vh * v_head_stride
    const float* log_decay = nullptr;  // [T, HV] cumulative log-gate g_t <= 0
    const float* beta = nullptr;       // [T, HV] step/write strength (nullable when !kUsesBetaScale)
    int64_t q_row_stride = 0;
    int64_t k_row_stride = 0;
    int64_t v_row_stride = 0;
    int64_t q_head_stride = 0;
    int64_t k_head_stride = 0;
    int64_t v_head_stride = 0;
};

template <int StateDim,
          int KeyHeads,
          int ValHeads,
          typename HeadMapPolicy = ContiguousGqaHeadMap<KeyHeads, ValHeads>,
          typename UpdateRule    = GatedDeltaNetRule,
          int ChunkSize          = hw::kWmmaTileM>
struct Gfx1101LinearStateTraits {
    static_assert(StateDim >= 16 && (StateDim % 16 == 0),
                  "StateDim must be a positive multiple of WMMA tile size 16");
    static_assert(ChunkSize == hw::kWmmaTileM,
                  "gfx1101 WMMA chunk size must equal 16");

    static constexpr int kStateDim        = StateDim;
    static constexpr int kChunkSize       = ChunkSize;
    static constexpr int kKeyHeads        = KeyHeads;
    static constexpr int kValHeads        = ValHeads;
    static constexpr int kTilesPerState   = StateDim / hw::kWmmaTileM;
    static constexpr int kWavesPerBlock   = kTilesPerState;  // 1 Wave32 per 16 value columns
    static constexpr int kThreadsPerBlock = kWavesPerBlock * hw::kWaveSize;
    static constexpr int kPrepWaves       = HeadMapPolicy::kVpk;
    static constexpr int kLdsKeyStride    = StateDim + hw::kLdsPadHalfs;
    static constexpr int kPrefetchAhead   = 3;

    // Static LDS footprint check against gfx1101's 64 KiB/CU budget.
    static constexpr std::size_t kScanLdsBytes =
        sizeof(uint16_t) * (2u * kChunkSize * kLdsKeyStride +
                            static_cast<std::size_t>(kStateDim) * kChunkSize +
                            2u * kChunkSize * kChunkSize) +
        sizeof(float) * (2u * kChunkSize * kStateDim +
                         static_cast<std::size_t>(kChunkSize) * kWavesPerBlock +
                         2u * kChunkSize + kStateDim);

    static_assert(kScanLdsBytes <= hw::kMaxLdsBytes,
                  "Gfx1101LinearStateTraits scan LDS exceeds 64 KiB/CU limit");

    STRATA_HYB_HD static constexpr int key_head_of(int vh) noexcept {
        return HeadMapPolicy::key_head_of(vh);
    }

    STRATA_HYB_HD static constexpr int val_head_of(int qh, int j) noexcept {
        return HeadMapPolicy::val_head_of(qh, j);
    }

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

    /// Computes K*S0 and Q*S0 for one Wave32's 16 value columns using gfx1101 FP16 WMMA.
    STRATA_HYB_D static void project_state(const hw::f8_v (&s)[kTilesPerState],
                                           const hw::f16_t* __restrict__ sk_lds,
                                           const hw::f16_t* __restrict__ sq_lds,
                                           int col_in_tile,
                                           hw::WmmaPermSel ps,
                                           hw::f8_v& out_ks,
                                           hw::f8_v& out_qs) noexcept {
        out_ks = hw::f8_v{};
        out_qs = hw::f8_v{};
#pragma unroll
        for (int j = 0; j < kTilesPerState; ++j) {
            const hw::h16_v b = hw::wmma_acc_to_b(s[j], ps);
            out_ks = hw::wmma_f32_16x16x16_f16(hw::lds_load_h16(sk_lds + col_in_tile * kLdsKeyStride + 16 * j), b, out_ks);
            out_qs = hw::wmma_f32_16x16x16_f16(hw::lds_load_h16(sq_lds + col_in_tile * kLdsKeyStride + 16 * j), b, out_qs);
        }
    }

    /// Computes per-token chunk payload `y` according to UpdateRule (GDN vs Mamba-2 vs GLA).
    STRATA_HYB_D static hw::f8_v build_chunk_payload(const float* __restrict__ sv_lds,
                                                     const float* __restrict__ sg_lds,
                                                     const float* __restrict__ sb_lds,
                                                     const hw::f8_v& ks,
                                                     int col,
                                                     int hi) noexcept {
        hw::f8_v y{};
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = 2 * v + hi;
            float val = sv_lds[t * kStateDim + col];
            if constexpr (UpdateRule::kUsesDeltaSub) {
                val -= __expf(sg_lds[t]) * ks[v];
            }
            if constexpr (UpdateRule::kUsesBetaScale) {
                val *= sb_lds[t];
            }
            y[v] = val;
        }
        return y;
    }

    /// Applies WY forward-substitution T = (I + A)^-1 in registers (only compiled when kUsesWyInverse).
    STRATA_HYB_D static void solve_wy_16x16(const float* __restrict__ sa_16x16,
                                            hw::f16_t* __restrict__ t_out_16x16,
                                            int lane) noexcept {
        if constexpr (UpdateRule::kUsesWyInverse) {
            if (lane < kChunkSize) {
                float tc[kChunkSize];
#pragma unroll
                for (int t = 0; t < kChunkSize; ++t) {
                    float val = (t == lane) ? 1.0f : 0.0f;
#pragma unroll
                    for (int k = 0; k < t; ++k) {
                        val = fmaf(-sa_16x16[t * kChunkSize + k], tc[k], val);
                    }
                    tc[t] = val;
                    t_out_16x16[t * kChunkSize + lane] = static_cast<hw::f16_t>(val);
                }
            }
        }
    }

    /// Updates the recurrent state S_new = exp(g_last) * S_old + K^T * (exp(g_last - g_t) * D).
    STRATA_HYB_D static void update_state(hw::f8_v (&s)[kTilesPerState],
                                          const hw::f8_v& d_tile,
                                          const hw::f16_t* __restrict__ skt_lds,
                                          const float* __restrict__ sg_lds,
                                          int col_in_tile,
                                          int hi,
                                          hw::WmmaPermSel ps) noexcept {
        const float gl = sg_lds[kChunkSize - 1];
        hw::f8_v dd{};
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const float gt = sg_lds[2 * v + hi];
            const float diff = (gl == gt) ? 0.0f : (gl - gt);
            dd[v] = __expf(diff) * d_tile[v];
        }
        const hw::h16_v db = hw::wmma_acc_to_b(dd, ps);
        const float eg = __expf(gl);
#pragma unroll
        for (int j = 0; j < kTilesPerState; ++j) {
            s[j] = hw::wmma_f32_16x16x16_f16(
                hw::lds_load_h16(skt_lds + (16 * j + col_in_tile) * kChunkSize), db, s[j] * eg);
        }
    }

    /// Wave-count-agnostic sum-of-squares reduction across kWavesPerBlock (fixes hardcoded GW_NW==8).
    STRATA_HYB_D static float reduce_row_sq_sum(const float* __restrict__ sn_lds, int token_row) noexcept {
        float ss = 0.0f;
        const float* row = sn_lds + token_row * kWavesPerBlock;
#pragma unroll
        for (int w = 0; w < kWavesPerBlock; ++w) {
            ss += row[w];
        }
        return ss;
    }

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
};

// ============================================================================
// PART 2: Model-Agnostic INT8 Block-Indexer Scoring Traits (Wave32 dot4)
//         Supports QSA, CSA2, and generic Top-K Block Sparse Attention
// ============================================================================

/// Head-aggregation policies for sparse block scoring.
struct ReluSumHeadAgg {
    STRATA_HYB_HD static inline float init() noexcept { return 0.0f; }
    STRATA_HYB_HD static inline float accumulate(float acc, float head_dot, float /*weight*/) noexcept {
        return acc + ((head_dot > 0.0f) ? head_dot : 0.0f);
    }
    static constexpr bool kLipschitzOne = true;  // ReLU is 1-Lipschitz -> exact L1 enclosure holds
};

struct WeightedReluSumHeadAgg {
    STRATA_HYB_HD static inline float init() noexcept { return 0.0f; }
    STRATA_HYB_HD static inline float accumulate(float acc, float head_dot, float weight) noexcept {
        return acc + weight * ((head_dot > 0.0f) ? head_dot : 0.0f);
    }
    static constexpr bool kLipschitzOne = false;
};

struct LinearSumHeadAgg {
    STRATA_HYB_HD static inline float init() noexcept { return 0.0f; }
    STRATA_HYB_HD static inline float accumulate(float acc, float head_dot, float /*weight*/) noexcept {
        return acc + head_dot;
    }
    static constexpr bool kLipschitzOne = true;
};

struct MaxHeadAgg {
    STRATA_HYB_HD static inline float init() noexcept { return -3.402823466e+38f; }
    STRATA_HYB_HD static inline float accumulate(float acc, float head_dot, float /*weight*/) noexcept {
        return (head_dot > acc) ? head_dot : acc;
    }
    static constexpr bool kLipschitzOne = true;  // max is 1-Lipschitz in L_inf <= L1
};

/// 4-byte-aligned INT8 + FP16-scale block descriptor (eliminates align-2 loads on gfx1101).
template <int IdxDim>
struct alignas(4) AlignedBlockInt8Fp16 {
    static_assert(IdxDim > 0 && (IdxDim % 4 == 0), "IdxDim must be a multiple of 4");
    int8_t   q[IdxDim];
    uint16_t scale_fp16;
    uint16_t reserved_pad;  // keeps struct size a multiple of 4 (132 B at IdxDim=128)
};

/// Structure-of-Arrays view for coalesced 128-bit loads and persistent incremental append.
struct SoaBlockViewInt8 {
    const int8_t*   q_keys      = nullptr;  // [n_blocks, IdxDim], 16-byte aligned rows
    const uint16_t* scales_fp16 = nullptr;  // [n_blocks] IEEE-754 binary16 scales
};

/// Packed INT8 query descriptor parameterized by (IdxHeads, IdxDim).
template <int IdxHeads, int IdxDim>
struct alignas(16) BlockIndexerQueryInt8 {
    int8_t q[IdxHeads][IdxDim];
    float  scale[IdxHeads];
    float  head_weight[IdxHeads];  // 1.0f for unweighted policies
    float  q_err_coeff;            // sum_h (0.5 * ||q_h||_1) for exact Pass-1/Pass-2 enclosure
    float  q_scale_sum;            // sum_h (|w_h| * scale[h])
};

struct ScoreEnclosure {
    float    score;
    float    eps;
    float    lower;
    float    upper;
    uint32_t order_key;
};

template <int IdxDim,
          int IdxHeads,
          int BlockCells,
          typename HeadAggPolicy = ReluSumHeadAgg>
struct Gfx1101BlockIndexerTraits {
    static_assert(IdxDim >= 32 && (IdxDim % 32 == 0),
                  "IdxDim must be a multiple of 32 for Wave32 lane mapping");
    static_assert(IdxHeads >= 1 && IdxHeads <= 16,
                  "IdxHeads must be in [1, 16]");
    static_assert(BlockCells >= 1, "BlockCells must be positive");

    static constexpr int kIdxDim         = IdxDim;
    static constexpr int kIdxHeads       = IdxHeads;
    static constexpr int kBlockCells     = BlockCells;
    static constexpr int kActiveLanes    = (IdxDim >= 128) ? hw::kWaveSize : (IdxDim / 4);
    static constexpr int kDot4Iters      = (IdxDim >= 128) ? (IdxDim / 128) : 1;
    static constexpr int kElemsPerLane   = kDot4Iters * 4;
    static constexpr int kWavesPerBlock  = 8;  // 256 threads/workgroup on gfx1101

    static_assert(kActiveLanes * kElemsPerLane == IdxDim,
                  "Wave32 lane mapping must partition IdxDim evenly");
    static_assert(sizeof(BlockIndexerQueryInt8<IdxHeads, IdxDim>) <= hw::kMaxLdsBytes / 2,
                  "Query LDS staging exceeds half of gfx1101 64 KiB/CU budget");

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)

    /// Decode IEEE-754 binary16 scale bits to FP32 on device (preserves +Inf sentinel 0x7C00u).
    STRATA_HYB_D static float decode_fp16_scale(uint16_t hbits) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
        return __half2float(__ushort_as_half(hbits));
#else
        const uint32_t sign = (static_cast<uint32_t>(hbits) & 0x8000u) << 16;
        const uint32_t exp  = (static_cast<uint32_t>(hbits) >> 10) & 0x1fu;
        const uint32_t mant = static_cast<uint32_t>(hbits) & 0x03ffu;
        uint32_t fbits = 0;
        if (exp == 0u) {
            if (mant == 0u) {
                fbits = sign;
            } else {
                const float sub = ldexpf(static_cast<float>(mant), -24);
                return (sign != 0u) ? -sub : sub;
            }
        } else if (exp == 31u) {
            fbits = sign | 0x7f800000u | (mant << 13);
        } else {
            fbits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &fbits, sizeof(float));
        return out;
#endif
    }

    /// Wave32 Pass-1 INT8 block scoring + rigorous error-bound enclosure `[score - eps, score + eps]`.
    /// Call with 1 Wave32 per block (lane = threadIdx.x & 31); valid on lane 0.
    STRATA_HYB_D static ScoreEnclosure score_block_int8_wave32(
        const int8_t* __restrict__ k_row,
        float s_k,
        const BlockIndexerQueryInt8<IdxHeads, IdxDim>& s_q,
        int lane) noexcept {
        const float kPosInf = hw::pos_inf_f32();
        const float kNegInf = hw::neg_inf_f32();

        const bool q_fin = hw::is_finite_f32(s_q.q_err_coeff) && hw::is_finite_f32(s_q.q_scale_sum);
        if (!q_fin || !hw::is_finite_f32(s_k) || s_k < 0.0f) {
            return ScoreEnclosure{0.0f, kPosInf, kNegInf, kPosInf, 0u};
        }
        if (!(s_k > 0.0f)) {
            constexpr float kEps0 = 1e-5f;
            return ScoreEnclosure{0.0f, kEps0, -kEps0, kEps0, hw::order_key_f32(0.0f)};
        }

        int32_t acc[IdxHeads];
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) acc[h] = 0;
        int32_t k_l1_lane = 0;

        if (lane < kActiveLanes) {
#pragma unroll
            for (int it = 0; it < kDot4Iters; ++it) {
                const int elem_off = (it * kActiveLanes + lane) * 4;
                const int32_t kp = hw::load_i8x4_safe(k_row + elem_off);
                k_l1_lane += hw::abs_sum_i8x4(kp);
#pragma unroll
                for (int h = 0; h < IdxHeads; ++h) {
                    const int32_t qp = hw::load_i8x4_safe(s_q.q[h] + elem_off);
                    acc[h] = hw::dot4_i32_i8(qp, kp, acc[h]);
                }
            }
        }

        // Reduce across full wave width so non-power-of-two kActiveLanes (e.g. IdxDim=96 -> 24)
        // includes lanes 16..23; inactive lanes >= kActiveLanes hold 0.
        const int32_t k_l1 = hw::wave_sum_i32<hw::kWaveSize>(k_l1_lane);
        float sc = HeadAggPolicy::init();
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) {
            const int32_t h_sum = hw::wave_sum_i32<hw::kWaveSize>(acc[h]);
            const float d = static_cast<float>(h_sum) * (s_q.scale[h] * s_k);
            sc = HeadAggPolicy::accumulate(sc, d, s_q.head_weight[h]);
        }

        const float dual_coeff = s_q.q_err_coeff + 0.5f * s_q.q_scale_sum * static_cast<float>(k_l1);
        const float eps = dual_coeff * s_k * 1.001f + 1e-5f * (1.0f + fabsf(sc));
        const float raw_lb = sc - eps;
        const float raw_ub = sc + eps;
        const float lb = hw::is_finite_f32(raw_lb) ? raw_lb : kNegInf;
        const float ub = hw::is_finite_f32(raw_ub) ? raw_ub : kPosInf;
        return ScoreEnclosure{sc, eps, lb, ub, hw::order_key_f32(sc)};
    }

    /// Wave32 Pass-2 exact FP32 candidate rescore matching `HeadAggPolicy` (Delta-KLD = 0).
    STRATA_HYB_D static float rescore_block_fp32_wave32(
        const float* __restrict__ k_fp32_row,
        const float* __restrict__ q_fp32_lds,  // [IdxHeads][IdxDim]
        const float* __restrict__ head_weights,
        int lane) noexcept {
        float acc[IdxHeads];
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) acc[h] = 0.0f;

        if (lane < kActiveLanes) {
#pragma unroll
            for (int it = 0; it < kDot4Iters; ++it) {
                const int base = (it * kActiveLanes + lane) * 4;
                float4 kv;
                __builtin_memcpy(&kv, k_fp32_row + base, sizeof(float4));
#pragma unroll
                for (int h = 0; h < IdxHeads; ++h) {
                    float4 qv;
                    __builtin_memcpy(&qv, q_fp32_lds + h * IdxDim + base, sizeof(float4));
                    acc[h] = fmaf(qv.x, kv.x, acc[h]);
                    acc[h] = fmaf(qv.y, kv.y, acc[h]);
                    acc[h] = fmaf(qv.z, kv.z, acc[h]);
                    acc[h] = fmaf(qv.w, kv.w, acc[h]);
                }
            }
        }

        float sc = HeadAggPolicy::init();
#pragma unroll
        for (int h = 0; h < IdxHeads; ++h) {
            const float d = hw::wave_sum_f32<hw::kWaveSize>(acc[h]);
            const float w = (head_weights != nullptr) ? head_weights[h] : 1.0f;
            sc = HeadAggPolicy::accumulate(sc, d, w);
        }
        return sc;
    }

#endif  // defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
};

}  // namespace strata::kernels::hip::hybrid_attn
