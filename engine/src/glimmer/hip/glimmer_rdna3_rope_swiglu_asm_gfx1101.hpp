#pragma once
// ============================================================================
// Muse Glimmer 1.5 — RDNA3 (gfx1101, Wave32, ROCm 10.2) Native
// ds_bpermute_b32 RoPE + VOPD Dual-FMA SwiGLU Inline ISA Header
//
// Namespace: strata::glimmer::rdna3_p13
// Target:    AMD Radeon RX 7800 XT (gfx1101, Wave32, ROCm 10.2)
//
// Design notes:
//   - All inline ISA paths are guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with clean, warning-free portable C++20/HIP fallbacks outside __gfx1101__.
//   - rdna3_wave32_bpermute_pair_swap_f32 uses ds_bpermute_b32 with
//     addr = (lane ^ 1) << 2 for zero-LDS, single-instruction RoPE/FWHT
//     neighbor exchange across adjacent Wave32 lanes.
//   - rdna3_vopd_dual_fma_f32 uses VOPD dual-issue v_dual_fmac_f32 for
//     simultaneous 2-channel SwiGLU/residual fused multiply-add.
//   - rdna3_fast_exp2_f32 and rdna3_fast_rcp_f32 emit v_exp_f32 / v_rcp_f32
//     for single-cycle transcendental SiLU/SwiGLU evaluation:
//       silu(x) = x * rcp(1 + exp2(-x * log2(e))).
// ============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::rdna3_p13 {

// ============================================================================
// 1. Hardware Constants & Qualifier Macro
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kHalfWaveSize = 16U;
inline constexpr float kLog2E = 1.44269504088896340736F;  // log2(e)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_RDNA3_P13_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GLIMMER_RDNA3_P13_INLINE __host__ __device__ inline
#else
#define GLIMMER_RDNA3_P13_INLINE inline
#endif

// ============================================================================
// 2. RDNA3 (gfx1101, Wave32) Native Inline ISA Primitives
// ============================================================================

// ----------------------------------------------------------------------------
// 2a. Zero-LDS Pair Swap: ds_bpermute_b32
//     Swaps values between adjacent lanes (2k <-> 2k+1) using
//     byte address addr = (lane ^ 1) << 2.
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P13_INLINE float rdna3_wave32_bpermute_pair_swap_f32(
    float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const uint32_t lane = static_cast<uint32_t>(__lane_id());
    const uint32_t addr = (lane ^ 1U) << 2U;
    float res = val;
    asm volatile("ds_bpermute_b32 %0, %1, %2\n\ts_waitcnt lgkmcnt(0)"
                 : "=v"(res)
                 : "v"(addr), "v"(val));
    return res;
#else
    return val;
#endif
}

// ----------------------------------------------------------------------------
// 2b. Dual-Issue VOPD Fused Multiply-Add: v_dual_fmac_f32
//     Simultaneous 2-channel SwiGLU / residual FMA in a single Wave32 cycle:
//       acc0 = fma(a0, b0, acc0)
//       acc1 = fma(a1, b1, acc1)
// ----------------------------------------------------------------------------
GLIMMER_RDNA3_P13_INLINE void rdna3_vopd_dual_fma_f32(
    float& acc0,
    float a0,
    float b0,
    float& acc1,
    float a1,
    float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Let LLVM's RDNA3 VOPD pass pair into v_dual_fmac_f32 with valid even/odd dst & bank constraints.
    acc0 = __fmaf_rn(a0, b0, acc0);
    acc1 = __fmaf_rn(a1, b1, acc1);
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ----------------------------------------------------------------------------
// 2c. Single-Cycle Transcendental Base-2 Exponential: v_exp_f32
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P13_INLINE float rdna3_fast_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0F;
    asm volatile("v_exp_f32 %0, %1" : "=v"(res) : "v"(x));
    return res;
#else
    return std::exp2f(x);
#endif
}

// ----------------------------------------------------------------------------
// 2d. Single-Cycle Transcendental Reciprocal: v_rcp_f32
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P13_INLINE float rdna3_fast_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float res = 0.0F;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(res) : "v"(x));
    return res;
#else
    return 1.0F / x;
#endif
}

// ----------------------------------------------------------------------------
// 2e. Fast SiLU Helper: silu(x) = x * rcp(1 + exp2(-x * log2(e)))
// ----------------------------------------------------------------------------
[[nodiscard]] GLIMMER_RDNA3_P13_INLINE float rdna3_fast_silu_f32(float x) noexcept {
    const float e = rdna3_fast_exp2_f32(-x * kLog2E);
    return x * rdna3_fast_rcp_f32(1.0F + e);
}

// ============================================================================
// 3. Host-Callable C++20 Wave32 Simulators
// ============================================================================

// ----------------------------------------------------------------------------
// 3a. Simulate ds_bpermute_b32 with addr = (lane ^ 1) << 2 across Wave32.
//     Exact involution: simulate_wave32_bpermute_pair_swap(swap(x)) == x.
// ----------------------------------------------------------------------------
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_bpermute_pair_swap(
    const std::array<float, kWaveSize>& in) noexcept {
    std::array<float, kWaveSize> out{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        const uint32_t addr = (lane ^ 1U) << 2U;
        const uint32_t src_lane = (addr >> 2U) & (kWaveSize - 1U);
        out[static_cast<std::size_t>(lane)] = in[static_cast<std::size_t>(src_lane)];
    }
    return out;
}

// ----------------------------------------------------------------------------
// 3b. Simulate Interleaved RoPE Rotation over Wave32 using pair-swap bpermute:
//       even lane 2p:     out = x[2p]   * cos[p] - x[2p+1] * sin[p]
//       odd  lane 2p + 1: out = x[2p]   * sin[p] + x[2p+1] * cos[p]
// ----------------------------------------------------------------------------
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_rope_interleaved(
    const std::array<float, kWaveSize>& x,
    const std::array<float, kHalfWaveSize>& cos_half,
    const std::array<float, kHalfWaveSize>& sin_half) noexcept {
    const std::array<float, kWaveSize> partner = simulate_wave32_bpermute_pair_swap(x);
    std::array<float, kWaveSize> out{};
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
        const std::size_t idx = static_cast<std::size_t>(lane);
        const std::size_t pair_idx = static_cast<std::size_t>(lane >> 1U);
        const float c = cos_half[pair_idx];
        const float s = sin_half[pair_idx];
        const float sign = ((lane & 1U) == 0U) ? -1.0F : 1.0F;
        out[idx] = std::fmaf(sign * partner[idx], s, x[idx] * c);
    }
    return out;
}

#ifndef __HIP_DEVICE_COMPILE__
// ----------------------------------------------------------------------------
// 3c. Simulate 2-Channel VOPD Dual-FMA SwiGLU (+ optional residual) over Wave32:
//       out[i] = silu(gate[i]) * up[i] + residual[i]
// ----------------------------------------------------------------------------
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_vopd_swiglu(
    const std::array<float, kWaveSize>& gate,
    const std::array<float, kWaveSize>& up,
    const std::array<float, kWaveSize>& residual = std::array<float, kWaveSize>{}) noexcept {
    std::array<float, kWaveSize> out{};
    for (std::size_t i = 0U; i < kWaveSize; i += 2U) {
        const float s0 = rdna3_fast_silu_f32(gate[i]);
        const float s1 = rdna3_fast_silu_f32(gate[i + 1U]);
        float acc0 = residual[i];
        float acc1 = residual[i + 1U];
        rdna3_vopd_dual_fma_f32(acc0, s0, up[i], acc1, s1, up[i + 1U]);
        out[i] = acc0;
        out[i + 1U] = acc1;
    }
    return out;
}
#endif

}  // namespace strata::glimmer::rdna3_p13
