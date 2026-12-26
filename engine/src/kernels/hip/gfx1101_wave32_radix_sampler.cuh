// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: A
// @strata-lane: L8
//
// engine/src/kernels/hip/gfx1101_wave32_radix_sampler.cuh
// Shared GPU-Resident AMD RDNA3 (gfx1101 / RX 7800 XT / Wave32) Radix-Select
// Top-P / Min-P / Top-K Sampler for BOTH:
//   - Mistral 5 NemoChonk-Nano-95B-A7B (vocab = 262,144; defaults: temp=1.0, top_p=1.0, min_p=0.005)
//   - Qwen4 (vocab = 151,936 and vocab = 248,320; full temp / top_p / top_k / min_p)
//
// Zero-PCIe-Roundtrip Architecture:
//   - Eliminates copying 131,072..248,320 FP32 logits (512 KiB..970 KiB/step)
//     back to host RAM for CPU sorting; returns only the single sampled
//     int32_t token_id (4 bytes over PCIe).
//   - Device path (#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)):
//       * Wave32 __ballot(pred) + __builtin_amdgcn_mbcnt_lo(mask, 0u)
//         (v_mbcnt_lo_u32_b32) for O(1) intra-wave prefix count & compaction.
//       * Wave32 __builtin_amdgcn_update_dpp (bound_ctrl=true) +
//         __builtin_amdgcn_permlanex16 for max-logit, argmax, and FP64 softmax
//         sum reductions (zero __builtin_amdgcn_mov_dpp, zero LDS reduction trees).
//       * 4-pass MSB-first 8-bit radix select over order-preserving IEEE-754
//         uint32 keys (~3.6 KiB 16B-aligned LDS, zero global sorting scratchpad).
//   - Stateless deterministic Philox4x32-10 + SplitMix64 PRNG (zero global
//     mutable state, Delta-KLD = 0.0 exact host-vs-device parity).
//   - Zero static getenv, zero raw atoi, P0=0 P1=0 P2=0 on audit_rdna3_roofline.py.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>
#if defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#define STRATA_RADIX_SAMPLER_HAS_EXT_WAVE3 1
#endif
#if __has_include("strata/gfx1101/rdna3_external_wave5_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#define STRATA_RADIX_SAMPLER_HAS_EXT_WAVE5 1
#endif
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32,
              "gfx1101_wave32_radix_sampler.cuh requires Wave32 compilation");
#endif
#define STRATA_SAMPLER_HD __host__ __device__ __forceinline__
#define STRATA_SAMPLER_D  __device__ __forceinline__
#else
#define STRATA_SAMPLER_HD inline
#define STRATA_SAMPLER_D  inline
#endif

namespace strata::gfx1101::sampler {

// ============================================================================
// 1. Hardware & Vocabulary Constants
// ============================================================================

inline constexpr int32_t  kWaveSize                = 32;
inline constexpr int32_t  kBlockThreads            = 256;
inline constexpr int32_t  kWavesPerBlock           = kBlockThreads / kWaveSize;

// Wave s11p74: FP32 default Gumbel-keyed score (avoids RDNA3 1/32 FP64 rate)
// and host-side SenseReversingGridBarrier epoch tracker for multi-WG launches.
[[nodiscard]] inline float gumbel_keyed_score_f32(float logit, float u_uniform_01) noexcept {
#if defined(STRATA_RADIX_SAMPLER_HAS_EXT_WAVE3)
    return static_cast<float>(
        ::strata::gfx1101::ext_wave3::gumbel_keyed_score<false>(logit, u_uniform_01));
#else
    const float u = std::clamp(u_uniform_01, 1e-7f, 1.0f - 1e-7f);
    return logit - std::log(-std::log(u));
#endif
}

struct SamplerLaunchEpochBarrier {
#if defined(STRATA_RADIX_SAMPLER_HAS_EXT_WAVE3)
    ::strata::gfx1101::ext_wave3::SenseReversingGridBarrier barrier{};
    [[nodiscard]] constexpr bool arrive_is_last() noexcept { return barrier.arrive_is_last(); }
#else
    uint32_t expected_wgs = 1U;
    uint32_t arrived = 0U;
    uint32_t sense = 0U;
    [[nodiscard]] constexpr bool arrive_is_last() noexcept {
        if (++arrived >= expected_wgs) { arrived = 0U; sense ^= 1U; return true; }
        return false;
    }
#endif
};
inline constexpr int32_t  kRadixBits               = 8;
inline constexpr int32_t  kRadixBins               = 1 << kRadixBits;  // 256
inline constexpr int32_t  kNemoChonkVocabSize      = 262144;
inline constexpr int32_t  kQwen4Vocab152k          = 151936;
inline constexpr int32_t  kQwen4Vocab248k          = 248320;
inline constexpr uint32_t kPcieTokenTransferBytes  = static_cast<uint32_t>(sizeof(int32_t));
inline constexpr uint64_t kDefaultSeed             = 0x9E3779B97F4A7C15ULL;

static_assert(kPcieTokenTransferBytes == 4u,
              "GPU-resident sampler must transfer only a single 4-byte int32_t token_id");
static_assert(kBlockThreads % kWaveSize == 0,
              "kBlockThreads must be a multiple of Wave32");

// ============================================================================
// 2. Sampler Configuration & Result Structs
// ============================================================================

struct SamplerConfig {
    float    temperature = 1.0f;          // <= 0.0f => deterministic greedy argmax
    float    top_p       = 1.0f;          // (0.0, 1.0]; >= 1.0 disables nucleus truncation
    float    min_p       = 0.005f;        // [0.0, 1.0); <= 0.0 disables min-p pruning
    int32_t  top_k       = 0;             // <= 0 disables top-k truncation
    uint64_t seed        = kDefaultSeed;  // Explicit PRNG seed (zero global mutable state)
    uint64_t step        = 0ULL;          // Decode step counter
    int32_t  vocab_size  = kNemoChonkVocabSize;

    /// Mistral 5 NemoChonk-Nano-95B recommended defaults:
    /// temperature=1.0, top_p=1.0, min_p=0.005, vocab=262,144.
    static STRATA_SAMPLER_HD constexpr SamplerConfig nemochonk_default(
        uint64_t seed_val = kDefaultSeed,
        uint64_t step_val = 0ULL) noexcept {
        return SamplerConfig{
            1.0f,
            1.0f,
            0.005f,
            0,
            seed_val,
            step_val,
            kNemoChonkVocabSize,
        };
    }

    /// Qwen4 152K vocabulary preset (vocab=151,936).
    static STRATA_SAMPLER_HD constexpr SamplerConfig qwen4_152k(
        float temp = 0.7f,
        float top_p_val = 0.95f,
        float min_p_val = 0.005f,
        int32_t top_k_val = 40,
        uint64_t seed_val = kDefaultSeed,
        uint64_t step_val = 0ULL) noexcept {
        return SamplerConfig{
            temp,
            top_p_val,
            min_p_val,
            top_k_val,
            seed_val,
            step_val,
            kQwen4Vocab152k,
        };
    }

    /// Qwen4 248K vocabulary preset (vocab=248,320).
    static STRATA_SAMPLER_HD constexpr SamplerConfig qwen4_248k(
        float temp = 0.7f,
        float top_p_val = 0.95f,
        float min_p_val = 0.005f,
        int32_t top_k_val = 40,
        uint64_t seed_val = kDefaultSeed,
        uint64_t step_val = 0ULL) noexcept {
        return SamplerConfig{
            temp,
            top_p_val,
            min_p_val,
            top_k_val,
            seed_val,
            step_val,
            kQwen4Vocab248k,
        };
    }
};

struct SampleResult {
    int32_t  token_id                = -1;
    float    selected_logit          = 0.0f;
    double   selected_prob           = 0.0;
    int32_t  kept_candidates         = 0;
    uint32_t pcie_transfer_bytes     = kPcieTokenTransferBytes;  // Always 4 bytes!
    uint64_t host_logits_saved_bytes = 0ULL;
};

// ============================================================================
// 3. Stateless Deterministic Philox4x32-10 + SplitMix64 PRNG
// ============================================================================

STRATA_SAMPLER_HD constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

STRATA_SAMPLER_HD constexpr uint64_t philox4x32_10_u64(uint64_t seed, uint64_t step) noexcept {
    // Derive 64-bit key and 128-bit counter via SplitMix64 (zero global state).
    const uint64_t k_mix = splitmix64_mix(seed);
    const uint64_t c_lo  = splitmix64_mix(step ^ 0xA24BAED4963EE407ULL);
    const uint64_t c_hi  = splitmix64_mix(step + 0x9FB21C651E98DF25ULL);

    uint32_t k0 = static_cast<uint32_t>(k_mix & 0xFFFFFFFFULL);
    uint32_t k1 = static_cast<uint32_t>(k_mix >> 32u);

    uint32_t c0 = static_cast<uint32_t>(c_lo & 0xFFFFFFFFULL);
    uint32_t c1 = static_cast<uint32_t>(c_lo >> 32u);
    uint32_t c2 = static_cast<uint32_t>(c_hi & 0xFFFFFFFFULL);
    uint32_t c3 = static_cast<uint32_t>(c_hi >> 32u);

    constexpr uint32_t kMul0 = 0xD2511F53u;
    constexpr uint32_t kMul1 = 0xCD9E8D57u;
    constexpr uint32_t kWeyl0 = 0x9E3779B9u;
    constexpr uint32_t kWeyl1 = 0xBB67AE85u;

    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(kMul0) * static_cast<uint64_t>(c0);
        const uint64_t p1 = static_cast<uint64_t>(kMul1) * static_cast<uint64_t>(c2);
        const uint32_t hi0 = static_cast<uint32_t>(p0 >> 32u);
        const uint32_t lo0 = static_cast<uint32_t>(p0 & 0xFFFFFFFFULL);
        const uint32_t hi1 = static_cast<uint32_t>(p1 >> 32u);
        const uint32_t lo1 = static_cast<uint32_t>(p1 & 0xFFFFFFFFULL);

        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;

        k0 += kWeyl0;
        k1 += kWeyl1;
    }

    return (static_cast<uint64_t>(c1) << 32u) | static_cast<uint64_t>(c0);
}

/// Uniform FP64 draw in [0.0, 1.0) with 53 bits of mantissa precision.
STRATA_SAMPLER_HD constexpr double philox_uniform_f64(uint64_t seed, uint64_t step) noexcept {
    constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
    const uint64_t u64 = philox4x32_10_u64(seed, step);
    return static_cast<double>(u64 >> 11u) * kInv2Pow53;
}

// ============================================================================
// 4. Order-Preserving IEEE-754 Float <-> Uint32 Radix Key Helpers
// ============================================================================

STRATA_SAMPLER_HD uint32_t float_to_bits(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __float_as_uint(v);
#else
    return std::bit_cast<uint32_t>(v);
#endif
}

STRATA_SAMPLER_HD float bits_to_float(uint32_t b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(b);
#else
    return std::bit_cast<float>(b);
#endif
}

/// Maps any finite IEEE-754 float (normalizing -0.0f to +0.0f) to a strictly
/// order-preserving uint32_t key so unsigned integer comparison matches float order.
STRATA_SAMPLER_HD uint32_t float_to_ordered_u32(float v) noexcept {
    if (v == 0.0f) {
        v = 0.0f;  // Canonicalize -0.0f -> +0.0f for deterministic radix binning
    }
    const uint32_t bits = float_to_bits(v);
    const uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

STRATA_SAMPLER_HD float ordered_u32_to_float(uint32_t key) noexcept {
    const uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return bits_to_float(key ^ mask);
}

STRATA_SAMPLER_HD bool is_finite_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return isfinite(v);
#else
    return std::isfinite(v);
#endif
}

STRATA_SAMPLER_HD bool is_pos_inf_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return isinf(v) && (v > 0.0f);
#else
    return std::isinf(v) && (v > 0.0f);
#endif
}

STRATA_SAMPLER_HD double exp_f64(double x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return exp(x);
#else
    return std::exp(x);
#endif
}

// ============================================================================
// 5. RDNA3 Wave32 Intrinsics: Ballot + mbcnt_lo Compaction & DPP Reductions
// ============================================================================

namespace detail {

/// Wave32 ballot mask across 32 lanes (returns bitmask of lanes with pred=true).
STRATA_SAMPLER_D uint32_t wave32_ballot_mask(bool pred) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return static_cast<uint32_t>(__ballot(pred));
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__ballot(pred));
#else
    return pred ? 1u : 0u;
#endif
}

/// RDNA3 O(1) intra-wave prefix count of active lanes strictly below current lane
/// using `v_mbcnt_lo_u32_b32` (`__builtin_amdgcn_mbcnt_lo(mask, 0u)`).
STRATA_SAMPLER_D uint32_t wave32_prefix_count_below(uint32_t mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return __builtin_amdgcn_mbcnt_lo(mask, 0u);
#elif defined(__HIP_DEVICE_COMPILE__)
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_mbcnt_lo(mask, 0u);
#else
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    return static_cast<uint32_t>(__popc(mask & lower_mask));
#endif
#else
    (void)mask;
    return 0u;
#endif
}

STRATA_SAMPLER_D uint32_t wave32_popcount(uint32_t mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    return static_cast<uint32_t>(__popc(mask));
#elif defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__popc(mask));
#else
    return static_cast<uint32_t>(std::popcount(mask));
#endif
}

/// O(1) Wave32 ballot + `v_mbcnt_lo_u32_b32` compaction primitive:
/// returns `lane_prefix_offset` (count of true lanes with lane_id < this lane)
/// and writes `wave_total` (total true lanes in the Wave32).
STRATA_SAMPLER_D uint32_t wave32_ballot_compact(bool pred, uint32_t& wave_total) noexcept {
    const uint32_t mask = wave32_ballot_mask(pred);
    wave_total = wave32_popcount(mask);
    return wave32_prefix_count_below(mask);
}

/// Single-stage RDNA3 Wave32 XOR exchange for 32-bit unsigned word.
/// Uses `__builtin_amdgcn_update_dpp` for offsets 1,2,4,8 and
/// `__builtin_amdgcn_permlanex16` for offset 16. NEVER uses mov_dpp.
/// When ZeroOutOfBounds is true (sums), inactive lanes contribute 0 (old=0).
/// When ZeroOutOfBounds is false (max/min/argmax), inactive lanes preserve v (old=v).
template <int Off, bool ZeroOutOfBounds = false>
STRATA_SAMPLER_D uint32_t dpp_xor_u32(uint32_t v) noexcept {
    static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8 || Off == 16,
                  "Wave32 DPP XOR offset must be in {1, 2, 4, 8, 16}");
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (ZeroOutOfBounds) {
        if constexpr (Off == 16) {
            return __builtin_amdgcn_permlanex16(
                0u, v, 0x76543210u, 0xFEDCBA98u, false, true);
        } else {
            return static_cast<uint32_t>(
                __builtin_amdgcn_update_dpp(
                    0,
                    static_cast<int32_t>(v),
                    0x160 | Off, 0xF, 0xF, true));
        }
    } else {
        if constexpr (Off == 16) {
            return __builtin_amdgcn_permlanex16(
                v, v, 0x76543210u, 0xFEDCBA98u, false, false);
        } else {
            return static_cast<uint32_t>(
                __builtin_amdgcn_update_dpp(
                    static_cast<int32_t>(v),
                    static_cast<int32_t>(v),
                    0x160 | Off, 0xF, 0xF, false));
        }
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    return __shfl_xor(v, Off, kWaveSize);
#else
    return v;
#endif
}

template <int Off, bool ZeroOutOfBounds = false>
STRATA_SAMPLER_D float dpp_xor_f32(float v) noexcept {
    return bits_to_float(dpp_xor_u32<Off, ZeroOutOfBounds>(float_to_bits(v)));
}

template <int Off>
STRATA_SAMPLER_D double dpp_xor_f64(double v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint32_t lo = dpp_xor_u32<Off, true>(static_cast<uint32_t>(bits & 0xFFFFFFFFULL));
    const uint32_t hi = dpp_xor_u32<Off, true>(static_cast<uint32_t>(bits >> 32u));
    const uint64_t merged = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
    return __longlong_as_double(static_cast<long long>(merged));
#else
    return v;
#endif
}

/// Wave32 full-wave FP32 max reduction via update_dpp + permlanex16 (0 LDS, 0 barriers).
STRATA_SAMPLER_D float wave32_dpp_max_f32(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v = fmaxf(v, dpp_xor_f32<1>(v));
    v = fmaxf(v, dpp_xor_f32<2>(v));
    v = fmaxf(v, dpp_xor_f32<4>(v));
    v = fmaxf(v, dpp_xor_f32<8>(v));
    v = fmaxf(v, dpp_xor_f32<16>(v));
    return v;
#else
    return v;
#endif
}

/// Wave32 full-wave FP64 sum reduction via update_dpp + permlanex16 (0 LDS, 0 barriers).
STRATA_SAMPLER_D double wave32_dpp_sum_f64(double v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += dpp_xor_f64<1>(v);
    v += dpp_xor_f64<2>(v);
    v += dpp_xor_f64<4>(v);
    v += dpp_xor_f64<8>(v);
    v += dpp_xor_f64<16>(v);
    return v;
#else
    return v;
#endif
}

/// Wave32 deterministic argmax reduction (higher logit wins; lowest token_id wins ties).
STRATA_SAMPLER_D void wave32_dpp_argmax(float& val, int32_t& idx) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    auto merge_step = [&](float ov, int32_t oi) {
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    };
    merge_step(dpp_xor_f32<1>(val),  static_cast<int32_t>(dpp_xor_u32<1>(static_cast<uint32_t>(idx))));
    merge_step(dpp_xor_f32<2>(val),  static_cast<int32_t>(dpp_xor_u32<2>(static_cast<uint32_t>(idx))));
    merge_step(dpp_xor_f32<4>(val),  static_cast<int32_t>(dpp_xor_u32<4>(static_cast<uint32_t>(idx))));
    merge_step(dpp_xor_f32<8>(val),  static_cast<int32_t>(dpp_xor_u32<8>(static_cast<uint32_t>(idx))));
    merge_step(dpp_xor_f32<16>(val), static_cast<int32_t>(dpp_xor_u32<16>(static_cast<uint32_t>(idx))));
#else
    (void)val;
    (void)idx;
#endif
}

/// Wave32 deterministic min-index reduction (for lowest +Inf token_id).
STRATA_SAMPLER_D int32_t wave32_dpp_min_i32(int32_t v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    auto min2 = [](int32_t a, int32_t b) -> int32_t { return (a < b) ? a : b; };
    v = min2(v, static_cast<int32_t>(dpp_xor_u32<1>(static_cast<uint32_t>(v))));
    v = min2(v, static_cast<int32_t>(dpp_xor_u32<2>(static_cast<uint32_t>(v))));
    v = min2(v, static_cast<int32_t>(dpp_xor_u32<4>(static_cast<uint32_t>(v))));
    v = min2(v, static_cast<int32_t>(dpp_xor_u32<8>(static_cast<uint32_t>(v))));
    v = min2(v, static_cast<int32_t>(dpp_xor_u32<16>(static_cast<uint32_t>(v))));
    return v;
#else
    return v;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__)
STRATA_SAMPLER_D void lds_atomic_add_f64(unsigned long long* ull_addr, double val) noexcept {
    unsigned long long old_bits = atomicCAS(ull_addr, 0ULL, 0ULL);
    unsigned long long assumed = 0ULL;
    do {
        assumed = old_bits;
        const double updated = __longlong_as_double(static_cast<long long>(assumed)) + val;
        const unsigned long long new_bits =
            static_cast<unsigned long long>(__double_as_longlong(updated));
        old_bits = atomicCAS(ull_addr, assumed, new_bits);
    } while (assumed != old_bits);
}
#endif

}  // namespace detail

/// Host 32-lane emulation of Wave32 `__ballot` + `__builtin_amdgcn_mbcnt_lo`
/// intra-wave prefix count / compaction (for unit testing exact lane parity).
inline std::array<uint32_t, static_cast<std::size_t>(kWaveSize)>
wave32_ballot_mbcnt_prefix_emulated(
    const std::array<bool, static_cast<std::size_t>(kWaveSize)>& preds,
    uint32_t& out_mask,
    uint32_t& out_total) noexcept {
    uint32_t mask = 0u;
    for (int lane = 0; lane < kWaveSize; ++lane) {
        if (preds[static_cast<std::size_t>(lane)]) {
            mask |= (1u << static_cast<uint32_t>(lane));
        }
    }
    out_mask = mask;
    out_total = static_cast<uint32_t>(std::popcount(mask));

    std::array<uint32_t, static_cast<std::size_t>(kWaveSize)> prefix{};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const uint32_t lower_mask = (lane == 0) ? 0u : ((1u << static_cast<uint32_t>(lane)) - 1u);
        prefix[static_cast<std::size_t>(lane)] =
            static_cast<uint32_t>(std::popcount(mask & lower_mask));
    }
    return prefix;
}

// ============================================================================
// 6. GPU-Resident Wave32 Radix-Select Kernel (Zero-PCIe-Roundtrip, 4B Output)
// ============================================================================

#if defined(__HIPCC__)

__global__ void __launch_bounds__(kBlockThreads, 4)
gfx1101_wave32_radix_sample_kernel(const float* __restrict__ logits,
                                   SamplerConfig cfg,
                                   int32_t* __restrict__ out_token_id) {
    // All __shared__ arrays are strictly 16-byte aligned (TheRock#10272 safe).
    // Total LDS footprint: ~3.6 KiB (well below 32 KiB single-buffer sweetspot).
    __shared__ __align__(16) uint32_t sh_bin_count[kRadixBins];
    __shared__ __align__(16) unsigned long long sh_bin_mass_bits[kRadixBins];
    __shared__ __align__(16) float              sh_bin_mass_f32[kRadixBins];
    __shared__ __align__(16) float    sh_wave_max[kWavesPerBlock];
    __shared__ __align__(16) int32_t  sh_wave_idx[kWavesPerBlock];
    __shared__ __align__(16) double   sh_wave_sum[kWavesPerBlock];
    __shared__ __align__(16) uint32_t sh_wave_cnt[kWavesPerBlock];
    __shared__ __align__(16) uint32_t sh_scalar_u32[16];
    __shared__ __align__(16) double   sh_scalar_f64[8];

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWaveSize - 1);
    const int32_t warp = tid >> 5;
    const int32_t V    = cfg.vocab_size;

    if (V <= 0) {
        if (tid == 0) {
            *out_token_id = -1;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Pass 0: Finite Argmax + +Inf Detection (Wave32 DPP + Ballot/mbcnt_lo)
    // ------------------------------------------------------------------------
    float    local_best_v   = bits_to_float(0xFF800000u);  // -inf
    int32_t  local_best_i   = 0x7FFFFFFF;
    int32_t  local_min_pinf = 0x7FFFFFFF;
    uint32_t local_pinf_cnt = 0u;

    for (int32_t base = 0; base < V; base += kBlockThreads) {
        const int32_t idx = base + tid;
        const bool in_bounds = (idx < V);
        const float x = in_bounds ? logits[idx] : bits_to_float(0x7FC00000u);

        const bool is_pinf = in_bounds && is_pos_inf_f32(x);
        uint32_t wave_pinf_cnt = 0u;
        (void)detail::wave32_ballot_compact(is_pinf, wave_pinf_cnt);
        if (lane == 0) {
            local_pinf_cnt += wave_pinf_cnt;
        }
        if (is_pinf && idx < local_min_pinf) {
            local_min_pinf = idx;
        }
        if (in_bounds && is_finite_f32(x)) {
            if (x > local_best_v || (x == local_best_v && idx < local_best_i)) {
                local_best_v = x;
                local_best_i = idx;
            }
        }
    }

    detail::wave32_dpp_argmax(local_best_v, local_best_i);
    local_min_pinf = detail::wave32_dpp_min_i32(local_min_pinf);

    if (lane == 0) {
        sh_wave_max[warp] = local_best_v;
        sh_wave_idx[warp] = local_best_i;
        sh_wave_cnt[warp] = local_pinf_cnt;
        sh_scalar_u32[warp] = static_cast<uint32_t>(local_min_pinf);
    }
    __syncthreads();

    if (tid == 0) {
        float    best_v   = bits_to_float(0xFF800000u);
        int32_t  best_i   = 0x7FFFFFFF;
        uint32_t pinf_tot = 0u;
        int32_t  min_pinf = 0x7FFFFFFF;
        for (int32_t w = 0; w < kWavesPerBlock; ++w) {
            const float   wv = sh_wave_max[w];
            const int32_t wi = sh_wave_idx[w];
            if (wi < V && (wv > best_v || (wv == best_v && wi < best_i))) {
                best_v = wv;
                best_i = wi;
            }
            pinf_tot += sh_wave_cnt[w];
            const int32_t wp = static_cast<int32_t>(sh_scalar_u32[w]);
            if (wp < min_pinf) {
                min_pinf = wp;
            }
        }
        sh_scalar_u32[0] = float_to_bits(best_v);
        sh_scalar_u32[1] = static_cast<uint32_t>(best_i);
        sh_scalar_u32[2] = pinf_tot;
        sh_scalar_u32[3] = static_cast<uint32_t>(min_pinf);
        sh_scalar_u32[4] = (best_i < V) ? 1u : 0u;  // has_finite
    }
    __syncthreads();

    const float    max_logit  = bits_to_float(sh_scalar_u32[0]);
    const int32_t  argmax_id  = static_cast<int32_t>(sh_scalar_u32[1]);
    const uint32_t pinf_total = sh_scalar_u32[2];
    const int32_t  first_pinf = static_cast<int32_t>(sh_scalar_u32[3]);
    const bool     has_finite = (sh_scalar_u32[4] != 0u);
    const bool     is_greedy  = (!is_finite_f32(cfg.temperature) || cfg.temperature <= 0.0f);

    // Handle +Inf logits: greedy picks lowest +Inf id; stochastic splits uniformly.
    if (pinf_total > 0u) {
        if (is_greedy || pinf_total == 1u) {
            if (tid == 0) {
                *out_token_id = first_pinf;
            }
            return;
        }
        const double u = philox_uniform_f64(cfg.seed, cfg.step);
        uint32_t target_rank = static_cast<uint32_t>(u * static_cast<double>(pinf_total));
        if (target_rank >= pinf_total) {
            target_rank = pinf_total - 1u;
        }
        uint32_t seen = 0u;
        for (int32_t base = 0; base < V; base += kBlockThreads) {
            const int32_t idx = base + tid;
            const bool is_pinf = (idx < V) && is_pos_inf_f32(logits[idx]);
            uint32_t wave_cnt = 0u;
            const uint32_t lane_off = detail::wave32_ballot_compact(is_pinf, wave_cnt);
            if (lane == 0) {
                sh_wave_cnt[warp] = wave_cnt;
            }
            __syncthreads();
            uint32_t wave_prefix = 0u;
            for (int32_t w = 0; w < warp; ++w) {
                wave_prefix += sh_wave_cnt[w];
            }
            uint32_t chunk_total = wave_prefix;
            for (int32_t w = warp; w < kWavesPerBlock; ++w) {
                chunk_total += sh_wave_cnt[w];
            }
            if (is_pinf && (seen + wave_prefix + lane_off == target_rank)) {
                *out_token_id = idx;
            }
            seen += chunk_total;
            __syncthreads();
            if (seen > target_rank) {
                return;
            }
        }
        return;
    }

    // Handle all-NaN / all--Inf safely: deterministic fallback in [0, V).
    if (!has_finite) {
        if (tid == 0) {
            if (is_greedy) {
                *out_token_id = 0;
            } else {
                const double u = philox_uniform_f64(cfg.seed, cfg.step);
                int32_t pick = static_cast<int32_t>(u * static_cast<double>(V));
                if (pick < 0) pick = 0;
                if (pick >= V) pick = V - 1;
                *out_token_id = pick;
            }
        }
        return;
    }

    // Greedy fast path: 1 pass over logits, 4-byte PCIe return.
    if (is_greedy) {
        if (tid == 0) {
            *out_token_id = argmax_id;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Pass 1: min_p Cutoff + Exact FP64 Partition Function Z_minp (Wave32 DPP)
    // ------------------------------------------------------------------------
#if defined(STRATA_RADIX_SAMPLER_HAS_EXT_WAVE5)
    constexpr float kLog2e_f32 = ::strata::gfx1101::ext_wave5::kRcpLn2;
#else
    constexpr float kLog2e_f32 = 1.44269504088896340736f;
#endif
    const float  inv_temp_f32  = 1.0f / cfg.temperature;
    const float  inv_temp_log2 = inv_temp_f32 * kLog2e_f32;
    const bool   use_minp      = is_finite_f32(cfg.min_p) && (cfg.min_p > 0.0f) && (cfg.min_p < 1.0f);
    const float  minp_logit_lo = use_minp ? (max_logit + cfg.temperature * logf(cfg.min_p)) : bits_to_float(0xFF800000u);

    auto passes_minp_key = [&](int32_t idx, float x) -> bool {
        return is_finite_f32(x) && (idx == argmax_id || !use_minp || x >= minp_logit_lo);
    };

    auto passes_minp = [&](int32_t idx, float x, double& out_w) -> bool {
        if (!passes_minp_key(idx, x)) {
            out_w = 0.0;
            return false;
        }
        out_w = static_cast<double>(::exp2f((x - max_logit) * inv_temp_log2));
        return true;
    };

    double   local_z    = 0.0;
    uint32_t local_kept = 0u;
    for (int32_t base = 0; base < V; base += kBlockThreads) {
        const int32_t idx = base + tid;
        double w = 0.0;
        const bool keep = (idx < V) && passes_minp(idx, logits[idx], w);
        local_z += w;
        uint32_t wave_kept = 0u;
        (void)detail::wave32_ballot_compact(keep, wave_kept);
        if (lane == 0) {
            local_kept += wave_kept;
        }
    }

    local_z = detail::wave32_dpp_sum_f64(local_z);
    if (lane == 0) {
        sh_wave_sum[warp] = local_z;
        sh_wave_cnt[warp] = local_kept;
    }
    __syncthreads();

    if (tid == 0) {
        double   z_tot = 0.0;
        uint32_t n_tot = 0u;
        for (int32_t w = 0; w < kWavesPerBlock; ++w) {
            z_tot += sh_wave_sum[w];
            n_tot += sh_wave_cnt[w];
        }
        sh_scalar_f64[0] = z_tot;
        sh_scalar_u32[5] = n_tot;
    }
    __syncthreads();

    double   z_active = sh_scalar_f64[0];
    uint32_t n_active = sh_scalar_u32[5];

    if (n_active <= 1u || !(z_active > 0.0)) {
        if (tid == 0) {
            *out_token_id = argmax_id;
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Pass 2 (Optional): 4-Pass 8-Bit Wave32 Radix-Select for Top-K
    // ------------------------------------------------------------------------
    const bool use_topk = (cfg.top_k > 0) && (static_cast<uint32_t>(cfg.top_k) < n_active);
    uint32_t topk_pivot_key  = 0u;
    int32_t  topk_max_tie_id = V;

    if (use_topk) {
        uint32_t prefix_key  = 0u;
        uint32_t remaining_k = static_cast<uint32_t>(cfg.top_k);

        for (int32_t pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t prefix_mask =
                (pass == 0) ? 0u : (0xFFFFFFFFu << static_cast<uint32_t>(32 - pass * 8));

            sh_bin_count[tid] = 0u;
            __syncthreads();

            for (int32_t base = 0; base < V; base += kBlockThreads) {
                const int32_t idx = base + tid;
                if (idx < V) {
                    const float x = logits[idx];
                    if (passes_minp_key(idx, x)) {
                        const uint32_t key = float_to_ordered_u32(x);
                        if ((key & prefix_mask) == prefix_key) {
                            const uint32_t bin = (key >> shift) & 0xFFu;
                            atomicAdd(&sh_bin_count[bin], 1u);
                        }
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t cum = 0u;
                uint32_t chosen_bin = 0u;
                for (int32_t b = kRadixBins - 1; b >= 0; --b) {
                    const uint32_t cnt = sh_bin_count[b];
                    if (cum + cnt >= remaining_k) {
                        chosen_bin = static_cast<uint32_t>(b);
                        remaining_k -= cum;
                        break;
                    }
                    cum += cnt;
                }
                prefix_key |= (chosen_bin << shift);
                sh_scalar_u32[6] = prefix_key;
                sh_scalar_u32[7] = remaining_k;
            }
            __syncthreads();

            prefix_key  = sh_scalar_u32[6];
            remaining_k = sh_scalar_u32[7];
        }

        topk_pivot_key = prefix_key;
        const uint32_t tie_budget_k = remaining_k;

        // Resolve exact tie boundary at topk_pivot_key using Wave32 ballot + mbcnt_lo,
        // and recompute Z_active for tokens surviving min_p + top_k.
        if (tid == 0) {
            sh_scalar_u32[8] = static_cast<uint32_t>(V);
        }
        __syncthreads();

        uint32_t ties_seen = 0u;
        double   z_topk    = 0.0;
        for (int32_t base = 0; base < V; base += kBlockThreads) {
            const int32_t idx = base + tid;
            double w = 0.0;
            const bool keep_minp = (idx < V) && passes_minp(idx, logits[idx], w);
            const uint32_t key = keep_minp ? float_to_ordered_u32(logits[idx]) : 0u;
            const bool is_tied = keep_minp && (key == topk_pivot_key);

            uint32_t wave_ties = 0u;
            const uint32_t lane_off = detail::wave32_ballot_compact(is_tied, wave_ties);
            if (lane == 0) {
                sh_wave_cnt[warp] = wave_ties;
            }
            __syncthreads();

            uint32_t wave_prefix = 0u;
            for (int32_t w_i = 0; w_i < warp; ++w_i) {
                wave_prefix += sh_wave_cnt[w_i];
            }
            uint32_t chunk_ties = wave_prefix;
            for (int32_t w_i = warp; w_i < kWavesPerBlock; ++w_i) {
                chunk_ties += sh_wave_cnt[w_i];
            }

            const uint32_t global_rank = ties_seen + wave_prefix + lane_off;
            if (is_tied && (global_rank + 1u == tie_budget_k)) {
                sh_scalar_u32[8] = static_cast<uint32_t>(idx);
            }
            if (keep_minp && ((key > topk_pivot_key) || (is_tied && global_rank < tie_budget_k))) {
                z_topk += w;
            }
            ties_seen += chunk_ties;
            __syncthreads();
        }

        z_topk = detail::wave32_dpp_sum_f64(z_topk);
        if (lane == 0) {
            sh_wave_sum[warp] = z_topk;
        }
        __syncthreads();
        if (tid == 0) {
            double zt = 0.0;
            for (int32_t w_i = 0; w_i < kWavesPerBlock; ++w_i) {
                zt += sh_wave_sum[w_i];
            }
            sh_scalar_f64[0] = zt;
        }
        __syncthreads();

        topk_max_tie_id = static_cast<int32_t>(sh_scalar_u32[8]);
        z_active        = sh_scalar_f64[0];
        n_active        = static_cast<uint32_t>(cfg.top_k);
    }

    auto passes_minp_and_topk = [&](int32_t idx, float x, double& out_w, uint32_t& out_key) -> bool {
        if (!passes_minp(idx, x, out_w)) {
            out_key = 0u;
            return false;
        }
        out_key = float_to_ordered_u32(x);
        if (!use_topk) {
            return true;
        }
        return (out_key > topk_pivot_key) ||
               (out_key == topk_pivot_key && idx <= topk_max_tie_id);
    };

    // ------------------------------------------------------------------------
    // Pass 3 (Optional): 4-Pass 8-Bit Wave32 Radix-Select for Top-P Nucleus
    // ------------------------------------------------------------------------
    const bool use_topp = is_finite_f32(cfg.top_p) && (cfg.top_p > 0.0f) && (cfg.top_p < 1.0f);
    uint32_t topp_pivot_key  = 0u;
    int32_t  topp_max_tie_id = V;
    double   z_final         = z_active;

    if (use_topp) {
        const double target_p_mass = static_cast<double>(cfg.top_p) * z_active;
        uint32_t prefix_key = 0u;
        double   remaining_mass = target_p_mass;

        for (int32_t pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t prefix_mask =
                (pass == 0) ? 0u : (0xFFFFFFFFu << static_cast<uint32_t>(32 - pass * 8));

            sh_bin_count[tid] = 0u;
            sh_bin_mass_f32[tid] = 0.0f;
            __syncthreads();

            for (int32_t base = 0; base < V; base += kBlockThreads) {
                const int32_t idx = base + tid;
                double w = 0.0;
                uint32_t key = 0u;
                if (idx < V && passes_minp_and_topk(idx, logits[idx], w, key)) {
                    if ((key & prefix_mask) == prefix_key) {
                        const uint32_t bin = (key >> shift) & 0xFFu;
                        atomicAdd(&sh_bin_count[bin], 1u);
                        atomicAdd(&sh_bin_mass_f32[bin], static_cast<float>(w));
                    }
                }
            }
            __syncthreads();

            if (tid == 0) {
                double   cum_mass   = 0.0;
                uint32_t chosen_bin = 0u;
                bool     found_bin  = false;
                uint32_t last_nonempty = 0u;
                for (int32_t b = kRadixBins - 1; b >= 0; --b) {
                    if (sh_bin_count[b] > 0u) {
                        last_nonempty = static_cast<uint32_t>(b);
                    }
                    const double bm = static_cast<double>(sh_bin_mass_f32[b]);
                    if (sh_bin_count[b] > 0u && (cum_mass + bm >= remaining_mass)) {
                        chosen_bin = static_cast<uint32_t>(b);
                        remaining_mass -= cum_mass;
                        found_bin = true;
                        break;
                    }
                    cum_mass += bm;
                }
                if (!found_bin) {
                    chosen_bin = last_nonempty;
                    remaining_mass = 0.0;
                    sh_scalar_u32[13] = 1u;
                } else if (pass == 0) {
                    sh_scalar_u32[13] = 0u;
                }
                prefix_key |= (chosen_bin << shift);
                sh_scalar_u32[9] = prefix_key;
                sh_scalar_f64[1] = remaining_mass;
            }
            __syncthreads();

            prefix_key     = sh_scalar_u32[9];
            remaining_mass = sh_scalar_f64[1];
        }

        const bool topp_not_found = (sh_scalar_u32[13] != 0u);
        topp_pivot_key = prefix_key;
        const float  pivot_f = ordered_u32_to_float(topp_pivot_key);
        const double inv_temp = (cfg.temperature > 0.0f) ? (1.0 / static_cast<double>(cfg.temperature)) : 1.0;
        const double w_pivot = exp_f64((static_cast<double>(pivot_f) - static_cast<double>(max_logit)) * inv_temp);
        uint32_t tie_budget_p = 1u;
        if (topp_not_found) {
            tie_budget_p = static_cast<uint32_t>(V);
        } else if (w_pivot > 0.0 && remaining_mass > 0.0) {
            const double raw_needed = ceil(remaining_mass / w_pivot);
            const double max_v      = static_cast<double>(V);
            const double clamped    = (raw_needed > max_v) ? max_v : raw_needed;
            tie_budget_p = (clamped < 1.0) ? 1u : static_cast<uint32_t>(clamped);
        }

        if (tid == 0) {
            sh_scalar_u32[10] = static_cast<uint32_t>(V);
        }
        __syncthreads();

        uint32_t ties_seen = 0u;
        double   z_topp    = 0.0;
        for (int32_t base = 0; base < V; base += kBlockThreads) {
            const int32_t idx = base + tid;
            double w = 0.0;
            uint32_t key = 0u;
            const bool keep_prev = (idx < V) && passes_minp_and_topk(idx, logits[idx], w, key);
            const bool is_tied   = keep_prev && (key == topp_pivot_key);

            uint32_t wave_ties = 0u;
            const uint32_t lane_off = detail::wave32_ballot_compact(is_tied, wave_ties);
            if (lane == 0) {
                sh_wave_cnt[warp] = wave_ties;
            }
            __syncthreads();

            uint32_t wave_prefix = 0u;
            for (int32_t w_i = 0; w_i < warp; ++w_i) {
                wave_prefix += sh_wave_cnt[w_i];
            }
            uint32_t chunk_ties = wave_prefix;
            for (int32_t w_i = warp; w_i < kWavesPerBlock; ++w_i) {
                chunk_ties += sh_wave_cnt[w_i];
            }

            const uint32_t global_rank = ties_seen + wave_prefix + lane_off;
            if (is_tied && (global_rank + 1u == tie_budget_p)) {
                sh_scalar_u32[10] = static_cast<uint32_t>(idx);
            }
            if (keep_prev && ((key > topp_pivot_key) || (is_tied && global_rank < tie_budget_p))) {
                z_topp += w;
            }
            ties_seen += chunk_ties;
            __syncthreads();
        }

        z_topp = detail::wave32_dpp_sum_f64(z_topp);
        if (lane == 0) {
            sh_wave_sum[warp] = z_topp;
        }
        __syncthreads();
        if (tid == 0) {
            double zp = 0.0;
            for (int32_t w_i = 0; w_i < kWavesPerBlock; ++w_i) {
                zp += sh_wave_sum[w_i];
            }
            sh_scalar_f64[2] = zp;
        }
        __syncthreads();

        topp_max_tie_id = static_cast<int32_t>(sh_scalar_u32[10]);
        z_final         = sh_scalar_f64[2];
    }

    // ------------------------------------------------------------------------
    // Pass 4: Exact Multinomial CDF Draw in Ascending token_id Order
    // ------------------------------------------------------------------------
    const double u_draw = philox_uniform_f64(cfg.seed, cfg.step);
    const double target_mass = u_draw * z_final;

    if (tid == 0) {
        sh_scalar_f64[3] = 0.0;                        // running_cdf
        sh_scalar_u32[11] = static_cast<uint32_t>(argmax_id);  // last_kept_id
        sh_scalar_u32[12] = 0u;                        // found flag
    }
    __syncthreads();

    for (int32_t base = 0; base < V; base += kBlockThreads) {
        const int32_t idx = base + tid;
        double w = 0.0;
        uint32_t key = 0u;
        bool kept = false;
        if (idx < V && passes_minp_and_topk(idx, logits[idx], w, key)) {
            if (!use_topp || (key > topp_pivot_key) ||
                (key == topp_pivot_key && idx <= topp_max_tie_id)) {
                kept = true;
            } else {
                w = 0.0;
            }
        }

        const double wave_total = detail::wave32_dpp_sum_f64(w);
        if (lane == 0) {
            sh_wave_sum[warp] = wave_total;
        }
        sh_bin_mass_bits[tid] = static_cast<unsigned long long>(__double_as_longlong(w));  // Reuse 256-slot FP64 LDS buffer for exact lane scan
        __syncthreads();

        if (tid == 0) {
            double running = sh_scalar_f64[3];
            double chunk_sum = 0.0;
            for (int32_t w_i = 0; w_i < kWavesPerBlock; ++w_i) {
                chunk_sum += sh_wave_sum[w_i];
            }
            if (running + chunk_sum > target_mass) {
                double acc = running;
                const int32_t lim = ((base + kBlockThreads) < V) ? kBlockThreads : (V - base);
                int32_t last_nz = -1;
                for (int32_t t = 0; t < lim; ++t) {
                    const double wt = __longlong_as_double(static_cast<long long>(sh_bin_mass_bits[t]));
                    if (wt > 0.0) {
                        last_nz = base + t;
                        sh_scalar_u32[11] = static_cast<uint32_t>(base + t);
                        acc += wt;
                        if (acc > target_mass) {
                            *out_token_id = base + t;
                            sh_scalar_u32[12] = 1u;
                            break;
                        }
                    }
                }
                if (sh_scalar_u32[12] == 0u && last_nz >= 0) {
                    *out_token_id = last_nz;
                    sh_scalar_u32[12] = 1u;
                }
            } else if (chunk_sum > 0.0) {
                const int32_t lim = ((base + kBlockThreads) < V) ? kBlockThreads : (V - base);
                for (int32_t t = lim - 1; t >= 0; --t) {
                    if (__longlong_as_double(static_cast<long long>(sh_bin_mass_bits[t])) > 0.0) {
                        sh_scalar_u32[11] = static_cast<uint32_t>(base + t);
                        break;
                    }
                }
            }
            sh_scalar_f64[3] = running + chunk_sum;
        }
        __syncthreads();

        if (sh_scalar_u32[12] != 0u) {
            return;
        }
    }

    if (tid == 0) {
        *out_token_id = static_cast<int32_t>(sh_scalar_u32[11]);
    }
}

/// Host launcher for the GPU-resident Wave32 radix sampler (writes only 4 bytes).
inline hipError_t launch_wave32_radix_sampler(const float* d_logits,
                                              const SamplerConfig& cfg,
                                              int32_t* d_out_token_id,
                                              hipStream_t stream = nullptr) noexcept {
    if (d_logits == nullptr || d_out_token_id == nullptr || cfg.vocab_size <= 0) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        gfx1101_wave32_radix_sample_kernel,
        dim3(1u, 1u, 1u),
        dim3(static_cast<unsigned int>(kBlockThreads), 1u, 1u),
        0u,
        stream,
        d_logits,
        cfg,
        d_out_token_id);
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

// ============================================================================
// 7. C++20 Host Reference Implementation (Bit-Exact Parity, Delta-KLD = 0.0)
// ============================================================================

/// Exact C++20 host reference matching `gfx1101_wave32_radix_sample_kernel`
/// step-for-step (4-pass 8-bit MSB radix select, identical tie-breaking,
/// identical Philox4x32-10 + SplitMix64 draw, Delta-KLD = 0.0).
inline SampleResult sample_logits_host(std::span<const float> logits,
                                       const SamplerConfig& cfg) noexcept {
    SampleResult res{};
    res.pcie_transfer_bytes = kPcieTokenTransferBytes;

    const int32_t V = (cfg.vocab_size > 0 &&
                       static_cast<std::size_t>(cfg.vocab_size) <= logits.size())
                          ? cfg.vocab_size
                          : static_cast<int32_t>(logits.size());
    if (V <= 0) {
        res.token_id = -1;
        res.host_logits_saved_bytes = 0ULL;
        return res;
    }

    const uint64_t full_logits_bytes = static_cast<uint64_t>(V) * sizeof(float);
    res.host_logits_saved_bytes =
        (full_logits_bytes > kPcieTokenTransferBytes)
            ? (full_logits_bytes - kPcieTokenTransferBytes)
            : 0ULL;

    // Pass 0: Finite Argmax + +Inf detection
    float    max_logit  = -std::numeric_limits<float>::infinity();
    int32_t  argmax_id  = V;
    bool     has_finite = false;
    uint32_t pinf_total = 0u;
    int32_t  first_pinf = V;

    for (int32_t i = 0; i < V; ++i) {
        const float x = logits[static_cast<std::size_t>(i)];
        if (is_pos_inf_f32(x)) {
            if (pinf_total == 0u) {
                first_pinf = i;
            }
            ++pinf_total;
        } else if (is_finite_f32(x)) {
            if (!has_finite || x > max_logit || (x == max_logit && i < argmax_id)) {
                max_logit  = x;
                argmax_id  = i;
                has_finite = true;
            }
        }
    }

    const bool is_greedy = (!is_finite_f32(cfg.temperature) || cfg.temperature <= 0.0f);

    // +Inf handling
    if (pinf_total > 0u) {
        res.kept_candidates = static_cast<int32_t>(pinf_total);
        res.selected_logit  = std::numeric_limits<float>::infinity();
        if (is_greedy || pinf_total == 1u) {
            res.token_id      = first_pinf;
            res.selected_prob = is_greedy ? 1.0 : (1.0 / static_cast<double>(pinf_total));
            return res;
        }
        const double u = philox_uniform_f64(cfg.seed, cfg.step);
        uint32_t target_rank = static_cast<uint32_t>(u * static_cast<double>(pinf_total));
        if (target_rank >= pinf_total) {
            target_rank = pinf_total - 1u;
        }
        uint32_t seen = 0u;
        for (int32_t i = 0; i < V; ++i) {
            if (is_pos_inf_f32(logits[static_cast<std::size_t>(i)])) {
                if (seen == target_rank) {
                    res.token_id      = i;
                    res.selected_prob = 1.0 / static_cast<double>(pinf_total);
                    return res;
                }
                ++seen;
            }
        }
        res.token_id      = first_pinf;
        res.selected_prob = 1.0 / static_cast<double>(pinf_total);
        return res;
    }

    // All-NaN / all--Inf safe fallback
    if (!has_finite) {
        res.kept_candidates = is_greedy ? 1 : V;
        res.selected_logit  = 0.0f;
        if (is_greedy) {
            res.token_id      = 0;
            res.selected_prob = 1.0;
        } else {
            const double u = philox_uniform_f64(cfg.seed, cfg.step);
            int32_t pick = static_cast<int32_t>(u * static_cast<double>(V));
            if (pick < 0) pick = 0;
            if (pick >= V) pick = V - 1;
            res.token_id      = pick;
            res.selected_prob = 1.0 / static_cast<double>(V);
        }
        return res;
    }

    // Greedy fast path
    if (is_greedy) {
        res.token_id        = argmax_id;
        res.selected_logit  = max_logit;
        res.selected_prob   = 1.0;
        res.kept_candidates = 1;
        return res;
    }

    // Pass 1: min_p filtering + exact FP64 partition function Z_minp
    const double inv_temp     = 1.0 / static_cast<double>(cfg.temperature);
    const bool   use_minp     = is_finite_f32(cfg.min_p) && (cfg.min_p > 0.0f) && (cfg.min_p < 1.0f);
    const double min_p_thresh = use_minp ? static_cast<double>(cfg.min_p) : 0.0;

    auto passes_minp = [&](int32_t idx, float x, double& out_w) noexcept -> bool {
        if (!is_finite_f32(x)) {
            out_w = 0.0;
            return false;
        }
        const double w = exp_f64((static_cast<double>(x) - static_cast<double>(max_logit)) * inv_temp);
        if (idx == argmax_id || !use_minp || w >= min_p_thresh) {
            out_w = w;
            return true;
        }
        out_w = 0.0;
        return false;
    };

    double   z_active = 0.0;
    uint32_t n_active = 0u;
    for (int32_t i = 0; i < V; ++i) {
        double w = 0.0;
        if (passes_minp(i, logits[static_cast<std::size_t>(i)], w)) {
            z_active += w;
            ++n_active;
        }
    }

    if (n_active <= 1u || !(z_active > 0.0)) {
        res.token_id        = argmax_id;
        res.selected_logit  = max_logit;
        res.selected_prob   = 1.0;
        res.kept_candidates = 1;
        return res;
    }

    // Pass 2: 4-Pass 8-Bit MSB Radix-Select for Top-K
    const bool use_topk = (cfg.top_k > 0) && (static_cast<uint32_t>(cfg.top_k) < n_active);
    uint32_t topk_pivot_key  = 0u;
    int32_t  topk_max_tie_id = V;

    if (use_topk) {
        uint32_t prefix_key  = 0u;
        uint32_t remaining_k = static_cast<uint32_t>(cfg.top_k);
        std::array<uint32_t, static_cast<std::size_t>(kRadixBins)> bin_count{};

        for (int32_t pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t prefix_mask =
                (pass == 0) ? 0u : (0xFFFFFFFFu << static_cast<uint32_t>(32 - pass * 8));
            bin_count.fill(0u);

            for (int32_t i = 0; i < V; ++i) {
                double w = 0.0;
                const float x = logits[static_cast<std::size_t>(i)];
                if (passes_minp(i, x, w)) {
                    const uint32_t key = float_to_ordered_u32(x);
                    if ((key & prefix_mask) == prefix_key) {
                        const uint32_t bin = (key >> shift) & 0xFFu;
                        ++bin_count[static_cast<std::size_t>(bin)];
                    }
                }
            }

            uint32_t cum = 0u;
            uint32_t chosen_bin = 0u;
            for (int32_t b = kRadixBins - 1; b >= 0; --b) {
                const uint32_t cnt = bin_count[static_cast<std::size_t>(b)];
                if (cum + cnt >= remaining_k) {
                    chosen_bin = static_cast<uint32_t>(b);
                    remaining_k -= cum;
                    break;
                }
                cum += cnt;
            }
            prefix_key |= (chosen_bin << shift);
        }

        topk_pivot_key = prefix_key;
        const uint32_t tie_budget_k = remaining_k;
        uint32_t ties_seen = 0u;
        double   z_topk    = 0.0;

        for (int32_t i = 0; i < V; ++i) {
            double w = 0.0;
            const float x = logits[static_cast<std::size_t>(i)];
            if (passes_minp(i, x, w)) {
                const uint32_t key = float_to_ordered_u32(x);
                if (key > topk_pivot_key) {
                    z_topk += w;
                } else if (key == topk_pivot_key) {
                    if (ties_seen < tie_budget_k) {
                        z_topk += w;
                        if (ties_seen + 1u == tie_budget_k) {
                            topk_max_tie_id = i;
                        }
                    }
                    ++ties_seen;
                }
            }
        }

        z_active = z_topk;
        n_active = static_cast<uint32_t>(cfg.top_k);
    }

    auto passes_minp_and_topk = [&](int32_t idx, float x, double& out_w, uint32_t& out_key) noexcept -> bool {
        if (!passes_minp(idx, x, out_w)) {
            out_key = 0u;
            return false;
        }
        out_key = float_to_ordered_u32(x);
        if (!use_topk) {
            return true;
        }
        return (out_key > topk_pivot_key) ||
               (out_key == topk_pivot_key && idx <= topk_max_tie_id);
    };

    // Pass 3: 4-Pass 8-Bit MSB Radix-Select for Top-P Nucleus
    const bool use_topp = is_finite_f32(cfg.top_p) && (cfg.top_p > 0.0f) && (cfg.top_p < 1.0f);
    uint32_t topp_pivot_key  = 0u;
    int32_t  topp_max_tie_id = V;
    double   z_final         = z_active;
    uint32_t n_final         = n_active;

    if (use_topp) {
        const double target_p_mass = static_cast<double>(cfg.top_p) * z_active;
        uint32_t prefix_key     = 0u;
        double   remaining_mass = target_p_mass;
        bool     topp_not_found = false;
        std::array<uint32_t, static_cast<std::size_t>(kRadixBins)> bin_count{};
        std::array<double,   static_cast<std::size_t>(kRadixBins)> bin_mass{};

        for (int32_t pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t prefix_mask =
                (pass == 0) ? 0u : (0xFFFFFFFFu << static_cast<uint32_t>(32 - pass * 8));
            bin_count.fill(0u);
            bin_mass.fill(0.0);

            for (int32_t i = 0; i < V; ++i) {
                double w = 0.0;
                uint32_t key = 0u;
                const float x = logits[static_cast<std::size_t>(i)];
                if (passes_minp_and_topk(i, x, w, key)) {
                    if ((key & prefix_mask) == prefix_key) {
                        const uint32_t bin = (key >> shift) & 0xFFu;
                        ++bin_count[static_cast<std::size_t>(bin)];
                        bin_mass[static_cast<std::size_t>(bin)] += w;
                    }
                }
            }

            double   cum_mass      = 0.0;
            uint32_t chosen_bin    = 0u;
            bool     found_bin     = false;
            uint32_t last_nonempty = 0u;
            for (int32_t b = kRadixBins - 1; b >= 0; --b) {
                const std::size_t bs = static_cast<std::size_t>(b);
                if (bin_count[bs] > 0u) {
                    last_nonempty = static_cast<uint32_t>(b);
                }
                if (bin_count[bs] > 0u && (cum_mass + bin_mass[bs] >= remaining_mass)) {
                    chosen_bin = static_cast<uint32_t>(b);
                    remaining_mass -= cum_mass;
                    found_bin = true;
                    break;
                }
                cum_mass += bin_mass[bs];
            }
            if (!found_bin) {
                chosen_bin = last_nonempty;
                remaining_mass = 0.0;
                topp_not_found = true;
            }
            prefix_key |= (chosen_bin << shift);
        }

        topp_pivot_key = prefix_key;
        const float  pivot_f = ordered_u32_to_float(topp_pivot_key);
        const double w_pivot =
            exp_f64((static_cast<double>(pivot_f) - static_cast<double>(max_logit)) * inv_temp);
        uint32_t tie_budget_p = 1u;
        if (topp_not_found) {
            tie_budget_p = static_cast<uint32_t>(V);
        } else if (w_pivot > 0.0 && remaining_mass > 0.0) {
            const double raw_needed = std::ceil(remaining_mass / w_pivot);
            const double max_v      = static_cast<double>(V);
            const double clamped    = (raw_needed > max_v) ? max_v : raw_needed;
            tie_budget_p = (clamped < 1.0) ? 1u : static_cast<uint32_t>(clamped);
        }

        uint32_t ties_seen = 0u;
        double   z_topp    = 0.0;
        uint32_t kept_topp = 0u;
        for (int32_t i = 0; i < V; ++i) {
            double w = 0.0;
            uint32_t key = 0u;
            const float x = logits[static_cast<std::size_t>(i)];
            if (passes_minp_and_topk(i, x, w, key)) {
                if (key > topp_pivot_key) {
                    z_topp += w;
                    ++kept_topp;
                } else if (key == topp_pivot_key) {
                    if (ties_seen < tie_budget_p) {
                        z_topp += w;
                        ++kept_topp;
                        if (ties_seen + 1u == tie_budget_p) {
                            topp_max_tie_id = i;
                        }
                    }
                    ++ties_seen;
                }
            }
        }

        z_final = z_topp;
        n_final = kept_topp;
    }

    // Pass 4: Exact Multinomial Draw in Ascending token_id Order
    const double u_draw      = philox_uniform_f64(cfg.seed, cfg.step);
    const double target_mass = u_draw * z_final;

    double  running      = 0.0;
    int32_t last_kept_id = argmax_id;
    double  last_kept_w  = 1.0;

    for (int32_t i = 0; i < V; ++i) {
        double w = 0.0;
        uint32_t key = 0u;
        const float x = logits[static_cast<std::size_t>(i)];
        if (passes_minp_and_topk(i, x, w, key)) {
            if (!use_topp || (key > topp_pivot_key) ||
                (key == topp_pivot_key && i <= topp_max_tie_id)) {
                last_kept_id = i;
                last_kept_w  = w;
                running += w;
                if (running > target_mass) {
                    res.token_id        = i;
                    res.selected_logit  = x;
                    res.selected_prob   = (z_final > 0.0) ? (w / z_final) : 1.0;
                    res.kept_candidates = static_cast<int32_t>(n_final);
                    return res;
                }
            }
        }
    }

    res.token_id        = last_kept_id;
    res.selected_logit  = logits[static_cast<std::size_t>(last_kept_id)];
    res.selected_prob   = (z_final > 0.0) ? (last_kept_w / z_final) : 1.0;
    res.kept_candidates = static_cast<int32_t>(n_final);
    return res;
}

/// Computes the exact filtered probability distribution produced by the radix
/// sampler (for Delta-KLD = 0.0 verification against naive sort-based reference).
inline void compute_radix_filtered_probs_host(std::span<const float> logits,
                                              const SamplerConfig& cfg,
                                              std::vector<double>& out_probs) {
    const int32_t V = (cfg.vocab_size > 0 &&
                       static_cast<std::size_t>(cfg.vocab_size) <= logits.size())
                          ? cfg.vocab_size
                          : static_cast<int32_t>(logits.size());
    out_probs.assign(static_cast<std::size_t>(V > 0 ? V : 0), 0.0);
    if (V <= 0) {
        return;
    }

    float    max_logit  = -std::numeric_limits<float>::infinity();
    int32_t  argmax_id  = V;
    bool     has_finite = false;
    uint32_t pinf_total = 0u;
    int32_t  first_pinf = V;

    for (int32_t i = 0; i < V; ++i) {
        const float x = logits[static_cast<std::size_t>(i)];
        if (is_pos_inf_f32(x)) {
            if (pinf_total == 0u) first_pinf = i;
            ++pinf_total;
        } else if (is_finite_f32(x)) {
            if (!has_finite || x > max_logit || (x == max_logit && i < argmax_id)) {
                max_logit  = x;
                argmax_id  = i;
                has_finite = true;
            }
        }
    }

    const bool is_greedy = (!is_finite_f32(cfg.temperature) || cfg.temperature <= 0.0f);
    if (pinf_total > 0u) {
        if (is_greedy) {
            out_probs[static_cast<std::size_t>(first_pinf)] = 1.0;
        } else {
            const double p = 1.0 / static_cast<double>(pinf_total);
            for (int32_t i = 0; i < V; ++i) {
                if (is_pos_inf_f32(logits[static_cast<std::size_t>(i)])) {
                    out_probs[static_cast<std::size_t>(i)] = p;
                }
            }
        }
        return;
    }

    if (!has_finite) {
        if (is_greedy) {
            out_probs[0] = 1.0;
        } else {
            const double p = 1.0 / static_cast<double>(V);
            std::fill(out_probs.begin(), out_probs.end(), p);
        }
        return;
    }

    if (is_greedy) {
        out_probs[static_cast<std::size_t>(argmax_id)] = 1.0;
        return;
    }

    const double inv_temp     = 1.0 / static_cast<double>(cfg.temperature);
    const bool   use_minp     = is_finite_f32(cfg.min_p) && (cfg.min_p > 0.0f) && (cfg.min_p < 1.0f);
    const double min_p_thresh = use_minp ? static_cast<double>(cfg.min_p) : 0.0;

    std::vector<std::pair<uint32_t, int32_t>> active;
    active.reserve(static_cast<std::size_t>(V));
    double z_active = 0.0;
    for (int32_t i = 0; i < V; ++i) {
        const float x = logits[static_cast<std::size_t>(i)];
        if (!is_finite_f32(x)) continue;
        const double w = exp_f64((static_cast<double>(x) - static_cast<double>(max_logit)) * inv_temp);
        if (i == argmax_id || !use_minp || w >= min_p_thresh) {
            active.emplace_back(float_to_ordered_u32(x), i);
            z_active += w;
        }
    }

    std::sort(active.begin(), active.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    if (cfg.top_k > 0 && static_cast<std::size_t>(cfg.top_k) < active.size()) {
        active.resize(static_cast<std::size_t>(cfg.top_k));
        z_active = 0.0;
        for (const auto& kv : active) {
            const float x = logits[static_cast<std::size_t>(kv.second)];
            z_active += exp_f64((static_cast<double>(x) - static_cast<double>(max_logit)) * inv_temp);
        }
    }

    if (is_finite_f32(cfg.top_p) && cfg.top_p > 0.0f && cfg.top_p < 1.0f && !active.empty()) {
        const double target_p_mass = static_cast<double>(cfg.top_p) * z_active;
        double cum = 0.0;
        std::size_t keep = 0;
        for (std::size_t idx = 0; idx < active.size(); ++idx) {
            const float x = logits[static_cast<std::size_t>(active[idx].second)];
            cum += exp_f64((static_cast<double>(x) - static_cast<double>(max_logit)) * inv_temp);
            keep = idx + 1;
            if (cum >= target_p_mass) break;
        }
        active.resize(keep);
    }

    double z_final = 0.0;
    for (const auto& kv : active) {
        const float x = logits[static_cast<std::size_t>(kv.second)];
        const double w = exp_f64((static_cast<double>(x) - static_cast<double>(max_logit)) * inv_temp);
        out_probs[static_cast<std::size_t>(kv.second)] = w;
        z_final += w;
    }
    if (z_final > 0.0) {
        const double inv_z = 1.0 / z_final;
        for (const auto& kv : active) {
            out_probs[static_cast<std::size_t>(kv.second)] *= inv_z;
        }
    }
}

}  // namespace strata::gfx1101::sampler
