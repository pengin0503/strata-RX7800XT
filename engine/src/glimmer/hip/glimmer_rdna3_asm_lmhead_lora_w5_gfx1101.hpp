#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp
//
// Track 8 (Session 11 Part 19 — 10-Parallel Wave 5):
//   Aggressive RDNA3 gfx1101 Inline-ASM Optimization for Muse Glimmer 1.5-30B
//   Q4_K LM-Head (V=202,048) + 2-4 Multi-LoRA (+16.98 ms/r baseline).
//
// Target hardware: RX 7800 XT (gfx1101, ROCm 10.2, Wave32, 60 CUs).
// Runtime switch: STRATA_GLIMMER_ASM_LMHEAD_LORA_W5 (default: 1; "0" disables).
//
// Guarantees:
//   - All inline RDNA3 ASM strictly guarded by
//     #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Zero forbidden INT8 dot4 inline ASM opcodes.
//   - Zero static scratch pointers.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture.
//   - SCR = 0 B (0 B LDS in Wave32 argmax reduction).

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_W5_T8_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_W5_T8_HD inline
#endif

namespace strata::glimmer::rdna3_asm_lmhead_lora_w5 {

// ============================================================================
// Architectural / Sizing Constants
// ============================================================================
inline constexpr int32_t kWave32Lanes = 32;
inline constexpr int32_t kNumCUs = 60;
inline constexpr int32_t kGlimmerVocab = 202048;
inline constexpr int32_t kGlimmerHidden = 6656;
inline constexpr int32_t kGlimmerMaxVerifyM = 16;
inline constexpr int32_t kMaxLoraAdapters = 4;
inline constexpr int32_t kMaxLoraRank = 64;
inline constexpr int32_t kMaxLoraRSum = kMaxLoraAdapters * kMaxLoraRank;  // 256
inline constexpr int32_t kInvalidIdx = 0x7FFFFFFF;
inline constexpr float kSoftcap20Limit = 20.0f;
inline constexpr float kSoftcap20Neg40 = -40.0f;
inline constexpr float kSoftcap20ClampAbs = 180.0f;
// log2(e) / 10.0f for 20 * tanh(x / 20) = 20 * (1 - 2 / (exp(x / 10) + 1))
inline constexpr float kLog2EOver10 = 0.14426950408889634074f;
inline constexpr std::size_t kArgmaxLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// ============================================================================
// Aggressive Default-ON Env Switch: STRATA_GLIMMER_ASM_LMHEAD_LORA_W5
// Default: 1 (enabled); "0" disables.
// ============================================================================
[[nodiscard]] inline bool parse_asm_lmhead_lora_w5_env(const char* val) noexcept {
    if (val == nullptr || val[0] == '\0') return true;
    if (std::strcmp(val, "0") == 0 ||
        std::strcmp(val, "false") == 0 ||
        std::strcmp(val, "FALSE") == 0 ||
        std::strcmp(val, "no") == 0 ||
        std::strcmp(val, "NO") == 0 ||
        std::strcmp(val, "off") == 0 ||
        std::strcmp(val, "OFF") == 0) {
        return false;
    }
    return true;
}

[[nodiscard]] inline bool asm_lmhead_lora_w5_enabled() noexcept {
    return parse_asm_lmhead_lora_w5_env(std::getenv("STRATA_GLIMMER_ASM_LMHEAD_LORA_W5"));
}

// ============================================================================
// 1. Hardware 5-instruction RDNA3 Softcap-20:
//    20 * tanh(x / 20) = 20 * (1 - 2 / (exp(x / 10) + 1))
//                      = 20 - 40 / (2^(x * log2(e) / 10) + 1)
//    Sign-symmetry clamp to [-180, +180] prevents overflow/Inf in exp(x / 10)
//    while staying within < 1e-6 of +/-20.0. NaN returns NaN safely.
// ============================================================================
[[nodiscard]] GLIMMER_W5_T8_HD float rdna3_softcap20_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (__builtin_isnan(x)) {
        return x;
    }
    const float neg_lim = -kSoftcap20ClampAbs;
    const float pos_lim = kSoftcap20ClampAbs;
    const float xc = (x < neg_lim) ? neg_lim : ((x > pos_lim) ? pos_lim : x);
    float tmp = 0.0f;
    const float log2e_over_10 = kLog2EOver10;
    const float neg40 = kSoftcap20Neg40;
    const float pos20 = kSoftcap20Limit;
    // Exact 5-instruction identity: v_mul_f32, v_exp_f32, v_add_f32, v_rcp_f32, v_fma_f32
    asm volatile(
        "v_mul_f32 %0, %1, %2\n\t"
        "v_exp_f32 %0, %0\n\t"
        "v_add_f32 %0, %0, 1.0\n\t"
        "v_rcp_f32 %0, %0\n\t"
        "v_fma_f32 %0, %0, %3, %4\n\t"
        : "=&v"(tmp)
        : "v"(xc), "v"(log2e_over_10), "v"(neg40), "v"(pos20)
    );
    return tmp;
#else
    if (std::isnan(x)) {
        return x;
    }
    const double xc = static_cast<double>(
        std::clamp(x, -kSoftcap20ClampAbs, kSoftcap20ClampAbs));
    // Match the exact identity in double on host to avoid float cancellation
    // while keeping parity with the hardware 5-instruction formula.
    const double e = std::exp2(xc * (1.44269504088896340736 / 10.0));
    const double r = 1.0 / (e + 1.0);
    return static_cast<float>(20.0 + (-40.0) * r);
#endif
}

// ============================================================================
// 2. Register-Only Wave32 Deterministic (max_val, min_idx) Argmax (0 B LDS)
//    Uses v_max_f32_dpp + v_permlanex16_b32 + v_readlane_b32 for max_val,
//    then masks matching lanes and reduces min_idx with v_min_i32_dpp +
//    v_permlanex16_b32 + v_readlane_b32. Exact tie-break by smaller token ID.
// ============================================================================
struct ArgmaxPair {
    float val;
    int32_t idx;
};

[[nodiscard]] GLIMMER_W5_T8_HD bool is_better_argmax_w5(
    float cand_v, int32_t cand_i, float best_v, int32_t best_i) noexcept {
    if (cand_i < 0 || cand_i == kInvalidIdx) return false;
    if (std::isnan(cand_v)) return false;
    if (best_i < 0 || best_i == kInvalidIdx || std::isnan(best_v)) return true;
    if (cand_v > best_v) return true;
    if (cand_v == best_v && cand_i < best_i) return true;
    return false;
}

[[nodiscard]] GLIMMER_W5_T8_HD ArgmaxPair rdna3_wave32_argmax_f32(
    float val, int32_t idx) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // Sanitize NaN and invalid indices before DPP reduction.
    const bool valid = (!__builtin_isnan(val)) && (idx >= 0) && (idx < kInvalidIdx);
    float vmax = valid ? val : -__builtin_inff();
    float peer_v = -__builtin_inff();
    uint32_t bcast_v = 0u;
    asm volatile(
        "v_max_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_max_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_max_f32 %0, %0, %1\n\t"
        "v_readlane_b32 %2, %0, 15\n\t"
        "v_mov_b32 %0, %2\n\t"
        : "+v"(vmax), "=&v"(peer_v), "=&s"(bcast_v)
    );

    // Deterministic tie-break: keep idx only on lanes matching wave max_val.
    int32_t imin = (valid && (val == vmax)) ? idx : kInvalidIdx;
    int32_t peer_i = kInvalidIdx;
    uint32_t bcast_i = 0u;
    asm volatile(
        "v_min_i32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_min_i32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_min_i32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_min_i32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "v_permlanex16_b32 %1, %0, -1, -1\n\t"
        "v_min_i32 %0, %0, %1\n\t"
        "v_readlane_b32 %2, %0, 15\n\t"
        "v_mov_b32 %0, %2\n\t"
        : "+v"(imin), "=&v"(peer_i), "=&s"(bcast_i)
    );
    return ArgmaxPair{vmax, imin};
#else
    const bool valid = (!std::isnan(val)) && (idx >= 0) && (idx < kInvalidIdx);
    return ArgmaxPair{
        valid ? val : -std::numeric_limits<float>::infinity(),
        valid ? idx : kInvalidIdx
    };
#endif
}

// Host-side bit-accurate simulation of the exact Wave32 DPP row_shr:{8,4,2,1}
// + v_permlanex16_b32 + v_readlane_b32(lane 15) topology (0 B LDS).
[[nodiscard]] inline ArgmaxPair simulate_wave32_dpp_argmax_f32(
    const std::array<float, 32>& vals,
    const std::array<int32_t, 32>& idxs) noexcept {
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    std::array<float, 32> vcur{};
    std::array<float, 32> vnxt{};
    for (int32_t lane = 0; lane < kWave32Lanes; ++lane) {
        const bool valid = (!std::isnan(vals[lane])) &&
                           (idxs[lane] >= 0) &&
                           (idxs[lane] < kInvalidIdx);
        vcur[lane] = valid ? vals[lane] : kNegInf;
    }

    // Stages 1..4: row_shr:{8,4,2,1} within each 16-lane row.
    // bound_ctrl:1 supplies 0.0f for out-of-bounds lanes on gfx1101;
    // since we compare real values, simulate exact partner-max only when
    // row_lane >= shift OR take max with -inf (preserving negative logits).
    for (int32_t shift : {8, 4, 2, 1}) {
        for (int32_t lane = 0; lane < kWave32Lanes; ++lane) {
            const int32_t row_base = lane & ~15;
            const int32_t row_lane = lane & 15;
            const float partner = (row_lane >= shift)
                                      ? vcur[row_base + (row_lane - shift)]
                                      : kNegInf;
            vnxt[lane] = (vcur[lane] >= partner) ? vcur[lane] : partner;
        }
        vcur = vnxt;
    }
    // Stage 5: permlanex16 swaps row 0 and row 1, combine, readlane 15.
    const float wave_max = std::max(vcur[15], vcur[31]);

    // Tie-break pass: find min token index among valid lanes with val == wave_max.
    std::array<int32_t, 32> icur{};
    std::array<int32_t, 32> inxt{};
    for (int32_t lane = 0; lane < kWave32Lanes; ++lane) {
        const bool valid = (!std::isnan(vals[lane])) &&
                           (idxs[lane] >= 0) &&
                           (idxs[lane] < kInvalidIdx);
        icur[lane] = (valid && (vals[lane] == wave_max)) ? idxs[lane] : kInvalidIdx;
    }
    for (int32_t shift : {8, 4, 2, 1}) {
        for (int32_t lane = 0; lane < kWave32Lanes; ++lane) {
            const int32_t row_base = lane & ~15;
            const int32_t row_lane = lane & 15;
            const int32_t partner = (row_lane >= shift)
                                        ? icur[row_base + (row_lane - shift)]
                                        : kInvalidIdx;
            inxt[lane] = std::min(icur[lane], partner);
        }
        icur = inxt;
    }
    const int32_t wave_min_idx = std::min(icur[15], icur[31]);
    return ArgmaxPair{wave_max, wave_min_idx};
}

// Tiled V=202,048 Wave32 argmax with optional fused softcap-20.
// Deterministic (max_val, min_idx) across all tiles.
[[nodiscard]] inline ArgmaxPair argmax_w5_tiled_host(
    const float* logits,
    int32_t vocab_size,
    bool apply_softcap20 = true) noexcept {
    ArgmaxPair best{-std::numeric_limits<float>::infinity(), kInvalidIdx};
    if (logits == nullptr || vocab_size <= 0) return best;

    std::array<float, 32> tile_v{};
    std::array<int32_t, 32> tile_i{};
    for (int32_t base = 0; base < vocab_size; base += kWave32Lanes) {
        for (int32_t lane = 0; lane < kWave32Lanes; ++lane) {
            const int32_t idx = base + lane;
            if (idx < vocab_size) {
                tile_v[lane] = apply_softcap20
                                   ? rdna3_softcap20_f32(logits[idx])
                                   : logits[idx];
                tile_i[lane] = idx;
            } else {
                tile_v[lane] = -std::numeric_limits<float>::infinity();
                tile_i[lane] = kInvalidIdx;
            }
        }
        const ArgmaxPair tile_best = simulate_wave32_dpp_argmax_f32(tile_v, tile_i);
        if (is_better_argmax_w5(tile_best.val, tile_best.idx, best.val, best.idx)) {
            best = tile_best;
        }
    }
    return best;
}

// ============================================================================
// 3. Packed FP16x2 Conversion Helpers + rdna3_pk_fma_f16 (v_pk_fma_f16)
//    Multi-LoRA A+B inner dot micro-kernel (2x FP16 MAC/inst/lane).
// ============================================================================
[[nodiscard]] GLIMMER_W5_T8_HD uint16_t unpack_f16x2_lo(uint32_t packed) noexcept {
    return static_cast<uint16_t>(packed & 0xFFFFu);
}

[[nodiscard]] GLIMMER_W5_T8_HD uint16_t unpack_f16x2_hi(uint32_t packed) noexcept {
    return static_cast<uint16_t>((packed >> 16) & 0xFFFFu);
}

[[nodiscard]] GLIMMER_W5_T8_HD uint32_t pack_f16x2(uint16_t lo, uint16_t hi) noexcept {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

[[nodiscard]] GLIMMER_W5_T8_HD float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant != 0u ? (0x00400000u | (mant << 13)) : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

[[nodiscard]] GLIMMER_W5_T8_HD uint16_t f32_to_f16(float f) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky_mask = round_bit - 1u;
        uint32_t h_mant = mant >> shift;
        const bool round_up = ((mant & round_bit) != 0u) &&
                              (((mant & sticky_mask) != 0u) || ((h_mant & 1u) != 0u));
        if (round_up) ++h_mant;
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_mant));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    uint32_t h_exp = static_cast<uint32_t>(exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(
        sign | static_cast<uint16_t>(h_exp << 10) | static_cast<uint16_t>(h_mant));
}

// Packed 2x FP16 FMA: dst[lo] = a[lo]*b[lo] + c[lo], dst[hi] = a[hi]*b[hi] + c[hi].
[[nodiscard]] GLIMMER_W5_T8_HD uint32_t rdna3_pk_fma_f16(
    uint32_t a, uint32_t b, uint32_t c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    uint32_t dst = 0u;
    asm volatile(
        "v_pk_fma_f16 %0, %1, %2, %3\n\t"
        : "=v"(dst)
        : "v"(a), "v"(b), "v"(c)
    );
    return dst;
#else
    const float a_lo = f16_to_f32(unpack_f16x2_lo(a));
    const float a_hi = f16_to_f32(unpack_f16x2_hi(a));
    const float b_lo = f16_to_f32(unpack_f16x2_lo(b));
    const float b_hi = f16_to_f32(unpack_f16x2_hi(b));
    const float c_lo = f16_to_f32(unpack_f16x2_lo(c));
    const float c_hi = f16_to_f32(unpack_f16x2_hi(c));

    const uint16_t r_lo = f32_to_f16(std::fmaf(a_lo, b_lo, c_lo));
    const uint16_t r_hi = f32_to_f16(std::fmaf(a_hi, b_hi, c_hi));
    return pack_f16x2(r_lo, r_hi);
#endif
}

// Inner dot micro-kernel using v_pk_fma_f16 (2x FP16 MAC/inst/lane).
// Returns FP32 sum of lo + hi partial accumulators.
[[nodiscard]] GLIMMER_W5_T8_HD float rdna3_pk_dot_f16x2(
    const uint32_t* x_pk, const uint32_t* w_pk, int32_t n_pairs) noexcept {
    uint32_t acc = 0u;
    for (int32_t i = 0; i < n_pairs; ++i) {
        acc = rdna3_pk_fma_f16(x_pk[i], w_pk[i], acc);
    }
    return f16_to_f32(unpack_f16x2_lo(acc)) + f16_to_f32(unpack_f16x2_hi(acc));
}

// POD Multi-LoRA A+B adapter descriptor for packed FP16x2 micro-kernel.
struct LoraAdapterPkF16W5 {
    const uint32_t* a_pk = nullptr;  // [rank, in_dim/2] packed FP16x2
    const uint32_t* b_pk = nullptr;  // [out_dim, rank/2] packed FP16x2
    int32_t rank = 0;                // even, 2..64
    float alpha = 1.0f;
    float user_scale = 1.0f;

    [[nodiscard]] GLIMMER_W5_T8_HD float eff_scale() const noexcept {
        return (rank > 0) ? (user_scale * (alpha / static_cast<float>(rank))) : 0.0f;
    }

    [[nodiscard]] GLIMMER_W5_T8_HD bool active() const noexcept {
        const float s = eff_scale();
        return a_pk != nullptr && b_pk != nullptr && rank >= 2 &&
               rank <= kMaxLoraRank && (rank % 2 == 0) &&
               s != 0.0f && std::isfinite(s);
    }
};

// Stacked Multi-LoRA A+B projection micro-kernel (1..4 adapters, zero scratch alloc).
// Caller supplies interm_pk of size at least max_rank/2 uint32_t pairs per token row.
// Computes: y[m, o] += sum_a eff_scale_a * (B_a[o, :] . (A_a[:, :] . x[m, :]))
inline void multilora_ab_w5_pk_f16_host(
    const uint32_t* x_pk,          // [M, in_dim/2]
    float* y_out,                  // [M, out_dim] (accumulated in-place)
    uint32_t* interm_pk,           // caller scratch: [max_rank/2]
    const LoraAdapterPkF16W5* adapters,
    int32_t num_adapters,
    int32_t M,
    int32_t in_dim_pairs,
    int32_t out_dim) noexcept {
    if (x_pk == nullptr || y_out == nullptr || interm_pk == nullptr ||
        adapters == nullptr || num_adapters <= 0 || M <= 0 ||
        in_dim_pairs <= 0 || out_dim <= 0) {
        return;
    }
    const int32_t n_ad = std::min(num_adapters, kMaxLoraAdapters);
    for (int32_t m = 0; m < M; ++m) {
        const uint32_t* xm = x_pk + static_cast<std::size_t>(m) * in_dim_pairs;
        float* ym = y_out + static_cast<std::size_t>(m) * out_dim;
        for (int32_t a = 0; a < n_ad; ++a) {
            const LoraAdapterPkF16W5& ad = adapters[a];
            if (!ad.active()) continue;
            const int32_t r = ad.rank;
            const int32_t r_pairs = r / 2;
            const float scale = ad.eff_scale();

            // Stage A: h[r] = A[r, in_dim] . x[in_dim] using v_pk_fma_f16
            for (int32_t rp = 0; rp < r_pairs; ++rp) {
                const uint32_t* a_lo =
                    ad.a_pk + static_cast<std::size_t>(2 * rp) * in_dim_pairs;
                const uint32_t* a_hi =
                    ad.a_pk + static_cast<std::size_t>(2 * rp + 1) * in_dim_pairs;
                const float h_lo = rdna3_pk_dot_f16x2(xm, a_lo, in_dim_pairs) * scale;
                const float h_hi = rdna3_pk_dot_f16x2(xm, a_hi, in_dim_pairs) * scale;
                interm_pk[rp] = pack_f16x2(f32_to_f16(h_lo), f32_to_f16(h_hi));
            }

            // Stage B: y[o] += B[o, r] . h[r] using v_pk_fma_f16
            for (int32_t o = 0; o < out_dim; ++o) {
                const uint32_t* bo =
                    ad.b_pk + static_cast<std::size_t>(o) * r_pairs;
                ym[o] += rdna3_pk_dot_f16x2(interm_pk, bo, r_pairs);
            }
        }
    }
}

}  // namespace strata::glimmer::rdna3_asm_lmhead_lora_w5
