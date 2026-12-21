// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w10_lazy_exp_base_attn_gfx1101.hpp
//
// Track 2 (Wave 10 / Session 11 Part 24):
// Port from woct0rdho/feather-attn commit 1b6f016b:
//   Lazy Exponential Base Online Softmax for RDNA3 FlashAttention.
//
// Defers `O *= exp2(m_base - m_new); l *= exp2(m_base - m_new); m_base = m_new`
// whenever `m_tile <= m_base + tau` (default tau = 1.0f in log2 units),
// eliminating redundant online-softmax rescaling FLOPs and `v_exp_f32` calls
// on flat/tail tiles across long 32K-256K contexts with exact FP32 parity.
//
// Design:
//   - Default-ON env switch: STRATA_W10_LAZY_EXP_BASE_ATTN (default 1, "0" disables).
//   - Zero extra LDS (0 B) and zero scratch (SCR = 0 B).
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     using `v_exp_f32` and `v_dual_fmac_f32` (VOPD), with exact C++20 host fallback.
//   - Strictly avoids legacy dot4 opcodes, sign mask tables, and static scratch buffers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W10_LEB_HD __host__ __device__ __forceinline__
#define STRATA_W10_LEB_D  __device__ __forceinline__
#else
#define STRATA_W10_LEB_HD inline
#define STRATA_W10_LEB_D  inline
#endif

namespace strata::kernels::w10_lazy_exp_base_attn {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kExtraLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;

// Log2-base conversion constant: exp(x) == exp2(x * kLog2e)
inline constexpr float kLog2e = 1.44269504088896340736f;

// Default lazy rescaling threshold in log2 units (feather-attn 1b6f016b).
// When m_tile <= m_base + tau, weights stay bounded by exp2(tau) <= 2.0f.
inline constexpr float kDefaultLazyTau = 1.0f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W10_LAZY_EXP_BASE_ATTN
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to eager online softmax per tile).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_W10_LAZY_EXP_BASE_ATTN");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// Device-Guarded RDNA3 Primitives (`v_exp_f32` / `v_dual_fmac_f32` on gfx1101)
// ============================================================================
STRATA_W10_LEB_HD float rdna3_exp2_f32(float x) noexcept {
    float out = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile("v_exp_f32 %0, %1" : "=v"(out) : "v"(x));
#else
    out = std::exp2f(x);
#endif
    return out;
}

STRATA_W10_LEB_HD void rdna3_dual_fmac_f32(float& acc0, float a0, float b0,
                                           float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile(
        "v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
        : "+v"(acc0), "+v"(acc1)
        : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fmaf(a0, b0, acc0);
    acc1 = std::fmaf(a1, b1, acc1);
#endif
}

// ============================================================================
// LazyExpBaseSoftmaxState<D>
//
// Maintains online softmax running state in base-2 log space:
//   - m_base: current exponential base (max logit minus up to `tau` slack)
//   - l_acc:  running denominator sum_j exp2(s_j - m_base)
//   - o_acc:  running numerator   sum_j exp2(s_j - m_base) * v_j[0..D-1]
//   - tau:    lazy rescaling threshold in log2 units (default kDefaultLazyTau)
//
// Stats tracking:
//   - tile_count:           total valid (non-masked) tiles processed
//   - rescale_count:        times lazy state rescaled O and l
//   - eager_rescale_count:  times eager softmax (m_tile > m_base) would rescale
// ============================================================================
template <int D>
struct LazyExpBaseSoftmaxState {
    static_assert(D > 0, "Head dimension D must be positive");

    float m_base = -std::numeric_limits<float>::infinity();
    float m_running_max = -std::numeric_limits<float>::infinity();
    float l_acc = 0.0f;
    float tau = kDefaultLazyTau;
    float o_acc[D]{};

    uint64_t tile_count = 0u;
    uint64_t rescale_count = 0u;
    uint64_t eager_rescale_count = 0u;
    bool initialized = false;

    STRATA_W10_LEB_HD void reset(float new_tau = kDefaultLazyTau) noexcept {
        m_base = -std::numeric_limits<float>::infinity();
        m_running_max = -std::numeric_limits<float>::infinity();
        l_acc = 0.0f;
        tau = (new_tau >= 0.0f) ? new_tau : 0.0f;
        for (int d = 0; d < D; ++d) {
            o_acc[d] = 0.0f;
        }
        tile_count = 0u;
        rescale_count = 0u;
        eager_rescale_count = 0u;
        initialized = false;
    }

    // Update running exponential base for a tile whose maximum log2-scaled logit is m_tile.
    // Returns true if O/l rescaling was performed, false if skipped.
    // Note: expects logits already in base-2 log space (multiply natural logits by kLog2e).
    STRATA_W10_LEB_HD bool begin_tile(float m_tile, bool lazy_enabled) noexcept {
        if (!std::isfinite(m_tile) && m_tile < 0.0f) {
            // Fully masked tile (-inf): skip without changing base or counters.
            return false;
        }

        ++tile_count;

        if (!initialized) {
            m_base = m_tile;
            m_running_max = m_tile;
            initialized = true;
            return false;
        }

        const bool would_eager_rescale = (m_tile > m_running_max);
        if (would_eager_rescale) {
            ++eager_rescale_count;
            m_running_max = m_tile;
        }

        const float effective_tau = lazy_enabled ? tau : 0.0f;
        if (m_tile > m_base + effective_tau) {
            const float alpha = rdna3_exp2_f32(m_base - m_tile);
            l_acc *= alpha;
            for (int d = 0; d < D; ++d) {
                o_acc[d] *= alpha;
            }
            m_base = m_tile;
            ++rescale_count;
            return true;
        }
        return false;
    }

    // Accumulate a single tile of log2-scaled logits `scores_log2[tile_n]`
    // and values `values[tile_n * D]` (row-major [tile_n, D]).
    STRATA_W10_LEB_HD bool update_tile(const float* scores_log2,
                                       const float* values,
                                       int tile_n,
                                       bool lazy_enabled) noexcept {
        if (tile_n <= 0 || scores_log2 == nullptr || values == nullptr) {
            return false;
        }

        float m_tile = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < tile_n; ++j) {
            const float s = scores_log2[j];
            if (s > m_tile) {
                m_tile = s;
            }
        }

        if (!std::isfinite(m_tile) && m_tile < 0.0f) {
            return false;
        }

        const bool rescaled = begin_tile(m_tile, lazy_enabled);
        const float base = m_base;

        for (int j = 0; j < tile_n; ++j) {
            const float p = rdna3_exp2_f32(scores_log2[j] - base);
            l_acc += p;
            const float* v_row = values + static_cast<std::size_t>(j) * D;
            int d = 0;
            for (; d + 1 < D; d += 2) {
                rdna3_dual_fmac_f32(o_acc[d], p, v_row[d],
                                    o_acc[d + 1], p, v_row[d + 1]);
            }
            if (d < D) {
                o_acc[d] = std::fmaf(p, v_row[d], o_acc[d]);
            }
        }
        return rescaled;
    }

    // Overload honoring the runtime kill-switch STRATA_W10_LAZY_EXP_BASE_ATTN.
    inline bool update_tile(const float* scores_log2,
                            const float* values,
                            int tile_n) noexcept {
        return update_tile(scores_log2, values, tile_n, env_enabled());
    }

    // Finalize normalized output vector out[0..D-1].
    STRATA_W10_LEB_HD void finalize(float* out) const noexcept {
        if (out == nullptr) return;
        if (!initialized || l_acc == 0.0f || !std::isfinite(l_acc)) {
            for (int d = 0; d < D; ++d) {
                out[d] = 0.0f;
            }
            return;
        }
        const float inv_l = 1.0f / l_acc;
        for (int d = 0; d < D; ++d) {
            out[d] = o_acc[d] * inv_l;
        }
    }

    // Fraction of processed tiles where O/l rescaling was skipped:
    //   1.0 - (rescale_count / tile_count)
    STRATA_W10_LEB_HD double rescale_skip_ratio() const noexcept {
        if (tile_count == 0u) return 0.0;
        return 1.0 - (static_cast<double>(rescale_count) /
                      static_cast<double>(tile_count));
    }

    // Fraction of eager rescales avoided by the lazy threshold:
    //   1.0 - (rescale_count / eager_rescale_count)
    STRATA_W10_LEB_HD double eager_rescales_avoided_ratio() const noexcept {
        if (eager_rescale_count == 0u) return 1.0;
        return 1.0 - (static_cast<double>(rescale_count) /
                      static_cast<double>(eager_rescale_count));
    }
};

}  // namespace strata::kernels::w10_lazy_exp_base_attn
