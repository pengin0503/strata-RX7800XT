// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w8_strided_gate_conv512_gfx1101.hpp
//
// Track 7 (Wave 8 / Session 11 Part 22 — Port from serrynaimo/RDNA-FAST
// commits 8c59bad1, 79b7e882, f36019e2):
//   Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Components:
//   (a) swift_strided_attn_gate_w8:
//       Applies sigmoid/SiLU output gate directly onto a non-contiguous
//       strided attention view (row_stride, head_stride) using RDNA3
//       `v_exp_f32` / `v_rcp_f32` + `v_dual_fmac_f32` VOPD dual-issue,
//       eliminating the intermediate contiguous copy (0 B cont HBM traffic).
//   (b) swift_small_im2col_conv512_w8:
//       For small-channel convolutions where `ic_kh_kw < 512` (e.g., PLE conv
//       `IC*KH*KW = 4`, or `K=3, IC=80 => 240`), packs 512 consecutive output
//       values per workgroup with stepped row/col indices (zero per-element
//       `/` or `%`), reducing workgroup launch count by up to 128x vs the
//       4-output baseline (512x vs 1-output/WG).
//   (c) RDNA3NormLaunchBoundsContract:
//       `__launch_bounds__(256, 2)` / `__launch_bounds__(512, 1)` wrappers
//       and compile-time occupancy validator (`SCR = 0 B`, `VGPR <= 64`).
//
// Env switch:
//   - `STRATA_SWIFT_W8_STRIDED_GATE_CONV512`: default ON (`1`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "rdna3_gfx1101_common.hpp"
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W8_HD __host__ __device__ __forceinline__
#define STRATA_W8_D  __device__ __forceinline__
#define STRATA_W8_LB_256_2 __launch_bounds__(256, 2)
#define STRATA_W8_LB_512_1 __launch_bounds__(512, 1)
#else
#define STRATA_W8_HD inline
#define STRATA_W8_D  inline
#define STRATA_W8_LB_256_2
#define STRATA_W8_LB_512_1
#endif

namespace strata::kernels::swift_w8_strided_gate_conv512 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr int kMaxVgpr = 64;
inline constexpr std::size_t kLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr int kConv512PackSize = 512;
inline constexpr int kConvBaselinePack4 = 4;
inline constexpr float kLog2e = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_W8_STRIDED_GATE_CONV512
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", true);
}

// ============================================================================
// Part (c): RDNA3 __launch_bounds__ Norm Contract & Occupancy Validator
// ============================================================================
struct RDNA3NormLaunchBoundsContract {
    static constexpr int kWave = kWaveSize;
    static constexpr int kVgprCap = kMaxVgpr;
    static constexpr std::size_t kRequiredScratchBytes = 0u;
    static constexpr int kThreads256 = 256;
    static constexpr int kMinBlocks256 = 2;
    static constexpr int kThreads512 = 512;
    static constexpr int kMinBlocks512 = 1;
    static constexpr int kTargetWavesPerCu = 16;

    static constexpr bool is_supported_shape(int threads_per_block, int min_blocks_per_cu) noexcept {
        return (threads_per_block == kThreads256 && min_blocks_per_cu >= kMinBlocks256) ||
               (threads_per_block == kThreads512 && min_blocks_per_cu >= kMinBlocks512);
    }

    static constexpr bool is_valid(
        int threads_per_block,
        int min_blocks_per_cu,
        int vgpr_per_thread,
        std::size_t scratch_bytes) noexcept {
        return is_supported_shape(threads_per_block, min_blocks_per_cu) &&
               (vgpr_per_thread > 0 && vgpr_per_thread <= kVgprCap) &&
               (scratch_bytes == kRequiredScratchBytes);
    }

    static constexpr int active_waves_per_cu(int threads_per_block, int min_blocks_per_cu) noexcept {
        return (threads_per_block / kWave) * min_blocks_per_cu;
    }

    template <int ThreadsPerBlock, int MinBlocksPerCU, int VgprPerThread, std::size_t ScratchBytes>
    struct Validator {
        static_assert(ScratchBytes == kRequiredScratchBytes,
                      "RDNA3NormLaunchBoundsContract requires SCR == 0 B");
        static_assert(VgprPerThread > 0 && VgprPerThread <= kVgprCap,
                      "RDNA3NormLaunchBoundsContract requires VGPR <= 64");
        static_assert(is_supported_shape(ThreadsPerBlock, MinBlocksPerCU),
                      "RDNA3NormLaunchBoundsContract requires (256, 2) or (512, 1)");
        static constexpr int kThreads = ThreadsPerBlock;
        static constexpr int kMinBlocks = MinBlocksPerCU;
        static constexpr int kVgpr = VgprPerThread;
        static constexpr std::size_t kScratch = ScratchBytes;
        static constexpr int kActiveWavesPerCu = active_waves_per_cu(ThreadsPerBlock, MinBlocksPerCU);
        static constexpr bool kOk = is_valid(ThreadsPerBlock, MinBlocksPerCU, VgprPerThread, ScratchBytes);
    };
};

// Pre-validated contract aliases for the two canonical norm launch shapes.
using Contract256x2 = RDNA3NormLaunchBoundsContract::Validator<256, 2, 64, 0u>;
using Contract512x1 = RDNA3NormLaunchBoundsContract::Validator<512, 1, 64, 0u>;

// ============================================================================
// RDNA3 Inline ASM Primitives (gfx1101-guarded + exact C++20 host fallback)
// ============================================================================

/// Fast sigmoid `1 / (1 + exp(-x))` via `v_exp_f32` (base-2) + `v_rcp_f32`
/// on gfx1101 device; exact IEEE-754 float expression on host.
STRATA_W8_HD float rdna3_sigmoid_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (!isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
    const float scaled = fminf(fmaxf(-x * kLog2e, -126.0f), 126.0f);
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return r;
#else
    if (!std::isfinite(x)) return x > 0.0f ? 1.0f : 0.0f;
    const float neg_x = -x < -88.0f ? -88.0f : (-x > 88.0f ? 88.0f : -x);
    return 1.0f / (1.0f + std::exp(neg_x));
#endif
}

/// Fast SiLU `x / (1 + exp(-x))` via `v_exp_f32` (base-2) + `v_rcp_f32`
/// on gfx1101 device; exact IEEE-754 float expression on host.
STRATA_W8_HD float rdna3_silu_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    if (!isfinite(x)) return 0.0f;
    const float scaled = fminf(fmaxf(-x * kLog2e, -126.0f), 126.0f);
    float e = 0.0f;
    float r = 0.0f;
    asm volatile("v_exp_f32 %0, %1" : "=v"(e) : "v"(scaled));
    const float denom = 1.0f + e;
    asm volatile("v_rcp_f32 %0, %1" : "=v"(r) : "v"(denom));
    return x * r;
#else
    if (!std::isfinite(x)) return 0.0f;
    const float neg_x = -x < -88.0f ? -88.0f : (-x > 88.0f ? 88.0f : -x);
    return x / (1.0f + std::exp(neg_x));
#endif
}

/// Dual-issue fused multiply-accumulate:
///   acc0 = fma(a0, b0, acc0)
///   acc1 = fma(a1, b1, acc1)
/// On gfx1101 device: issues `v_dual_fmac_f32 ... :: v_dual_fmac_f32 ...`.
STRATA_W8_HD void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
    strata::rdna3::dual_fmac(acc0, a0, b0, acc1, a1, b1);
}

// ============================================================================
// Part (a): Strided-View Attention Output Gate (zero contiguous copy)
// ============================================================================

enum class GateKind : int {
    Sigmoid = 0,
    SiLU = 1,
};

struct StridedGateView {
    int rows = 0;            // Number of sequence/token rows
    int heads = 0;           // Number of attention heads
    int head_dim = 0;        // Elements per head
    std::ptrdiff_t row_stride = 0;   // Stride between consecutive rows (elements)
    std::ptrdiff_t head_stride = 0;  // Stride between consecutive heads (elements)
};

struct StridedGateStats {
    bool used_strided_fast_path = false;
    std::size_t total_elems = 0u;
    std::size_t cont_copy_bytes = 0u;        // 0 B when strided fast path is active
    std::size_t saved_cont_copy_bytes = 0u;  // Bytes eliminated vs cont+gate
};

STRATA_W8_HD float eval_gate_f32(float g, GateKind kind) noexcept {
    return (kind == GateKind::SiLU) ? rdna3_silu_f32(g) : rdna3_sigmoid_f32(g);
}

/// Applies sigmoid or SiLU output gate directly onto a non-contiguous strided
/// attention view without materializing an intermediate contiguous buffer.
///
/// Indexing:
///   attn_val = attn_in[r * attn_view.row_stride + h * attn_view.head_stride + d]
///   gate_val = gate_in[r * gate_view.row_stride + h * gate_view.head_stride + d]
///   out[r * out_row_stride + h * out_head_stride + d] = attn_val * gate(gate_val)
///
/// When `STRATA_SWIFT_W8_STRIDED_GATE_CONV512=0`, reports `used_strided_fast_path=false`
/// and runs the exact scalar fallback loop so callers retain bit-safe parity.
inline StridedGateStats swift_strided_attn_gate_w8(
    const float* attn_in,
    const StridedGateView& attn_view,
    const float* gate_in,
    const StridedGateView& gate_view,
    float* out,
    std::ptrdiff_t out_row_stride,
    std::ptrdiff_t out_head_stride,
    GateKind kind = GateKind::Sigmoid) noexcept {
    StridedGateStats stats{};
    if (!attn_in || !gate_in || !out ||
        attn_view.rows <= 0 || attn_view.heads <= 0 || attn_view.head_dim <= 0) {
        return stats;
    }

    const int rows = attn_view.rows;
    const int heads = attn_view.heads;
    const int head_dim = attn_view.head_dim;
    const std::size_t total_elems =
        static_cast<std::size_t>(rows) *
        static_cast<std::size_t>(heads) *
        static_cast<std::size_t>(head_dim);
    const std::size_t elem_bytes = total_elems * sizeof(float);
    stats.total_elems = total_elems;

    const bool fast_on = env_enabled();
    if (fast_on) {
        stats.used_strided_fast_path = true;
        stats.cont_copy_bytes = 0u;
        stats.saved_cont_copy_bytes = elem_bytes;

        for (int r = 0; r < rows; ++r) {
            const float* attn_row = attn_in + static_cast<std::ptrdiff_t>(r) * attn_view.row_stride;
            const float* gate_row = gate_in + static_cast<std::ptrdiff_t>(r) * gate_view.row_stride;
            float* out_row = out + static_cast<std::ptrdiff_t>(r) * out_row_stride;

            for (int h = 0; h < heads; ++h) {
                const float* ap = attn_row + static_cast<std::ptrdiff_t>(h) * attn_view.head_stride;
                const float* gp = gate_row + static_cast<std::ptrdiff_t>(h) * gate_view.head_stride;
                float* op = out_row + static_cast<std::ptrdiff_t>(h) * out_head_stride;

                int d = 0;
                for (; d + 1 < head_dim; d += 2) {
                    const float gv0 = eval_gate_f32(gp[d], kind);
                    const float gv1 = eval_gate_f32(gp[d + 1], kind);
                    float acc0 = 0.0f;
                    float acc1 = 0.0f;
                    rdna3_vopd_dual_fmac_f32(acc0, ap[d], gv0, acc1, ap[d + 1], gv1);
                    op[d] = acc0;
                    op[d + 1] = acc1;
                }
                if (d < head_dim) {
                    const float gv = eval_gate_f32(gp[d], kind);
                    op[d] = ap[d] * gv;
                }
            }
        }
    } else {
        // Kill-switch fallback: scalar element-by-element (models cont + gate traffic).
        stats.used_strided_fast_path = false;
        stats.cont_copy_bytes = elem_bytes;
        stats.saved_cont_copy_bytes = 0u;

        for (int r = 0; r < rows; ++r) {
            for (int h = 0; h < heads; ++h) {
                for (int d = 0; d < head_dim; ++d) {
                    const std::ptrdiff_t ai =
                        static_cast<std::ptrdiff_t>(r) * attn_view.row_stride +
                        static_cast<std::ptrdiff_t>(h) * attn_view.head_stride + d;
                    const std::ptrdiff_t gi =
                        static_cast<std::ptrdiff_t>(r) * gate_view.row_stride +
                        static_cast<std::ptrdiff_t>(h) * gate_view.head_stride + d;
                    const std::ptrdiff_t oi =
                        static_cast<std::ptrdiff_t>(r) * out_row_stride +
                        static_cast<std::ptrdiff_t>(h) * out_head_stride + d;
                    const float g = eval_gate_f32(gate_in[gi], kind);
                    out[oi] = attn_in[ai] * g;
                }
            }
        }
    }

    return stats;
}

#if defined(__HIPCC__)
/// Device kernel for strided-view attention output gate (zero contiguous copy).
static __global__ STRATA_W8_LB_256_2 void swift_strided_attn_gate_w8_kernel(
    const float* __restrict__ attn_in,
    StridedGateView attn_view,
    const float* __restrict__ gate_in,
    StridedGateView gate_view,
    float* __restrict__ out,
    std::ptrdiff_t out_row_stride,
    std::ptrdiff_t out_head_stride,
    GateKind kind) {
    const int pairs_per_head = (attn_view.head_dim + 1) >> 1;
    const int total_pairs = attn_view.rows * attn_view.heads * pairs_per_head;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (tid >= total_pairs) return;

    const int pair_d = tid % pairs_per_head;
    const int rh = tid / pairs_per_head;
    const int h = rh % attn_view.heads;
    const int r = rh / attn_view.heads;
    const int d0 = pair_d << 1;

    const std::ptrdiff_t a_base =
        static_cast<std::ptrdiff_t>(r) * attn_view.row_stride +
        static_cast<std::ptrdiff_t>(h) * attn_view.head_stride;
    const std::ptrdiff_t g_base =
        static_cast<std::ptrdiff_t>(r) * gate_view.row_stride +
        static_cast<std::ptrdiff_t>(h) * gate_view.head_stride;
    const std::ptrdiff_t o_base =
        static_cast<std::ptrdiff_t>(r) * out_row_stride +
        static_cast<std::ptrdiff_t>(h) * out_head_stride;

    const float gv0 = eval_gate_f32(gate_in[g_base + d0], kind);
    const float av0 = attn_in[a_base + d0];

    if (d0 + 1 < attn_view.head_dim) {
        const float gv1 = eval_gate_f32(gate_in[g_base + d0 + 1], kind);
        const float av1 = attn_in[a_base + d0 + 1];
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        rdna3_vopd_dual_fmac_f32(acc0, av0, gv0, acc1, av1, gv1);
        out[o_base + d0] = acc0;
        out[o_base + d0 + 1] = acc1;
    } else {
        out[o_base + d0] = av0 * gv0;
    }
}
#endif

// ============================================================================
// Part (b): Small-Channel (IC*KH*KW < 512) 512-Packed Conv Workgroup
//           with Stepped Row/Col Indices (zero per-element `/` or `%`)
// ============================================================================

struct Conv512Params {
    int ic = 0;
    int ih = 0;
    int iw = 0;
    int oc = 0;
    int kh = 0;
    int kw = 0;
    int stride_h = 1;
    int stride_w = 1;
    int pad_h = 0;
    int pad_w = 0;
    int dilation_h = 1;
    int dilation_w = 1;

    constexpr int oh() const noexcept {
        if (ih <= 0 || kh <= 0 || stride_h <= 0 || dilation_h <= 0) return 0;
        const int eff_kh = (kh - 1) * dilation_h + 1;
        const int num = ih + 2 * pad_h - eff_kh;
        return (num >= 0) ? (num / stride_h + 1) : 0;
    }

    constexpr int ow() const noexcept {
        if (iw <= 0 || kw <= 0 || stride_w <= 0 || dilation_w <= 0) return 0;
        const int eff_kw = (kw - 1) * dilation_w + 1;
        const int num = iw + 2 * pad_w - eff_kw;
        return (num >= 0) ? (num / stride_w + 1) : 0;
    }

    constexpr int ic_kh_kw() const noexcept {
        return ic * kh * kw;
    }
};

struct Conv512Plan {
    bool use_conv512 = false;
    int ic_kh_kw = 0;
    int out_h = 0;
    int out_w = 0;
    int total_outputs = 0;
    int wg_count = 0;
    int wg_count_baseline_4 = 0;
    int wg_count_baseline_1 = 0;
    double wg_reduction_vs_4 = 1.0;
    double wg_reduction_vs_1 = 1.0;
};

inline constexpr int ceil_div_int(int a, int b) noexcept {
    return (a <= 0 || b <= 0) ? 0 : ((a + b - 1) / b);
}

inline Conv512Plan make_conv512_plan(const Conv512Params& p, bool enabled = env_enabled()) noexcept {
    Conv512Plan plan{};
    plan.ic_kh_kw = p.ic_kh_kw();
    plan.out_h = p.oh();
    plan.out_w = p.ow();
    plan.total_outputs = p.oc * plan.out_h * plan.out_w;
    if (plan.total_outputs <= 0 || plan.ic_kh_kw <= 0) {
        return plan;
    }

    plan.wg_count_baseline_1 = plan.total_outputs;
    plan.wg_count_baseline_4 = ceil_div_int(plan.total_outputs, kConvBaselinePack4);
    plan.use_conv512 = enabled && (plan.ic_kh_kw < kConv512PackSize);

    if (plan.use_conv512) {
        const int wg_per_oc = ceil_div_int(plan.out_h * plan.out_w, kConv512PackSize);
        plan.wg_count = p.oc * wg_per_oc;
    } else {
        plan.wg_count = plan.wg_count_baseline_4;
    }

    if (plan.wg_count > 0) {
        plan.wg_reduction_vs_4 =
            static_cast<double>(plan.wg_count_baseline_4) / static_cast<double>(plan.wg_count);
        plan.wg_reduction_vs_1 =
            static_cast<double>(plan.wg_count_baseline_1) / static_cast<double>(plan.wg_count);
    }
    return plan;
}

/// Computes a single NCHW convolution output at (oc, oh, ow) via direct stepped
/// coordinates without per-element division or modulo.
STRATA_W8_HD float conv512_eval_one_nchw(
    const float* input,
    const float* weight,
    const float* bias,
    const Conv512Params& p,
    int oc,
    int oh,
    int ow) noexcept {
    const int k_hw = p.kh * p.kw;
    const int ic_kh_kw = p.ic * k_hw;
    const int in_hw = p.ih * p.iw;
    const float* w_oc = weight + static_cast<std::ptrdiff_t>(oc) * ic_kh_kw;

    float acc = bias ? bias[oc] : 0.0f;
    const int ih_base = oh * p.stride_h - p.pad_h;
    const int iw_base = ow * p.stride_w - p.pad_w;

    for (int ic = 0; ic < p.ic; ++ic) {
        const float* in_c = input + static_cast<std::ptrdiff_t>(ic) * in_hw;
        const float* w_c = w_oc + static_cast<std::ptrdiff_t>(ic) * k_hw;

        int ih = ih_base;
        for (int kh = 0; kh < p.kh; ++kh, ih += p.dilation_h) {
            if (static_cast<unsigned>(ih) >= static_cast<unsigned>(p.ih)) {
                continue;
            }
            const float* in_row = in_c + static_cast<std::ptrdiff_t>(ih) * p.iw;
            const float* w_row = w_c + static_cast<std::ptrdiff_t>(kh) * p.kw;

            int iw = iw_base;
            int kw = 0;
            float acc1 = 0.0f;
            for (; kw + 1 < p.kw; kw += 2) {
                const int iw0 = iw;
                const int iw1 = iw + p.dilation_w;
                const float x0 = (static_cast<unsigned>(iw0) < static_cast<unsigned>(p.iw))
                                     ? in_row[iw0]
                                     : 0.0f;
                const float x1 = (static_cast<unsigned>(iw1) < static_cast<unsigned>(p.iw))
                                     ? in_row[iw1]
                                     : 0.0f;
                rdna3_vopd_dual_fmac_f32(acc, x0, w_row[kw], acc1, x1, w_row[kw + 1]);
                iw += 2 * p.dilation_w;
            }
            acc += acc1;
            if (kw < p.kw) {
                if (static_cast<unsigned>(iw) < static_cast<unsigned>(p.iw)) {
                    acc = std::fmaf(in_row[iw], w_row[kw], acc);
                }
            }
        }
    }
    return acc;
}

/// Small-channel (`IC*KH*KW < 512`) 512-packed convolution using stepped
/// `(oh, ow)` indices (zero per-element `/` or `%` inside the 512-value tile).
///
/// Layout:
///   input:  [IC, IH, IW] (NCHW, batch=1)
///   weight: [OC, IC, KH, KW]
///   bias:   [OC] (nullable)
///   output: [OC, OH, OW]
inline Conv512Plan swift_small_im2col_conv512_w8(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const Conv512Params& p) noexcept {
    const Conv512Plan plan = make_conv512_plan(p, env_enabled());
    if (!input || !weight || !output || plan.total_outputs <= 0 || plan.ic_kh_kw <= 0) {
        return plan;
    }

    const int oh_max = plan.out_h;
    const int ow_max = plan.out_w;
    const int spatial = oh_max * ow_max;

    if (plan.use_conv512) {
        const int wg_per_oc = ceil_div_int(spatial, kConv512PackSize);
        for (int oc = 0; oc < p.oc; ++oc) {
            float* out_oc = output + static_cast<std::ptrdiff_t>(oc) * spatial;
            for (int wg = 0; wg < wg_per_oc; ++wg) {
                const int base_idx = wg * kConv512PackSize;
                const int tile_end = std::min(base_idx + kConv512PackSize, spatial);

                // Compute (oh, ow) ONCE per 512-element workgroup tile.
                int oh = base_idx / ow_max;
                int ow = base_idx - oh * ow_max;

                // Stepped row/col iteration: zero per-element `/` or `%`.
                for (int idx = base_idx; idx < tile_end; ++idx) {
                    out_oc[idx] = conv512_eval_one_nchw(input, weight, bias, p, oc, oh, ow);
                    if (++ow == ow_max) {
                        ow = 0;
                        ++oh;
                    }
                }
            }
        }
    } else {
        // Fallback path when disabled via kill-switch or when ic_kh_kw >= 512.
        for (int oc = 0; oc < p.oc; ++oc) {
            float* out_oc = output + static_cast<std::ptrdiff_t>(oc) * spatial;
            for (int oh = 0; oh < oh_max; ++oh) {
                for (int ow = 0; ow < ow_max; ++ow) {
                    out_oc[oh * ow_max + ow] =
                        conv512_eval_one_nchw(input, weight, bias, p, oc, oh, ow);
                }
            }
        }
    }

    return plan;
}

#if defined(__HIPCC__)
/// Device kernel for small-channel 512-packed convolution using stepped indices.
static __global__ STRATA_W8_LB_512_1 void swift_small_im2col_conv512_w8_kernel(
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ output,
    Conv512Params p,
    int out_h,
    int out_w,
    int wg_per_oc) {
    const int spatial = out_h * out_w;
    const int wg_global = static_cast<int>(blockIdx.x);
    const int oc = wg_global / wg_per_oc;
    if (oc >= p.oc) return;
    const int wg = wg_global - oc * wg_per_oc;
    const int base_idx = wg * kConv512PackSize;

    // One-time tile origin computation per workgroup.
    const int base_oh = base_idx / out_w;
    const int base_ow = base_idx - base_oh * out_w;

    const int lane = static_cast<int>(threadIdx.x);
    const int idx = base_idx + lane;
    if (idx >= spatial) return;

    // Stepped advance without per-element division/modulo.
    int oh = base_oh;
    int ow = base_ow + lane;
    while (ow >= out_w) {
        ow -= out_w;
        ++oh;
    }

    output[static_cast<std::ptrdiff_t>(oc) * spatial + idx] =
        conv512_eval_one_nchw(input, weight, bias, p, oc, oh, ow);
}
#endif

}  // namespace strata::kernels::swift_w8_strided_gate_conv512
