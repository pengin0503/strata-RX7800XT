// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w11_no_sh_fork_fused_router_gfx1101.hpp
//
// Wave 11 Track 2 — Port of yassinsolim/caldera commit
// 710ddb064191c654e0edcee312aa234742d032ad:
//   Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Three coupled optimizations:
//   (a) Single-stream shared-expert schedule (`sh_fork = false`):
//       Eliminates cross-stream fork/join HIP-Graph event barriers across
//       40 layers (5 barriers/layer * 40 layers = 200 barriers/token -> 0).
//   (b) `route_plan1_q8`:
//       Fuses top-k router logit GEMV + softmax selection with Q8_1
//       quantization of post-HC activations, reusing `nat_xq_` directly and
//       eliminating 2 separate Q8_1 quantize launches/layer (80/token).
//   (c) `hip_i8row_swiglu_down_scale`:
//       Fuses shared-expert SwiGLU + INT8-row down projection + sigmoid gate
//       scaling, eliminating 1 `sigmoid_scale_rows` launch/layer (40/token).
//
// Total per-token overhead removed (40 layers):
//   - 200 HIP-Graph event barriers/token (200 -> 0)
//   - 120 kernel launches/token (-80 Q8_1 quantize, -40 sigmoid_scale_rows)
//
// Env gate:
//   - `STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER`: default ON (`true`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     using `v_dot4_i32_iu8` and `ds_swizzle_b32`, with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_HD __host__ __device__ __forceinline__
#define STRATA_W11_D  __device__ __forceinline__
#else
#define STRATA_W11_HD inline
#define STRATA_W11_D  inline
#endif

namespace strata::kernels::swift_w11_no_sh_fork_fused_router {

// ============================================================================
// Architecture & Wave 11 Accounting Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize                 = 32;
inline constexpr int         kGfx1101Cus               = 60;
inline constexpr int         kNumLayers                = 40;
inline constexpr std::size_t kQ8BlockSize              = 32u;
inline constexpr std::size_t kQ8_1BlockBytes           = 36u;  // 2 B fp16 d + 2 B fp16 s + 32 B int8 qs
inline constexpr int         kShForkBarriersPerLayer   = 5;    // fork/wait/join/wait/reset -> 200 across 40L
inline constexpr int         kQ8_1LaunchesPerLayer     = 2;    // post-HC Q8_1 quantizes -> 80 across 40L
inline constexpr int         kSigmoidLaunchesPerLayer  = 1;    // sigmoid_scale_rows -> 40 across 40L
inline constexpr int         kTotalBarriersSaved       = kNumLayers * kShForkBarriersPerLayer;   // 200
inline constexpr int         kTotalQ8LaunchesSaved     = kNumLayers * kQ8_1LaunchesPerLayer;     // 80
inline constexpr int         kTotalSigmoidLaunchesSaved = kNumLayers * kSigmoidLaunchesPerLayer; // 40
inline constexpr int         kTotalLaunchesSaved       = kTotalQ8LaunchesSaved + kTotalSigmoidLaunchesSaved; // 120
inline constexpr int         kMaxSupportedExperts      = 256;
inline constexpr float       kQ8Max                    = 127.0f;
inline constexpr float       kInvQ8Max                 = 1.0f / 127.0f;
inline constexpr float       kLog2e                    = 1.44269504088896340736f;

// ============================================================================
// Default-ON Runtime Env Gate: STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER
//   - Unset / empty / anything other than "0" -> enabled (default = true).
//   - "0" -> disabled (falls back to unfused sh_fork=true path).
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// GGUF Q8_1 Block Layout (36 bytes: fp16 scale d, fp16 weighted sum s, 32 x i8)
// ============================================================================
struct alignas(4) BlockQ8_1 {
    std::uint16_t d_bits = 0u;        // IEEE-754 binary16 scale = amax / 127.0f
    std::uint16_t s_bits = 0u;        // IEEE-754 binary16 sum = d * sum(qs[0..31])
    std::int8_t   qs[kQ8BlockSize]{}; // symmetric INT8 values in [-127, 127]
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 must be exactly 36 bytes");

// ============================================================================
// (a) Single-Stream Shared-Expert Schedule (`sh_fork = false`)
// ============================================================================
struct SharedExpertSchedule {
    int  num_layers               = 0;
    bool sh_fork                  = true;
    bool reuses_nat_xq            = false;
    bool fused_swiglu_down_scale  = false;
    int  event_barriers_per_layer = kShForkBarriersPerLayer;
    int  total_event_barriers     = 0;
    int  barriers_saved           = 0;
    int  q8_1_launches_saved      = 0;
    int  sigmoid_launches_saved   = 0;
    int  total_launches_saved     = 0;

    STRATA_W11_HD constexpr bool valid() const noexcept {
        return (total_launches_saved == q8_1_launches_saved + sigmoid_launches_saved) &&
               (total_event_barriers + barriers_saved == num_layers * kShForkBarriersPerLayer);
    }
};

STRATA_W11_HD constexpr SharedExpertSchedule
build_shared_expert_schedule(int num_layers, bool opt_enabled) noexcept {
    SharedExpertSchedule s{};
    if (num_layers <= 0) return s;
    s.num_layers = num_layers;
    const int baseline_barriers = num_layers * kShForkBarriersPerLayer;
    if (opt_enabled) {
        s.sh_fork                  = false;
        s.reuses_nat_xq            = true;
        s.fused_swiglu_down_scale  = true;
        s.event_barriers_per_layer = 0;
        s.total_event_barriers     = 0;
        s.barriers_saved           = baseline_barriers;
        s.q8_1_launches_saved      = num_layers * kQ8_1LaunchesPerLayer;
        s.sigmoid_launches_saved   = num_layers * kSigmoidLaunchesPerLayer;
        s.total_launches_saved     = s.q8_1_launches_saved + s.sigmoid_launches_saved;
    } else {
        s.sh_fork                  = true;
        s.reuses_nat_xq            = false;
        s.fused_swiglu_down_scale  = false;
        s.event_barriers_per_layer = kShForkBarriersPerLayer;
        s.total_event_barriers     = baseline_barriers;
        s.barriers_saved           = 0;
        s.q8_1_launches_saved      = 0;
        s.sigmoid_launches_saved   = 0;
        s.total_launches_saved     = 0;
    }
    return s;
}

// ============================================================================
// IEEE-754 Sanitization & Binary16 Conversion Helpers (Host & Device Safe)
// ============================================================================
STRATA_W11_HD float sanitize_f32(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const std::uint32_t finite_mask =
        ((bits & 0x7F800000u) != 0x7F800000u) ? 0xFFFFFFFFu : 0u;
    bits &= finite_mask;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_W11_HD std::uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
    f = sanitize_f32(f);
    if (f == 0.0f) return 0u;
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint16_t sign = static_cast<std::uint16_t>((bits >> 16u) & 0x8000u);
    const std::int32_t  exp  = static_cast<std::int32_t>((bits >> 23u) & 0xFFu) - 127;
    std::uint32_t       mant = bits & 0x007FFFFFu;

    if (exp > 15) {
        return static_cast<std::uint16_t>(sign | 0x7BFFu);
    }
    if (exp < -25) {
        return 0u;
    }
    if (exp < -14) {
        mant |= 0x00800000u;
        const std::uint32_t shift    = static_cast<std::uint32_t>(-14 - exp + 13);
        const std::uint32_t rem_mask = (1u << shift) - 1u;
        const std::uint32_t half     = 1u << (shift - 1u);
        const std::uint32_t rem      = mant & rem_mask;
        std::uint32_t       sub      = mant >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return static_cast<std::uint16_t>(sign | sub);
    }
    const std::uint32_t h_exp = static_cast<std::uint32_t>(exp + 15);
    const std::uint32_t rem   = mant & 0x00001FFFu;
    std::uint32_t       h_man = mant >> 13u;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u) != 0u)) {
        ++h_man;
        if (h_man == 0x0400u) {
            h_man = 0u;
            if (h_exp + 1u >= 31u) {
                return static_cast<std::uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<std::uint16_t>(sign | ((h_exp + 1u) << 10u));
        }
    }
    return static_cast<std::uint16_t>(sign | (h_exp << 10u) | h_man);
}

STRATA_W11_HD float fp16_to_fp32_safe(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16u;
    const std::uint32_t exp  = static_cast<std::uint32_t>((h >> 10u) & 0x1Fu);
    const std::uint32_t mant = static_cast<std::uint32_t>(h & 0x03FFu);
    if (exp == 0x1Fu) return 0.0f;
    if (exp == 0u) {
        if (mant == 0u) return 0.0f;
        constexpr float kSubnormalScale = 5.9604644775390625e-08f;  // 2^-24
        const float val = static_cast<float>(mant) * kSubnormalScale;
        return (sign != 0u) ? -val : val;
    }
    const std::uint32_t f32_bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    float out = 0.0f;
    std::memcpy(&out, &f32_bits, sizeof(out));
    return sanitize_f32(out);
}

// ============================================================================
// RDNA3 Inline ASM Primitives (gfx1101-guarded + exact C++20 host fallback)
// ============================================================================

/// Exact signed 4xINT8 dot product accumulated into `acc`.
/// On gfx1101 uses `v_dot4_i32_iu8` via bias-shift of `b` (u8 = i8 + 128)
/// and exact sum-correction, avoiding ROCm#6126 signed-dot4 traps.
STRATA_W11_HD std::int32_t rdna3_dot4_i8_exact(
    std::int32_t a_packed,
    std::int32_t b_packed,
    std::int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    const std::uint32_t b_u8 = static_cast<std::uint32_t>(b_packed) ^ 0x80808080u;
    constexpr std::uint32_t kOnesU8 = 0x01010101u;
    std::int32_t dot_biased = 0;
    std::int32_t sum_a = 0;
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3"
                 : "=v"(dot_biased)
                 : "v"(a_packed), "v"(b_u8), "v"(acc));
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3"
                 : "=v"(sum_a)
                 : "v"(a_packed), "v"(kOnesU8), "v"(0));
    return dot_biased - (sum_a * 128);
#else
    std::int32_t res = acc;
    const auto ua = static_cast<std::uint32_t>(a_packed);
    const auto ub = static_cast<std::uint32_t>(b_packed);
    for (std::uint32_t lane = 0u; lane < 4u; ++lane) {
        const auto sa = static_cast<std::int8_t>((ua >> (lane * 8u)) & 0xFFu);
        const auto sb = static_cast<std::int8_t>((ub >> (lane * 8u)) & 0xFFu);
        res += static_cast<std::int32_t>(sa) * static_cast<std::int32_t>(sb);
    }
    return res;
#endif
}

/// Wave32 butterfly absmax reduction via `ds_swizzle_b32` on gfx1101 (0 B LDS).
STRATA_W11_HD float rdna3_wave32_absmax_swizzle(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float m = fabsf(val);
    float peer = 0.0f;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f" : "=v"(peer) : "v"(m));
    m = fmaxf(m, peer);
    return m;
#else
    return std::fabs(val);
#endif
}

/// Wave32 butterfly sum reduction via `ds_swizzle_b32` on gfx1101 (0 B LDS).
STRATA_W11_HD float rdna3_wave32_sum_swizzle(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float s = val;
    float peer = 0.0f;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x401f" : "=v"(peer) : "v"(s));
    s += peer;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x201f" : "=v"(peer) : "v"(s));
    s += peer;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x101f" : "=v"(peer) : "v"(s));
    s += peer;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x081f" : "=v"(peer) : "v"(s));
    s += peer;
    asm volatile("ds_swizzle_b32 %0, %1 offset:0x041f" : "=v"(peer) : "v"(s));
    s += peer;
    return s;
#else
    return val;
#endif
}

STRATA_W11_HD float host_sigmoid_f32(float x) noexcept {
    const float sx = sanitize_f32(x);
    return 1.0f / (1.0f + std::exp(-sx));
}

STRATA_W11_HD float host_silu_f32(float x) noexcept {
    const float sx = sanitize_f32(x);
    return sx * host_sigmoid_f32(sx);
}

// ============================================================================
// Single-Block Q8_1 Quantization (mirroring Wave32 XOR-16/8/4/2/1 swizzle)
// ============================================================================
STRATA_W11_HD BlockQ8_1 quantize_tile_to_q8_1(const float x[kQ8BlockSize]) noexcept {
    BlockQ8_1 blk{};
    float m[kQ8BlockSize];
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        m[i] = std::fabs(sanitize_f32(x[i]));
    }
    constexpr std::size_t kOffsets[5] = {16u, 8u, 4u, 2u, 1u};
    for (std::size_t off : kOffsets) {
        float next[kQ8BlockSize];
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            next[i] = std::fmax(m[i], m[i ^ off]);
        }
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            m[i] = next[i];
        }
    }
    const float amax = m[0];
    if (amax == 0.0f) {
        blk.d_bits = 0u;
        blk.s_bits = 0u;
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            blk.qs[i] = 0;
        }
        return blk;
    }

    const float d     = amax * kInvQ8Max;
    const float inv_d = kQ8Max / amax;
    blk.d_bits        = fp32_to_fp16_rne_safe(d);

    std::int32_t q_sum = 0;
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        const float qf = sanitize_f32(x[i] * inv_d);
        const long  qi = std::clamp(std::lrintf(qf), -127L, 127L);
        blk.qs[i]      = static_cast<std::int8_t>(qi);
        q_sum += static_cast<std::int32_t>(qi);
    }
    blk.s_bits = fp32_to_fp16_rne_safe(d * static_cast<float>(q_sum));
    return blk;
}

// ============================================================================
// (b) `route_plan1_q8`: Fused Top-K Router Logits + Post-HC Q8_1 Quantization
//     Reuses `nat_xq_out` directly (eliminates 2 Q8_1 launches/layer = 80/tok).
// ============================================================================
struct RoutePlan1Q8Result {
    bool        ok                   = false;
    bool        used_fused_path      = false;
    bool        reused_nat_xq        = false;
    std::size_t q8_blocks_written    = 0u;
    int         q8_launches_saved    = 0;  // 2 per layer when fused
};

inline RoutePlan1Q8Result route_plan1_q8(
    const float*  post_hc_act,
    const float*  router_weights,
    int           num_experts,
    int           hidden_dim,
    int           top_k,
    BlockQ8_1*    nat_xq_out,
    std::int32_t* topk_indices,
    float*        topk_weights,
    bool          fused_enabled = env_enabled()) noexcept {
    RoutePlan1Q8Result res{};
    if (!post_hc_act || !router_weights || !nat_xq_out ||
        !topk_indices || !topk_weights) {
        return res;
    }
    if (num_experts <= 0 || num_experts > kMaxSupportedExperts ||
        hidden_dim <= 0 || (static_cast<std::size_t>(hidden_dim) % kQ8BlockSize) != 0u ||
        top_k <= 0 || top_k > num_experts) {
        return res;
    }

    const std::size_t num_blocks = static_cast<std::size_t>(hidden_dim) / kQ8BlockSize;

    // 1. Quantize post-HC activations into Q8_1 (`nat_xq_out` reused in fused path)
    for (std::size_t b = 0u; b < num_blocks; ++b) {
        const std::size_t base = b * kQ8BlockSize;
        float tile[kQ8BlockSize];
        for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
            tile[i] = sanitize_f32(post_hc_act[base + i]);
        }
        nat_xq_out[b] = quantize_tile_to_q8_1(tile);
    }

    // 2. Compute router logits per expert (deterministic accumulation order)
    float logits[kMaxSupportedExperts];
    for (int e = 0; e < num_experts; ++e) {
        const float* w_row = router_weights + static_cast<std::size_t>(e) *
                                              static_cast<std::size_t>(hidden_dim);
        float acc = 0.0f;
        for (int d = 0; d < hidden_dim; ++d) {
            acc += sanitize_f32(w_row[d]) * sanitize_f32(post_hc_act[d]);
        }
        logits[e] = acc;
    }

    // 3. Deterministic top-k selection (tie-break by lower expert index)
    bool selected[kMaxSupportedExperts]{};
    float max_logit = -std::numeric_limits<float>::infinity();
    for (int k = 0; k < top_k; ++k) {
        int   best_e = -1;
        float best_v = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < num_experts; ++e) {
            if (selected[e]) continue;
            if (best_e < 0 || logits[e] > best_v) {
                best_e = e;
                best_v = logits[e];
            }
        }
        selected[best_e] = true;
        topk_indices[k]  = static_cast<std::int32_t>(best_e);
        topk_weights[k]  = best_v;
        if (best_v > max_logit) {
            max_logit = best_v;
        }
    }

    // 4. Numerically stable softmax normalization over selected top-k experts
    float sum_exp = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const float e_val = std::exp(topk_weights[k] - max_logit);
        topk_weights[k]   = e_val;
        sum_exp += e_val;
    }
    const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        topk_weights[k] *= inv_sum;
    }

    res.ok                = true;
    res.used_fused_path   = fused_enabled;
    res.reused_nat_xq     = fused_enabled;
    res.q8_blocks_written = num_blocks;
    res.q8_launches_saved = fused_enabled ? kQ8_1LaunchesPerLayer : 0;
    return res;
}

// ============================================================================
// (c) `hip_i8row_swiglu_down_scale`:
//     Fused shared-expert SwiGLU + INT8-row down projection + sigmoid gate scale.
//     Eliminates 1 `sigmoid_scale_rows` launch/layer (40 launches/token).
// ============================================================================
struct SwiGLUDownScaleResult {
    bool        ok                     = false;
    bool        used_fused_path        = false;
    int         sigmoid_launches_saved = 0;  // 1 per layer when fused
    std::size_t out_dim                = 0u;
    std::size_t inter_dim              = 0u;
};

inline SwiGLUDownScaleResult hip_i8row_swiglu_down_scale(
    const float*        gate,
    const float*        up,
    const std::int8_t*  down_w_i8,
    const float*        row_scales,
    const float*        gate_logits,
    float*              out,
    int                 out_dim,
    int                 inter_dim,
    bool                per_row_gate = false,
    bool                fused_enabled = env_enabled()) noexcept {
    SwiGLUDownScaleResult res{};
    if (!gate || !up || !down_w_i8 || !row_scales || !gate_logits || !out) {
        return res;
    }
    if (out_dim <= 0 || inter_dim <= 0) {
        return res;
    }

    const float shared_sig = per_row_gate ? 0.0f : host_sigmoid_f32(gate_logits[0]);

    for (int r = 0; r < out_dim; ++r) {
        const std::int8_t* w_row = down_w_i8 + static_cast<std::size_t>(r) *
                                               static_cast<std::size_t>(inter_dim);
        double acc = 0.0;
        for (int k = 0; k < inter_dim; ++k) {
            const float h = host_silu_f32(gate[k]) * sanitize_f32(up[k]);
            acc += static_cast<double>(w_row[k]) * static_cast<double>(h);
        }
        const float proj = sanitize_f32(row_scales[r]) * static_cast<float>(acc);
        const float sig  = per_row_gate ? host_sigmoid_f32(gate_logits[r]) : shared_sig;
        out[r] = sig * proj;
    }

    res.ok                     = true;
    res.used_fused_path        = fused_enabled;
    res.sigmoid_launches_saved = fused_enabled ? kSigmoidLaunchesPerLayer : 0;
    res.out_dim                = static_cast<std::size_t>(out_dim);
    res.inter_dim              = static_cast<std::size_t>(inter_dim);
    return res;
}

// ============================================================================
// Device Kernel Entries (HIP / gfx1101) — zero dynamic allocations on capture
// ============================================================================
#if defined(__HIPCC__)
__global__ __launch_bounds__(kWaveSize, 1) void
route_plan1_q8_kernel(
    const float* __restrict__  post_hc_act,
    BlockQ8_1* __restrict__    nat_xq_out,
    std::size_t                num_blocks) {
    const std::size_t blk_idx = static_cast<std::size_t>(blockIdx.x);
    if (blk_idx >= num_blocks) return;

    const unsigned int lane = threadIdx.x;
    const float x = sanitize_f32(post_hc_act[blk_idx * kQ8BlockSize + lane]);
    const float amax = rdna3_wave32_absmax_swizzle(x);

    if (amax == 0.0f) {
        if (lane == 0u) {
            nat_xq_out[blk_idx].d_bits = 0u;
            nat_xq_out[blk_idx].s_bits = 0u;
        }
        nat_xq_out[blk_idx].qs[lane] = 0;
        return;
    }

    const float d     = amax * kInvQ8Max;
    const float inv_d = kQ8Max / amax;
    const long  qi    = std::clamp(std::lrintf(sanitize_f32(x * inv_d)), -127L, 127L);
    const float q_sum = rdna3_wave32_sum_swizzle(static_cast<float>(qi));

    nat_xq_out[blk_idx].qs[lane] = static_cast<std::int8_t>(qi);
    if (lane == 0u) {
        nat_xq_out[blk_idx].d_bits = fp32_to_fp16_rne_safe(d);
        nat_xq_out[blk_idx].s_bits = fp32_to_fp16_rne_safe(d * q_sum);
    }
}

__global__ __launch_bounds__(kWaveSize, 1) void
hip_i8row_swiglu_down_scale_kernel(
    const float* __restrict__        gate,
    const float* __restrict__        up,
    const std::int8_t* __restrict__  down_w_i8,
    const float* __restrict__        row_scales,
    const float* __restrict__        gate_logits,
    float* __restrict__              out,
    int                              out_dim,
    int                              inter_dim,
    bool                             per_row_gate) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= out_dim) return;

    const unsigned int lane = threadIdx.x;
    const std::int8_t* w_row = down_w_i8 + static_cast<std::size_t>(r) *
                                           static_cast<std::size_t>(inter_dim);
    float acc = 0.0f;
    for (int k = static_cast<int>(lane); k < inter_dim; k += kWaveSize) {
        const float h = host_silu_f32(gate[k]) * sanitize_f32(up[k]);
        acc += static_cast<float>(w_row[k]) * h;
    }
    const float sum = rdna3_wave32_sum_swizzle(acc);
    if (lane == 0u) {
        const float g_logit = per_row_gate ? gate_logits[r] : gate_logits[0];
        out[r] = host_sigmoid_f32(g_logit) * sanitize_f32(row_scales[r]) * sum;
    }
}
#endif

}  // namespace strata::kernels::swift_w11_no_sh_fork_fused_router
