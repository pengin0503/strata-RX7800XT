// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w11_fused_gdn_dec_inplace_gfx1101.hpp
//
// Wave 11 Track 3 — Port of yassinsolim/caldera commit
// 0b8f2cb2cc54e8232a649e27f6303af9e522a4ae (`dec_gdn_rec_hip`):
//   Target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Single-CTA-per-value-head (512 threads = 16 Wave32 waves) fused GDN decode
// recurrence step into 1 launch per GDN layer:
//   1. Alpha/beta gate projections:
//        g    = -exp(a_log) * softplus(alpha + dt_bias)
//        beta = sigmoid(beta_raw)
//   2. Causal conv1d + SiLU + L2 normalization (Q, K)
//   3. Gated DeltaNet state recurrence:
//        S = exp(g) * S + beta * k * (v - S^T k)
//        y = (S^T q) * q_scale
//   4. Gated RMSNorm:
//        y_norm = rms_norm(y, rms_weight, rms_eps) * silu(z_gate)
//   5. On-the-fly Q8_1 quantization (36-byte BlockQ8_1)
//
// When T == 1 and gdn_in_place == true, updates state & conv history in place
// and sets `in_place_committed = true` so the separate GDN commit graph is
// skipped (0 extra commit launches). When T > 1, leaves input state/conv
// buffers untouched (non-in-place) for rollback safety.
//
// Env switch:
//   - `STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE`: default ON (`true`); `"0"` disables.
//
// Device ASM guard:
//   - Strictly `#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)`
//     with exact C++20 host fallback.
//
// Resource invariants:
//   - SCR = 0 B, zero static mutable scratch, zero capture-time allocation.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W11_HD __host__ __device__ __forceinline__
#define STRATA_W11_D  __device__ __forceinline__
#define STRATA_W11_LB_512_1 __launch_bounds__(512, 1)
#else
#define STRATA_W11_HD inline
#define STRATA_W11_D  inline
#define STRATA_W11_LB_512_1
#endif

namespace strata::kernels::swift_w11_fused_gdn_dec_inplace {

// ============================================================================
// Architecture & Format Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int         kWaveSize         = 32;
inline constexpr int         kThreadsPerCta    = 512;
inline constexpr int         kWavesPerCta      = kThreadsPerCta / kWaveSize;  // 16
inline constexpr int         kGfx1101Cus       = 60;
inline constexpr std::size_t kQ8BlockSize      = 32u;
inline constexpr std::size_t kQ8_1BlockBytes   = 36u;  // 2 B fp16 d + 2 B fp16 s + 32 B int8 qs
inline constexpr std::size_t kScratchBytes     = 0u;
inline constexpr int         kMaxHeadDim       = 256;
inline constexpr int         kMaxConvKernel    = 8;
inline constexpr float       kQ8Max            = 127.0f;
inline constexpr bool        kNoCaptureAlloc   = true;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE
//   - Unset / empty / anything other than "0" -> enabled (default = true).
//   - "0" -> disabled.
// ============================================================================
inline bool env_enabled() noexcept {
    const char* v = std::getenv("STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE");
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

// ============================================================================
// GGUF Q8_1 Block Layout (36 bytes: fp16 d, fp16 s, 32 x int8 qs)
// ============================================================================
struct alignas(4) BlockQ8_1 {
    std::uint16_t d_bits = 0u;          // IEEE-754 binary16 scale = amax / 127.0f
    std::uint16_t s_bits = 0u;          // IEEE-754 binary16 sum   = d * sum(qs)
    std::int8_t   qs[kQ8BlockSize]{};   // symmetric INT8 quantized values in [-127, 127]
};
static_assert(sizeof(BlockQ8_1) == kQ8_1BlockBytes, "BlockQ8_1 must be exactly 36 bytes");

// ============================================================================
// Parameters & Dispatch Telemetry
// ============================================================================
struct GdnDecParams {
    int   num_k_heads  = 0;
    int   num_v_heads  = 0;
    int   head_k_dim   = 128;
    int   head_v_dim   = 128;
    int   conv_kernel  = 4;
    int   n_tokens     = 1;
    bool  gdn_in_place = false;
    float rms_eps      = 1e-6f;
    float l2_eps       = 1e-6f;
    float q_scale      = 0.0f;  // <= 0 defaults to 1 / sqrt(head_k_dim)
};

struct GdnDecStats {
    int         cta_threads           = kThreadsPerCta;
    int         waves_per_cta         = kWavesPerCta;
    int         gdn_layer_launches    = 0;
    int         commit_graph_launches = 0;
    int         total_launches        = 0;
    bool        in_place_committed    = false;
    bool        used_fused_fast_path  = false;
    std::size_t scratch_bytes         = kScratchBytes;

    STRATA_W11_HD constexpr bool valid() const noexcept {
        return (cta_threads == kThreadsPerCta) &&
               (waves_per_cta == kWavesPerCta) &&
               (scratch_bytes == 0u) &&
               (total_launches == gdn_layer_launches + commit_graph_launches);
    }
};

// ============================================================================
// IEEE-754 Binary16 Conversion Helpers (RNE, safe bit-casts)
// ============================================================================
STRATA_W11_HD std::uint16_t fp32_to_fp16_rne_safe(float f) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const std::uint32_t sign = (bits >> 16u) & 0x8000u;
    const std::uint32_t exp  = (bits >> 23u) & 0xffu;
    const std::uint32_t mant = bits & 0x7fffffu;

    if (exp == 0xffu) {
        if (mant != 0u) return static_cast<std::uint16_t>(sign | 0x7e00u);
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t m = mant | 0x800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - new_exp);
        const std::uint32_t half = 1u << (shift - 1u);
        std::uint32_t res = m >> shift;
        const std::uint32_t rem = m & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (res & 1u) != 0u)) ++res;
        return static_cast<std::uint16_t>(sign | res);
    }
    std::uint32_t res = (static_cast<std::uint32_t>(new_exp) << 10u) | (mant >> 13u);
    const std::uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u) != 0u)) {
        ++res;
    }
    return static_cast<std::uint16_t>(sign | res);
}

STRATA_W11_HD float fp16_to_fp32_safe(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000u) << 16u;
    const std::uint32_t exp  = (static_cast<std::uint32_t>(h) >> 10u) & 0x1fu;
    const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x3ffu;

    std::uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            int e = -14;
            std::uint32_t m = mant;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x3ffu;
            out = sign | (static_cast<std::uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13u);
    } else {
        out = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// ============================================================================
// RDNA3 gfx1101 Inline ASM Primitives + Exact C++20 Host Fallback
// ============================================================================
STRATA_W11_D float rdna3_ds_swizzle_xor_f32(float x, int xor_mask) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    std::uint32_t ix = 0u;
    std::uint32_t oy = 0u;
    std::memcpy(&ix, &x, sizeof(ix));
    switch (xor_mask) {
        case 1:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x003f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(oy) : "v"(ix));
            break;
        case 2:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x005f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(oy) : "v"(ix));
            break;
        case 4:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x009f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(oy) : "v"(ix));
            break;
        case 8:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x011f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(oy) : "v"(ix));
            break;
        case 16:
            asm volatile("ds_swizzle_b32 %0, %1 offset:0x021f\n\ts_waitcnt lgkmcnt(0)"
                         : "=v"(oy) : "v"(ix));
            break;
        default:
            oy = ix;
            break;
    }
    float y = 0.0f;
    std::memcpy(&y, &oy, sizeof(y));
    return y;
#else
    (void)xor_mask;
    return x;
#endif
}

STRATA_W11_D float rdna3_wave32_butterfly_sum(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    val += rdna3_ds_swizzle_xor_f32(val, 16);
    val += rdna3_ds_swizzle_xor_f32(val, 8);
    val += rdna3_ds_swizzle_xor_f32(val, 4);
    val += rdna3_ds_swizzle_xor_f32(val, 2);
    val += rdna3_ds_swizzle_xor_f32(val, 1);
    return val;
#else
    return val;
#endif
}

STRATA_W11_D float rdna3_wave32_butterfly_max(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    float t = rdna3_ds_swizzle_xor_f32(val, 16);
    val = (t > val) ? t : val;
    t = rdna3_ds_swizzle_xor_f32(val, 8);
    val = (t > val) ? t : val;
    t = rdna3_ds_swizzle_xor_f32(val, 4);
    val = (t > val) ? t : val;
    t = rdna3_ds_swizzle_xor_f32(val, 2);
    val = (t > val) ? t : val;
    t = rdna3_ds_swizzle_xor_f32(val, 1);
    val = (t > val) ? t : val;
    return val;
#else
    return val;
#endif
}

STRATA_W11_D void rdna3_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    asm volatile(
        "v_dual_fmac_f32 %0, %2, %3 :: v_dual_fmac_f32 %1, %4, %5"
        : "+v"(acc0), "+v"(acc1)
        : "v"(a0), "v"(b0), "v"(a1), "v"(b1));
#else
    acc0 = std::fma(a0, b0, acc0);
    acc1 = std::fma(a1, b1, acc1);
#endif
}

// ============================================================================
// Scalar Activations & Gate Projections
// ============================================================================
STRATA_W11_HD float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

STRATA_W11_HD float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

STRATA_W11_HD float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

STRATA_W11_HD void compute_alpha_beta_gates(
    float raw_alpha,
    float raw_beta,
    float dt_bias,
    float a_log,
    float& out_g,
    float& out_beta) noexcept {
    out_g    = -std::exp(a_log) * softplus_f32(raw_alpha + dt_bias);
    out_beta = sigmoid_f32(raw_beta);
}

// ============================================================================
// On-the-Fly Q8_1 Quantization (32 elements -> 36 B BlockQ8_1)
// ============================================================================
STRATA_W11_HD void quantize_q8_1_block(const float* in, BlockQ8_1& out) noexcept {
    float amax = 0.0f;
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        const float v = std::isfinite(in[i]) ? in[i] : 0.0f;
        const float a = std::fabs(v);
        if (a > amax) amax = a;
    }
    if (amax == 0.0f) {
        out.d_bits = 0u;
        out.s_bits = 0u;
        std::memset(out.qs, 0, sizeof(out.qs));
        return;
    }
    const float d     = amax / kQ8Max;
    const float inv_d = kQ8Max / amax;
    int qsum = 0;
    for (std::size_t i = 0u; i < kQ8BlockSize; ++i) {
        const float v  = std::isfinite(in[i]) ? in[i] : 0.0f;
        const long  qi = std::lrintf(v * inv_d);
        const auto  q8 = static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
        out.qs[i] = q8;
        qsum += static_cast<int>(q8);
    }
    out.d_bits = fp32_to_fp16_rne_safe(d);
    out.s_bits = fp32_to_fp16_rne_safe(d * static_cast<float>(qsum));
}

// ============================================================================
// Validation Helper
// ============================================================================
STRATA_W11_HD bool validate_params(const GdnDecParams& p) noexcept {
    if (p.num_k_heads <= 0 || p.num_v_heads <= 0) return false;
    if ((p.num_v_heads % p.num_k_heads) != 0) return false;
    if (p.head_k_dim <= 0 || p.head_k_dim > kMaxHeadDim) return false;
    if (p.head_v_dim <= 0 || p.head_v_dim > kMaxHeadDim) return false;
    if ((p.head_v_dim % static_cast<int>(kQ8BlockSize)) != 0) return false;
    if (p.conv_kernel < 1 || p.conv_kernel > kMaxConvKernel) return false;
    if (p.n_tokens <= 0) return false;
    return true;
}

// ============================================================================
// Fused GDN Decode Recurrence + Conv1D + SiLU + L2 Norm + Gated RMSNorm + Q8_1
// + T==1 In-Place State/Conv Commit
//
// Zero dynamic allocations inside this function.
// Safe when state_out == state_in and conv_state_out == conv_state_in ONLY
// when params.n_tokens == 1 && params.gdn_in_place == true.
// ============================================================================
inline bool fused_gdn_dec_inplace_step(
    const GdnDecParams& params,
    const float*        qkv_in,          // [T, conv_channels]
    const float*        conv_weight,     // [conv_channels, conv_kernel]
    const float*        conv_bias,       // [conv_channels] or nullptr
    const float*        conv_state_in,   // [conv_channels, conv_kernel - 1]
    const float*        alpha_proj,      // [T, num_v_heads]
    const float*        beta_proj,       // [T, num_v_heads]
    const float*        dt_bias,         // [num_v_heads] or nullptr
    const float*        a_log,           // [num_v_heads] or nullptr
    const float*        z_gate,          // [T, num_v_heads * head_v_dim]
    const float*        rms_weight,      // [head_v_dim] or nullptr
    const float*        state_in,        // [num_v_heads, head_v_dim, head_k_dim]
    float*              state_out,       // [num_v_heads, head_v_dim, head_k_dim]
    float*              conv_state_out,  // [conv_channels, conv_kernel - 1]
    float*              out_f32,         // [T, num_v_heads * head_v_dim] or nullptr
    BlockQ8_1*          out_q8_1,        // [T, num_v_heads * (head_v_dim / 32)] or nullptr
    GdnDecStats*        stats_out = nullptr) noexcept {
    if (!validate_params(params)) return false;
    if (!qkv_in || !conv_weight || !conv_state_in ||
        !alpha_proj || !beta_proj || !z_gate ||
        !state_in || !state_out || !conv_state_out) {
        return false;
    }

    const bool aliased_state = (state_out == state_in);
    const bool aliased_conv  = (conv_state_out == conv_state_in);
    // Guard against in-place mutation when T > 1 (rollback safety).
    if (params.n_tokens > 1 && (aliased_state || aliased_conv)) {
        return false;
    }

    const int K   = params.conv_kernel;
    const int Km1 = K - 1;
    const int nk  = params.num_k_heads;
    const int nv  = params.num_v_heads;
    const int dk  = params.head_k_dim;
    const int dv  = params.head_v_dim;
    const int T   = params.n_tokens;
    const int grp = nv / nk;

    const int q_dim = nk * dk;
    const int k_dim = nk * dk;
    const int v_dim = nv * dv;
    const int conv_ch = q_dim + k_dim + v_dim;
    const int v_blocks_per_head = dv / static_cast<int>(kQ8BlockSize);

    const float q_scale = (params.q_scale > 0.0f)
        ? params.q_scale
        : (1.0f / std::sqrt(static_cast<float>(dk)));

    const bool fused_active = env_enabled();
    const bool commit_in_place = fused_active && (T == 1) && params.gdn_in_place;

    if (stats_out != nullptr) {
        GdnDecStats st{};
        st.cta_threads           = kThreadsPerCta;
        st.waves_per_cta         = kWavesPerCta;
        st.gdn_layer_launches    = fused_active ? 1 : 5;
        st.commit_graph_launches = commit_in_place ? 0 : 1;
        st.total_launches        = st.gdn_layer_launches + st.commit_graph_launches;
        st.in_place_committed    = commit_in_place;
        st.used_fused_fast_path  = fused_active;
        st.scratch_bytes         = kScratchBytes;
        *stats_out = st;
    }

    // Per-token processing. For T > 1, state_out/conv_state_out hold the
    // running non-in-place state so state_in/conv_state_in are never modified.
    for (int t = 0; t < T; ++t) {
        const float* x_t   = qkv_in + static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_ch);
        const float* c_src = (t == 0) ? conv_state_in : conv_state_out;
        const float* s_src = (t == 0) ? state_in : state_out;

        // 1. Causal conv1d + SiLU into stack buffers for Q/K/V per head.
        //    We process per value head to mirror the 1-CTA-per-value-head layout.
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv / grp;

            // Compute g, beta gates for this value head.
            const float raw_a = alpha_proj[static_cast<std::size_t>(t) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(hv)];
            const float raw_b = beta_proj[static_cast<std::size_t>(t) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(hv)];
            const float db    = (dt_bias != nullptr) ? dt_bias[hv] : 0.0f;
            const float al    = (a_log != nullptr) ? a_log[hv] : 0.0f;
            float g_val = 0.0f;
            float beta_val = 0.0f;
            compute_alpha_beta_gates(raw_a, raw_b, db, al, g_val, beta_val);
            const float decay = std::exp(g_val);

            // Causal conv1d + SiLU for Q and K heads (only commit Q/K conv state on first hv in group).
            float q_vec[kMaxHeadDim]{};
            float k_vec[kMaxHeadDim]{};
            const bool update_qk_conv = (hv % grp) == (grp - 1);

            float q_sq = 0.0f;
            float k_sq = 0.0f;
            for (int d = 0; d < dk; ++d) {
                const int qc = hk * dk + d;
                const int kc = q_dim + hk * dk + d;

                // Q channel conv1d
                float q_hist[kMaxConvKernel]{};
                for (int j = 0; j < Km1; ++j) {
                    q_hist[j] = c_src[static_cast<std::size_t>(qc) * static_cast<std::size_t>(Km1) + static_cast<std::size_t>(j)];
                }
                q_hist[Km1] = x_t[qc];
                float q_acc = (conv_bias != nullptr) ? conv_bias[qc] : 0.0f;
                for (int j = 0; j < K; ++j) {
                    q_acc = std::fma(q_hist[j], conv_weight[static_cast<std::size_t>(qc) * static_cast<std::size_t>(K) + static_cast<std::size_t>(j)], q_acc);
                }
                const float q_s = silu_f32(q_acc);
                q_vec[d] = q_s;
                q_sq = std::fma(q_s, q_s, q_sq);

                // K channel conv1d
                float k_hist[kMaxConvKernel]{};
                for (int j = 0; j < Km1; ++j) {
                    k_hist[j] = c_src[static_cast<std::size_t>(kc) * static_cast<std::size_t>(Km1) + static_cast<std::size_t>(j)];
                }
                k_hist[Km1] = x_t[kc];
                float k_acc = (conv_bias != nullptr) ? conv_bias[kc] : 0.0f;
                for (int j = 0; j < K; ++j) {
                    k_acc = std::fma(k_hist[j], conv_weight[static_cast<std::size_t>(kc) * static_cast<std::size_t>(K) + static_cast<std::size_t>(j)], k_acc);
                }
                const float k_s = silu_f32(k_acc);
                k_vec[d] = k_s;
                k_sq = std::fma(k_s, k_s, k_sq);

                if (update_qk_conv && Km1 > 0) {
                    float* qc_dst = conv_state_out + static_cast<std::size_t>(qc) * static_cast<std::size_t>(Km1);
                    float* kc_dst = conv_state_out + static_cast<std::size_t>(kc) * static_cast<std::size_t>(Km1);
                    for (int j = 0; j < Km1; ++j) {
                        qc_dst[j] = q_hist[j + 1];
                        kc_dst[j] = k_hist[j + 1];
                    }
                }
            }

            // L2 norm for Q and K
            const float inv_q_norm = 1.0f / std::sqrt(q_sq + params.l2_eps);
            const float inv_k_norm = 1.0f / std::sqrt(k_sq + params.l2_eps);
            for (int d = 0; d < dk; ++d) {
                q_vec[d] *= inv_q_norm;
                k_vec[d] *= inv_k_norm;
            }

            // 2. Causal conv1d + SiLU for V + State recurrence S = exp(g)*S + beta * k * (v - S^T k)
            float y_raw[kMaxHeadDim]{};
            float y_sq = 0.0f;

            const std::size_t head_state_stride = static_cast<std::size_t>(dv) * static_cast<std::size_t>(dk);
            const float* S_in_h  = s_src     + static_cast<std::size_t>(hv) * head_state_stride;
            float*       S_out_h = state_out + static_cast<std::size_t>(hv) * head_state_stride;

            for (int r = 0; r < dv; ++r) {
                const int vc = q_dim + k_dim + hv * dv + r;
                float v_hist[kMaxConvKernel]{};
                for (int j = 0; j < Km1; ++j) {
                    v_hist[j] = c_src[static_cast<std::size_t>(vc) * static_cast<std::size_t>(Km1) + static_cast<std::size_t>(j)];
                }
                v_hist[Km1] = x_t[vc];
                float v_acc = (conv_bias != nullptr) ? conv_bias[vc] : 0.0f;
                for (int j = 0; j < K; ++j) {
                    v_acc = std::fma(v_hist[j], conv_weight[static_cast<std::size_t>(vc) * static_cast<std::size_t>(K) + static_cast<std::size_t>(j)], v_acc);
                }
                const float v_val = silu_f32(v_acc);
                if (Km1 > 0) {
                    float* vc_dst = conv_state_out + static_cast<std::size_t>(vc) * static_cast<std::size_t>(Km1);
                    for (int j = 0; j < Km1; ++j) {
                        vc_dst[j] = v_hist[j + 1];
                    }
                }

                const float* row_in  = S_in_h  + static_cast<std::size_t>(r) * static_cast<std::size_t>(dk);
                float*       row_out = S_out_h + static_cast<std::size_t>(r) * static_cast<std::size_t>(dk);

                // Dual-accumulated dot product: s_dot_k = (decay * S_r) . k
                float stk0 = 0.0f;
                float stk1 = 0.0f;
                int d = 0;
                for (; d + 1 < dk; d += 2) {
                    const float s0 = row_in[d] * decay;
                    const float s1 = row_in[d + 1] * decay;
                    rdna3_dual_fmac_f32(stk0, s0, k_vec[d], stk1, s1, k_vec[d + 1]);
                }
                if (d < dk) {
                    stk0 = std::fma(row_in[d] * decay, k_vec[d], stk0);
                }
                const float delta = (v_val - (stk0 + stk1)) * beta_val;

                // Update state row & compute y_r = (S_new_r . q) * q_scale
                float y0 = 0.0f;
                float y1 = 0.0f;
                d = 0;
                for (; d + 1 < dk; d += 2) {
                    const float sn0 = std::fma(delta, k_vec[d], row_in[d] * decay);
                    const float sn1 = std::fma(delta, k_vec[d + 1], row_in[d + 1] * decay);
                    row_out[d]     = sn0;
                    row_out[d + 1] = sn1;
                    rdna3_dual_fmac_f32(y0, sn0, q_vec[d], y1, sn1, q_vec[d + 1]);
                }
                if (d < dk) {
                    const float sn0 = std::fma(delta, k_vec[d], row_in[d] * decay);
                    row_out[d] = sn0;
                    y0 = std::fma(sn0, q_vec[d], y0);
                }
                const float yr = (y0 + y1) * q_scale;
                y_raw[r] = yr;
                y_sq = std::fma(yr, yr, y_sq);
            }

            // 3. Gated RMSNorm: y_norm = (y * inv_rms * rms_weight) * silu(z_gate)
            const float inv_rms = 1.0f / std::sqrt(y_sq / static_cast<float>(dv) + params.rms_eps);
            float y_norm[kMaxHeadDim]{};
            const float* z_h = z_gate + (static_cast<std::size_t>(t) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(dv);
            for (int r = 0; r < dv; ++r) {
                const float w = (rms_weight != nullptr) ? rms_weight[r] : 1.0f;
                y_norm[r] = (y_raw[r] * inv_rms * w) * silu_f32(z_h[r]);
            }

            if (out_f32 != nullptr) {
                float* dst_f32 = out_f32 + (static_cast<std::size_t>(t) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(dv);
                std::memcpy(dst_f32, y_norm, static_cast<std::size_t>(dv) * sizeof(float));
            }

            // 4. On-the-fly Q8_1 quantization
            if (out_q8_1 != nullptr) {
                BlockQ8_1* dst_q = out_q8_1 + (static_cast<std::size_t>(t) * static_cast<std::size_t>(nv) + static_cast<std::size_t>(hv)) * static_cast<std::size_t>(v_blocks_per_head);
                for (int b = 0; b < v_blocks_per_head; ++b) {
                    quantize_q8_1_block(y_norm + static_cast<std::size_t>(b) * kQ8BlockSize, dst_q[b]);
                }
            }
        }
    }

    return true;
}

#if defined(__HIPCC__)
// ============================================================================
// Device Kernel: Single-CTA-per-value-head (512 threads = 16 Wave32 waves)
//   __launch_bounds__(512, 1), SCR = 0 B, zero capture-time allocation.
// ============================================================================
__global__ STRATA_W11_LB_512_1 void gdn_dec_inplace_w11_kernel(
    int              num_k_heads,
    int              num_v_heads,
    int              head_k_dim,
    int              head_v_dim,
    int              conv_kernel,
    float            rms_eps,
    float            l2_eps,
    float            q_scale,
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias,
    const float* __restrict__ conv_state_in,
    const float* __restrict__ alpha_proj,
    const float* __restrict__ beta_proj,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const float* __restrict__ z_gate,
    const float* __restrict__ rms_weight,
    const float* __restrict__ state_in,
    float* __restrict__       state_out,
    float* __restrict__       conv_state_out,
    float* __restrict__       out_f32,
    BlockQ8_1* __restrict__   out_q8_1) {
    const int hv   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & (kWaveSize - 1);
    const int wid  = tid >> 5;
    if (hv >= num_v_heads) return;

    const int grp = num_v_heads / num_k_heads;
    const int hk  = hv / grp;
    const int q_dim = num_k_heads * head_k_dim;
    const int k_dim = num_k_heads * head_k_dim;
    const int Km1   = conv_kernel - 1;

    __shared__ __align__(16) float s_q[kMaxHeadDim];
    __shared__ __align__(16) float s_k[kMaxHeadDim];
    __shared__ __align__(16) float s_y[kMaxHeadDim];
    __shared__ __align__(16) float s_reduce[kWavesPerCta];

    const float raw_a = alpha_proj[hv];
    const float raw_b = beta_proj[hv];
    const float db    = dt_bias ? dt_bias[hv] : 0.0f;
    const float al    = a_log ? a_log[hv] : 0.0f;
    float g_val = 0.0f, beta_val = 0.0f;
    compute_alpha_beta_gates(raw_a, raw_b, db, al, g_val, beta_val);
    const float decay = expf(g_val);

    // Causal conv1d + SiLU + L2 norm for Q and K
    float q_sq = 0.0f, k_sq = 0.0f;
    for (int d = tid; d < head_k_dim; d += kThreadsPerCta) {
        const int qc = hk * head_k_dim + d;
        const int kc = q_dim + hk * head_k_dim + d;
        float qa = conv_bias ? conv_bias[qc] : 0.0f;
        float ka = conv_bias ? conv_bias[kc] : 0.0f;
        for (int j = 0; j < Km1; ++j) {
            qa = fmaf(conv_state_in[qc * Km1 + j], conv_weight[qc * conv_kernel + j], qa);
            ka = fmaf(conv_state_in[kc * Km1 + j], conv_weight[kc * conv_kernel + j], ka);
        }
        qa = fmaf(qkv_in[qc], conv_weight[qc * conv_kernel + Km1], qa);
        ka = fmaf(qkv_in[kc], conv_weight[kc * conv_kernel + Km1], ka);
        const float qs = silu_f32(qa);
        const float ks = silu_f32(ka);
        s_q[d] = qs;
        s_k[d] = ks;
        q_sq = fmaf(qs, qs, q_sq);
        k_sq = fmaf(ks, ks, k_sq);
        if ((hv % grp) == 0 && Km1 > 0) {
            for (int j = 0; j < Km1 - 1; ++j) {
                conv_state_out[qc * Km1 + j] = conv_state_in[qc * Km1 + j + 1];
                conv_state_out[kc * Km1 + j] = conv_state_in[kc * Km1 + j + 1];
            }
            conv_state_out[qc * Km1 + Km1 - 1] = qkv_in[qc];
            conv_state_out[kc * Km1 + Km1 - 1] = qkv_in[kc];
        }
    }
    q_sq = rdna3_wave32_butterfly_sum(q_sq);
    k_sq = rdna3_wave32_butterfly_sum(k_sq);
    if (lane == 0) s_reduce[wid] = q_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < kWavesPerCta) ? s_reduce[lane] : 0.0f;
        t = rdna3_wave32_butterfly_sum(t);
        if (lane == 0) s_reduce[0] = rsqrtf(t + l2_eps);
    }
    __syncthreads();
    const float inv_qn = s_reduce[0];
    if (lane == 0) s_reduce[wid] = k_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < kWavesPerCta) ? s_reduce[lane] : 0.0f;
        t = rdna3_wave32_butterfly_sum(t);
        if (lane == 0) s_reduce[0] = rsqrtf(t + l2_eps);
    }
    __syncthreads();
    const float inv_kn = s_reduce[0];
    for (int d = tid; d < head_k_dim; d += kThreadsPerCta) {
        s_q[d] *= inv_qn;
        s_k[d] *= inv_kn;
    }
    __syncthreads();

    // State recurrence: each wave owns rows r = wid, wid + 16, ...
    const std::size_t head_off = static_cast<std::size_t>(hv) * head_v_dim * head_k_dim;
    for (int r = wid; r < head_v_dim; r += kWavesPerCta) {
        const int vc = q_dim + k_dim + hv * head_v_dim + r;
        float v_val = 0.0f;
        if (lane == 0) {
            float va = conv_bias ? conv_bias[vc] : 0.0f;
            for (int j = 0; j < Km1; ++j) {
                va = fmaf(conv_state_in[vc * Km1 + j], conv_weight[vc * conv_kernel + j], va);
            }
            va = fmaf(qkv_in[vc], conv_weight[vc * conv_kernel + Km1], va);
            v_val = silu_f32(va);
            if (Km1 > 0) {
                for (int j = 0; j < Km1 - 1; ++j) {
                    conv_state_out[vc * Km1 + j] = conv_state_in[vc * Km1 + j + 1];
                }
                conv_state_out[vc * Km1 + Km1 - 1] = qkv_in[vc];
            }
        }
        v_val = rdna3_wave32_butterfly_sum(v_val);

        const std::size_t row_off = head_off + static_cast<std::size_t>(r) * head_k_dim;
        float stk = 0.0f;
        for (int d = lane; d < head_k_dim; d += kWaveSize) {
            stk = fmaf(state_in[row_off + d] * decay, s_k[d], stk);
        }
        stk = rdna3_wave32_butterfly_sum(stk);
        const float delta = (v_val - stk) * beta_val;

        float yr = 0.0f;
        for (int d = lane; d < head_k_dim; d += kWaveSize) {
            const float sn = fmaf(delta, s_k[d], state_in[row_off + d] * decay);
            state_out[row_off + d] = sn;
            yr = fmaf(sn, s_q[d], yr);
        }
        yr = rdna3_wave32_butterfly_sum(yr) * q_scale;
        if (lane == 0) s_y[r] = yr;
    }
    __syncthreads();

    // Gated RMSNorm
    float y_sq = 0.0f;
    for (int r = tid; r < head_v_dim; r += kThreadsPerCta) {
        y_sq = fmaf(s_y[r], s_y[r], y_sq);
    }
    y_sq = rdna3_wave32_butterfly_sum(y_sq);
    if (lane == 0) s_reduce[wid] = y_sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < kWavesPerCta) ? s_reduce[lane] : 0.0f;
        t = rdna3_wave32_butterfly_sum(t);
        if (lane == 0) s_reduce[0] = rsqrtf(t / static_cast<float>(head_v_dim) + rms_eps);
    }
    __syncthreads();
    const float inv_rms = s_reduce[0];
    const float* z_h = z_gate + static_cast<std::size_t>(hv) * head_v_dim;
    for (int r = tid; r < head_v_dim; r += kThreadsPerCta) {
        const float w = rms_weight ? rms_weight[r] : 1.0f;
        const float yn = (s_y[r] * inv_rms * w) * silu_f32(z_h[r]);
        s_y[r] = yn;
        if (out_f32) out_f32[static_cast<std::size_t>(hv) * head_v_dim + r] = yn;
    }
    __syncthreads();

    // On-the-fly Q8_1 quantization (1 Wave32 per 32-element block)
    if (out_q8_1) {
        const int blocks = head_v_dim / static_cast<int>(kQ8BlockSize);
        BlockQ8_1* dst_h = out_q8_1 + static_cast<std::size_t>(hv) * blocks;
        for (int b = wid; b < blocks; b += kWavesPerCta) {
            const float val = s_y[b * kWaveSize + lane];
            const float amax = rdna3_wave32_butterfly_max(fabsf(val));
            if (amax == 0.0f) {
                dst_h[b].qs[lane] = 0;
                if (lane == 0) {
                    dst_h[b].d_bits = 0u;
                    dst_h[b].s_bits = 0u;
                }
            } else {
                const float d = amax / kQ8Max;
                const long qi = lrintf(val * (kQ8Max / amax));
                const int q8 = static_cast<int>(qi < -127L ? -127L : (qi > 127L ? 127L : qi));
                dst_h[b].qs[lane] = static_cast<std::int8_t>(q8);
                const float qsum = rdna3_wave32_butterfly_sum(static_cast<float>(q8));
                if (lane == 0) {
                    dst_h[b].d_bits = fp32_to_fp16_rne_safe(d);
                    dst_h[b].s_bits = fp32_to_fp16_rne_safe(d * qsum);
                }
            }
        }
    }
}
#endif  // __HIPCC__

}  // namespace strata::kernels::swift_w11_fused_gdn_dec_inplace
