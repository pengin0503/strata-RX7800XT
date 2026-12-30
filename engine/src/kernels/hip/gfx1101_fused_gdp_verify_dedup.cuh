// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// engine/src/kernels/hip/gfx1101_fused_gdp_verify_dedup.cuh
//
// Track 2: Port of Strata 0.2.36 ncx/hip Fused GDP T=1..8 & Dedup Verify Experts
// for AMD RX 7800 XT (gfx1101, Wave32, Linux ROCm 10.2).
//
// Upstream reference:
//   Niko1221/Strata commit 25e8ab62c12e20efdb6362ab5cb7b2ba54a91278
//     - engine/src/nemochonk/ncx/ncx_hip_trunk.cuh (k_hip_gdp_fused)
//     - engine/src/nemochonk/ncx/ncx_hip_experts_dedup.cuh (k_group_verify_hip, dedup plan)
//
// Locked constraints satisfied:
//   - Header-only HIP/C++20 with host-compilable reference path
//   - Namespace: strata::hip_gfx1101
//   - Wave32 (32 lanes) fused GDP recurrence for T=1..8 verify tokens
//   - ZERO raw v_dot4_i32_i8 inline asm
//   - ZERO static float* s_scratch
//   - ZERO hipMalloc during HIP-Graph capture (all plans/buffers caller-owned)
//   - SCR = 0 B design, zero LDS bank conflicts
//   - GPU device kernels guarded by #if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::hip_gfx1101 {

// ============================================================================
// Architecture & Kernel Constants (RX 7800 XT gfx1101, Wave32)
// ============================================================================

#ifndef STRATA_HIP_GFX1101_KWAVESIZE_DEFINED
#define STRATA_HIP_GFX1101_KWAVESIZE_DEFINED
inline constexpr int kWaveSize = 32;
#endif
inline constexpr int kBlockThreads = 256;
inline constexpr int kWarpsPerBlock = kBlockThreads / kWaveSize;  // 8

// Fused GDP dimensions (matching upstream Strata 0.2.36 ncx_hip_trunk.cuh)
inline constexpr int kGdpDk = 128;
inline constexpr int kGdpDv = 64;
inline constexpr int kGdpNhh = 3;  // 3-Householder / rank-3 recurrence steps
inline constexpr int kGdpRpw = kGdpDv / kWarpsPerBlock;  // 8 rows of V per warp
inline constexpr int kGdpNq = kGdpDk;                    // 128
inline constexpr int kGdpNk = kGdpNhh * kGdpDk;          // 384
inline constexpr int kGdpNv = kGdpNhh * kGdpDv;          // 192
inline constexpr int kGdpConvChannels = kGdpNq + kGdpNk + kGdpNv;  // 704
inline constexpr int kGdpConvKernelSize = 4;
inline constexpr int kGdpConvStateLen = 3;
inline constexpr int kGdpMaxT = 8;

// Verify expert deduplication constants (T=1..8, K=8 -> up to 64 slots)
inline constexpr int kMaxVerifyTokens = 8;
inline constexpr int kMaxExpertsPerToken = 8;
inline constexpr int kMaxVerifySlots = kMaxVerifyTokens * kMaxExpertsPerToken;  // 64

// Scratch byte budget invariant (0 B global scratch allocated inside kernels)
inline constexpr std::size_t kKernelScratchBytes = 0u;

// Packed fused_in stride helper for a given number of heads H.
inline constexpr int gdp_fused_stride(int H) noexcept {
    constexpr int per_head = kGdpNq + kGdpNk + kGdpNv + kGdpDv + 1 + kGdpNhh;
    return H > 0 && H <= INT32_MAX / per_head ? H * per_head : 0;
}

// ============================================================================
// Portable Host/Device Math Helpers
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#define STRATA_GFX1101_HD __host__ __device__ __forceinline__
#define STRATA_GFX1101_D __device__ __forceinline__
#else
#define STRATA_GFX1101_HD inline
#define STRATA_GFX1101_D inline
#endif

STRATA_GFX1101_HD float gdp_sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

STRATA_GFX1101_HD float gdp_silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

STRATA_GFX1101_HD float gdp_softplus_f32(float x) noexcept {
    return (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
}

// ============================================================================
// VerifyExpertDedupPlan (T=1..8, K=8, up to 64 slots, SCR=0 B, zero hipMalloc)
// ============================================================================

struct VerifyExpertDedupPlan {
    int32_t num_tokens = 0;                                    // T in [0, 8]
    int32_t experts_per_token = 0;                             // K in [0, 8]
    int32_t total_slots = 0;                                   // T * K <= 64
    int32_t valid_slots = 0;                                   // count of slots with expert_id >= 0
    int32_t unique_count = 0;                                  // U in [0, valid_slots]
    int32_t max_group_size = 0;                                // max multiplicity of any unique expert

    // Compact unique expert ID list: valid indices [0, unique_count).
    std::array<int32_t, kMaxVerifySlots> unique_experts{};

    // Inverse gather table: slot = t * K + k -> unique_idx in [0, unique_count), or -1 if invalid.
    std::array<int32_t, kMaxVerifySlots> slot_to_unique{};

    // Multiplicity of each unique expert u in [0, unique_count).
    std::array<int32_t, kMaxVerifySlots> group_counts{};

    // CSR offsets into group_slots: expert u owns group_slots[group_offsets[u] .. group_offsets[u+1]).
    std::array<int32_t, kMaxVerifySlots + 1> group_offsets{};

    // Compact list of (t * K + k) slot indices grouped by unique expert ID.
    std::array<int32_t, kMaxVerifySlots> group_slots{};

    // Fraction of expert weight loads eliminated: 1.0 - (U / valid_slots).
    constexpr float bandwidth_saving_ratio() const noexcept {
        if (valid_slots <= 0) return 0.0f;
        return 1.0f - static_cast<float>(unique_count) / static_cast<float>(valid_slots);
    }

    // Reconstruct the expert ID at (token, k) via the inverse gather table.
    constexpr int32_t reconstruct_expert(int32_t token, int32_t k) const noexcept {
        if (token < 0 || token >= num_tokens || k < 0 || k >= experts_per_token) return -1;
        const int32_t slot = token * experts_per_token + k;
        const int32_t u = slot_to_unique[static_cast<std::size_t>(slot)];
        if (u < 0 || u >= unique_count) return -1;
        return unique_experts[static_cast<std::size_t>(u)];
    }
};

// Host-compilable deterministic dedup plan builder (O(N^2), N <= 64, zero allocation).
// Negative expert IDs are treated as masked/invalid padding slots (mapped to -1).
inline bool build_verify_expert_dedup_plan(
    const int32_t* expert_ids,
    int32_t num_tokens,
    int32_t experts_per_token,
    VerifyExpertDedupPlan& out_plan) noexcept {
    if (expert_ids == nullptr && num_tokens > 0 && experts_per_token > 0) return false;
    if (num_tokens < 0 || num_tokens > kMaxVerifyTokens) return false;
    if (experts_per_token < 0 || experts_per_token > kMaxExpertsPerToken) return false;

    const int32_t total = num_tokens * experts_per_token;
    if (total > kMaxVerifySlots) return false;

    out_plan.num_tokens = num_tokens;
    out_plan.experts_per_token = experts_per_token;
    out_plan.total_slots = total;
    out_plan.valid_slots = 0;
    out_plan.unique_count = 0;
    out_plan.max_group_size = 0;

    for (int32_t i = 0; i < kMaxVerifySlots; ++i) {
        out_plan.unique_experts[static_cast<std::size_t>(i)] = -1;
        out_plan.slot_to_unique[static_cast<std::size_t>(i)] = -1;
        out_plan.group_counts[static_cast<std::size_t>(i)] = 0;
        out_plan.group_offsets[static_cast<std::size_t>(i)] = 0;
        out_plan.group_slots[static_cast<std::size_t>(i)] = -1;
    }
    out_plan.group_offsets[static_cast<std::size_t>(kMaxVerifySlots)] = 0;

    // Pass 1: Assign unique indices in deterministic first-seen order.
    int32_t u_count = 0;
    int32_t v_count = 0;
    for (int32_t s = 0; s < total; ++s) {
        const int32_t e = expert_ids[s];
        if (e < 0) {
            out_plan.slot_to_unique[static_cast<std::size_t>(s)] = -1;
            continue;
        }
        ++v_count;
        int32_t found = -1;
        for (int32_t u = 0; u < u_count; ++u) {
            if (out_plan.unique_experts[static_cast<std::size_t>(u)] == e) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found = u_count++;
            out_plan.unique_experts[static_cast<std::size_t>(found)] = e;
        }
        out_plan.slot_to_unique[static_cast<std::size_t>(s)] = found;
        out_plan.group_counts[static_cast<std::size_t>(found)] += 1;
    }

    out_plan.valid_slots = v_count;
    out_plan.unique_count = u_count;

    // Pass 2: Build CSR offsets and track max group multiplicity.
    int32_t running = 0;
    int32_t max_grp = 0;
    for (int32_t u = 0; u < u_count; ++u) {
        out_plan.group_offsets[static_cast<std::size_t>(u)] = running;
        const int32_t cnt = out_plan.group_counts[static_cast<std::size_t>(u)];
        running += cnt;
        if (cnt > max_grp) max_grp = cnt;
    }
    out_plan.group_offsets[static_cast<std::size_t>(u_count)] = running;
    out_plan.max_group_size = max_grp;

    // Pass 3: Scatter slot indices into CSR group_slots.
    std::array<int32_t, kMaxVerifySlots> write_cursor{};
    for (int32_t u = 0; u < u_count; ++u) {
        write_cursor[static_cast<std::size_t>(u)] =
            out_plan.group_offsets[static_cast<std::size_t>(u)];
    }
    for (int32_t s = 0; s < total; ++s) {
        const int32_t u = out_plan.slot_to_unique[static_cast<std::size_t>(s)];
        if (u >= 0) {
            const int32_t pos = write_cursor[static_cast<std::size_t>(u)]++;
            out_plan.group_slots[static_cast<std::size_t>(pos)] = s;
        }
    }

    return true;
}

// Convenience overload with explicit default K=8.
inline bool build_verify_expert_dedup_plan_k8(
    const int32_t* expert_ids,
    int32_t num_tokens,
    VerifyExpertDedupPlan& out_plan) noexcept {
    return build_verify_expert_dedup_plan(
        expert_ids, num_tokens, kMaxExpertsPerToken, out_plan);
}

// ============================================================================
// Host Reference: Sequential Scalar GDP T=1 Step & Fused T=1..8 Loop (FP32)
// ============================================================================

// Executes exactly ONE token step (scalar sequential reference).
// Layouts:
//   row_in:    [gdp_fused_stride(H)] = [q(H*128), k(H*384), v(H*192), gate(H*64), decay(H), beta(H*3)]
//   q_st:      [H*128, 3], q_w: [H*128, 4]
//   k_st:      [H*384, 3], k_w: [H*384, 4]
//   v_st:      [H*192, 3], v_w: [H*192, 4]
//   A_log:     [H], dt_bias: [H]
//   ssm_state: [H, 64, 128]
//   o_norm_w:  [H, 64]
//   out_row:   [H, 64]
inline void gdp_step_scalar_ref_f32(
    const float* row_in,
    float* q_st, const float* q_w,
    float* k_st, const float* k_w,
    float* v_st, const float* v_w,
    const float* A_log, const float* dt_bias,
    float* ssm_state,
    const float* o_norm_w,
    float* out_row,
    int H,
    float decay_lower_bound,
    float eps) noexcept {
    if (!gdp_fused_stride(H) || !row_in || !q_st || !q_w || !k_st || !k_w ||
        !v_st || !v_w || !A_log || !dt_bias || !ssm_state || !o_norm_w || !out_row) return;
    const int dq = H * kGdpNq;
    const int dk = H * kGdpNk;
    const int dv = H * kGdpNv;
    const int dg = H * kGdpDv;
    const int dd = H;

    const float* q_in = row_in;
    const float* k_in = row_in + dq;
    const float* v_in = row_in + dq + dk;
    const float* gate = row_in + dq + dk + dv;
    const float* decay_raw = row_in + dq + dk + dv + dg;
    const float* beta_raw = row_in + dq + dk + dv + dg + dd;

    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kGdpDk));

    std::array<float, kGdpNq> q_conv{};
    std::array<float, kGdpNk> k_conv{};
    std::array<float, kGdpNv> v_conv{};
    std::array<float, kGdpDv> o_head{};
    std::array<float, kGdpDv> g_head{};

    for (int h = 0; h < H; ++h) {
        // 1. Causal depthwise conv1d (K=4, state=3) + SiLU for Q, K, V
        for (int ch = 0; ch < kGdpNq; ++ch) {
            const int c = h * kGdpNq + ch;
            float* st = q_st + static_cast<std::size_t>(c) * kGdpConvStateLen;
            const float* w = q_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
            const float x = q_in[c];
            const float y = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3];
            q_conv[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
            st[0] = st[1];
            st[1] = st[2];
            st[2] = x;
        }
        for (int ch = 0; ch < kGdpNk; ++ch) {
            const int c = h * kGdpNk + ch;
            float* st = k_st + static_cast<std::size_t>(c) * kGdpConvStateLen;
            const float* w = k_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
            const float x = k_in[c];
            const float y = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3];
            k_conv[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
            st[0] = st[1];
            st[1] = st[2];
            st[2] = x;
        }
        for (int ch = 0; ch < kGdpNv; ++ch) {
            const int c = h * kGdpNv + ch;
            float* st = v_st + static_cast<std::size_t>(c) * kGdpConvStateLen;
            const float* w = v_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
            const float x = v_in[c];
            const float y = st[0] * w[0] + st[1] * w[1] + st[2] * w[2] + x * w[3];
            v_conv[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
            st[0] = st[1];
            st[1] = st[2];
            st[2] = x;
        }

        // 2. State decay
        float* s = ssm_state + static_cast<std::size_t>(h) * kGdpDv * kGdpDk;
        const float neg_exp_a = -std::exp(A_log[h]);
        const float d_in = decay_raw[h] + dt_bias[h];
        const float exponent = neg_exp_a * gdp_softplus_f32(d_in);
        const float decay_f = std::exp(exponent > decay_lower_bound ? exponent : decay_lower_bound);
        for (int i = 0; i < kGdpDv * kGdpDk; ++i) {
            s[i] *= decay_f;
        }

        // 3. 3-Householder DeltaNet recurrence update
        for (int hh = 0; hh < kGdpNhh; ++hh) {
            const float* kh = k_conv.data() + hh * kGdpDk;
            const float* vh = v_conv.data() + hh * kGdpDv;
            float ksq = 0.0f;
            for (int d = 0; d < kGdpDk; ++d) ksq += kh[d] * kh[d];
            const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
            const float beta_f = gdp_sigmoid_f32(beta_raw[h * kGdpNhh + hh]);

            for (int r = 0; r < kGdpDv; ++r) {
                float* sr = s + static_cast<std::size_t>(r) * kGdpDk;
                float kv = 0.0f;
                for (int d = 0; d < kGdpDk; ++d) kv += sr[d] * (kh[d] * kinv);
                const float delta = (vh[r] - kv) * beta_f;
                for (int d = 0; d < kGdpDk; ++d) sr[d] += delta * (kh[d] * kinv);
            }
        }

        // 4. Query projection
        float qsq = 0.0f;
        for (int d = 0; d < kGdpDk; ++d) qsq += q_conv[static_cast<std::size_t>(d)] * q_conv[static_cast<std::size_t>(d)];
        const float qinv = (1.0f / std::sqrt(qsq + 1e-6f)) * q_scale;
        for (int r = 0; r < kGdpDv; ++r) {
            const float* sr = s + static_cast<std::size_t>(r) * kGdpDk;
            float acc = 0.0f;
            for (int d = 0; d < kGdpDk; ++d) acc += sr[d] * (q_conv[static_cast<std::size_t>(d)] * qinv);
            o_head[static_cast<std::size_t>(r)] = acc;
        }

        // 5. Gated RMSNorm output
        float gsq = 0.0f;
        for (int r = 0; r < kGdpDv; ++r) {
            const float g = o_head[static_cast<std::size_t>(r)] *
                            gdp_silu_f32(gate[static_cast<std::size_t>(h) * kGdpDv + r]);
            g_head[static_cast<std::size_t>(r)] = g;
            gsq += g * g;
        }
        const float inv_rms = 1.0f / std::sqrt(gsq / static_cast<float>(kGdpDv) + eps);
        for (int r = 0; r < kGdpDv; ++r) {
            const std::size_t idx = static_cast<std::size_t>(h) * kGdpDv + r;
            out_row[idx] = g_head[static_cast<std::size_t>(r)] * inv_rms * o_norm_w[idx];
        }
    }
}

// Host-compilable fused GDP T=1..8 reference mirroring the GPU kernel's register-state
// loop (load SSM + conv1d shift-registers ONCE, loop t=0..T-1, store ONCE, optional history).
inline bool fused_gdp_t1_to_8_ref_f32(
    const float* fused_in,
    int T,
    float* q_st, const float* q_w,
    float* k_st, const float* k_w,
    float* v_st, const float* v_w,
    const float* A_log, const float* dt_bias,
    float* ssm_state,
    const float* o_norm_w,
    float* out,
    int H,
    float decay_lower_bound,
    float eps,
    float* q_hist = nullptr,
    float* k_hist = nullptr,
    float* v_hist = nullptr,
    float* ssm_hist = nullptr) noexcept {
    if (T < 1 || T > kGdpMaxT || !gdp_fused_stride(H) || !fused_in ||
        !q_st || !q_w || !k_st || !k_w || !v_st || !v_w || !A_log || !dt_bias ||
        !ssm_state || !o_norm_w || !out) return false;

    const int dq = H * kGdpNq;
    const int dk = H * kGdpNk;
    const int dv = H * kGdpNv;
    const int dg = H * kGdpDv;
    const int dd = H;
    const int stride = gdp_fused_stride(H);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(kGdpDk));

    std::array<float, kGdpNq * kGdpConvStateLen> q_reg{};
    std::array<float, kGdpNk * kGdpConvStateLen> k_reg{};
    std::array<float, kGdpNv * kGdpConvStateLen> v_reg{};
    std::array<float, kGdpDv * kGdpDk> s_reg{};
    std::array<float, kGdpNq> s_q{};
    std::array<float, kGdpNk> s_k{};
    std::array<float, kGdpNv> s_v{};
    std::array<float, kGdpDv> s_o{};
    std::array<float, kGdpDv> s_g{};

    for (int h = 0; h < H; ++h) {
        // Load conv1d shift-registers & SSM state ONCE per head.
        for (int ch = 0; ch < kGdpNq; ++ch) {
            const float* src = q_st + static_cast<std::size_t>(h * kGdpNq + ch) * kGdpConvStateLen;
            q_reg[static_cast<std::size_t>(ch * 3 + 0)] = src[0];
            q_reg[static_cast<std::size_t>(ch * 3 + 1)] = src[1];
            q_reg[static_cast<std::size_t>(ch * 3 + 2)] = src[2];
        }
        for (int ch = 0; ch < kGdpNk; ++ch) {
            const float* src = k_st + static_cast<std::size_t>(h * kGdpNk + ch) * kGdpConvStateLen;
            k_reg[static_cast<std::size_t>(ch * 3 + 0)] = src[0];
            k_reg[static_cast<std::size_t>(ch * 3 + 1)] = src[1];
            k_reg[static_cast<std::size_t>(ch * 3 + 2)] = src[2];
        }
        for (int ch = 0; ch < kGdpNv; ++ch) {
            const float* src = v_st + static_cast<std::size_t>(h * kGdpNv + ch) * kGdpConvStateLen;
            v_reg[static_cast<std::size_t>(ch * 3 + 0)] = src[0];
            v_reg[static_cast<std::size_t>(ch * 3 + 1)] = src[1];
            v_reg[static_cast<std::size_t>(ch * 3 + 2)] = src[2];
        }

        float* s_global = ssm_state + static_cast<std::size_t>(h) * kGdpDv * kGdpDk;
        for (int i = 0; i < kGdpDv * kGdpDk; ++i) {
            s_reg[static_cast<std::size_t>(i)] = s_global[i];
        }

        const float neg_exp_a = -std::exp(A_log[h]);
        const float bias_h = dt_bias[h];

        // Fused token loop (Wave32 reduction order mirrored: 4-wide lanes with xor butterfly)
        for (int t = 0; t < T; ++t) {
            const float* row = fused_in + static_cast<std::size_t>(t) * stride;
            const float* q_in = row;
            const float* k_in = row + dq;
            const float* v_in = row + dq + dk;
            const float* gate = row + dq + dk + dv;
            const float* decay_raw = row + dq + dk + dv + dg;
            const float* beta_raw = row + dq + dk + dv + dg + dd;

            for (int ch = 0; ch < kGdpNq; ++ch) {
                const int c = h * kGdpNq + ch;
                const float* w = q_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
                float& c0 = q_reg[static_cast<std::size_t>(ch * 3 + 0)];
                float& c1 = q_reg[static_cast<std::size_t>(ch * 3 + 1)];
                float& c2 = q_reg[static_cast<std::size_t>(ch * 3 + 2)];
                const float x = q_in[c];
                const float y = std::fma(c0, w[0], std::fma(c1, w[1], std::fma(c2, w[2], x * w[3])));
                s_q[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
                c0 = c1;
                c1 = c2;
                c2 = x;
                if (q_hist != nullptr) {
                    float* ht = q_hist + (static_cast<std::size_t>(t) * dq + c) * kGdpConvStateLen;
                    ht[0] = c0; ht[1] = c1; ht[2] = c2;
                }
            }
            for (int ch = 0; ch < kGdpNk; ++ch) {
                const int c = h * kGdpNk + ch;
                const float* w = k_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
                float& c0 = k_reg[static_cast<std::size_t>(ch * 3 + 0)];
                float& c1 = k_reg[static_cast<std::size_t>(ch * 3 + 1)];
                float& c2 = k_reg[static_cast<std::size_t>(ch * 3 + 2)];
                const float x = k_in[c];
                const float y = std::fma(c0, w[0], std::fma(c1, w[1], std::fma(c2, w[2], x * w[3])));
                s_k[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
                c0 = c1;
                c1 = c2;
                c2 = x;
                if (k_hist != nullptr) {
                    float* ht = k_hist + (static_cast<std::size_t>(t) * dk + c) * kGdpConvStateLen;
                    ht[0] = c0; ht[1] = c1; ht[2] = c2;
                }
            }
            for (int ch = 0; ch < kGdpNv; ++ch) {
                const int c = h * kGdpNv + ch;
                const float* w = v_w + static_cast<std::size_t>(c) * kGdpConvKernelSize;
                float& c0 = v_reg[static_cast<std::size_t>(ch * 3 + 0)];
                float& c1 = v_reg[static_cast<std::size_t>(ch * 3 + 1)];
                float& c2 = v_reg[static_cast<std::size_t>(ch * 3 + 2)];
                const float x = v_in[c];
                const float y = std::fma(c0, w[0], std::fma(c1, w[1], std::fma(c2, w[2], x * w[3])));
                s_v[static_cast<std::size_t>(ch)] = gdp_silu_f32(y);
                c0 = c1;
                c1 = c2;
                c2 = x;
                if (v_hist != nullptr) {
                    float* ht = v_hist + (static_cast<std::size_t>(t) * dv + c) * kGdpConvStateLen;
                    ht[0] = c0; ht[1] = c1; ht[2] = c2;
                }
            }

            const float d_in = decay_raw[h] + bias_h;
            const float exponent = neg_exp_a * gdp_softplus_f32(d_in);
            const float decay_f = std::exp(exponent > decay_lower_bound ? exponent : decay_lower_bound);
            for (int i = 0; i < kGdpDv * kGdpDk; ++i) {
                s_reg[static_cast<std::size_t>(i)] *= decay_f;
            }

            // Wave32 butterfly emulation for 32-lane x 4-element reductions
            auto wave32_sum = [](std::array<float, kWaveSize> lanes) noexcept -> float {
                for (int off = 16; off > 0; off >>= 1) {
                    std::array<float, kWaveSize> next{};
                    for (int l = 0; l < static_cast<int>(kWaveSize); ++l) {
                        next[static_cast<std::size_t>(l)] =
                            lanes[static_cast<std::size_t>(l)] +
                            lanes[static_cast<std::size_t>(l ^ off)];
                    }
                    lanes = next;
                }
                return lanes[0];
            };

            for (int hh = 0; hh < kGdpNhh; ++hh) {
                const float* kh = s_k.data() + hh * kGdpDk;
                const float* vh = s_v.data() + hh * kGdpDv;
                std::array<float, kWaveSize> k_lanes{};
                for (int l = 0; l < static_cast<int>(kWaveSize); ++l) {
                    const float x0 = kh[l * 4 + 0];
                    const float x1 = kh[l * 4 + 1];
                    const float x2 = kh[l * 4 + 2];
                    const float x3 = kh[l * 4 + 3];
                    k_lanes[static_cast<std::size_t>(l)] = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
                }
                const float kinv = 1.0f / std::sqrt(wave32_sum(k_lanes) + 1e-6f);
                const float beta_f = gdp_sigmoid_f32(beta_raw[h * kGdpNhh + hh]);

                for (int r = 0; r < kGdpDv; ++r) {
                    float* sr = s_reg.data() + static_cast<std::size_t>(r) * kGdpDk;
                    std::array<float, kWaveSize> kv_lanes{};
                    for (int l = 0; l < static_cast<int>(kWaveSize); ++l) {
                        const int base = l * 4;
                        kv_lanes[static_cast<std::size_t>(l)] =
                            sr[base + 0] * (kh[base + 0] * kinv) +
                            sr[base + 1] * (kh[base + 1] * kinv) +
                            sr[base + 2] * (kh[base + 2] * kinv) +
                            sr[base + 3] * (kh[base + 3] * kinv);
                    }
                    const float delta = (vh[r] - wave32_sum(kv_lanes)) * beta_f;
                    for (int d = 0; d < kGdpDk; ++d) {
                        sr[d] = std::fma(delta, kh[d] * kinv, sr[d]);
                    }
                }
            }

            std::array<float, kWaveSize> q_lanes{};
            for (int l = 0; l < static_cast<int>(kWaveSize); ++l) {
                const float x0 = s_q[static_cast<std::size_t>(l * 4 + 0)];
                const float x1 = s_q[static_cast<std::size_t>(l * 4 + 1)];
                const float x2 = s_q[static_cast<std::size_t>(l * 4 + 2)];
                const float x3 = s_q[static_cast<std::size_t>(l * 4 + 3)];
                q_lanes[static_cast<std::size_t>(l)] = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
            }
            const float qinv = (1.0f / std::sqrt(wave32_sum(q_lanes) + 1e-6f)) * q_scale;

            for (int r = 0; r < kGdpDv; ++r) {
                const float* sr = s_reg.data() + static_cast<std::size_t>(r) * kGdpDk;
                std::array<float, kWaveSize> o_lanes{};
                for (int l = 0; l < static_cast<int>(kWaveSize); ++l) {
                    const int base = l * 4;
                    o_lanes[static_cast<std::size_t>(l)] =
                        sr[base + 0] * (s_q[static_cast<std::size_t>(base + 0)] * qinv) +
                        sr[base + 1] * (s_q[static_cast<std::size_t>(base + 1)] * qinv) +
                        sr[base + 2] * (s_q[static_cast<std::size_t>(base + 2)] * qinv) +
                        sr[base + 3] * (s_q[static_cast<std::size_t>(base + 3)] * qinv);
                }
                s_o[static_cast<std::size_t>(r)] = wave32_sum(o_lanes);
            }

            if (ssm_hist != nullptr) {
                float* sh = ssm_hist + (static_cast<std::size_t>(t) * H + h) * kGdpDv * kGdpDk;
                for (int i = 0; i < kGdpDv * kGdpDk; ++i) {
                    sh[i] = s_reg[static_cast<std::size_t>(i)];
                }
            }

            // Gated RMSNorm with 2-warp Wave32 partial sum emulation (matching s_w[0] + s_w[1])
            std::array<float, kWaveSize> w0_lanes{};
            std::array<float, kWaveSize> w1_lanes{};
            for (int r = 0; r < kGdpDv; ++r) {
                const std::size_t idx = static_cast<std::size_t>(h) * kGdpDv + r;
                const float g = s_o[static_cast<std::size_t>(r)] * gdp_silu_f32(gate[idx]);
                s_g[static_cast<std::size_t>(r)] = g;
                if (r < static_cast<int>(kWaveSize)) {
                    w0_lanes[static_cast<std::size_t>(r)] = g * g;
                } else {
                    w1_lanes[static_cast<std::size_t>(r - static_cast<int>(kWaveSize))] = g * g;
                }
            }
            const float sum_sq = wave32_sum(w0_lanes) + wave32_sum(w1_lanes);
            const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(kGdpDv) + eps);
            for (int r = 0; r < kGdpDv; ++r) {
                const std::size_t idx = static_cast<std::size_t>(h) * kGdpDv + r;
                out[static_cast<std::size_t>(t) * dg + idx] =
                    s_g[static_cast<std::size_t>(r)] * inv_rms * o_norm_w[idx];
            }
        }

        // Store final SSM + conv1d states ONCE after all T tokens.
        for (int i = 0; i < kGdpDv * kGdpDk; ++i) {
            s_global[i] = s_reg[static_cast<std::size_t>(i)];
        }
        for (int ch = 0; ch < kGdpNq; ++ch) {
            float* dst = q_st + static_cast<std::size_t>(h * kGdpNq + ch) * kGdpConvStateLen;
            dst[0] = q_reg[static_cast<std::size_t>(ch * 3 + 0)];
            dst[1] = q_reg[static_cast<std::size_t>(ch * 3 + 1)];
            dst[2] = q_reg[static_cast<std::size_t>(ch * 3 + 2)];
        }
        for (int ch = 0; ch < kGdpNk; ++ch) {
            float* dst = k_st + static_cast<std::size_t>(h * kGdpNk + ch) * kGdpConvStateLen;
            dst[0] = k_reg[static_cast<std::size_t>(ch * 3 + 0)];
            dst[1] = k_reg[static_cast<std::size_t>(ch * 3 + 1)];
            dst[2] = k_reg[static_cast<std::size_t>(ch * 3 + 2)];
        }
        for (int ch = 0; ch < kGdpNv; ++ch) {
            float* dst = v_st + static_cast<std::size_t>(h * kGdpNv + ch) * kGdpConvStateLen;
            dst[0] = v_reg[static_cast<std::size_t>(ch * 3 + 0)];
            dst[1] = v_reg[static_cast<std::size_t>(ch * 3 + 1)];
            dst[2] = v_reg[static_cast<std::size_t>(ch * 3 + 2)];
        }
    }

    return true;
}

// ============================================================================
// GPU Device Kernels (AMD ROCm gfx1101 / Wave32 ONLY)
// ============================================================================

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)

STRATA_GFX1101_D float wave32_sum_f32(float v) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, kWaveSize);
    }
    return v;
}

STRATA_GFX1101_D void wave32_reduce8_f32(float (&v)[kGdpRpw]) noexcept {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < kGdpRpw; ++r) {
            v[r] += __shfl_xor(v[r], off, kWaveSize);
        }
    }
}

STRATA_GFX1101_D float2 bf16x2_to_f32x2(uint32_t pair_bits) noexcept {
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
}

STRATA_GFX1101_D uint32_t f32x2_to_bf16x2(float a, float b) noexcept {
    const __hip_bfloat16 ba = __float2bfloat16(a);
    const __hip_bfloat16 bb = __float2bfloat16(b);
    uint16_t ra = 0, rb = 0;
    __builtin_memcpy(&ra, &ba, 2);
    __builtin_memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// Single-Wave32 on-device builder for VerifyExpertDedupPlan (zero global scratch, zero hipMalloc).
__global__ void __launch_bounds__(32) k_gfx1101_build_verify_dedup_plan(
    const int32_t* __restrict__ expert_ids,
    int32_t num_tokens,
    int32_t experts_per_token,
    VerifyExpertDedupPlan* __restrict__ out_plan) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    const int32_t total = num_tokens * experts_per_token;
    out_plan->num_tokens = num_tokens;
    out_plan->experts_per_token = experts_per_token;
    out_plan->total_slots = total;
    out_plan->valid_slots = 0;
    out_plan->unique_count = 0;
    out_plan->max_group_size = 0;

    int32_t u_exp[kMaxVerifySlots];
    int32_t u_cnt[kMaxVerifySlots];
    int32_t s2u[kMaxVerifySlots];
    int32_t u_count = 0;
    int32_t v_count = 0;

    for (int32_t s = 0; s < total; ++s) {
        const int32_t e = expert_ids[s];
        if (e < 0) {
            s2u[s] = -1;
            continue;
        }
        ++v_count;
        int32_t found = -1;
        for (int32_t u = 0; u < u_count; ++u) {
            if (u_exp[u] == e) {
                found = u;
                break;
            }
        }
        if (found < 0) {
            found = u_count++;
            u_exp[found] = e;
            u_cnt[found] = 0;
        }
        s2u[s] = found;
        u_cnt[found] += 1;
    }

    out_plan->valid_slots = v_count;
    out_plan->unique_count = u_count;

    int32_t running = 0;
    int32_t max_grp = 0;
    int32_t cursor[kMaxVerifySlots];
    for (int32_t u = 0; u < u_count; ++u) {
        out_plan->unique_experts[static_cast<std::size_t>(u)] = u_exp[u];
        out_plan->group_counts[static_cast<std::size_t>(u)] = u_cnt[u];
        out_plan->group_offsets[static_cast<std::size_t>(u)] = running;
        cursor[u] = running;
        running += u_cnt[u];
        if (u_cnt[u] > max_grp) max_grp = u_cnt[u];
    }
    out_plan->group_offsets[static_cast<std::size_t>(u_count)] = running;
    out_plan->max_group_size = max_grp;

    for (int32_t s = 0; s < total; ++s) {
        out_plan->slot_to_unique[static_cast<std::size_t>(s)] = s2u[s];
        if (s2u[s] >= 0) {
            out_plan->group_slots[static_cast<std::size_t>(cursor[s2u[s]]++)] = s;
        }
    }
}

// Wave32 Fused GDP T=1..8 kernel for RX 7800 XT (gfx1101).
// Grid: (H), Block: (256) = 8 Wave32 warps, SCR = 0 B, zero LDS bank conflicts.
// Loads ssm_state and conv1d shift-registers ONCE per block, loops t=0..T-1 in registers,
// writes optional rollback histories, stores final state ONCE.
__global__ void __launch_bounds__(256) k_gfx1101_fused_gdp_t1_to_8_wave32(
    const __hip_bfloat16* __restrict__ fused_in,
    int T,
    __hip_bfloat16* __restrict__ q_st,
    const __hip_bfloat16* __restrict__ q_w,
    __hip_bfloat16* __restrict__ k_st,
    const __hip_bfloat16* __restrict__ k_w,
    __hip_bfloat16* __restrict__ v_st,
    const __hip_bfloat16* __restrict__ v_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const __hip_bfloat16* __restrict__ o_norm_w,
    __hip_bfloat16* __restrict__ out,
    int H,
    float decay_lower_bound,
    float eps,
    __hip_bfloat16* __restrict__ q_hist,
    __hip_bfloat16* __restrict__ k_hist,
    __hip_bfloat16* __restrict__ v_hist,
    float* __restrict__ ssm_hist) {
    // Bank-conflict-free LDS buffers (16-byte aligned, uniform lane access).
    __shared__ __align__(16) __hip_bfloat16 s_q[kGdpNq];
    __shared__ __align__(16) __hip_bfloat16 s_k[kGdpNk];
    __shared__ __align__(16) __hip_bfloat16 s_v[kGdpNv];
    __shared__ __align__(16) __hip_bfloat16 s_o[kGdpDv];
    __shared__ __align__(16) float s_w[2];

    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    const int dq = H * kGdpNq;
    const int dk = H * kGdpNk;
    const int dv = H * kGdpNv;
    const int dg = H * kGdpDv;
    const int dd = H;
    const int fused_stride = gdp_fused_stride(H);

    // Load conv1d weights and initial shift-register state into registers ONCE.
    float cw[3][4];
    float cs0[3], cs1[3], cs2[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + kBlockThreads * i;
        cw[i][0] = cw[i][1] = cw[i][2] = cw[i][3] = 0.0f;
        cs0[i] = cs1[i] = cs2[i] = 0.0f;
        if (ch < kGdpConvChannels) {
            const __hip_bfloat16* w = nullptr;
            const __hip_bfloat16* st = nullptr;
            if (ch < kGdpNq) {
                const int c = h * kGdpNq + ch;
                w = q_w + static_cast<int64_t>(c) * kGdpConvKernelSize;
                st = q_st + static_cast<int64_t>(c) * kGdpConvStateLen;
            } else if (ch < kGdpNq + kGdpNk) {
                const int c = h * kGdpNk + (ch - kGdpNq);
                w = k_w + static_cast<int64_t>(c) * kGdpConvKernelSize;
                st = k_st + static_cast<int64_t>(c) * kGdpConvStateLen;
            } else {
                const int c = h * kGdpNv + (ch - kGdpNq - kGdpNk);
                w = v_w + static_cast<int64_t>(c) * kGdpConvKernelSize;
                st = v_st + static_cast<int64_t>(c) * kGdpConvStateLen;
            }
            cw[i][0] = __bfloat162float(w[0]);
            cw[i][1] = __bfloat162float(w[1]);
            cw[i][2] = __bfloat162float(w[2]);
            cw[i][3] = __bfloat162float(w[3]);
            cs0[i] = __bfloat162float(st[0]);
            cs1[i] = __bfloat162float(st[1]);
            cs2[i] = __bfloat162float(st[2]);
        }
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(static_cast<float>(kGdpDk));
    const int dv0 = wid * kGdpRpw;
    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + static_cast<int64_t>(h) * kGdpDv * kGdpDk);
    float4 s[kGdpRpw];
    #pragma unroll
    for (int r = 0; r < kGdpRpw; ++r) {
        s[r] = head_state4[static_cast<int64_t>(dv0 + r) * kWaveSize + lane];
    }
    const float onw_t = (tid < kGdpDv) ? __bfloat162float(o_norm_w[static_cast<int64_t>(h) * kGdpDv + tid]) : 0.0f;

    #pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const __hip_bfloat16* row = fused_in + static_cast<int64_t>(t) * fused_stride;
        const __hip_bfloat16* q_in = row;
        const __hip_bfloat16* k_in = row + dq;
        const __hip_bfloat16* v_in = row + dq + dk;
        const __hip_bfloat16* gate = row + dq + dk + dv;
        const __hip_bfloat16* decay_raw = row + dq + dk + dv + dg;
        const __hip_bfloat16* beta_raw = row + dq + dk + dv + dg + dd;

        const float dec_raw = __bfloat162float(decay_raw[h]);
        float beta_raw_f[kGdpNhh];
        #pragma unroll
        for (int hh = 0; hh < kGdpNhh; ++hh) {
            beta_raw_f[hh] = __bfloat162float(beta_raw[h * kGdpNhh + hh]);
        }
        const float gate_t = (tid < kGdpDv) ? __bfloat162float(gate[static_cast<int64_t>(h) * kGdpDv + tid]) : 0.0f;

        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int ch = tid + kBlockThreads * i;
            if (ch < kGdpConvChannels) {
                float x = 0.0f;
                __hip_bfloat16* dst = nullptr;
                __hip_bfloat16* chist = nullptr;
                int c = 0, C = 0;
                if (ch < kGdpNq) {
                    c = h * kGdpNq + ch;
                    C = dq;
                    x = __bfloat162float(q_in[c]);
                    dst = s_q + ch;
                    chist = q_hist;
                } else if (ch < kGdpNq + kGdpNk) {
                    c = h * kGdpNk + (ch - kGdpNq);
                    C = dk;
                    x = __bfloat162float(k_in[c]);
                    dst = s_k + (ch - kGdpNq);
                    chist = k_hist;
                } else {
                    c = h * kGdpNv + (ch - kGdpNq - kGdpNk);
                    C = dv;
                    x = __bfloat162float(v_in[c]);
                    dst = s_v + (ch - kGdpNq - kGdpNk);
                    chist = v_hist;
                }
                const float y = fmaf(cs0[i], cw[i][0], fmaf(cs1[i], cw[i][1], fmaf(cs2[i], cw[i][2], x * cw[i][3])));
                *dst = __float2bfloat16(gdp_silu_f32(y));
                // Match BF16 round-trip of sequential T=1 state storage for bit-exact parity.
                const __hip_bfloat16 b0 = __float2bfloat16(cs1[i]);
                const __hip_bfloat16 b1 = __float2bfloat16(cs2[i]);
                const __hip_bfloat16 b2 = __float2bfloat16(x);
                cs0[i] = __bfloat162float(b0);
                cs1[i] = __bfloat162float(b1);
                cs2[i] = __bfloat162float(b2);
                if (chist != nullptr) {
                    __hip_bfloat16* ht = chist + (static_cast<int64_t>(t) * C + c) * kGdpConvStateLen;
                    ht[0] = b0;
                    ht[1] = b1;
                    ht[2] = b2;
                }
            }
        }
        __syncthreads();

        const float d_in = dec_raw + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * gdp_softplus_f32(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < kGdpRpw; ++r) {
            s[r].x *= decay_f;
            s[r].y *= decay_f;
            s[r].z *= decay_f;
            s[r].w *= decay_f;
        }

        #pragma unroll
        for (int hh = 0; hh < kGdpNhh; ++hh) {
            const uint2 kb = reinterpret_cast<const uint2*>(s_k + hh * kGdpDk)[lane];
            const float2 k01 = bf16x2_to_f32x2(kb.x);
            const float2 k23 = bf16x2_to_f32x2(kb.y);
            const float ksq = wave32_sum_f32(k01.x * k01.x + k01.y * k01.y + k23.x * k23.x + k23.y * k23.y);
            const float kinv = rsqrtf(ksq + 1e-6f);
            const float kx = k01.x * kinv;
            const float ky = k01.y * kinv;
            const float kz = k23.x * kinv;
            const float kw = k23.y * kinv;

            float kv[kGdpRpw];
            #pragma unroll
            for (int r = 0; r < kGdpRpw; ++r) {
                kv[r] = s[r].x * kx + s[r].y * ky + s[r].z * kz + s[r].w * kw;
            }
            wave32_reduce8_f32(kv);

            const float beta_f = gdp_sigmoid_f32(beta_raw_f[hh]);
            #pragma unroll
            for (int j = 0; j < kGdpRpw / 2; ++j) {
                const float2 vf = bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(s_v + hh * kGdpDv + dv0 + 2 * j));
                const float d0 = (vf.x - kv[2 * j]) * beta_f;
                const float d1 = (vf.y - kv[2 * j + 1]) * beta_f;
                s[2 * j].x = fmaf(d0, kx, s[2 * j].x);
                s[2 * j].y = fmaf(d0, ky, s[2 * j].y);
                s[2 * j].z = fmaf(d0, kz, s[2 * j].z);
                s[2 * j].w = fmaf(d0, kw, s[2 * j].w);
                s[2 * j + 1].x = fmaf(d1, kx, s[2 * j + 1].x);
                s[2 * j + 1].y = fmaf(d1, ky, s[2 * j + 1].y);
                s[2 * j + 1].z = fmaf(d1, kz, s[2 * j + 1].z);
                s[2 * j + 1].w = fmaf(d1, kw, s[2 * j + 1].w);
            }
        }

        const uint2 qb = reinterpret_cast<const uint2*>(s_q)[lane];
        const float2 q01 = bf16x2_to_f32x2(qb.x);
        const float2 q23 = bf16x2_to_f32x2(qb.y);
        const float qsq = wave32_sum_f32(q01.x * q01.x + q01.y * q01.y + q23.x * q23.x + q23.y * q23.y);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        const float qx = q01.x * qinv;
        const float qy = q01.y * qinv;
        const float qz = q23.x * qinv;
        const float qw = q23.y * qinv;

        float o[kGdpRpw];
        #pragma unroll
        for (int r = 0; r < kGdpRpw; ++r) {
            o[r] = s[r].x * qx + s[r].y * qy + s[r].z * qz + s[r].w * qw;
        }
        wave32_reduce8_f32(o);

        if (lane == 0) {
            #pragma unroll
            for (int j = 0; j < kGdpRpw / 2; ++j) {
                *reinterpret_cast<uint32_t*>(s_o + dv0 + 2 * j) = f32x2_to_bf16x2(o[2 * j], o[2 * j + 1]);
            }
        }

        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + (static_cast<int64_t>(t) * H + h) * kGdpDv * kGdpDk);
            #pragma unroll
            for (int r = 0; r < kGdpRpw; ++r) {
                hist4[static_cast<int64_t>(dv0 + r) * kWaveSize + lane] = s[r];
            }
        }
        __syncthreads();

        float g = 0.0f;
        if (tid < kGdpDv) {
            g = __bfloat162float(s_o[tid]) * gdp_silu_f32(gate_t);
            const float sq = wave32_sum_f32(g * g);
            if (lane == 0) {
                s_w[wid] = sq;
            }
        }
        __syncthreads();

        if (tid < kGdpDv) {
            const float inv_rms = rsqrtf((s_w[0] + s_w[1]) / static_cast<float>(kGdpDv) + eps);
            out[static_cast<int64_t>(t) * dg + static_cast<int64_t>(h) * kGdpDv + tid] =
                __float2bfloat16(g * inv_rms * onw_t);
        }
        if (t + 1 < T) __syncthreads();
    }

    // Store final SSM + conv1d states ONCE after all T tokens.
    #pragma unroll
    for (int r = 0; r < kGdpRpw; ++r) {
        head_state4[static_cast<int64_t>(dv0 + r) * kWaveSize + lane] = s[r];
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int ch = tid + kBlockThreads * i;
        if (ch < kGdpConvChannels) {
            __hip_bfloat16* st = nullptr;
            if (ch < kGdpNq) st = q_st + static_cast<int64_t>(h * kGdpNq + ch) * kGdpConvStateLen;
            else if (ch < kGdpNq + kGdpNk) st = k_st + static_cast<int64_t>(h * kGdpNk + (ch - kGdpNq)) * kGdpConvStateLen;
            else st = v_st + static_cast<int64_t>(h * kGdpNv + (ch - kGdpNq - kGdpNk)) * kGdpConvStateLen;
            st[0] = __float2bfloat16(cs0[i]);
            st[1] = __float2bfloat16(cs1[i]);
            st[2] = __float2bfloat16(cs2[i]);
        }
    }
}

// HIP-Graph-safe launcher (ZERO hipMalloc, SCR = 0 B).
inline hipError_t launch_fused_gdp_t1_to_8_wave32(
    const __hip_bfloat16* fused_in,
    int T,
    __hip_bfloat16* q_st,
    const __hip_bfloat16* q_w,
    __hip_bfloat16* k_st,
    const __hip_bfloat16* k_w,
    __hip_bfloat16* v_st,
    const __hip_bfloat16* v_w,
    const float* A_log,
    const float* dt_bias,
    float* ssm_state,
    const __hip_bfloat16* o_norm_w,
    __hip_bfloat16* out,
    int n_heads,
    float decay_lower_bound,
    float eps,
    __hip_bfloat16* q_hist,
    __hip_bfloat16* k_hist,
    __hip_bfloat16* v_hist,
    float* ssm_hist,
    hipStream_t stream) noexcept {
    if (T < 1 || T > kGdpMaxT || !gdp_fused_stride(n_heads) || !fused_in ||
        !q_st || !q_w || !k_st || !k_w || !v_st || !v_w || !A_log || !dt_bias ||
        !ssm_state || !o_norm_w || !out) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        k_gfx1101_fused_gdp_t1_to_8_wave32,
        dim3(static_cast<unsigned>(n_heads)),
        dim3(kBlockThreads),
        0u,
        stream,
        fused_in, T,
        q_st, q_w,
        k_st, k_w,
        v_st, v_w,
        A_log, dt_bias,
        ssm_state,
        o_norm_w, out,
        n_heads, decay_lower_bound, eps,
        q_hist, k_hist, v_hist, ssm_hist);
    return hipGetLastError();
}

inline hipError_t launch_build_verify_dedup_plan_wave32(
    const int32_t* expert_ids,
    int32_t num_tokens,
    int32_t experts_per_token,
    VerifyExpertDedupPlan* out_plan,
    hipStream_t stream) noexcept {
    if (expert_ids == nullptr || out_plan == nullptr ||
        num_tokens < 0 || num_tokens > kMaxVerifyTokens ||
        experts_per_token < 0 || experts_per_token > kMaxExpertsPerToken) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        k_gfx1101_build_verify_dedup_plan,
        dim3(1u),
        dim3(kWaveSize),
        0u,
        stream,
        expert_ids, num_tokens, experts_per_token, out_plan);
    return hipGetLastError();
}

#else  // Host-only compilation fallback

// Host-compilable entry point for parity verification & non-gfx1101 unit tests.
inline int launch_fused_gdp_t1_to_8_wave32(
    const float* fused_in,
    int T,
    float* q_st, const float* q_w,
    float* k_st, const float* k_w,
    float* v_st, const float* v_w,
    const float* A_log, const float* dt_bias,
    float* ssm_state,
    const float* o_norm_w,
    float* out,
    int n_heads,
    float decay_lower_bound,
    float eps,
    float* q_hist = nullptr,
    float* k_hist = nullptr,
    float* v_hist = nullptr,
    float* ssm_hist = nullptr) noexcept {
    return fused_gdp_t1_to_8_ref_f32(
               fused_in, T, q_st, q_w, k_st, k_w, v_st, v_w,
               A_log, dt_bias, ssm_state, o_norm_w, out,
               n_heads, decay_lower_bound, eps,
               q_hist, k_hist, v_hist, ssm_hist)
               ? 0
               : -1;
}

#endif  // defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)

}  // namespace strata::hip_gfx1101
