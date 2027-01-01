// SPDX-License-Identifier: MIT
// engine/src/plamo3/plamo3_gfx1101_kernels.hpp
// RX 7800 XT (gfx1101) Wave32 kernel launch contracts & exact FP32 CPU reference
// implementations for PLaMo 3 Translate (ΔKLD <= 0.005, <= 32,768 B LDS, 0 B scratch).
#pragma once

#include "plamo3_config.hpp"
#include "plamo3_swa_kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::plamo3::kernels {

// Verified gfx1101 LDS tile budget (all stages strictly <= 32,768 B, 2+ WG/CU)
struct Gfx1101TileLds {
    static constexpr uint32_t kQkNormBytes = 128u * 4u + 32u * 4u;        // 640 B
    static constexpr uint32_t kRopeBytes = 128u * 4u * 2u;                // 1,024 B
    static constexpr uint32_t kAttnFlashTileBytes = 3u * (32u * 128u * 2u); // 24,576 B
    static constexpr uint32_t kLmHeadTileBytes = 32u * 128u * 2u + 32u * 4u; // 8,320 B
    static constexpr uint32_t kFusedAttnPipelineBytes = kQkNormBytes + kRopeBytes + kAttnFlashTileBytes; // 26,240 B
};

static_assert(Gfx1101TileLds::kFusedAttnPipelineBytes <= kGfx1101LdsCapBytes,
              "Fused QK-Norm + RoPE + Attn tile must fit within 32 KiB LDS");
static_assert(Gfx1101TileLds::kLmHeadTileBytes <= kGfx1101LdsCapBytes,
              "LM-head GEMV tile must fit within 32 KiB LDS");

// Host FP32 reference: RMSNorm with optional additive weight offset
inline void ref_rmsnorm_f32(const float* x, const float* w, float* out,
                            int64_t n, float eps, float offset = 0.0f) noexcept {
    double sum_sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        sum_sq += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / static_cast<double>(n) + static_cast<double>(eps));
    for (int64_t i = 0; i < n; ++i) {
        const double scale = static_cast<double>(offset) + static_cast<double>(w[i]);
        out[i] = static_cast<float>(static_cast<double>(x[i]) * inv_rms * scale);
    }
}

// Host FP32 reference: Sandwich post-norm + residual add + next pre-norm
inline void ref_sandwich_postnorm_res_prenorm_f32(
    float* residual, const float* sublayer_out,
    const float* post_w, const float* next_pre_w, float* next_norm_out,
    int64_t hidden_size, float eps,
    float post_offset = 0.0f, float next_pre_offset = 0.0f) noexcept {
    std::vector<float> normed(static_cast<size_t>(hidden_size));
    ref_rmsnorm_f32(sublayer_out, post_w, normed.data(), hidden_size, eps, post_offset);
    for (int64_t i = 0; i < hidden_size; ++i) {
        residual[i] += normed[i];
    }
    if (next_pre_w && next_norm_out) {
        ref_rmsnorm_f32(residual, next_pre_w, next_norm_out, hidden_size, eps, next_pre_offset);
    }
}

// Host FP32 reference: NeoX half-split RoPE (local default or global YaRN with concentration)
inline void ref_neox_rope_head_f32(float* vec, int64_t head_dim, int64_t pos,
                                   bool is_full_attn, const Plamo3Config& cfg) noexcept {
    const int64_t half = head_dim / 2;
    const double conc = is_full_attn ? cfg.yarn_concentration() : 1.0;
    for (int64_t i = 0; i < half; ++i) {
        const double inv_f = is_full_attn
                                 ? yarn_inv_freq(i, head_dim, cfg)
                                 : local_inv_freq(i, head_dim, cfg);
        const double theta = static_cast<double>(pos) * inv_f;
        const double c = std::cos(theta) * conc;
        const double s = std::sin(theta) * conc;
        const double x1 = static_cast<double>(vec[i]);
        const double x2 = static_cast<double>(vec[i + half]);
        vec[i] = static_cast<float>(x1 * c - x2 * s);
        vec[i + half] = static_cast<float>(x2 * c + x1 * s);
    }
}

// Reference activation for adapter-declared Gate/Up coordinates. Unknown orders or
// unsupported activations leave the destination untouched; the projections remain usable.
inline bool ref_swiglu_views_f32(common::FfnKind kind, common::GateUpOrder order, uint64_t width,
                                 const float* first, uint64_t nfirst, const float* second,
                                 uint64_t nsecond, float* out, uint64_t nout) noexcept {
    const auto v=common::gate_up_views(order,width);
    if (!v || common::swiglu_route(kind,order,true)==common::SwiGluRoute::Unresolved ||
        nout < width || !out || !first) return false;
    const auto fits = [&](common::ActivationView a) {
        const uint64_t n = a.source ? nsecond : nfirst;
        return (!a.source || second) && a.first < n && (n-1-a.first)/a.stride >= width-1;
    };
    if (!fits(v->gate) || !fits(v->up)) return false;
    const float* gp = v->gate.source ? second : first;
    const float* up = v->up.source ? second : first;
    for (uint64_t i=0;i<width;++i) {
        const float g=gp[v->gate.first+i*v->gate.stride], u=up[v->up.first+i*v->up.stride];
        out[i]=(g/(1.0f+std::exp(-g)))*u;
    }
    return true;
}

// Host FP32 reference: Packed ffn_up [2 * FF] SwiGLU -> silu(h0) * h1
inline void ref_swiglu_packed_f32(const float* gate_up, float* out, int64_t intermediate_size) noexcept {
    if (intermediate_size > 0)
        (void)ref_swiglu_views_f32(common::FfnKind::DenseSwiGlu,common::plamo_gate_up_order,
                                  intermediate_size,gate_up,2ull*intermediate_size,nullptr,0,out,intermediate_size);
}

// Host FP32 reference: SWA-bounded online-softmax GQA/MQA attention decode
// Note: K in kv_cache is stored normalized pre-RoPE (matching PLaMo 3 modeling_plamo.py),
// so RoPE is applied to each cached K at its logical position t during score evaluation.
inline void ref_swa_gqa_decode_f32(
    const float* q_rot,        // [n_head, head_dim] (post Q-norm + RoPE at pos)
    const float* k_cache,      // [ring_cap, n_head_kv, head_dim] (post K-norm, pre-RoPE)
    const float* v_cache,      // [ring_cap, n_head_kv, head_dim] (unnormalized)
    float* out,                // [n_head, head_dim]
    int64_t pos, int64_t ring_cap, bool is_full_attn, const Plamo3Config& cfg) noexcept {
    const int64_t D = cfg.head_dim;
    const int64_t gqa = cfg.gqa_ratio();
    const int64_t t_start = swa_window_start(pos, cfg.swa_window, is_full_attn);
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));
    std::vector<float> k_tmp(static_cast<size_t>(D));

    for (int64_t qh = 0; qh < cfg.n_head; ++qh) {
        const int64_t kvh = qh / gqa;
        const float* q = q_rot + qh * D;
        float* o = out + qh * D;
        std::fill(o, o + D, 0.0f);

        float m = -1e30f;
        float l = 0.0f;
        for (int64_t t = t_start; t <= pos; ++t) {
            const int64_t slot = is_full_attn ? t : swa_ring_slot(t, ring_cap);
            const float* k_raw = k_cache + (slot * cfg.n_head_kv + kvh) * D;
            const float* v_row = v_cache + (slot * cfg.n_head_kv + kvh) * D;
            std::copy(k_raw, k_raw + D, k_tmp.begin());
            ref_neox_rope_head_f32(k_tmp.data(), D, t, is_full_attn, cfg);

            double dot = 0.0;
            for (int64_t d = 0; d < D; ++d) {
                dot += static_cast<double>(q[d]) * static_cast<double>(k_tmp[d]);
            }
            const float score = static_cast<float>(dot) * inv_sqrt_d;
            const float m_new = std::max(m, score);
            const float alpha = std::exp(m - m_new);
            const float p = std::exp(score - m_new);
            l = l * alpha + p;
            for (int64_t d = 0; d < D; ++d) {
                o[d] = o[d] * alpha + p * v_row[d];
            }
            m = m_new;
        }
        if (l > 0.0f) {
            const float inv_l = 1.0f / l;
            for (int64_t d = 0; d < D; ++d) o[d] *= inv_l;
        }
    }
}

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
void launch_plamo3_sandwich_rmsnorm_residual_gfx1101(
    float* d_residual, const float* d_sublayer, const float* d_post_w,
    const float* d_next_pre_w, float* d_next_norm_out,
    int32_t hidden_size, float eps, float post_offset, float next_pre_offset,
    void* stream);

void launch_plamo3_fused_qknorm_rope_kvstore_gfx1101(
    float* d_qkv, const float* d_q_norm_w, const float* d_k_norm_w,
    const float* d_cos_row, const float* d_sin_row,
    float* d_k_cache, float* d_v_cache,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim,
    int32_t kv_slot, float eps, float qk_offset, void* stream);

void launch_plamo3_fused_swiglu_packed_gfx1101(
    const float* d_gate_up, float* d_out, int32_t intermediate_size, void* stream);
#endif

}  // namespace strata::plamo3::kernels
