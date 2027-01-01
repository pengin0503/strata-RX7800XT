// SPDX-License-Identifier: MIT
// engine/src/plamo3/plamo3_swa_kv_cache.hpp
// SWA ring-buffer KV cache sizing, modular indexing, and RX 7800 XT 16 GB VRAM budgeter.
// PLaMo 3 stores normalized, pre-RoPE K and unnormalized V per layer; 7 of 8 layers
// use a bounded sliding window (W = 2048), slashing 32K KV VRAM by 82.0%.
#pragma once

#include "plamo3_config.hpp"

#include <algorithm>
#include <cstdint>

namespace strata::plamo3 {

struct LayerKvPlan {
    int64_t layer_idx = 0;
    bool is_full_attn = false;
    int64_t capacity_tokens = 0;
    uint64_t kv_bytes = 0;
};

struct ModelKvBudget {
    int64_t n_ctx = 0;
    int64_t prefill_chunk = 0;
    int64_t full_layers = 0;
    int64_t swa_layers = 0;
    uint64_t full_baseline_bytes = 0;
    uint64_t swa_optimized_bytes = 0;
    uint64_t saved_bytes = 0;

    double saved_pct() const noexcept {
        if (full_baseline_bytes == 0) return 0.0;
        return 100.0 * static_cast<double>(saved_bytes) / static_cast<double>(full_baseline_bytes);
    }
};

struct VramFitReport {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t cap_bytes = 0;
    bool fits_100pct_vram = false;
    int64_t headroom_mib = 0;
};

inline constexpr int64_t swa_ring_capacity(int64_t n_ctx, int64_t swa_window, int64_t prefill_chunk) noexcept {
    if (swa_window <= 0) return n_ctx;
    const int64_t ring = swa_window + (n_ctx > swa_window ? prefill_chunk : 0);
    return (n_ctx < ring) ? n_ctx : ring;
}

inline constexpr int64_t swa_ring_slot(int64_t pos, int64_t ring_cap) noexcept {
    return ring_cap > 0 ? (pos % ring_cap) : 0;
}

inline constexpr int64_t swa_window_start(int64_t pos, int64_t swa_window, bool is_full_attn) noexcept {
    if (is_full_attn || swa_window <= 0) return 0;
    const int64_t start = pos + 1 - swa_window;
    return start > 0 ? start : 0;
}

inline constexpr uint64_t kv_bytes_per_token_layer(const Plamo3Config& cfg, uint64_t elem_bytes = 2ull) noexcept {
    // K + V tensors: 2 * n_head_kv * head_dim * elem_bytes
    return 2ull * static_cast<uint64_t>(cfg.n_head_kv) *
           static_cast<uint64_t>(cfg.head_dim) * elem_bytes;
}

inline LayerKvPlan plan_layer_kv(const Plamo3Config& cfg, int64_t layer_idx, int64_t n_ctx,
                                 int64_t prefill_chunk = 256, uint64_t elem_bytes = 2ull) noexcept {
    LayerKvPlan plan;
    plan.layer_idx = layer_idx;
    plan.is_full_attn = cfg.is_full_attn(layer_idx);
    plan.capacity_tokens = plan.is_full_attn
                               ? n_ctx
                               : swa_ring_capacity(n_ctx, cfg.swa_window, prefill_chunk);
    plan.kv_bytes = static_cast<uint64_t>(plan.capacity_tokens) * kv_bytes_per_token_layer(cfg, elem_bytes);
    return plan;
}

inline ModelKvBudget estimate_kv_budget_by_count(const Plamo3Config& cfg, int64_t n_ctx, int64_t full_layers,
                                        int64_t prefill_chunk, uint64_t elem_bytes) noexcept {
    ModelKvBudget b;
    b.n_ctx = n_ctx;
    b.prefill_chunk = prefill_chunk;
    b.full_layers = full_layers;
    b.swa_layers = cfg.n_layers - full_layers;
    const uint64_t bpt = kv_bytes_per_token_layer(cfg, elem_bytes);
    b.full_baseline_bytes = static_cast<uint64_t>(cfg.n_layers) * static_cast<uint64_t>(n_ctx) * bpt;
    const uint64_t full_bytes = static_cast<uint64_t>(b.full_layers) * static_cast<uint64_t>(n_ctx) * bpt;
    const int64_t ring_cap = swa_ring_capacity(n_ctx, cfg.swa_window, prefill_chunk);
    const uint64_t swa_bytes = static_cast<uint64_t>(b.swa_layers) * static_cast<uint64_t>(ring_cap) * bpt;
    b.swa_optimized_bytes = full_bytes + swa_bytes;
    b.saved_bytes = (b.full_baseline_bytes > b.swa_optimized_bytes)
                        ? (b.full_baseline_bytes - b.swa_optimized_bytes)
                        : 0ull;
    return b;
}

inline ModelKvBudget estimate_kv_budget(const Plamo3Config& cfg, int64_t n_ctx,
                                        int64_t prefill_chunk = 256, uint64_t elem_bytes = 2ull) noexcept {
    return estimate_kv_budget_by_count(cfg,n_ctx,cfg.count_full_layers(),prefill_chunk,elem_bytes);
}

inline VramFitReport evaluate_rx7800xt_fit(const Plamo3Config& cfg, uint64_t weights_bytes,
                                           int64_t n_ctx, int64_t prefill_chunk = 256,
                                           uint64_t elem_bytes = 2ull,
                                           uint64_t scratch_mib = 512ull,
                                           uint64_t cap_mib = kRx7800XtHeadlessCapMiB) noexcept {
    const ModelKvBudget kv = estimate_kv_budget(cfg, n_ctx, prefill_chunk, elem_bytes);
    VramFitReport r;
    r.weights_bytes = weights_bytes;
    r.kv_bytes = kv.swa_optimized_bytes;
    r.scratch_bytes = scratch_mib * 1024ull * 1024ull;
    r.total_bytes = r.weights_bytes + r.kv_bytes + r.scratch_bytes;
    r.cap_bytes = cap_mib * 1024ull * 1024ull;
    r.fits_100pct_vram = (r.total_bytes <= r.cap_bytes);
    const int64_t diff = static_cast<int64_t>(r.cap_bytes) - static_cast<int64_t>(r.total_bytes);
    r.headroom_mib = diff / (1024ll * 1024ll);
    return r;
}

}  // namespace strata::plamo3
