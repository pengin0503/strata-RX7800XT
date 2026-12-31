#pragma once
// Host-side identity of a captured whole-token graph. The binding lives
// inside its owner so independent sessions never lock a global registry.
#include "strata/core/geometry.hpp"

#include <cstdint>
#include <tuple>

namespace strata::core {

inline bool token_graph_same_geometry(const ModelGeometry& a, const ModelGeometry& b) noexcept {
    auto fields = [](const ModelGeometry& g) {
        return std::tie(g.n_embd, g.n_layers, g.qsa_interval, g.n_vocab, g.rms_eps,
                        g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads, g.ssm_d_conv,
                        g.ssm_conv_channels, g.ssm_value_dim, g.n_head, g.n_head_kv,
                        g.head_dim, g.n_rot, g.idx_q_heads, g.idx_key_dim, g.idx_block, g.idx_top_k,
                        g.hc, g.hc_lr, g.n_expert, g.n_expert_used, g.n_ff, g.n_ff_shexp,
                        g.family, g.n_mtp_layers, g.n_ff_dense, g.sliding_window, g.swa_pattern,
                        g.rope_freq_base, g.rope_freq_base_swa, g.has_post_norm, g.tied_embeddings);
    };
    return fields(a) == fields(b);
}

struct TokenGraphBinding {
    const void* exec = nullptr;
    const void* weights = nullptr;
    const void* parts = nullptr;
    uint64_t state_sig = 0;
    uint64_t hits_sig = 0;
    uint64_t weights_sig = 0;
    ModelGeometry geometry{};
    int flush_us = 2000;
    bool strict_fence = false;

    bool matches_runtime(const void* graph, uint64_t state, const ModelGeometry& shape) const noexcept {
        return graph && exec == graph && weights && state_sig == state &&
               token_graph_same_geometry(geometry, shape);
    }
    bool matches_capture(const void* graph, uint64_t state, const ModelGeometry& shape,
                         const void* weight_table, uint64_t weight_hash, const void* dst,
                         uint64_t hits_hash) const noexcept {
        return matches_runtime(graph, state, shape) && weights == weight_table && weights_sig == weight_hash &&
               parts == dst && hits_sig == hits_hash;
    }
};

}  // namespace strata::core
