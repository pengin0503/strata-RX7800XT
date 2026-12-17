#pragma once

#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/swift_roster.hpp"

namespace strata::kernels::cpu {

// Check once at route setup, not in a per-token kernel dispatcher.
inline bool is_swift_iq3_xxs(const ExpertLayout& layout, const core::ModelGeometry& g) noexcept {
    if (!layout.native || layout.n_layers != 40 || layout.n_expert != 256 || layout.fmt.size() != 40 ||
        g.family != strata::ModelFamily::Qwen4Exp || g.n_layers != 40 || g.n_embd != 2048 ||
        g.n_head != 16 || g.n_head_kv != 2 || g.head_dim != 256 || g.n_rot != 64 ||
        g.qsa_interval != 4 || g.idx_q_heads != 4 || g.idx_key_dim != 128 || g.idx_block != 4 ||
        g.idx_top_k != 2048 || g.n_expert != 256 || g.n_expert_used != 8 ||
        g.n_ff != 512 || g.n_ff_shexp != 512 || g.hc != 4 || g.hc_lr != 256) return false;
    for (int i = 0; i < 40; ++i) {
        const auto& f = layout.fmt[i];
        if (f.gu_type != kSwiftIq3XxsRoster[i][0] || f.d_type != kSwiftIq3XxsRoster[i][2] || f.n_embd != 2048 || f.n_ff != 512 ||
            f.had_gu || f.had_d || f.tail_off) return false;
    }
    return true;
}

} // namespace strata::kernels::cpu
