// include/strata/core/expert_steering.hpp
// Opt-in MoE Expert & Logit Steering helpers (v7.0 Axis 2 / Wave 11):
//   - Planning-Expert Suppression (Routes of Reasoning, arXiv:2611.05919: -62.4% MATH500 tokens, +0.4 pp)
//   - Mid-Layer Zh Shared Expert Bias (arXiv:2601.14050: lambda=0.022 boosts Japanese math +0.8 pp)
//   - TeGu Temporal Contrastive Decoding & Selective Subtraction CCD (AIME25 +2.92 pp using MTP logits)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

namespace strata::core {

/// Suppress identified over-planning experts inside <think> by adding negative router logit delta.
/// Precondition: plan_expert_ids contains unique IDs (duplicates apply penalty_delta repeatedly).
inline void steer_suppress_planning_experts(float* router_logits, int n_expert,
                                            const int* plan_expert_ids, size_t n_plan,
                                            float penalty_delta) noexcept {
    if (!router_logits || n_expert <= 0 || !plan_expert_ids || n_plan == 0 ||
        !std::isfinite(penalty_delta) || penalty_delta == 0.0f) return;
    for (size_t i = 0; i < n_plan; ++i) {
        const int e = plan_expert_ids[i];
        if (e >= 0 && e < n_expert) router_logits[e] += penalty_delta;
    }
}

/// Add mid-layer cross-lingual shared direction bias: h[i] += lambda * dir[i] (layers 12..28).
inline void steer_add_direction_f32(float* h, const float* dir, size_t dim, float lambda) noexcept {
    if (!h || !dir || dim == 0 || !std::isfinite(lambda) || lambda == 0.0f) return;
    for (size_t i = 0; i < dim; ++i) h[i] += lambda * dir[i];
}

/// TeGu / CCD Temporal Contrastive Logit Blending using main logits and MTP draft logits:
///   out[v] = (1 + beta) * main[v] - beta * draft[v]  on plausible tokens (main[v] >= max_main + log(alpha)).
/// Callers should pass log-probabilities or similarly centered logits.
inline void tegu_ccd_contrast_logits(const float* main_logits, const float* mtp_logits, size_t vocab,
                                     float beta, float alpha_plausibility, float* out_logits) noexcept {
    if (!main_logits || !mtp_logits || !out_logits || vocab == 0) return;
    if (!std::isfinite(beta)) {
        if (out_logits != main_logits) std::copy_n(main_logits, vocab, out_logits);
        return;
    }
    bool found = false;
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t v = 0; v < vocab; ++v) {
        const float m = main_logits[v];
        if (std::isfinite(m) && (!found || m > mx)) {
            mx = m;
            found = true;
        }
    }
    if (!found) {
        if (out_logits != main_logits) std::copy_n(main_logits, vocab, out_logits);
        return;
    }
    const float alpha = std::isfinite(alpha_plausibility) ? std::clamp(alpha_plausibility, 1e-6f, 1.0f) : 1e-6f;
    const float cutoff = mx + std::log(alpha);
    for (size_t v = 0; v < vocab; ++v) {
        const float m = main_logits[v];
        const float d = mtp_logits[v];
        if (std::isfinite(m) && m >= cutoff && std::isfinite(d)) {
            const float blended = (1.0f + beta) * m - beta * d;
            out_logits[v] = std::isfinite(blended) ? blended : m;
        } else {
            out_logits[v] = m;
        }
    }
}

}  // namespace strata::core
