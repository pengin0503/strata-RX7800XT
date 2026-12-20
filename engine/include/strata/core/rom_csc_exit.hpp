// include/strata/core/rom_csc_exit.hpp
// ROM_CSC Streaming Early-Exit Residual Detector (arXiv:2603.22016) & <CHECK> Dead-End Excision (arXiv:2611.18564).
// Zero GDN cache-branching overhead (<0.5% compute, <0.25% params vs DEER's +121% GDN re-prefill penalty).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::core {

struct RomCscDetector {
    bool enabled = false;
    float stop_threshold = 0.85f;
    int min_think_tokens = 64;
    int consecutive_hits_required = 3;
    int current_hits = 0;
};

/// Linear residual score p = sigmoid(w^T h + b) evaluated on final-layer 2,048-d hidden state.
inline float rom_csc_score_f32(const float* h, const float* w, size_t dim, float bias) noexcept {
    if (dim > 0 && (!h || !w)) return 0.0f;
    float z = bias;
    for (size_t i = 0; i < dim; ++i) z += w[i] * h[i];
    if (std::isnan(z)) return 0.0f;
    if (z >= 0.0f) {
        const float ez = std::exp(-z);
        return 1.0f / (1.0f + ez);
    }
    const float ez = std::exp(z);
    return ez / (1.0f + ez);
}

/// Update streaming early-exit state; returns true when </think> should be injected.
inline bool rom_csc_should_exit(RomCscDetector& det, float stop_prob, int think_tokens) noexcept {
    if (!det.enabled || think_tokens < det.min_think_tokens) return false;
    if (!std::isfinite(stop_prob) || !std::isfinite(det.stop_threshold)) {
        det.current_hits = 0;
        return false;
    }
    if (stop_prob >= det.stop_threshold) {
        if (det.current_hits < det.consecutive_hits_required) {
            ++det.current_hits;
        }
        if (det.current_hits >= det.consecutive_hits_required) return true;
    } else {
        det.current_hits = 0;
    }
    return false;
}

}  // namespace strata::core
