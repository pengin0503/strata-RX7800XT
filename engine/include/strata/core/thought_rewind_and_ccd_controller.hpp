// engine/include/strata/core/thought_rewind_and_ccd_controller.hpp
// Unifies two more unwired Strata primitives into zero-alloc, strictly default-OFF
// runtime helpers (PR #11 Wave 4):
//   1. GDN Thought Rewind Guard (core/gdn_thought_surgery.hpp):
//      Periodic GDN recurrent-state snapshots + exact TF-rewind when a <think> branch loops/stalls.
//   2. TeGu Temporal Contrastive Decoding (core/expert_steering.hpp, arXiv:2601.21744):
//      Contrasts main-head logits against existing MTP-head logits at zero extra VRAM cost
//      (strictly default-OFF; mutually exclusive with alesha-v3 T>1).
#pragma once

#include "strata/core/expert_steering.hpp"
#include "strata/core/gdn_thought_surgery.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::core {

struct ThoughtSurgeryConfig {
    bool gdn_rewind_enabled = false;
    int snapshot_interval_tokens = 64;
    int max_stalled_hesitations = 4;
    float tegu_ccd_alpha = 0.0f;   // 0.0 = OFF; typical opt-in: 0.2..0.5
    float tegu_ccd_beta  = 0.1f;   // plausibility cutoff fraction
};

inline ThoughtSurgeryConfig thought_surgery_config_from_env() noexcept {
    ThoughtSurgeryConfig cfg{};
    if (const char* v = std::getenv("STRATA_GDN_THOUGHT_REWIND"); v && v[0] == '1' && v[1] == '\0') {
        cfg.gdn_rewind_enabled = true;
    }
    if (const char* v = std::getenv("STRATA_GDN_SNAP_INTERVAL"); v && v[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const long x = std::strtol(v, &end, 10);
        if (errno == 0 && end != v && *end == '\0' && x >= 8 && x <= 1024) {
            cfg.snapshot_interval_tokens = static_cast<int>(x);
        }
    }
    if (const char* v = std::getenv("STRATA_TEGU_CCD_ALPHA"); v && v[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const float a = std::strtof(v, &end);
        if (errno == 0 && end != v && *end == '\0' && std::isfinite(a) && a > 0.0f && a <= 1.0f) {
            cfg.tegu_ccd_alpha = a;
        }
    }
    if (const char* v = std::getenv("STRATA_TEGU_CCD_BETA"); v && v[0] != '\0') {
        errno = 0;
        char* end = nullptr;
        const float b = std::strtof(v, &end);
        if (errno == 0 && end != v && *end == '\0' && std::isfinite(b) && b > 0.0f && b <= 1.0f) {
            cfg.tegu_ccd_beta = b;
        }
    }
    return cfg;
}

class GdnThoughtRewindGuard {
public:
    explicit GdnThoughtRewindGuard(const ThoughtSurgeryConfig& cfg = {}) noexcept : cfg_(cfg) {}

    bool should_snapshot(bool in_think_block, int think_tokens_generated) const noexcept {
        if (!cfg_.gdn_rewind_enabled || !in_think_block || think_tokens_generated <= 0 ||
            cfg_.snapshot_interval_tokens <= 0) return false;
        return (think_tokens_generated % cfg_.snapshot_interval_tokens) == 0;
    }

    /// Track consecutive hesitation/loop markers inside <think>; returns true when
    /// a rewind to the last clean GDN snapshot is recommended.
    bool observe_token(bool in_think_block, bool is_hesitation_marker) noexcept {
        if (!cfg_.gdn_rewind_enabled || !in_think_block || cfg_.max_stalled_hesitations <= 0) {
            consecutive_hesitations_ = 0;
            return false;
        }
        if (is_hesitation_marker) {
            ++consecutive_hesitations_;
            if (consecutive_hesitations_ >= cfg_.max_stalled_hesitations) {
                consecutive_hesitations_ = 0;
                ++rewinds_triggered_;
                return true;
            }
        } else {
            consecutive_hesitations_ = 0;
        }
        return false;
    }

    uint64_t rewinds_triggered() const noexcept { return rewinds_triggered_; }

private:
    ThoughtSurgeryConfig cfg_{};
    int consecutive_hesitations_ = 0;
    uint64_t rewinds_triggered_ = 0;
};

/// Opt-in TeGu Temporal Contrastive Decoding wrapper.
/// Returns false (and leaves out_logits untouched) when alpha <= 0, alesha_loop_active == true,
/// or either logit buffer is null.
inline bool apply_tegu_ccd_opt_in(
    const ThoughtSurgeryConfig& cfg,
    bool alesha_loop_active,
    const float* main_logits,
    const float* mtp_logits,
    size_t vocab,
    float* out_logits) noexcept {
    if (!std::isfinite(cfg.tegu_ccd_alpha) || cfg.tegu_ccd_alpha <= 0.0f ||
        !std::isfinite(cfg.tegu_ccd_beta) || cfg.tegu_ccd_beta <= 0.0f ||
        alesha_loop_active || !main_logits || !mtp_logits || !out_logits || vocab == 0) {
        return false;
    }
    tegu_ccd_contrast_logits(main_logits, mtp_logits, vocab, cfg.tegu_ccd_alpha, cfg.tegu_ccd_beta, out_logits);
    return true;
}

}  // namespace strata::core
