// engine/include/strata/core/think_efficiency_engine.hpp
// Unifies Strata's unwired thinking-efficiency & reliability primitives into a zero-alloc
// per-token runtime controller (PR #11 Wave 1, strictly default-OFF):
//   1. Hesitation Penalty inside <think> (arXiv:2606.00206: cuts quantized overthinking errors up to 58%)
//   2. Soft-to-Hard </think> Budget Ramp (85%..100% smooth logit boost + 100% forced close)
//   3. ROM_CSC Streaming Early-Exit Detector integration (rom_csc_exit.hpp)
//   4. SwiReasoning Latent-Thought Entropy Switch integration (swireasoning.hpp)
#pragma once

#include "strata/core/rom_csc_exit.hpp"
#include "strata/core/swireasoning.hpp"
#include "strata/core/v7_think_controls.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

struct ThinkStepAction {
    bool apply_hesitation_penalty = false;
    float hesitation_delta = 0.0f;
    float close_think_logit_boost = 0.0f;  // soft ramp boost on </think> token
    bool force_close_think = false;        // hard inject </think> token
    bool enter_latent_thought = false;     // SwiReasoning latent-thought trigger
};

class ThinkEfficiencyEngine {
public:
    ThinkEfficiencyEngine(const V7ThinkControls& ctl, int32_t close_think_token_id,
                          std::vector<int32_t> hesitation_token_ids = {})
        : ctl_(ctl),
          close_think_id_(close_think_token_id),
          hesitation_ids_(std::move(hesitation_token_ids)) {
        swi_.enabled = (std::isfinite(ctl.swireasoning_entropy_h) && ctl.swireasoning_entropy_h > 0.0f);
        swi_.fixed_threshold = swi_.enabled ? ctl.swireasoning_entropy_h : 0.0f;
    }

    void set_rom_csc(const RomCscDetector& det) noexcept { rom_ = det; }

    /// Evaluate per-token thinking controls inside or outside <think>.
    /// When all controls are OFF (default), returns an all-false/zero action.
    ThinkStepAction step(bool in_think_block, int think_tokens_generated,
                         float prev_entropy_nats, float rom_stop_prob = 0.0f) noexcept {
        ThinkStepAction act{};
        if (!in_think_block) {
            rom_.current_hits = 0;
            swi_.in_latent_mode = false;
            swi_.latent_steps = 0;
            return act;
        }

        // 1. Hesitation penalty on overthinking markers inside <think>
        if (std::isfinite(ctl_.hesitation_penalty) && ctl_.hesitation_penalty < 0.0f && !hesitation_ids_.empty()) {
            act.apply_hesitation_penalty = true;
            act.hesitation_delta = ctl_.hesitation_penalty;
        }

        // 2. Soft-to-Hard </think> budget ramp (85%..100% of think_hard_cap)
        if (ctl_.think_hard_cap > 0 && close_think_id_ >= 0) {
            const int soft_start = static_cast<int>((static_cast<int64_t>(ctl_.think_hard_cap) * 85) / 100);
            if (think_tokens_generated >= ctl_.think_hard_cap) {
                act.force_close_think = true;
            } else if (think_tokens_generated >= soft_start) {
                const int span = (std::max)(1, ctl_.think_hard_cap - soft_start);
                const float frac = static_cast<float>(think_tokens_generated - soft_start) / static_cast<float>(span);
                act.close_think_logit_boost = 1.0f + 7.0f * frac;  // +1.0 .. +8.0 logit ramp
            }
        }

        // 3. ROM_CSC streaming early-exit detector
        if (rom_csc_should_exit(rom_, rom_stop_prob, think_tokens_generated)) {
            act.force_close_think = true;
        }

        // 4. SwiReasoning latent-thought entropy switch
        if (std::isfinite(ctl_.swireasoning_entropy_h) && ctl_.swireasoning_entropy_h > 0.0f) {
            act.enter_latent_thought = swireasoning_step(swi_, prev_entropy_nats);
        }

        return act;
    }

    /// Apply hesitation penalty and </think> soft boost directly to a host/CPU logit row in O(|H|).
    void apply_to_logits(float* logits, size_t vocab, const ThinkStepAction& act) const noexcept {
        if (!logits || vocab == 0) return;
        if (act.apply_hesitation_penalty) {
            for (int32_t tid : hesitation_ids_) {
                if (tid >= 0 && static_cast<size_t>(tid) < vocab) {
                    logits[tid] += act.hesitation_delta;
                }
            }
        }
        if (act.close_think_logit_boost > 0.0f && close_think_id_ >= 0 &&
            static_cast<size_t>(close_think_id_) < vocab) {
            logits[close_think_id_] += act.close_think_logit_boost;
        }
    }

    const std::vector<int32_t>& hesitation_ids() const noexcept { return hesitation_ids_; }
    int32_t close_think_id() const noexcept { return close_think_id_; }

private:
    V7ThinkControls ctl_{};
    int32_t close_think_id_ = -1;
    std::vector<int32_t> hesitation_ids_;
    RomCscDetector rom_{};
    SwiReasoningState swi_{};
};

}  // namespace strata::core
