#pragma once

#include <cmath>
#include <cstdint>

#include "strata/core/phase_sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/kernels/sampler.hpp"

namespace strata::program {

// A slot can outlive its admission request. Preserve the sampler (including
// seed and penalties), the current phase and the remaining thinking budget.
struct SlotSampling {
    strata::core::PhaseSamplingState phase;
    strata::kernels::SamplerParams params;
    strata::core::SlotHold hold;

    void init(const strata::core::PhaseSamplingState& current,
              const strata::kernels::SamplerParams& request,
              long long hold_n, long long hold_id, bool hold_on) noexcept {
        phase = current;
        params = request;
        hold = strata::core::slot_hold_from(hold_n, hold_id, hold_on);
        if (phase.enabled) set_temperature();
    }
    bool needs_token_hook() const noexcept {
        return hold.on || phase.enabled;
    }
    int bound(int count, const int32_t* outputs) const noexcept {
        if (!phase.enabled || count <= 0) return count;
        return phase.bound_accepted(count, outputs);
    }
    // Only emitted outputs, never forced prompt rows or rejected drafts.
    // True means the verifier must take new parameters for this slot.
    bool emitted(int32_t token) noexcept {
        if (hold.on) strata::core::slot_hold_emitted(hold, token);
        if (!phase.enabled || !phase.observe_token(token)) return false;
        set_temperature();
        return true;
    }
    bool emitted_batch(const int32_t* tokens, int count) noexcept {
        if (!needs_token_hook() || count <= 0 || tokens == nullptr) return false;
        bool changed = false;
        for (int i = 0; i < count; ++i) {
            const int32_t tok = tokens[i];
            if (hold.on) strata::core::slot_hold_emitted(hold, tok);
            if (phase.enabled && phase.observe_token(tok)) changed = true;
        }
        if (changed) set_temperature();
        return changed;
    }
private:
    void set_temperature() noexcept {
        params.temperature = phase.effective_temp(params.temperature);
        params.greedy = !std::isfinite(params.temperature) || params.temperature <= 0.0f;
    }
};

} // namespace strata::program
