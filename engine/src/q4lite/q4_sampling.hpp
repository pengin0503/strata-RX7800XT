#pragma once
// Device-independent Q4 request sampling, shared by GEN, batch slots and MTP.
#include "strata/common/sampling_primitives.hpp"
#include "strata/core/phase_sampling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace strata::q4lite {

struct SpecSampling {
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    uint64_t seed = 0;
    float pen_repeat = 1.0f, pen_freq = 0.0f, pen_present = 0.0f;
    int pen_last_n = 64, pen_from = -1;
    float think_temp = -1.0f, answer_temp = -1.0f;
    int think_start_id = core::kQwen4ThinkStartId, think_end_id = core::kQwen4ThinkEndId;
    constexpr bool has_penalty() const noexcept { return pen_repeat != 1.0f || pen_freq != 0.0f || pen_present != 0.0f; }
    constexpr bool phase_enabled() const noexcept { return think_temp >= 0.0f || answer_temp >= 0.0f; }
    constexpr bool needs_host_sampling() const noexcept { return temperature > 0.0f || think_temp > 0.0f || answer_temp > 0.0f || has_penalty(); }

    // Initialize each request from its entire prompt (including any reused
    // prefix). An explicit temperature wins over env; custom boundary IDs
    // also apply when the temperatures themselves come from the env.
    core::PhaseSamplingState phase_for(const std::vector<int>& ids, core::PhaseSamplingState defaults) const noexcept {
        auto phase = phase_enabled()
            ? core::PhaseSamplingState::from_params(think_temp, answer_temp, temperature, think_start_id, think_end_id)
            : defaults;
        phase.think_start_id = think_start_id;
        phase.think_end_id = think_end_id;
        if (phase.enabled) phase.init_from_prompt(ids);
        return phase;
    }

    // A batched step emits one token per slot. Re-evaluate after each
    // emission, not just at admission or for the batch as a whole.
    bool needs_row_logits(const core::PhaseSamplingState& phase) const noexcept {
        return phase.effective_temp(temperature) > 0.0f || has_penalty();
    }
};

// The speculative suffix belongs to this row's history for penalties but
// must not enter the caller's committed sequence before verification.
inline void apply_pen_window(float* lg, int V, const SpecSampling& q, const int* seq_data, int seq_n, const int* extra_data, int extra_n, std::vector<int>& scratch) {
    const strata::common::PenaltyConfig cfg{q.pen_repeat, q.pen_freq, q.pen_present, q.pen_last_n, q.pen_from};
    strata::common::apply_penalty_window(lg, V, cfg, seq_data, seq_n, extra_data, extra_n, scratch);
}

inline void apply_penalties(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    apply_pen_window(lg, V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
}

}  // namespace strata::q4lite
