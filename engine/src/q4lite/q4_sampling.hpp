#pragma once
// Device-independent Q4 request sampling, shared by GEN, batch slots and MTP.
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
    if (!lg || V <= 0 || q.pen_last_n == 0 || !q.has_penalty()) return;
    if (seq_n < 0 || extra_n < 0 || (seq_n > 0 && !seq_data) || (extra_n > 0 && !extra_data)) return;
    const bool use_repeat = std::isfinite(q.pen_repeat) && q.pen_repeat > 0.0f && q.pen_repeat != 1.0f;
    const float pen_freq = std::isfinite(q.pen_freq) ? q.pen_freq : 0.0f;
    const float pen_present = std::isfinite(q.pen_present) ? q.pen_present : 0.0f;
    if (!use_repeat && pen_freq == 0.0f && pen_present == 0.0f) return;
    const int64_t total_n = static_cast<int64_t>(seq_n) + static_cast<int64_t>(extra_n);
    int64_t lo = q.pen_last_n < 0 ? 0 : std::max<int64_t>(0, total_n - static_cast<int64_t>(q.pen_last_n));
    if (q.pen_from >= 0) lo = std::max<int64_t>(lo, std::min<int64_t>(q.pen_from, total_n));
    const int64_t total_window = total_n - lo;
    if (total_window <= 0) return;

    // Fast path for common small-to-medium penalty windows (<= 256 tokens):
    // O(W) stack-resident open-addressed hash table (zero heap alloc, <= 0.5 load factor),
    // bit-exact (0-ULP) parity with the std::sort fallback below.
    constexpr int kSmallWindowMax = 256;
    if (total_window <= kSmallWindowMax) {
        constexpr uint32_t kCap = 512;
        constexpr uint32_t kMask = kCap - 1u;
        int keys[kCap];
        uint16_t counts[kCap]{};
        uint16_t used_slots[kSmallWindowMax];
        int n_used = 0;

        auto insert_tok = [&](int tok) noexcept {
            if (tok < 0 || tok >= V) return;
            uint32_t slot = (static_cast<uint32_t>(tok) * 2654435761u) >> 23;
            while (counts[slot] != 0 && keys[slot] != tok) {
                slot = (slot + 1u) & kMask;
            }
            if (counts[slot] == 0) {
                keys[slot] = tok;
                used_slots[n_used++] = static_cast<uint16_t>(slot);
            }
            ++counts[slot];
        };

        for (int64_t i = lo; i < seq_n; ++i) insert_tok(seq_data[i]);
        const int64_t extra_lo = std::max<int64_t>(lo, seq_n) - seq_n;
        for (int64_t i = extra_lo; i < extra_n; ++i) insert_tok(extra_data[i]);

        for (int u = 0; u < n_used; ++u) {
            const uint16_t slot = used_slots[u];
            float& x = lg[keys[slot]];
            if (use_repeat) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
            x -= pen_freq * static_cast<float>(counts[slot]) + pen_present;
        }
        return;
    }

    scratch.clear();
    for (int64_t i = lo; i < seq_n; ++i) {
        const int tok = seq_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    const int64_t extra_lo = std::max<int64_t>(lo, seq_n) - seq_n;
    for (int64_t i = extra_lo; i < extra_n; ++i) {
        const int tok = extra_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (use_repeat) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= pen_freq * static_cast<float>(b - a) + pen_present;
        a = b;
    }
}

inline void apply_penalties(float* lg, int V, const SpecSampling& q, const std::vector<int>& seq, std::vector<int>& scratch) {
    apply_pen_window(lg, V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch);
}

}  // namespace strata::q4lite
