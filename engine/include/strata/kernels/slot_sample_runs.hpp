#pragma once

#include "strata/kernels/sampler.hpp"

#include "strata/kernels/window_limits.hpp"

#include <cmath>

namespace strata::kernels {

inline constexpr int kSlotRunMax = 16;

// One slot implies the same bias pointer, seed, filters and history layout.
// Only combine consecutive absolute draw indices: the split sampler uses
// p.counter + row, history + row * stride, and a separate output per row.
// submit may decline a group only *before* launching anything. In that case
// emit the original single rows, including their normal backend selection.
template<class Submit>
bool dispatch_slot_samples(const int* rows, const int64_t* pos, const size_t* offsets, const SamplerParams* params,
                           int count, bool lora_applied, bool coalesce, Submit&& submit) {
    bool any = false;
    for (int t = 0; t < count;) {
        auto sp = params[rows[t]];
        const size_t stride = offsets[t + 1] - offsets[t];
        const bool plain = (sp.greedy || sp.temperature <= 0.0f) && !stride && !sp.logit_bias;
        if (plain && !lora_applied) { ++t; continue; }
        if (!plain) sp.counter = static_cast<uint64_t>(pos[t]);
        if (!stride) sp.penalty_last_n = 0;
        int end = t + 1;
        if (coalesce && !lora_applied && !sp.greedy && sp.temperature > 0.0f &&
            std::isfinite(sp.temperature) && pos[t] >= 0) {
            while (end < count && end - t < kSlotRunMax && rows[end] == rows[t] &&
                   offsets[end + 1] - offsets[end] == stride && pos[end] >= 0 &&
                   static_cast<uint64_t>(pos[end]) == sp.counter + static_cast<uint64_t>(end - t)) ++end;
        }
        if (end == t + 1 || !submit(t, end - t, (int) stride, sp)) {
            for (int i = t; i < end; ++i) {
                if (!plain) sp.counter = static_cast<uint64_t>(pos[i]);
                submit(i, 1, (int) stride, sp);
            }
        }
        any = true;
        t = end;
    }
    return any;
}

#if defined(STRATA_USE_HIP)
bool try_sample_slot_run(const float* logits, int rows, int vocab, const int* history, int stride,
                         const SamplerParams& params, int* out, void* stream);
#endif

}  // namespace strata::kernels
