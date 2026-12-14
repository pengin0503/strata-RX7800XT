// Generation slots retain the request sampler and hold across windows,
// including a slot that reads its own prompt instead of GEN admission.
#include "../src/program/generate_slot.hpp"
#include <cassert>
#include <cstdio>

int main() {
    constexpr int start = 123, stop = 456;
    const int64_t prompt[]{start, stop, 9, start, 11};
    auto phase = strata::core::PhaseSamplingState::from_params(0.9f, 0.f, 0.6f, start, stop);
    phase.init_from_prompt(prompt, 5);
    strata::kernels::SamplerParams sp;
    sp.seed = 778;
    sp.temperature = .6f;
    sp.penalty_last_n = 21;
    sp.top_k = 9;
    strata::program::SlotSampling a, b;
    a.init(phase, sp, 768, stop, true);
    b.init({}, sp, 1, stop, true);
    const int32_t window[]{12, stop, 42};
    assert(a.params.temperature == .9f && !a.params.greedy);
    assert(b.params.temperature == .6f);
    assert(strata::core::slot_cap(8192, a.hold) == 768);
    assert(a.bound(3, window) == 2 && b.bound(3, window) == 3);
    assert(!a.emitted(12) && a.hold.on);
    assert(a.emitted(stop) && !a.hold.on);
    assert(a.params.temperature == 0 && a.params.greedy && a.params.seed == 778);
    assert(a.params.top_k == 9 && a.params.penalty_last_n == 21);
    assert(a.bound(3, window) == 3);
    assert(!b.emitted(12) && strata::core::slot_hold_reached(b.hold, 1, 8192));
    assert(b.params.temperature == .6f && !b.params.greedy);
    assert(a.emitted(start) && !a.params.greedy && a.params.temperature == .9f);
    b.init(phase, sp, 1, stop, true);
    assert(b.emitted(stop) && !strata::core::slot_hold_reached(b.hold, 1, 8192));
    assert(b.params.greedy && !a.params.greedy);
    // Normal admission already emitted </think>. Do not re-enable its hold.
    phase.observe_token(stop);
    b.init(phase, sp, 768, stop, false);
    assert(!b.hold.on && b.params.greedy);
    // Every prefix of a matching speculative proposal ends at the first
    // transition. Re-running its tail starts with the new temperature.
    for (int n = 1; n <= 8; ++n)
        for (int cut = 0; cut < n; ++cut) {
            int32_t tokens[8]{};
            tokens[cut] = start;
            b.init(phase, sp, -1, -1, false);
            assert(b.bound(n, tokens) == cut + 1);
            for (int i = 0; i <= cut; ++i) assert(b.emitted(tokens[i]) == (i == cut));
            assert(!b.params.greedy && b.params.temperature == .9f);
        }
    std::puts("generate_slot: hold, sampler boundary and slot independence passed");
}
