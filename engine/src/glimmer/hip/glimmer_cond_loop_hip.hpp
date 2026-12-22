#pragma once
// Adapted from Niko1221/Strata commits eee6b159 / f40ae4f7 (Blackwell CondLoopRunner) for Linux + RDNA3 (gfx1101).
// Implements host-side burst replay with deterministic suffix-miss-streak scaling (no CUDA conditional-node dependency).

#include <cstdint>

namespace strata::glimmer::cond_loop {

struct GlimmerCondLoopState {
    std::int32_t max_rounds = 4;
    std::int32_t rounds = 0;
    std::int32_t suffix_miss_streak = 0;
    bool suffix_active = false;
    bool stop_requested = false;
};

constexpr std::int32_t compute_burst_max_rounds(bool suffix_active,
                                                std::int32_t suffix_miss_streak) noexcept {
    if (!suffix_active) return 4;
    return (suffix_miss_streak >= 2) ? 12 : 4;
}

inline void note_suffix_round(GlimmerCondLoopState& st, bool hit) noexcept {
    if (hit) {
        st.suffix_miss_streak = 0;
    } else if (st.suffix_miss_streak < 1024) {
        ++st.suffix_miss_streak;
    }
    st.max_rounds = compute_burst_max_rounds(st.suffix_active, st.suffix_miss_streak);
}

template <typename StepFn>
inline std::int32_t run_burst_replay(GlimmerCondLoopState& st, StepFn&& step_fn) {
    st.rounds = 0;
    st.stop_requested = false;
    st.max_rounds = compute_burst_max_rounds(st.suffix_active, st.suffix_miss_streak);
    while (st.rounds < st.max_rounds && !st.stop_requested) {
        const bool keep_going = step_fn(st.rounds);
        ++st.rounds;
        if (!keep_going) {
            st.stop_requested = true;
            break;
        }
    }
    return st.rounds;
}

}  // namespace strata::glimmer::cond_loop
