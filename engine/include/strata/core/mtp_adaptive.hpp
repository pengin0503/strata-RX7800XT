#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::core {

// Per-drafter policy state, unchanged hysteresis and EMA arithmetic.
struct MtpAdaptiveSpec {
    float ema_acc = 0.0f;
    float ema_prop = 0.0f;
    int samples = 0;
    int cur_cap = 0;
    int prev_prop = 0;
    int cooldown = 0;
    int full_streak = 0;
    int64_t last_p = -1;

    int cap(int64_t p, int a, int max_steps, float lo, float hi) {
        if (max_steps <= 1) {
            if (p <= last_p) *this = MtpAdaptiveSpec{};
            return max_steps;
        }
        if (cur_cap <= 0 || p <= last_p) {
            *this = MtpAdaptiveSpec{};
            cur_cap = max_steps;
            return max_steps;
        }
        if (prev_prop > 0) {
            const int acc = (std::max)(0, (std::min)(a, prev_prop));
            constexpr float kAlpha = 0.25f;
            if (samples == 0) {
                ema_acc = (float) acc;
                ema_prop = (float) prev_prop;
            } else {
                ema_acc = (1.0f - kAlpha) * ema_acc + kAlpha * (float) acc;
                ema_prop = (1.0f - kAlpha) * ema_prop + kAlpha * (float) prev_prop;
            }
            if (samples < 1000000) ++samples;
            if (acc == prev_prop && prev_prop == cur_cap) {
                if (full_streak < 2) ++full_streak;
            } else {
                full_streak = 0;
            }
            if (cooldown > 0) --cooldown;
            if (full_streak >= 2 && cur_cap < max_steps) {
                ++cur_cap;
                full_streak = 0;
                cooldown = 2;
            } else if (cooldown == 0 && samples >= 2 && ema_prop > 0.0f) {
                const float rate = ema_acc / ema_prop;
                if (rate < lo && cur_cap > 1) {
                    --cur_cap;
                    cooldown = 3;
                } else if (rate > hi && cur_cap < max_steps) {
                    ++cur_cap;
                    cooldown = 3;
                }
            }
        }
        cur_cap = (std::max)(1, (std::min)(cur_cap, max_steps));
        return cur_cap;
    }
    void record(int64_t p, int proposals) {
        last_p = p;
        prev_prop = (std::max)(0, proposals);
    }
};

}  // namespace strata::core
