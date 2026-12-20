// include/strata/core/v7_think_controls.hpp
// Opt-in (default OFF) runtime configuration & math helpers for Qwen4-35B-A3B v7.0 thinking & looped inference:
//   - STRATA_LOOP_LAYER_K2=1          Layer-mode K=2 damped-Euler looping (arXiv:2605.23872, Blocks 4-5 layers 16..23,
//                                     decode_mode=bypass so decode slowdown = 0%, 0 extra VRAM)
//   - STRATA_THINK_HESITATION_PENALTY Hesitation-token logit penalty inside <think> (arXiv:2606.00206 / NoWait)
//   - STRATA_THINK_HARD_CAP           Hard </think> injection budget cap (prevents low-effort runaway & empty HTTP 200)
//   - STRATA_SWIREASONING_ENTROPY_H   Training-free SwiReasoning latent-thought entropy switch (arXiv:2510.05069v3)
//   - STRATA_L24_PROBE_PATH / TAU     Post-CoT Layer-24 linear certainty probe & Bayes abstention threshold
#pragma once

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace strata::core {

struct V7LoopConfig {
    bool enabled = false;
    int k_passes = 2;
    float alpha = 0.5f;        // H_1 = (1 - alpha) * H_0 + alpha * g(H_0)
    int layer_start = 16;      // Qwen4-35B-A3B Block 4 start
    int layer_end = 23;        // Qwen4-35B-A3B Block 5 end
    bool decode_bypass = true; // prefill-only by default (0% decode slowdown)
};

struct V7ThinkControls {
    V7LoopConfig loop;
    float hesitation_penalty = 0.0f;      // negative logit delta (e.g. -2.5f); 0.0f = OFF
    int think_hard_cap = 0;               // 0 = OFF; e.g. 2048 or 4096
    float swireasoning_entropy_h = 0.0f;  // 0.0f = OFF
    std::string l24_probe_path;           // empty = OFF
    float l24_tau_bayes = 0.90f;          // C_hall / (C_hall + C_abs) for 9:1 cost ratio
};

namespace detail_v7_think {
inline bool parse_strict_int(const char* s, int& out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0') return false;
    if (v < 0L || v > static_cast<long>((std::numeric_limits<int>::max)())) return false;
    out = static_cast<int>(v);
    return true;
}
inline bool parse_strict_float(const char* s, float& out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(s, &end);
    if (errno != 0 || end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}
}  // namespace detail_v7_think

inline V7ThinkControls v7_think_controls_from_env() {
    V7ThinkControls cfg;
    if (const char* v = std::getenv("STRATA_LOOP_LAYER_K2"); v != nullptr && v[0] == '1' && v[1] == '\0') {
        cfg.loop.enabled = true;
    }
    if (const char* v = std::getenv("STRATA_LOOP_ALPHA"); v != nullptr && v[0] != '\0') {
        float a = 0.0f;
        if (detail_v7_think::parse_strict_float(v, a) && a > 0.0f && a <= 1.0f) cfg.loop.alpha = a;
    }
    int ls = cfg.loop.layer_start;
    int le = cfg.loop.layer_end;
    if (const char* v = std::getenv("STRATA_LOOP_START"); v != nullptr && v[0] != '\0') {
        int tmp = 0;
        if (detail_v7_think::parse_strict_int(v, tmp)) ls = tmp;
    }
    if (const char* v = std::getenv("STRATA_LOOP_END"); v != nullptr && v[0] != '\0') {
        int tmp = 0;
        if (detail_v7_think::parse_strict_int(v, tmp)) le = tmp;
    }
    if (ls <= le) {
        cfg.loop.layer_start = ls;
        cfg.loop.layer_end = le;
    }
    if (const char* v = std::getenv("STRATA_LOOP_DECODE_MODE"); v != nullptr && std::strcmp(v, "active") == 0) {
        cfg.loop.decode_bypass = false;
    }
    if (const char* v = std::getenv("STRATA_THINK_HESITATION_PENALTY"); v != nullptr && v[0] != '\0') {
        float pen = 0.0f;
        if (detail_v7_think::parse_strict_float(v, pen) && pen <= 0.0f) cfg.hesitation_penalty = pen;
    }
    if (const char* v = std::getenv("STRATA_THINK_HARD_CAP"); v != nullptr && v[0] != '\0') {
        int cap = 0;
        if (detail_v7_think::parse_strict_int(v, cap) && cap > 0) cfg.think_hard_cap = cap;
    }
    if (const char* v = std::getenv("STRATA_SWIREASONING_ENTROPY_H"); v != nullptr && v[0] != '\0') {
        float h = 0.0f;
        if (detail_v7_think::parse_strict_float(v, h) && h > 0.0f) cfg.swireasoning_entropy_h = h;
    }
    if (const char* v = std::getenv("STRATA_L24_PROBE_PATH"); v != nullptr && v[0] != '\0') {
        cfg.l24_probe_path = v;
    }
    if (const char* v = std::getenv("STRATA_L24_TAU_BAYES"); v != nullptr && v[0] != '\0') {
        float t = 0.0f;
        if (detail_v7_think::parse_strict_float(v, t) && t > 0.0f && t < 1.0f) cfg.l24_tau_bayes = t;
    }
    return cfg;
}

inline bool v7_should_loop_layer(const V7LoopConfig& loop, int layer_idx, bool is_prefill) noexcept {
    if (!loop.enabled) return false;
    if (!is_prefill && loop.decode_bypass) return false;
    return layer_idx >= loop.layer_start && layer_idx <= loop.layer_end;
}

/// Damped-Euler state interpolation: h_inout[i] = (1 - alpha) * h_inout[i] + alpha * g_h[i].
inline void v7_apply_damped_euler_f32(float* h_inout, const float* g_h, std::size_t n, float alpha) noexcept {
    if (h_inout == nullptr || g_h == nullptr || n == 0 || !std::isfinite(alpha)) return;
    const float one_minus = 1.0f - alpha;
    for (std::size_t i = 0; i < n; ++i) {
        h_inout[i] = one_minus * h_inout[i] + alpha * g_h[i];
    }
}

}  // namespace strata::core
