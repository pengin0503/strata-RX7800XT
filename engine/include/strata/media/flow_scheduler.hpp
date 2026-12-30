// engine/include/strata/media/flow_scheduler.hpp
//
// Model- and quantization-independent flow-matching / diffusion sampler math.
// Pure C++20 header-only library: no GPU, HIP/ROCm, CUDA, quant layout or model
// checkpoint dependency. Shared by image, video and audio-video denoisers.
//
// What it covers:
//   * sigma schedules: uniform with flow shift, resolution-dependent shift,
//     and fixed distilled sigma tables (Qwen-Image-2.1-Turbo, LTX-2.5);
//   * sigma -> training timestep mapping and monotonic MoE boundary crossing
//     (Wan 2.2 high-noise / low-noise expert switch);
//   * discrete-flow Euler step written as separate operations to match
//     stable-diffusion.cpp's float32 loop order (see terminal/tools/image/gate/
//     sampler_ref.py, euler_flow);
//   * generic ODE integrators in sigma time: Euler, Heun (2nd-order RK),
//     and nonuniform order-2 Adams-Bashforth multistep;
//   * CFG velocity guidance.
//
// Sources for the schedule formulas: docs/MEDIA_MODEL_SPEC_WAN_2_2.md (shift),
// docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md (Turbo 8-step sigma table, base
// resolution shift), docs/MEDIA_MODEL_SPEC_LTX_2_5.md (distilled tables),
// terminal/tools/image/gate/sampler_ref.py (discrete flow Euler loop order).
// GPU NOT RUN: all formulas are analytic; no performance claims.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

namespace strata::media {

enum class ScheduleStatus : std::uint8_t {
    Ok = 0,
    Empty,
    TooFewSteps,
    InvalidSteps,
    InvalidShift,
    InvalidTerminal,
    NonDecreasing,
    NonUnitStart,
    NonZeroEnd,
    InvalidRange,
};

inline const char* schedule_status_name(ScheduleStatus s) noexcept {
    switch (s) {
        case ScheduleStatus::Ok: return "ok";
        case ScheduleStatus::Empty: return "empty";
        case ScheduleStatus::TooFewSteps: return "too_few_steps";
        case ScheduleStatus::InvalidSteps: return "invalid_steps";
        case ScheduleStatus::InvalidShift: return "invalid_shift";
        case ScheduleStatus::InvalidTerminal: return "invalid_terminal";
        case ScheduleStatus::NonDecreasing: return "non_decreasing";
        case ScheduleStatus::NonUnitStart: return "non_unit_start";
        case ScheduleStatus::NonZeroEnd: return "non_zero_end";
        case ScheduleStatus::InvalidRange: return "invalid_range";
    }
    return "unknown";
}

struct SigmaSchedule {
    std::vector<double> sigmas;
    ScheduleStatus status = ScheduleStatus::Empty;

    bool valid() const noexcept { return status == ScheduleStatus::Ok; }
    std::size_t steps() const noexcept { return sigmas.empty() ? 0 : sigmas.size() - 1; }
    double sigma(std::size_t i) const noexcept { return sigmas[i]; }
};

// Validate a sigma vector: steps >= 1, sigmas.back() == 0, strictly decreasing,
// all finite in [0, 1]. Full schedules require sigmas[0] == 1; resumed stages
// (e.g. LTX-2.5 Stage 2 re-noised at 0.909375) pass require_unit_start = false.
inline SigmaSchedule validate_sigmas(std::vector<double> sigmas,
                                     bool require_unit_start = true) {
    SigmaSchedule out{std::move(sigmas), ScheduleStatus::Ok};
    const auto& s = out.sigmas;
    if (s.empty()) { out.status = ScheduleStatus::Empty; return out; }
    if (s.size() < 2) { out.status = ScheduleStatus::TooFewSteps; return out; }
    if (!std::isfinite(s.front()) || (require_unit_start && s.front() != 1.0) ||
        (!require_unit_start && !(s.front() > 0.0 && s.front() <= 1.0))) {
        out.status = ScheduleStatus::NonUnitStart;
        return out;
    }
    if (!std::isfinite(s.back()) || s.back() != 0.0) { out.status = ScheduleStatus::NonZeroEnd; return out; }
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (!std::isfinite(s[i]) || s[i] < 0.0 || s[i] > 1.0) {
            out.status = ScheduleStatus::InvalidRange;
            return out;
        }
        if (i > 0 && !(s[i] < s[i - 1])) {
            out.status = ScheduleStatus::NonDecreasing;
            return out;
        }
    }
    return out;
}

// Flow-matching resolution shift (Wan 2.2 set_timesteps):
//   sigma' = shift * sigma / (1 + (shift - 1) * sigma)
// shift == 1 is identity; shift > 1 pushes density toward lower noise.
inline double apply_flow_shift(double sigma, double shift) {
    const double denom = 1.0 + (shift - 1.0) * sigma;
    return shift * sigma / denom;
}

// Resolution-dependent shift for Qwen-style base flow schedules:
//   mu = base_shift + (max_shift - base_shift) * clamp((tokens - lo)/(hi - lo), 0, 1)
// Anchored by default at 256 .. 8192 latent tokens (docs/MEDIA_MODEL_SPEC_QWEN_IMAGE_2_1.md).
inline double resolution_shift(double latent_tokens, double base_shift = 0.5,
                               double max_shift = 0.9, double anchor_low = 256.0,
                               double anchor_high = 8192.0) {
    if (!std::isfinite(latent_tokens) || !std::isfinite(base_shift) ||
        !std::isfinite(max_shift) || !std::isfinite(anchor_low) ||
        !std::isfinite(anchor_high) || anchor_high <= anchor_low) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    const double u = std::clamp((latent_tokens - anchor_low) / (anchor_high - anchor_low), 0.0, 1.0);
    return base_shift + (max_shift - base_shift) * u;
}

// Uniform timesteps linspace(1, 0, steps+1), transformed by apply_flow_shift
// with optional terminal clamp (e.g. Qwen base shift_terminal = 0.02).
inline SigmaSchedule make_uniform_schedule(std::size_t steps, double shift = 1.0,
                                           double terminal = 0.0) {
    if (steps == 0 || steps > 100000) return {{}, ScheduleStatus::InvalidSteps};
    if (!std::isfinite(shift) || shift <= 0.0) return {{}, ScheduleStatus::InvalidShift};
    if (!std::isfinite(terminal) || terminal < 0.0 || terminal >= 1.0)
        return {{}, ScheduleStatus::InvalidTerminal};
    std::vector<double> s(steps + 1);
    for (std::size_t i = 0; i <= steps; ++i) {
        const double t = (steps == 0) ? 0.0 : 1.0 - static_cast<double>(i) / static_cast<double>(steps);
        s[i] = std::max(apply_flow_shift(t, shift), terminal);
    }
    s.front() = 1.0;
    s.back() = 0.0;
    return validate_sigmas(std::move(s));
}

// Resolution-dependent schedule: shift derived from latent token count.
inline SigmaSchedule make_resolution_schedule(std::size_t steps, double latent_tokens,
                                              double base_shift = 0.5, double max_shift = 0.9,
                                              double terminal = 0.02) {
    const double shift = resolution_shift(latent_tokens, base_shift, max_shift);
    return make_uniform_schedule(steps, shift, terminal);
}

inline SigmaSchedule make_fixed_schedule(std::initializer_list<double> sigmas,
                                         bool require_unit_start = true) {
    return validate_sigmas(std::vector<double>(sigmas), require_unit_start);
}
inline SigmaSchedule make_fixed_schedule(std::vector<double> sigmas,
                                         bool require_unit_start = true) {
    return validate_sigmas(std::move(sigmas), require_unit_start);
}

// Canonical distilled schedules from repo specs (no network / no HW run).
// Qwen-Image-2.1-Turbo: 8 fixed steps, 9 sigmas, CFG = 1.
inline SigmaSchedule qwen_image_turbo_sigmas() {
    return make_fixed_schedule({1.0, 0.978453, 0.95418, 0.926626, 0.89508,
                                0.845148, 0.704534, 0.414568, 0.0});
}
// LTX-2.5 distilled Stage 1: 8 Euler steps, 9 sigmas.
inline SigmaSchedule ltx25_stage1_sigmas() {
    return make_fixed_schedule({1.0, 0.99375, 0.9875, 0.98125, 0.975,
                                0.909375, 0.725, 0.421875, 0.0});
}
// LTX-2.5 distilled Stage 2: 3 Euler steps, 4 sigmas.
inline SigmaSchedule ltx25_stage2_sigmas() {
    return make_fixed_schedule({0.909375, 0.725, 0.421875, 0.0}, false);
}

// Flow sigma -> discrete training timestep used by timestep MoE thresholds
// (Wan 2.2: boundary = 0.875 T2V / 0.900 I2V on 1000 timesteps).
inline double sigma_to_timestep(double sigma, std::uint32_t num_train_timesteps = 1000) {
    if (!std::isfinite(sigma) || num_train_timesteps == 0) return -1.0;
    return sigma * static_cast<double>(num_train_timesteps);
}

// True iff decreasing sigma from `from` to `to` crosses a boundary expressed in
// normalized timestep units (0..1). Used to fire the one-shot Wan expert swap.
inline bool crosses_moe_boundary(double from_sigma, double to_sigma, double boundary_norm) {
    return from_sigma >= boundary_norm && to_sigma < boundary_norm;
}

// CFG velocity combination: v_uncond + cfg * (v_cond - v_uncond).
// cfg == 1 returns v_cond exactly (single forward pass path).
template <class T>
inline void guided_velocity(const std::vector<T>& v_cond, const std::vector<T>& v_uncond,
                            T cfg, std::vector<T>& out) {
    const std::size_t n = v_cond.size();
    out.resize(n);
    if (cfg == T(1)) {
        std::copy(v_cond.begin(), v_cond.end(), out.begin());
        return;
    }
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = v_uncond[i] + cfg * (v_cond[i] - v_uncond[i]);
    }
}

// Discrete-flow Euler step in the exact operation order of sd.cpp's Tensor loops
// and terminal/tools/image/gate/sampler_ref.py::euler_flow (no FMA fusion):
//   denoised = velocity * (-sigma) + x
//   d        = (x - denoised) / sigma
//   x        = x + d * (next_sigma - sigma)
// sigma == 0 or sigma == next_sigma is a no-op.
template <class T>
inline void step_discrete_flow_euler(std::vector<T>& x, const std::vector<T>& velocity,
                                     T sigma, T next_sigma, std::vector<T>& scratch) {
    if (sigma == T(0) || sigma == next_sigma) return;
    const std::size_t n = x.size();
    scratch.resize(n);
    const T c_skip = T(1);
    const T c_out = -sigma;
    for (std::size_t i = 0; i < n; ++i) scratch[i] = velocity[i] * c_out + x[i] * c_skip;
    const T sigma_copy = sigma;
    for (std::size_t i = 0; i < n; ++i) scratch[i] = (x[i] - scratch[i]) / sigma_copy;
    const T delta = next_sigma - sigma;
    for (std::size_t i = 0; i < n; ++i) x[i] = x[i] + scratch[i] * delta;
}

// Generic ODE step in sigma time: x += delta * v (delta = next_sigma - sigma < 0).
template <class T>
inline void step_euler(std::vector<T>& x, const std::vector<T>& velocity, T delta) {
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = x[i] + delta * velocity[i];
}

// Heun / improved Euler: caller supplies v0 = V(x, sigma) and
// v1 = V(x + delta*v0, next_sigma); x += 0.5*delta*(v0 + v1).
template <class T>
inline void step_heun(std::vector<T>& x, const std::vector<T>& v0,
                      const std::vector<T>& v1, T delta) {
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = x[i] + (delta / T(2)) * (v0[i] + v1[i]);
    }
}

// Nonuniform order-2 Adams-Bashforth multistep (exact for velocity linear in
// sigma). Falls back to Euler when delta_prev == 0 (first multistep call).
template <class T>
inline void step_multistep_order2(std::vector<T>& x, const std::vector<T>& v_cur,
                                  const std::vector<T>& v_prev, T delta, T delta_prev) {
    if (delta_prev == T(0)) { step_euler(x, v_cur, delta); return; }
    const T corr = delta / (T(2) * delta_prev);
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = x[i] + delta * (v_cur[i] + corr * (v_cur[i] - v_prev[i]));
    }
}

enum class Integrator : std::uint8_t { Euler = 0, Heun, AdamsBashforth2 };

// Integrate dx/dsigma = V(x, sigma) over a validated schedule.
// V must be callable as std::vector<T>(const std::vector<T>& x, double sigma).
template <class T, class VelocityFn>
inline bool integrate_schedule(std::vector<T>& x, const SigmaSchedule& schedule,
                               VelocityFn&& velocity, Integrator method) {
    if (!schedule.valid() || x.empty()) return false;
    const std::size_t steps = schedule.steps();
    std::vector<T> v_prev, v_cur, v_pred, x_pred, scratch;
    T delta_prev = T(0);
    for (std::size_t i = 0; i < steps; ++i) {
        const double s0 = schedule.sigma(i);
        const double s1 = schedule.sigma(i + 1);
        if (s0 == s1) continue;
        const T delta = static_cast<T>(s1 - s0);
        v_cur = velocity(x, s0);
        if (v_cur.size() != x.size()) return false;
        switch (method) {
            case Integrator::Euler:
                step_euler(x, v_cur, delta);
                break;
            case Integrator::Heun:
                x_pred = x;
                step_euler(x_pred, v_cur, delta);
                v_pred = velocity(x_pred, s1);
                if (v_pred.size() != x.size()) return false;
                step_heun(x, v_cur, v_pred, delta);
                break;
            case Integrator::AdamsBashforth2:
                step_multistep_order2(x, v_cur, v_prev, delta, delta_prev);
                break;
        }
        v_prev = std::move(v_cur);
        delta_prev = delta;
    }
    return true;
}

}  // namespace strata::media
