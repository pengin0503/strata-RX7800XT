// engine/tests/media_flow_scheduler_test.cpp
//
// Standalone C++20/23 offline unit tests for the generic flow sampler/scheduler
// library (engine/include/strata/media/flow_scheduler.hpp).
//
// Build (no GPU, no HIP/ROCm, no CMake):
//   g++ -std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iengine/include
//       engine/tests/media_flow_scheduler_test.cpp -o /tmp/media_flow_scheduler_test
//   /tmp/media_flow_scheduler_test
//
// -ffp-contract=off preserves the separate float32 operation loops of sd.cpp /
// terminal/tools/image/gate/sampler_ref.py (no FMA contraction).

#include "strata/media/flow_scheduler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL at line " << line << ": " << expr << "\n";
        std::exit(1);
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

bool approx(double a, double b, double eps = 1e-9) {
    return std::isfinite(a) && std::fabs(a - b) <= eps;
}

void test_schedule_validation() {
    using namespace strata::media;
    CHECK(validate_sigmas({}).status == ScheduleStatus::Empty);
    CHECK(validate_sigmas({1.0}).status == ScheduleStatus::TooFewSteps);
    CHECK(validate_sigmas({0.5, 0.0}).status == ScheduleStatus::NonUnitStart);
    CHECK(validate_sigmas({1.0, 0.5}).status == ScheduleStatus::NonZeroEnd);
    CHECK(validate_sigmas({1.0, 0.5, 0.5, 0.0}).status == ScheduleStatus::NonDecreasing);
    CHECK(validate_sigmas({1.0, 0.8, 0.9, 0.0}).status == ScheduleStatus::NonDecreasing);
    CHECK(validate_sigmas({1.0, -0.1, 0.0}).status == ScheduleStatus::InvalidRange);
    CHECK(validate_sigmas({1.0, std::numeric_limits<double>::quiet_NaN(), 0.0}).status ==
          ScheduleStatus::InvalidRange);
    CHECK(std::string(schedule_status_name(ScheduleStatus::NonDecreasing)) == "non_decreasing");

    const auto ok = validate_sigmas({1.0, 0.5, 0.0});
    CHECK(ok.valid() && ok.steps() == 2 && ok.sigma(0) == 1.0 && ok.sigma(2) == 0.0);
}

void test_canonical_distilled_tables() {
    using namespace strata::media;
    const auto turbo = qwen_image_turbo_sigmas();
    CHECK(turbo.valid() && turbo.steps() == 8);
    CHECK(approx(turbo.sigma(1), 0.978453) && approx(turbo.sigma(7), 0.414568));
    CHECK(turbo.sigma(8) == 0.0);

    const auto s1 = ltx25_stage1_sigmas();
    CHECK(s1.valid() && s1.steps() == 8 && approx(s1.sigma(4), 0.975));
    CHECK(approx(s1.sigma(5), 0.909375) && approx(s1.sigma(7), 0.421875));

    const auto s2 = ltx25_stage2_sigmas();
    CHECK(s2.valid() && s2.steps() == 3 && s2.sigma(0) == 0.909375 && s2.sigma(3) == 0.0);
    CHECK(std::string(schedule_status_name(ScheduleStatus::Ok)) == "ok");
}

void test_shifts_and_uniform_schedules() {
    using namespace strata::media;
    CHECK(approx(apply_flow_shift(0.0, 5.0), 0.0));
    CHECK(approx(apply_flow_shift(1.0, 5.0), 1.0));
    CHECK(approx(apply_flow_shift(0.5, 1.0), 0.5));
    CHECK(apply_flow_shift(0.5, 5.0) > 0.5);
    CHECK(apply_flow_shift(0.5, 0.5) < 0.5);
    double prev = 1.0;
    for (int i = 1; i <= 100; ++i) {
        const double s = apply_flow_shift(1.0 - i / 100.0, 5.0);
        CHECK(s < prev);
        prev = s;
    }

    const auto u = make_uniform_schedule(10, 5.0);
    CHECK(u.valid() && u.steps() == 10 && u.sigma(0) == 1.0 && u.sigma(10) == 0.0);
    for (std::size_t i = 1; i < u.sigmas.size(); ++i) CHECK(u.sigma(i) < u.sigma(i - 1));

    CHECK(make_uniform_schedule(0, 1.0).status == ScheduleStatus::InvalidSteps);
    CHECK(make_uniform_schedule(8, 0.0).status == ScheduleStatus::InvalidShift);
    CHECK(make_uniform_schedule(8, -2.0).status == ScheduleStatus::InvalidShift);
    CHECK(make_uniform_schedule(8, 1.0, 1.0).status == ScheduleStatus::InvalidTerminal);

    const auto clamped = make_uniform_schedule(10, 5.0, 0.02);
    CHECK(clamped.valid());
    for (std::size_t i = 0; i < 10; ++i) CHECK(clamped.sigma(i) >= 0.02);
    CHECK(clamped.sigma(1) > 0.02);
    CHECK(clamped.sigma(10) == 0.0);

    CHECK(approx(resolution_shift(128.0), 0.5));
    CHECK(approx(resolution_shift(8192.0), 0.9));
    CHECK(approx(resolution_shift(16384.0), 0.9));
    CHECK(approx(resolution_shift(4096.0), 0.5 + 0.4 * (3840.0 / 7936.0)));
    CHECK(std::isnan(resolution_shift(4096.0, 0.5, 0.9, 8192.0, 256.0)));

    const auto lo = make_resolution_schedule(20, 256.0);
    const auto hi = make_resolution_schedule(20, 8192.0);
    CHECK(lo.valid() && hi.valid());
    CHECK(hi.sigma(1) > lo.sigma(1));  // stronger shift keeps more high-noise mass
}

void test_timestep_and_moe_boundary() {
    using namespace strata::media;
    CHECK(approx(sigma_to_timestep(0.875, 1000), 875.0));
    CHECK(approx(sigma_to_timestep(0.9, 1000), 900.0));
    CHECK(sigma_to_timestep(-0.1, 1000) < 0.0);
    CHECK(sigma_to_timestep(0.5, 0) < 0.0);

    CHECK(crosses_moe_boundary(0.9, 0.874, 0.875));
    CHECK(!crosses_moe_boundary(0.874, 0.8, 0.875));
    CHECK(!crosses_moe_boundary(0.875, 0.875, 0.875));

    const auto sched = make_uniform_schedule(40, 5.0);
    CHECK(sched.valid());
    int crossings_t2v = 0, crossings_i2v = 0;
    for (std::size_t i = 0; i < sched.steps(); ++i) {
        crossings_t2v += crosses_moe_boundary(sched.sigma(i), sched.sigma(i + 1), 0.875) ? 1 : 0;
        crossings_i2v += crosses_moe_boundary(sched.sigma(i), sched.sigma(i + 1), 0.900) ? 1 : 0;
    }
    CHECK(crossings_t2v == 1 && crossings_i2v == 1);
}

void test_cfg_guidance() {
    using namespace strata::media;
    const std::vector<float> cond{1.0f, 2.0f, -3.0f};
    const std::vector<float> uncond{0.0f, 1.0f, -1.0f};
    std::vector<float> out;
    guided_velocity(cond, uncond, 1.0f, out);
    CHECK(out == cond);
    guided_velocity(cond, uncond, 2.0f, out);
    CHECK(out.size() == 3 && out[0] == 2.0f && out[1] == 3.0f && out[2] == -5.0f);
    guided_velocity(cond, uncond, 0.0f, out);
    CHECK(out == uncond);
}

void test_discrete_flow_euler_bit_exact() {
    using namespace strata::media;
    // Independent float32 reference with three separate loops (sampler_ref.py order).
    std::vector<float> ref{4.0f, -2.0f, 0.5f};
    const std::vector<float> vel{1.0f, 3.0f, -1.0f};
    const float sigma = 0.5f, next = 0.25f;
    {
        const float c_skip = 1.0f, c_out = -sigma;
        std::vector<float> den(ref.size()), d(ref.size());
        for (std::size_t i = 0; i < ref.size(); ++i) den[i] = vel[i] * c_out + ref[i] * c_skip;
        for (std::size_t i = 0; i < ref.size(); ++i) d[i] = (ref[i] - den[i]) / sigma;
        for (std::size_t i = 0; i < ref.size(); ++i) ref[i] = ref[i] + d[i] * (next - sigma);
    }
    CHECK(ref[0] == 3.75f && ref[1] == -2.75f && ref[2] == 0.75f);

    std::vector<float> x{4.0f, -2.0f, 0.5f};
    std::vector<float> scratch;
    step_discrete_flow_euler(x, vel, sigma, next, scratch);
    CHECK(x.size() == ref.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        CHECK(x[i] == ref[i]);  // bit-exact float32
    }
    const auto before = x;
    step_discrete_flow_euler(x, vel, 0.0f, 0.0f, scratch);
    CHECK(x == before);
    step_discrete_flow_euler(x, vel, 0.7f, 0.7f, scratch);
    CHECK(x == before);
}

void test_integrators() {
    using namespace strata::media;
    const auto sched = make_uniform_schedule(10, 1.0);
    CHECK(sched.valid());

    // Constant velocity: all three integrators are exact.
    auto const_v = [](const std::vector<double>&, double) {
        return std::vector<double>{-1.0, -2.0};
    };
    for (auto method : {Integrator::Euler, Integrator::Heun, Integrator::AdamsBashforth2}) {
        std::vector<double> x{2.0, 5.0};
        CHECK(integrate_schedule(x, sched, const_v, method));
        CHECK(approx(x[0], 3.0, 1e-9) && approx(x[1], 7.0, 1e-9));
    }

    // Velocity independent of x but linear in sigma: v(sigma) = sigma.
    // Exact integral from sigma=1 to 0 is -0.5. Heun (trapezoid) is exact;
    // AB2 is exact after step 0 but its first step falls back to Euler
    // (-0.25 vs exact -0.21875), so total is -0.53125; Euler gives -0.625.
    auto linear_v = [](const std::vector<double>&, double s) {
        return std::vector<double>{s};
    };
    const auto s4 = make_uniform_schedule(4, 1.0);
    std::vector<double> xe{0.0};
    std::vector<double> xh{0.0};
    std::vector<double> xa{0.0};
    CHECK(integrate_schedule(xe, s4, linear_v, Integrator::Euler));
    CHECK(integrate_schedule(xh, s4, linear_v, Integrator::Heun));
    CHECK(integrate_schedule(xa, s4, linear_v, Integrator::AdamsBashforth2));
    CHECK(approx(xh[0], -0.5, 1e-12) && approx(xa[0], -0.53125, 1e-12));
    CHECK(approx(xe[0], -0.625, 1e-12));

    // Linear ODE dx/dsigma = x, x(0) = exp(-1) with 400 steps.
    auto lin_ode = [](const std::vector<double>& x, double) {
        return std::vector<double>{x[0]};
    };
    const auto s400 = make_uniform_schedule(400, 1.0);
    std::vector<double> x_euler{1.0}, x_heun{1.0}, x_ab2{1.0};
    CHECK(integrate_schedule(x_euler, s400, lin_ode, Integrator::Euler));
    CHECK(integrate_schedule(x_heun, s400, lin_ode, Integrator::Heun));
    CHECK(integrate_schedule(x_ab2, s400, lin_ode, Integrator::AdamsBashforth2));
    const double exact = std::exp(-1.0);
    CHECK(std::fabs(x_heun[0] - exact) < std::fabs(x_euler[0] - exact));
    CHECK(std::fabs(x_ab2[0] - exact) < std::fabs(x_euler[0] - exact));
    CHECK(approx(x_heun[0], exact, 1e-6) && approx(x_ab2[0], exact, 1e-6));

    // Invalid schedule / mismatched velocity size return false.
    std::vector<double> y{1.0};
    CHECK(!integrate_schedule(y, make_uniform_schedule(0), lin_ode, Integrator::Euler));
    CHECK(!integrate_schedule(y, sched, [](const std::vector<double>&, double) {
        return std::vector<double>{1.0, 2.0};
    }, Integrator::Euler));
}

}  // namespace

int main() {
    test_schedule_validation();
    test_canonical_distilled_tables();
    test_shifts_and_uniform_schedules();
    test_timestep_and_moe_boundary();
    test_cfg_guidance();
    test_discrete_flow_euler_bit_exact();
    test_integrators();
    std::cout << "MEDIA_FLOW_SCHEDULER_TEST PASS (" << g_checks << " checks)\n";
    return 0;
}
