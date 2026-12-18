#include "board_fixture.hpp"
#include "../hip/nemochonk_gdp_householder3_gfx1101.hip"

#include <algorithm>
#include <array>
#include <limits>

namespace {
using namespace nano_board;
namespace k = strata::nemochonk::hip;
namespace n = strata::nemochonk;
constexpr double poison = -12345.;

double clean(float v) { return std::isfinite(v) ? v : 0.; }
double silu(double v) { return v / (1. + std::exp(-v)); }
float fixture(size_t i, int seed) {
  return float(int((i * unsigned(seed) + 9) % 61) - 30) / 128.f;
}

void conv4() {
  constexpr unsigned batch = 2, channels = 259;
  constexpr size_t elems = batch * channels;
  std::vector<float> w(4 * channels), bias(channels), x(elems), state(4 * elems);
  for (size_t i = 0; i < w.size(); ++i) w[i] = fixture(i, 11);
  for (size_t i = 0; i < bias.size(); ++i) bias[i] = fixture(i, 17);
  for (size_t i = 0; i < state.size(); ++i) state[i] = fixture(i, 23);
  state[3] = std::numeric_limits<float>::infinity();
  Device<float> input(elems), d_state(state), d_weight(w), d_bias(bias);
  Device<float> d_y(std::vector<float>(elems + 1, float(poison)));
  std::vector<double> history(state.begin(), state.end());
  for (int step = 0; step < 5; ++step) {
    const bool gated = step % 2 != 0, use_bias = step != 2;
    for (size_t i = 0; i < x.size(); ++i) x[i] = fixture(i + step * 17, 7 + step * 2);
    x[step * 31] = std::numeric_limits<float>::quiet_NaN();
    input.put(x);
    hip_check(k::launch_nemochonk_gdp_conv4_gfx1101(input.data(), d_state.data(),
        d_weight.data(), use_bias ? d_bias.data() : nullptr, d_y.data(),
        batch, channels, gated, nullptr), "GDP conv4 launch");
    hip_check(hipDeviceSynchronize(), "GDP conv4 completion");
    const auto got = d_y.get();
    const auto gpu_state = d_state.get();
    require(got.back() == poison, "conv4 wrote past batch tail");
    for (size_t i = 0; i < elems; ++i) {
      auto* h = history.data() + 4 * i;
      for (int j = 0; j < 3; ++j) h[j] = clean(float(h[j+1]));
      h[3] = clean(x[i]);
      const size_t c = i % channels;
      double want = use_bias ? bias[c] : 0.;
      for (int j = 0; j < 4; ++j) {
        want += h[j] * w[4*c+j];
        near(gpu_state[4*i+j], h[j], 0., 0., "conv4 history", 4*i+j);
      }
      near(got[i], gated ? silu(want) : want, 1e-6, 2e-6, "conv4 output", i);
    }
  }
}

void recurrent() {
  constexpr unsigned batch = 2, heads = n::kGdpNumQkHeads, dk = n::kGdpQkDim, dv = n::kGdpVDim;
  constexpr unsigned order = n::kGdpHouseholderOrder, bh = batch * heads;
  std::vector<float> state(size_t(bh)*dv*dk), q(size_t(bh)*dk), key(size_t(bh)*order*dk);
  std::vector<float> val(size_t(bh)*order*dv), beta(size_t(bh)*order), decay(bh), scale(heads);
  std::vector<float> gate(size_t(bh)*dv), weight(dv);
  for (size_t i = 0; i < state.size(); ++i) state[i] = fixture(i, 29);
  state[197] = std::numeric_limits<float>::quiet_NaN();
  for (size_t i = 0; i < scale.size(); ++i) scale[i] = i % 5 == 0 ? -.25f : .25f;
  for (size_t i = 0; i < weight.size(); ++i) weight[i] = 1.f + fixture(i, 17);
  Device<float> s(state), dq(q.size()), kk(key.size()), vv(val.size()), bb(beta.size()),
      dd(decay.size()), sc(scale), zz(gate.size()), ww(weight);
  Device<float> out(std::vector<float>(bh*dv+1, float(poison)));
  std::vector<double> expected(state.begin(), state.end()), y(bh*dv);
  constexpr float eps = 1e-5f;
  for (unsigned step = 0; step < 3; ++step) {
    const float ignore = std::numeric_limits<float>::quiet_NaN();
    const bool use_val = step != 1, use_gate = step != 2;
    for (unsigned t = 0; t < bh; ++t) {
      decay[t] = t % 9 == 0 ? ignore : (float(t % 7) - 3.f + .5f * step);
      for (unsigned i = 0; i < dk; ++i) q[t * dk + i] = fixture(t * dk + i + step, 17);
      for (unsigned r = 0; r < order; ++r) {
        beta[t * order + r] = float((t + r + step) % 7) / 2.f - .5f;
        for (unsigned d = 0; d < dk; ++d) {
          key[(t * order + r) * dk + d] =
            (r == 1 && t % 5 == 0) ? 0.f : fixture(d + t * 11 + r * 41 + step * 23, 7 + r * 2);
        }
        for (unsigned v = 0; v < dv; ++v) val[(t * order + r) * dv + v] = fixture(v + t + 19 * r + step, 11);
      }
      for (unsigned v = 0; v < dv; ++v) gate[t * dv + v] = fixture(v + t + step, 13);
    }
    q[3] = ignore;
    gate[5] = ignore;
    dq.put(q); kk.put(key); vv.put(val); bb.put(beta); dd.put(decay); zz.put(gate);
    hip_check(k::launch_nemochonk_gdp_householder3_step_gfx1101(s.data(), dq.data(), kk.data(),
        use_val ? vv.data() : nullptr, bb.data(), dd.data(), step ? sc.data() : nullptr,
        use_gate ? zz.data() : nullptr, step ? ww.data() : nullptr, out.data(), batch, heads,
        eps, nullptr), "GDP recurrent launch");
    hip_check(hipDeviceSynchronize(), "GDP recurrent completion");

    for (unsigned t = 0; t < bh; ++t) {
      const double x = clean(decay[t]);
      const double sp = std::isnan(decay[t]) ? 0. : std::log1p(std::exp(x));
      const double alpha = std::exp(-sp * (step ? std::max(0., double(scale[t % heads])) : 1.));
      auto* S = expected.data() + size_t(t)*dv*dk;
      for (size_t i = 0; i < dv*dk; ++i) S[i] = (std::isfinite(S[i]) ? S[i] : 0.) * alpha;
      for (unsigned r = 0; r < order; ++r) {
        std::array<double, dk> u{};
        double norm2 = 0.;
        for (unsigned d = 0; d < dk; ++d) {
          u[d] = key[(t*order+r)*dk+d];
          norm2 += u[d]*u[d];
        }
        if (norm2 <= 1e-12) continue;
        const double denom = std::sqrt(norm2);
        for (auto& a : u) a /= denom;
        const double b = std::clamp(double(beta[t*order+r]), 0., 2.);
        for (unsigned v = 0; v < dv; ++v) {
          double dot = 0.;
          for (unsigned d = 0; d < dk; ++d) dot += u[d]*S[v*dk+d];
          const double delta = b * ((use_val ? val[(t*order+r)*dv+v] : 0.) - dot);
          for (unsigned d = 0; d < dk; ++d) S[v*dk+d] += delta*u[d];
        }
      }
      double rms2 = 0.;
      for (unsigned v = 0; v < dv; ++v) {
        double dot = 0.;
        for (unsigned d = 0; d < dk; ++d) dot += clean(q[t*dk+d])*S[v*dk+d];
        y[t*dv+v] = dot;
        rms2 += dot*dot;
      }
      const double rms = std::sqrt(rms2 / dv + eps);
      for (unsigned v = 0; v < dv; ++v)
        y[t*dv+v] *= (step ? weight[v] : 1.) * (use_gate ? silu(clean(gate[t*dv+v])) : 1.) / rms;
    }
    const auto got_state = s.get(), got = out.get();
    require(got.back() == poison, "GDP wrote past batch/head output");
    for (size_t i = 0; i < expected.size(); ++i) near(got_state[i], expected[i], 3e-6, 2e-5, "GDP state", i);
    for (size_t i = 0; i < y.size(); ++i) near(got[i], y[i], 8e-6, 5e-5, "GDP output", i);
  }
}
} // namespace

int main() {
  return nano_board::run("Nano GDP conv4 and Householder-3 recurrent update", [] {
    conv4();
    recurrent();
  });
}
