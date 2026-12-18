#include "board_fixture.hpp"
#include "../hip/nemochonk_moe_router_sqrelu_gfx1101.hip"

#include <algorithm>
#include <numeric>
#include <limits>

namespace {
using namespace nano_board;
namespace k = strata::nemochonk::hip_gfx1101;
constexpr int top = 10;
constexpr float poison = -12345.f;

double sigmoid(float logit) {
  const double x = std::isfinite(logit) ? logit : -80.;
  return 1. / (1. + std::exp(-x));
}

void route(int experts, bool biased) {
  constexpr int tokens = 7;  // four waves per block, then a partial final block
  std::vector<float> logits(experts * tokens), bias(experts);
  for (int e = 0; e < experts; ++e)
    bias[e] = static_cast<float>((73 * e) % 521 - 260) / 1024.f;
  if (biased) bias[experts - 1] = std::numeric_limits<float>::quiet_NaN();
  for (int t = 0; t < tokens; ++t)
    for (int e = 0; e < experts; ++e)
      logits[t * experts + e] = t == 0 ? 0.f : float((e * 17 + t * 11) % 9 - 4) / 2.f;
  logits[2 * experts + 1] = std::numeric_limits<float>::infinity();
  logits[3 * experts + 2] = std::numeric_limits<float>::quiet_NaN();
  for (int e = 0; e < experts; ++e) logits[6 * experts + e] = -80.f;
  Device<float> d_logits(logits), d_bias(bias), d_weight(std::vector<float>(tokens * top + 1, poison));
  Device<uint16_t> d_id(std::vector<uint16_t>(tokens * top + 1, 65535));
  hip_check(k::launch_nemochonk_moe_router_top10_gfx1101(d_logits.data(),
      biased ? d_bias.data() : nullptr, d_id.data(), d_weight.data(), tokens, experts), "router launch");
  hip_check(hipDeviceSynchronize(), "router completion");
  const auto ids = d_id.get();
  const auto weights = d_weight.get();
  require(ids.back() == 65535 && weights.back() == poison, "router wrote past token tail");

  for (int t = 0; t < tokens; ++t) {
    std::vector<double> mass(experts);
    std::vector<float> score(experts);
    for (int e = 0; e < experts; ++e) {
      mass[e] = sigmoid(logits[t * experts + e]);
      const float b = biased && std::isfinite(bias[e]) ? bias[e] : 0.f;
      score[e] = static_cast<float>(mass[e]) + b;
    }
    std::vector<int> order(experts);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return score[a] > score[b]; });
    double sum = 0;
    for (int j = 0; j < top; ++j) sum += mass[order[j]];
    for (int j = 0; j < top; ++j) {
      const size_t i = size_t(t) * top + j;
      require(ids[i] == order[j], "router selected different expert at token " + std::to_string(t) +
                " rank " + std::to_string(j) + " got=" + std::to_string(ids[i]) +
                " expected=" + std::to_string(order[j]));
      near(weights[i], sum > 1e-12 ? 3.16 * mass[order[j]] / sum : 0.,
           2e-6, 2e-6, "route weight", i);
    }
  }
}

void activation(int n, bool unaligned) {
  const int base = unaligned ? 1 : 0;
  std::vector<float> x(base + n + 1);
  for (int i = 0; i < n; ++i) x[base + i] = (float(i % 61) - 12.f) * .75f;
  x[base] = std::numeric_limits<float>::quiet_NaN();
  if (n > 2) x[base + 2] = std::numeric_limits<float>::infinity();
  Device<float> input(x), output(std::vector<float>(x.size(), poison));
  hip_check(k::launch_nemochonk_sqrelu_tanh16_gfx1101(
      input.data() + base, output.data() + base, n), "SqReLU launch");
  hip_check(hipDeviceSynchronize(), "SqReLU completion");
  const auto got = output.get();
  require(got.back() == poison && (!base || got.front() == poison), "activation wrote past fixture");
  for (int i = 0; i < n; ++i) {
    const double v = x[base+i];
    const double y = std::isfinite(v) ? 16.0 * std::tanh(std::max(0., v) / 16.) : 0.;
    near(got[base+i], y*y, 1e-6, 3e-6, "SqReLU", i);
  }
}
} // namespace

int main() {
  return nano_board::run("Nano MoE router (score-bias) and SqReLU", [] {
    for (int n : {17, 257, 512}) for (bool bias : {false, true}) route(n, bias);
    for (int n : {1, 3, 4, 1023, 1024, 1025, 1031}) for (bool unaligned : {false, true})
      activation(n, unaligned);
  });
}
