#include "board_fixture.hpp"
#include "../hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip"

#include <algorithm>
#include <array>
#include <limits>

namespace {
using namespace nano_board;
namespace k = strata::nemochonk::hip_gfx1101;
constexpr unsigned layer = 7, stride = 640, page = 64, layers = 8, ctx = 193;
constexpr unsigned kd = 256, id = 128;
constexpr float poison = -12345.f;
constexpr double scale = .25;
constexpr std::array<uint32_t, 4> pages{2, 0, 3, 1};

double e4m3(uint8_t b) {
  const unsigned e = (b >> 3) & 15, m = b & 7;
  const double sign = (b & 128) ? -1. : 1.;
  if (e == 15 && m == 7) return 0.;
  return sign * (e == 0 ? std::ldexp(double(m), -9) : std::ldexp(1. + m / 8., int(e) - 7));
}

uint8_t code(unsigned t, unsigned d, unsigned salt) {
  constexpr uint8_t values[] = {0, 0x80, 1, 0x07, 0x29, 0x30, 0x38, 0xa9,
                                 0xb0, 0xb8, 0x3e, 0xbe, 0x7f, 0xff, 0x7e, 0xfe};
  return values[(t * 13 + d * 11 + d / 7 + t / 19 + salt) % std::size(values)];
}
float query(unsigned h, unsigned d) {
  return float(int((37 * d + 13 * h + d / 11) % 33) - 16) / 128.f;
}

void cache_tests(unsigned pad) {
  // The oracle writes an independent page-major [phys][layer][K|V|indexer]
  // image. A permuted table and poisoned untouched layers catch layout bugs.
  std::vector<uint8_t> pool(pad + pages.size()*layers*page*stride, uint8_t{0x3f});
  for (unsigned t = 0; t < ctx; ++t) {
    const size_t base = pad + (size_t(pages[t/page])*layers + layer)*page*stride;
    for (unsigned d = 0; d < kd; ++d) {
      pool[base + (t%page)*kd+d] = code(t,d,1);
      pool[base + page*kd + (t%page)*kd+d] = code(t,d,3);
    }
    for (unsigned d = 0; d < id; ++d) pool[base + 2*page*kd + (t%page)*id+d] = code(t,d,5);
  }
  Device<uint8_t> d_pool(pool);
  Device<uint32_t> table(std::vector<uint32_t>(pages.begin(), pages.end()));
  const std::vector<float> weights{.5f, -.125f, .75f, 1.5f};
  std::vector<float> q(4*id);
  for (unsigned h = 0; h < 4; ++h) for (unsigned d = 0; d < id; ++d) q[h*id+d] = query(h,d);
  Device<float> d_q(q), d_w(weights), d_score(ctx+1);
  // page and wave boundaries, including both sides of a 4-token burst.
  for (unsigned length : {1u, 3u, 4u, 5u, 7u, 8u, 9u, 63u, 64u, 65u, 127u, 129u, ctx}) {
    for (bool relu : {false, true}) {
      d_score.put(std::vector<float>(ctx+1, poison));
      hip_check(k::launch_dsa_indexer_score_paged_gfx1101(
          d_q.data(), relu ? d_w.data() : nullptr, d_pool.data()+pad, table.data(),
          d_score.data(), length, layer, scale, relu, nullptr), "DSA indexer launch");
      hip_check(hipDeviceSynchronize(), "DSA indexer completion");
      const auto scores = d_score.get();
      for (unsigned t = 0; t < length; ++t) {
        double want = 0;
        for (unsigned h = 0; h < 4; ++h) {
          double dot = 0;
          for (unsigned d = 0; d < id; ++d) dot += q[h*id+d] * e4m3(code(t,d,5)) * scale;
          want += relu ? std::max(0., dot)*weights[h] : dot;
        }
        near(scores[t], want, 1e-5, 2e-6, "FP8 indexer score", t);
      }
      for (unsigned t = length; t <= ctx; ++t) require(scores[t] == poison, "DSA wrote beyond seq_len");
    }
  }
  if (pad != 0) return; // sparse MQA's uint2 loads need 8-byte alignment

  std::vector<uint32_t> picks{192, 0, 65, 191, 127, 64, 61, 2, 128, 175, 10, 132};
  Device<uint32_t> selected(picks);
  std::vector<float> queries(16*kd);
  for (unsigned h = 0; h < 16; ++h) for (unsigned d = 0; d < kd; ++d) queries[h*kd+d] = query(h,d);
  Device<float> d_queries(queries), output(std::vector<float>(16*kd+1, poison));
  constexpr float sm = .0625f, ks = .25f, vs = .125f;
  hip_check(k::launch_dsa_sparse_mqa_decode_gfx1101(d_queries.data(), d_pool.data(),
      table.data(), selected.data(), output.data(), ctx, static_cast<uint32_t>(picks.size()), layer,
      sm, ks, vs, nullptr), "sparse MQA launch");
  hip_check(hipDeviceSynchronize(), "sparse MQA completion");
  const auto got = output.get();
  require(got.back() == poison, "DSA MQA wrote beyond output");
  for (unsigned h = 0; h < 16; ++h) {
    std::vector<double> logits(picks.size());
    for (size_t j = 0; j < picks.size(); ++j)
      for (unsigned d = 0; d < kd; ++d) logits[j] += queries[h*kd+d]*e4m3(code(picks[j],d,1))*ks*sm;
    const double largest = *std::max_element(logits.begin(), logits.end());
    double sum = 0.;
    for (auto& x : logits) { x = std::exp(x - largest); sum += x; }
    for (unsigned d = 0; d < kd; ++d) {
      double want = 0.;
      for (size_t j = 0; j < picks.size(); ++j) want += (logits[j] / sum)*e4m3(code(picks[j],d,3))*vs;
      near(got[h*kd+d], want, 2e-5, 4e-5, "sparse MQA", h*kd+d);
    }
  }
}

void compact() {
  std::vector<float> scores(4111);
  for (unsigned i = 0; i < scores.size(); ++i) scores[i] = float((i*47)%257)/128.f - 1.f;
  scores[19] = std::numeric_limits<float>::quiet_NaN();
  scores[86] = std::numeric_limits<float>::infinity();
  Device<float> score(scores);
  for (const auto& [limit, threshold] : {std::pair{2048u, .8f}, std::pair{2048u, -.9f},
                                       std::pair{17u, 0.f}, std::pair{2048u, 10.f}}) {
    Device<uint32_t> out(std::vector<uint32_t>(limit+1, UINT32_MAX)), count(std::vector<uint32_t>{0});
    hip_check(k::launch_dsa_indexer_topk_compact_gfx1101(score.data(), out.data(), count.data(),
        static_cast<uint32_t>(scores.size()), limit, threshold, nullptr), "compaction launch");
    hip_check(hipDeviceSynchronize(), "compaction completion");
    const auto got = out.get();
    const unsigned n = count.get()[0];
    const unsigned hits = static_cast<unsigned>(std::count_if(scores.begin(), scores.end(),
        [threshold](float x) { return x >= threshold; }));
    require(n == std::min(hits, limit), "incorrect count/cap in threshold compaction");
    std::vector<bool> seen(scores.size(), false);
    for (unsigned i = 0; i < n; ++i) {
      const auto t = got[i];
      require(t < scores.size() && !seen[t] && scores[t] >= threshold,
              "compaction returned a duplicate, out-of-range or below-threshold position");
      seen[t] = true;
    }
    for (size_t i = n; i < got.size(); ++i) require(got[i] == UINT32_MAX, "compaction wrote beyond count");
  }
}
} // namespace

int main() {
  return nano_board::run("Nano paged FP8 DSA scores, threshold compaction and MQA", [] {
    cache_tests(0); cache_tests(4); compact();
  });
}
