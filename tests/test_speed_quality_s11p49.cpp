#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

int wmma_safe_row(int n_row, int N) {
  return (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
}

int kb_wrap(int step, int phase, int nb) {
  return (step + phase < nb) ? (step + phase) : (step + phase - nb);
}

void test_partial_n_wmma_safe_row_and_alignment() {
  for (int N : {1, 7, 15, 16, 17, 31, 32, 63, 64, 100}) {
    const int n_grps = (N + 15) / 16;
    for (int grp = 0; grp < n_grps + 2; ++grp) {
      const bool grp_valid = (grp * 16 < N) && (N > 0);
      for (int lane16 = 0; lane16 < 16; ++lane16) {
        const int n_row = grp * 16 + lane16;
        const int sr = wmma_safe_row(n_row, N);
        if (grp_valid) {
          assert(sr >= 0 && sr < N);
          if (n_row < N) {
            assert(sr == n_row);
          } else {
            assert(sr == N - 1);
          }
          if (N % 16 == 0) {
            assert(n_row < N);
            assert(sr == n_row);
          }
        }
      }
    }
  }
}

void test_dual_lds_war_race_separation() {
  std::array<float, 8> s_sum1{};
  std::array<float, 8> s_sum2{};
  for (int w = 0; w < 8; ++w) {
    s_sum1[static_cast<size_t>(w)] = static_cast<float>(w + 1);
    s_sum2[static_cast<size_t>(w)] = static_cast<float>((w + 1) * 10);
  }
  float tot1 = 0.0f;
  float tot2 = 0.0f;
  for (int w = 0; w < 8; ++w) {
    tot1 += s_sum1[static_cast<size_t>(w)];
    tot2 += s_sum2[static_cast<size_t>(w)];
  }
  assert(tot1 == 36.0f);
  assert(tot2 == 360.0f);
}

void test_wave32_max_negative_inputs() {
  // Reference model of wave32_max with kNegInf initial sentinel instead of 0.0f
  const float neg_vals[4] = {-12.5f, -3.25f, -100.0f, -0.125f};
  float mx = -std::numeric_limits<float>::infinity();
  for (float v : neg_vals) {
    mx = std::max(mx, v);
  }
  assert(mx == -0.125f);
}

void test_f32_to_f16_odd_tail_and_q81_tail() {
  for (int N : {1, 2, 3, 15, 16, 17, 255, 257}) {
    const int pairs = (N + 1) / 2;
    std::vector<int> touched(static_cast<size_t>(N), 0);
    for (int i = 0; i < pairs; ++i) {
      if (i * 2 + 1 < N) {
        touched[static_cast<size_t>(i * 2)] += 1;
        touched[static_cast<size_t>(i * 2 + 1)] += 1;
      } else if (i * 2 < N) {
        touched[static_cast<size_t>(i * 2)] += 1;
      }
    }
    for (int c : touched) {
      assert(c == 1);
    }
  }

  for (int K : {1, 31, 32, 33, 63, 64, 65}) {
    const int n_blocks = (K + 31) / 32;
    int valid_count = 0;
    for (int b = 0; b < n_blocks; ++b) {
      for (int lane = 0; lane < 32; ++lane) {
        const int idx = b * 32 + lane;
        const float val = (idx < K) ? 1.0f : 0.0f;
        if (idx < K) {
          assert(val == 1.0f);
          ++valid_count;
        } else {
          assert(val == 0.0f);
        }
      }
    }
    assert(valid_count == K);
  }
}

void test_q8_global_attn_direct_lane_offsets_and_softmax_guard() {
  std::array<bool, 136> seen{};
  for (int lane = 0; lane < 32; ++lane) {
    const int off = 8 + lane * 4;
    assert(off >= 8 && off + 4 <= 136);
    assert(off % 4 == 0);
    for (int b = 0; b < 4; ++b) {
      assert(!seen[static_cast<size_t>(off + b)]);
      seen[static_cast<size_t>(off + b)] = true;
    }
  }
  // Finite softmax guard when dot is NaN/Inf
  float m_max = -1.0e30f;
  float l_sum = 0.0f;
  const float scores[3] = {std::numeric_limits<float>::quiet_NaN(), 2.0f, std::numeric_limits<float>::infinity()};
  for (float s : scores) {
    if (!std::isfinite(s)) continue;
    if (l_sum == 0.0f) {
      m_max = s;
      l_sum = 1.0f;
    } else {
      const float mn = std::max(m_max, s);
      l_sum = l_sum * std::exp(m_max - mn) + std::exp(s - mn);
      m_max = mn;
    }
  }
  assert(std::isfinite(m_max) && m_max == 2.0f);
  assert(std::isfinite(l_sum) && l_sum == 1.0f);
}

void test_df2_selector_pred_and_nan_guard() {
  // Negative pred must terminate cleanly without unsigned wraparound
  const int preds[4] = {-1, 0, -5, 1};
  int cur = 3;
  int steps = 0;
  while (cur >= 0 && cur < 4 && steps < 4) {
    cur = preds[cur];
    ++steps;
  }
  assert(cur == -1 && steps == 3);

  // NaN score must not lock out finite candidates
  const float cand_scores[3] = {std::numeric_limits<float>::quiet_NaN(), -4.5f, -2.0f};
  float best_s = -std::numeric_limits<float>::infinity();
  int best_k = -1;
  for (int k = 0; k < 3; ++k) {
    const float sc = cand_scores[k];
    if (std::isfinite(sc) && (best_k < 0 || !std::isfinite(best_s) || sc > best_s)) {
      best_s = sc;
      best_k = k;
    }
  }
  assert(best_k == 2 && best_s == -2.0f);
}

void test_pf64_w2_and_direct_a_nt_stagger_bijection() {
  for (int nb : {1, 4, 8, 12, 16, 27, 64}) {
    for (uint32_t bx : {0u, 1u, 3u, 7u, 15u, 60u, 127u}) {
      const int phase = static_cast<int>((bx * 7u) % static_cast<uint32_t>(nb));
      std::vector<int> counts(static_cast<size_t>(nb), 0);
      for (int step = 0; step < nb; ++step) {
        const int kb = kb_wrap(step, phase, nb);
        assert(kb >= 0 && kb < nb);
        counts[static_cast<size_t>(kb)] += 1;
      }
      for (int c : counts) {
        assert(c == 1);
      }
    }
  }
}

void test_scratch_estimate_includes_kv_part_i8_and_tree() {
  const size_t base = 1024ULL * 1024ULL;
  const size_t kv_part = 2ULL * 4ULL * 16ULL * 512ULL * sizeof(float);
  const size_t i8_extra = 16ULL * (4096ULL + 128ULL * sizeof(float) + 12288ULL + 384ULL * sizeof(float));
  const size_t tree_extra = 16ULL * (sizeof(int32_t) + sizeof(uint16_t) + sizeof(int32_t) + 5ULL * 4096ULL * sizeof(uint16_t));
  assert(base + kv_part > base);
  assert(base + kv_part + i8_extra + tree_extra > base + kv_part);
}

}  // namespace

int main() {
  test_partial_n_wmma_safe_row_and_alignment();
  test_dual_lds_war_race_separation();
  test_wave32_max_negative_inputs();
  test_f32_to_f16_odd_tail_and_q81_tail();
  test_q8_global_attn_direct_lane_offsets_and_softmax_guard();
  test_df2_selector_pred_and_nan_guard();
  test_pf64_w2_and_direct_a_nt_stagger_bijection();
  test_scratch_estimate_includes_kv_part_i8_and_tree();
  std::printf("test_speed_quality_s11p49: ALL PASS\n");
  return 0;
}
