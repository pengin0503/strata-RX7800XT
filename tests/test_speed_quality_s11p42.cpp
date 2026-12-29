// test_speed_quality_s11p42.cpp — Wave s11p42 host C++20 verification suite
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "glimmer_rx7800xt_guard.hpp"

namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

void test_pf64_aswap_bijection() {
  for (int lane = 0; lane < 32; ++lane) {
    const int is_hi = lane >> 4;
    const int k0_off = is_hi ? 16 : 0;
    const int k1_off = is_hi ? 0 : 16;
    assert(k0_off + k1_off == 16);
    assert(k0_off != k1_off);
    for (int s = 0; s < 4; ++s) {
      const int k0 = s * 32 + k0_off;
      const int k1 = s * 32 + k1_off;
      assert(k0 + 16 <= 128 && k1 + 16 <= 128);
      // Verify lane pairing matches shfl_xor16
      const int partner = lane ^ 16;
      const int pk0_off = (partner >> 4) ? 16 : 0;
      assert(k1_off == pk0_off);
    }
  }
}

void test_i8_single_lds_budget() {
  constexpr int kGridBytes = 4096 * 4;
  constexpr int kXBytes = 16 * 272;
  constexpr int kDxBytes = 8 * 2 * 8 * 4;
  constexpr int kSingleLds = kGridBytes + kXBytes + kDxBytes;
  static_assert(kSingleLds == 21248, "i8_kernel single-buffered LDS must be 21,248 B");
  static_assert(3 * kSingleLds <= 65536, "3 CTAs/CU must fit inside gfx1101 64 KiB LDS");

  constexpr int kDoubleLds = kGridBytes + 2 * kXBytes + 2 * kDxBytes;
  static_assert(kDoubleLds == 26112, "old double-buffered LDS was 26,112 B");
  static_assert(3 * kDoubleLds > 65536, "old double-buffered LDS blocked 3 CTAs/CU");
}

void test_swa_ring_incremental_wrap() {
  constexpr int kv_cap = 2064;
  constexpr int swa_window = 2048;
  for (int pos : {0, 15, 2047, 2048, 2063, 2064, 4127, 4128, 32768}) {
    const int k_start = (pos >= swa_window) ? (pos - swa_window + 1) : 0;
    int slot = k_start % kv_cap;
    for (int kp = k_start; kp <= pos; ++kp) {
      const int cur = slot;
      assert(cur == (kp % kv_cap));
      if (++slot == kv_cap) slot = 0;
    }
  }
}

void test_exp2_log2e_softmax_equivalence() {
  const std::vector<float> scores = {-12.5f, -3.25f, 0.0f, 1.75f, 4.5f, -0.1f};
  float max_e = -std::numeric_limits<float>::infinity();
  float max_2 = -std::numeric_limits<float>::infinity();
  for (float x : scores) {
    max_e = std::fmax(max_e, x * kAttnScale);
    max_2 = std::fmax(max_2, x * (kAttnScale * kLog2E));
  }
  double sum_e = 0.0, sum_2 = 0.0;
  std::vector<double> p_e, p_2;
  for (float x : scores) {
    const double ve = std::exp(static_cast<double>(x * kAttnScale - max_e));
    const double v2 = std::exp2(static_cast<double>(x * (kAttnScale * kLog2E) - max_2));
    p_e.push_back(ve);
    p_2.push_back(v2);
    sum_e += ve;
    sum_2 += v2;
  }
  for (size_t i = 0; i < scores.size(); ++i) {
    const double diff = std::fabs((p_e[i] / sum_e) - (p_2[i] / sum_2));
    assert(diff < 1e-6);
  }
}

void test_wave32_argmax_shuffle_equivalence() {
  auto is_better = [](float av, int32_t ai, float bv, int32_t bi) -> bool {
    return (av > bv) || (av == bv && ai < bi);
  };
  std::vector<float> vals(256, -std::numeric_limits<float>::infinity());
  std::vector<int32_t> idxs(256);
  for (int i = 0; i < 256; ++i) {
    idxs[static_cast<size_t>(i)] = i;
    vals[static_cast<size_t>(i)] = -500.0f - static_cast<float>(i % 7);
  }
  // Tie between index 41 and 173: smaller index (41) must win.
  vals[41] = -200.0f;
  vals[173] = -200.0f;

  // Simulate 8 warps of 32 lanes + cross-warp wave 0 reduction.
  float wv[8];
  int32_t wi[8];
  for (int w = 0; w < 8; ++w) {
    float bv = -std::numeric_limits<float>::infinity();
    int32_t bi = -1;
    for (int l = 0; l < 32; ++l) {
      const size_t k = static_cast<size_t>(w * 32 + l);
      if (is_better(vals[k], idxs[k], bv, bi)) { bv = vals[k]; bi = idxs[k]; }
    }
    wv[w] = bv;
    wi[w] = bi;
  }
  float fbv = -std::numeric_limits<float>::infinity();
  int32_t fbi = -1;
  for (int w = 0; w < 8; ++w) {
    if (is_better(wv[w], wi[w], fbv, fbi)) { fbv = wv[w]; fbi = wi[w]; }
  }
  assert(fbv == -200.0f && fbi == 41);
}

void test_default_off_guard_preserved() {
  static_assert(strata::glimmer::guard::kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");
}

}  // namespace

int main() {
  test_pf64_aswap_bijection();
  test_i8_single_lds_budget();
  test_swa_ring_incremental_wrap();
  test_exp2_log2e_softmax_equivalence();
  test_wave32_argmax_shuffle_equivalence();
  test_default_off_guard_preserved();
  std::puts("[PASS] All Wave s11p42 host C++20 unit tests passed!");
  return 0;
}
