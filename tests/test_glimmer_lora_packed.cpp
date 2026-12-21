#include "glimmer_lora_packed_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace lp = strata::glimmer::lora_packed;

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));  \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

static void naive_lora_add_ref(const void* a_ptr,
                               const void* b_ptr,
                               bool is_f16,
                               const float* x,
                               float* y,
                               int M,
                               int in_dim,
                               int out_dim,
                               int rank,
                               float scale) {
  if (scale == 0.0f || rank <= 0) return;
  std::vector<float> tmp(static_cast<std::size_t>(M) * rank, 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int r = 0; r < rank; ++r) {
      double acc = 0.0;
      for (int k = 0; k < in_dim; ++k) {
        const float av = is_f16
            ? lp::packed_fp16_to_fp32(static_cast<const uint16_t*>(a_ptr)[static_cast<std::size_t>(r) * in_dim + k])
            : static_cast<const float*>(a_ptr)[static_cast<std::size_t>(r) * in_dim + k];
        acc += static_cast<double>(av) * static_cast<double>(x[static_cast<std::size_t>(m) * in_dim + k]);
      }
      tmp[static_cast<std::size_t>(m) * rank + r] = static_cast<float>(acc);
    }
    for (int o = 0; o < out_dim; ++o) {
      double acc = 0.0;
      for (int r = 0; r < rank; ++r) {
        const float bv = is_f16
            ? lp::packed_fp16_to_fp32(static_cast<const uint16_t*>(b_ptr)[static_cast<std::size_t>(o) * rank + r])
            : static_cast<const float*>(b_ptr)[static_cast<std::size_t>(o) * rank + r];
        acc += static_cast<double>(tmp[static_cast<std::size_t>(m) * rank + r] * scale) * static_cast<double>(bv);
      }
      y[static_cast<std::size_t>(m) * out_dim + o] += static_cast<float>(acc);
    }
  }
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float mx = 0.0f;
  const std::size_t n = a.size();
  for (std::size_t i = 0; i < n; ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

static void fill_rand(std::mt19937& rng, std::vector<float>& v, float lo, float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  for (float& x : v) x = dist(rng);
}

static std::vector<uint16_t> to_f16_vec(const std::vector<float>& src) {
  std::vector<uint16_t> dst(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) {
    dst[i] = lp::packed_fp32_to_fp16(src[i]);
  }
  return dst;
}

static void test_traits_and_defaults() {
  static_assert(std::is_trivially_copyable_v<lp::GlimmerPackedLoraSlot>,
                "GlimmerPackedLoraSlot must be trivially copyable for HIP kernel arg pass");
  static_assert(std::is_trivially_copyable_v<lp::GlimmerPackedLoraGroup>,
                "GlimmerPackedLoraGroup must be trivially copyable for HIP kernel arg pass");
  CHECK(!lp::glimmer_lora_packed_enabled(), "STRATA_GLIMMER_LORA_PACKED must default to OFF (0)");
  CHECK(lp::GlimmerPackedLoraGroup::required_tmp_floats(1) == 1024U, "1 adapter tmp floats");
  CHECK(lp::GlimmerPackedLoraGroup::required_tmp_floats(2) == 2048U, "2 adapters tmp floats (fits d_blora_tmp_)");
  CHECK(lp::GlimmerPackedLoraGroup::required_tmp_floats(4) == 4096U, "4 adapters max tmp floats");
  std::printf("[PASS] traits_and_defaults (POD, default=0, tmp_floats={1024,2048,4096})\n");
}

static void test_single_lora_f16_r16() {
  std::mt19937 rng(101);
  const int M = 16;
  const int in_dim = 6656;
  const int out_dim = 4096;
  const int rank = 16;
  const float scale = 2.0f;  // alpha=32 / rank=16

  std::vector<float> x(static_cast<std::size_t>(M) * in_dim);
  std::vector<float> a_f32(static_cast<std::size_t>(rank) * in_dim);
  std::vector<float> b_f32(static_cast<std::size_t>(out_dim) * rank);
  fill_rand(rng, x, -0.5f, 0.5f);
  fill_rand(rng, a_f32, -0.05f, 0.05f);
  fill_rand(rng, b_f32, -0.05f, 0.05f);
  auto a_f16 = to_f16_vec(a_f32);
  auto b_f16 = to_f16_vec(b_f32);

  std::vector<float> y_base(static_cast<std::size_t>(M) * out_dim);
  fill_rand(rng, y_base, -1.0f, 1.0f);
  auto y_ref = y_base;
  auto y_got = y_base;

  naive_lora_add_ref(a_f16.data(), b_f16.data(), true, x.data(), y_ref.data(), M, in_dim, out_dim, rank, scale);

  lp::GlimmerPackedLoraGroup g{};
  g.num_adapters = 1;
  g.num_projs = 1;
  g.M = M;
  g.in_dim = in_dim;
  g.out_dims[0] = out_dim;
  g.d_y[0] = y_got.data();
  g.slots[0][0] = {a_f16.data(), b_f16.data(), rank, 1, scale};

  std::vector<float> tmp(lp::GlimmerPackedLoraGroup::required_tmp_floats(1), 0.0f);
  std::size_t x_reads = 0U;
  const auto plan = lp::run_packed_lora_group_cpu(g, x.data(), tmp.data(), tmp.size(), &x_reads);

  const float err = max_abs_diff(y_ref, y_got);
  CHECK(!plan.skipped, "single F16 r=16 must not be skipped");
  CHECK(plan.all_f16, "single F16 group must select all_f16=true");
  CHECK(plan.total_kernels() == 2 && plan.memset_calls == 1, "expected 1 memset + 2 kernels");
  CHECK(x_reads == static_cast<std::size_t>(M) * in_dim, "X must be read exactly once");
  CHECK(err < 1e-4f, "single F16 r=16 parity exceeded 1e-4");
  std::printf("[PASS] single_lora_f16_r16 (6656->4096, max_err=%.3e, x_reads=%zu)\n", err, x_reads);
}

static void test_stacked_2loras_qkvg_mixed() {
  std::mt19937 rng(202);
  const int M = 16;
  const int in_dim = 6656;
  const int out_dims[4] = {4096, 512, 512, 4096};  // Q, K, V, Gate
  const int ranks[2] = {16, 1};                    // Fable Coder (F16, r=16) + Uncensored (F32, r=1)
  const int is_f16[2] = {1, 0};
  const float scales[2] = {2.0f, 1.0f};

  std::vector<float> x(static_cast<std::size_t>(M) * in_dim);
  fill_rand(rng, x, -0.4f, 0.4f);

  std::vector<uint16_t> a16[4], b16[4];
  std::vector<float> a32[4], b32[4];
  std::vector<float> y_ref[4], y_got[4];

  lp::GlimmerPackedLoraGroup g{};
  g.num_adapters = 2;
  g.num_projs = 4;
  g.M = M;
  g.in_dim = in_dim;

  for (int p = 0; p < 4; ++p) {
    y_ref[p].resize(static_cast<std::size_t>(M) * out_dims[p]);
    fill_rand(rng, y_ref[p], -0.5f, 0.5f);
    y_got[p] = y_ref[p];
    g.out_dims[p] = out_dims[p];
    g.d_y[p] = y_got[p].data();

    // Adapter 0: F16 r=16
    std::vector<float> af0(static_cast<std::size_t>(ranks[0]) * in_dim);
    std::vector<float> bf0(static_cast<std::size_t>(out_dims[p]) * ranks[0]);
    fill_rand(rng, af0, -0.04f, 0.04f);
    fill_rand(rng, bf0, -0.04f, 0.04f);
    a16[p] = to_f16_vec(af0);
    b16[p] = to_f16_vec(bf0);
    g.slots[0][p] = {a16[p].data(), b16[p].data(), ranks[0], is_f16[0], scales[0]};
    naive_lora_add_ref(a16[p].data(), b16[p].data(), true, x.data(), y_ref[p].data(),
                       M, in_dim, out_dims[p], ranks[0], scales[0]);

    // Adapter 1: F32 r=1
    a32[p].resize(static_cast<std::size_t>(ranks[1]) * in_dim);
    b32[p].resize(static_cast<std::size_t>(out_dims[p]) * ranks[1]);
    fill_rand(rng, a32[p], -0.08f, 0.08f);
    fill_rand(rng, b32[p], -0.08f, 0.08f);
    g.slots[1][p] = {a32[p].data(), b32[p].data(), ranks[1], is_f16[1], scales[1]};
    naive_lora_add_ref(a32[p].data(), b32[p].data(), false, x.data(), y_ref[p].data(),
                       M, in_dim, out_dims[p], ranks[1], scales[1]);
  }

  std::vector<float> tmp(lp::GlimmerPackedLoraGroup::required_tmp_floats(2), 0.0f);
  std::size_t x_reads = 0U;
  const auto plan = lp::run_packed_lora_group_cpu(g, x.data(), tmp.data(), tmp.size(), &x_reads);

  CHECK(!plan.skipped, "stacked 2-LoRA group must not be skipped");
  CHECK(!plan.all_f16, "mixed F16+F32 group must select all_f16=false");
  CHECK(plan.active_slots == 8, "expected 8 active slots (2 adapters x 4 projs)");
  CHECK(plan.grid_a == 26, "6656/256 = 26 K-tiles");
  CHECK(plan.grid_b_x == 64 && plan.grid_b_y == 4, "grid_b = (4096/64=64, 4 projs)");
  CHECK(plan.total_kernels() == 2 && plan.memset_calls == 1, "expected 1 memset + 2 kernels (3 ops)");
  CHECK(x_reads == static_cast<std::size_t>(M) * in_dim,
        "shared X must be read ONCE across all 2 adapters x 4 projections");

  float worst = 0.0f;
  for (int p = 0; p < 4; ++p) {
    worst = std::max(worst, max_abs_diff(y_ref[p], y_got[p]));
  }
  CHECK(worst < 1e-4f, "stacked 2-LoRA Q/K/V/G parity exceeded 1e-4");
  std::printf("[PASS] stacked_2loras_qkvg_mixed (F16 r=16 + F32 r=1, max_err=%.3e, x_reads=%zu = 1x X)\n",
              worst, x_reads);
}

static void test_zero_scale_hot_bypass() {
  std::mt19937 rng(303);
  const int M = 16;
  const int in_dim = 256;
  const int out_dim = 128;
  const int rank = 16;

  std::vector<float> x(static_cast<std::size_t>(M) * in_dim);
  std::vector<float> a_f32(static_cast<std::size_t>(rank) * in_dim);
  std::vector<float> b_f32(static_cast<std::size_t>(out_dim) * rank);
  std::vector<float> y_init(static_cast<std::size_t>(M) * out_dim);
  fill_rand(rng, x, -1.0f, 1.0f);
  fill_rand(rng, a_f32, -0.1f, 0.1f);
  fill_rand(rng, b_f32, -0.1f, 0.1f);
  fill_rand(rng, y_init, -2.0f, 2.0f);

  // Case A: all slots scale=0.0f => 0 launches, bit-exact Y unchanged
  auto y_got = y_init;
  lp::GlimmerPackedLoraGroup g{};
  g.num_adapters = 2;
  g.num_projs = 1;
  g.M = M;
  g.in_dim = in_dim;
  g.out_dims[0] = out_dim;
  g.d_y[0] = y_got.data();
  g.slots[0][0] = {a_f32.data(), b_f32.data(), rank, 0, 0.0f};
  g.slots[1][0] = {a_f32.data(), b_f32.data(), rank, 0, 0.0f};

  std::vector<float> tmp(lp::GlimmerPackedLoraGroup::required_tmp_floats(2), 0.0f);
  std::size_t x_reads = 999U;
  const auto plan_all_zero = lp::run_packed_lora_group_cpu(g, x.data(), tmp.data(), tmp.size(), &x_reads);
  CHECK(plan_all_zero.skipped, "all-zero-scale group must be skipped");
  CHECK(plan_all_zero.total_ops() == 0, "all-zero-scale group must emit 0 ops");
  CHECK(x_reads == 0U, "all-zero-scale group must read 0 X elements");
  CHECK(std::memcmp(y_init.data(), y_got.data(), y_init.size() * sizeof(float)) == 0,
        "all-zero-scale bypass must leave Y bit-exact");

  // Case B: adapter 0 scale=0.0f, adapter 1 scale=0.5f => matches adapter 1 only
  auto y_ref = y_init;
  naive_lora_add_ref(a_f32.data(), b_f32.data(), false, x.data(), y_ref.data(), M, in_dim, out_dim, rank, 0.5f);
  g.slots[1][0].scale = 0.5f;
  const auto plan_partial = lp::run_packed_lora_group_cpu(g, x.data(), tmp.data(), tmp.size(), &x_reads);
  CHECK(!plan_partial.skipped && plan_partial.active_slots == 1, "expected 1 active slot");
  const float err = max_abs_diff(y_ref, y_got);
  CHECK(err < 1e-5f, "partial zero-scale parity failed");
  std::printf("[PASS] zero_scale_hot_bypass (all-zero ops=0, partial max_err=%.3e)\n", err);
}

static void test_alignment_safety_dims() {
  std::mt19937 rng(404);
  const int M = 16;
  const int dims[] = {6656, 19968, 4096, 261};  // production + unaligned odd dim
  for (int in_dim : dims) {
    const int out_dim = (in_dim == 261) ? 67 : 128;
    const int rank = 16;
    std::vector<float> x(static_cast<std::size_t>(M) * in_dim);
    std::vector<float> a_f32(static_cast<std::size_t>(rank) * in_dim);
    std::vector<float> b_f32(static_cast<std::size_t>(out_dim) * rank);
    std::vector<float> y_ref(static_cast<std::size_t>(M) * out_dim, 0.0f);
    std::vector<float> y_got(static_cast<std::size_t>(M) * out_dim, 0.0f);
    fill_rand(rng, x, -0.25f, 0.25f);
    fill_rand(rng, a_f32, -0.02f, 0.02f);
    fill_rand(rng, b_f32, -0.02f, 0.02f);

    naive_lora_add_ref(a_f32.data(), b_f32.data(), false, x.data(), y_ref.data(), M, in_dim, out_dim, rank, 1.5f);

    lp::GlimmerPackedLoraGroup g{};
    g.num_adapters = 1;
    g.num_projs = 1;
    g.M = M;
    g.in_dim = in_dim;
    g.out_dims[0] = out_dim;
    g.d_y[0] = y_got.data();
    g.slots[0][0] = {a_f32.data(), b_f32.data(), rank, 0, 1.5f};

    std::vector<float> tmp(lp::GlimmerPackedLoraGroup::required_tmp_floats(1), 0.0f);
    const auto plan = lp::run_packed_lora_group_cpu(g, x.data(), tmp.data(), tmp.size());
    const float err = max_abs_diff(y_ref, y_got);
    CHECK(!plan.skipped, "alignment test must not be skipped");
    CHECK(plan.grid_a >= 1 && plan.grid_a <= lp::kMaxGridA, "grid_a bounded by 60 CUs");
    CHECK(err < 1e-4f, "alignment parity failed");
    std::printf("[PASS] alignment_safety (in_dim=%5d, out_dim=%3d, grid_a=%2d, max_err=%.3e)\n",
                in_dim, out_dim, plan.grid_a, err);
  }
}

static void test_launch_count_reduction() {
  // Compare 2 stacked adapters across Q/K/V/Gate (4 sibling projs) and Gate+Up (2 sibling projs):
  //   Legacy (no SHARED_X): per adapter * per proj = (1 memset + 1 Phase-A + 1 Phase-B) = 3 ops
  //     Q/K/V/G (2x4) = 24 ops (16 kernels), Gate+Up (2x2) = 12 ops (8 kernels), total w/ O & Down = 48 ops (32 kernels)
  //   Part 6 (SHARED_X Q/K/V/G only):
  //     Q/K/V/G (2x4) = 2*(1+1+4) = 12 ops (10 kernels), Gate+Up = 12 ops (8 kernels), total w/ O & Down = 36 ops (26 kernels)
  //   Part 15 (Packed):
  //     Q/K/V/G (2x4) = 1 memset + 1 Phase-A + 1 Phase-B = 3 ops (2 kernels)
  //     Gate+Up (2x2) = 1 memset + 1 Phase-A + 1 Phase-B = 3 ops (2 kernels)
  //     Attn_O  (2x1) = 1 memset + 1 Phase-A + 1 Phase-B = 3 ops (2 kernels)
  //     Down    (2x1) = 1 memset + 1 Phase-A + 1 Phase-B = 3 ops (2 kernels)
  //     Total per layer = 12 ops (8 kernels) -> 4.0x fewer ops / 4.0x fewer kernels vs Legacy, 3.0x vs Part 6!
  const int dummy_a = 1, dummy_b = 1;
  float dummy_y[16] = {};

  lp::GlimmerPackedLoraGroup qkvg{};
  qkvg.num_adapters = 2;
  qkvg.num_projs = 4;
  qkvg.M = 16;
  qkvg.in_dim = 6656;
  const int qkvg_o[4] = {4096, 512, 512, 4096};
  for (int p = 0; p < 4; ++p) {
    qkvg.out_dims[p] = qkvg_o[p];
    qkvg.d_y[p] = dummy_y;
    qkvg.slots[0][p] = {&dummy_a, &dummy_b, 16, 1, 2.0f};
    qkvg.slots[1][p] = {&dummy_a, &dummy_b, 1, 0, 1.0f};
  }
  const auto pq = lp::plan_packed_lora_group(qkvg);
  CHECK(pq.total_ops() == 3 && pq.total_kernels() == 2, "Q/K/V/G packed = 3 ops (2 kernels)");

  lp::GlimmerPackedLoraGroup gu{};
  gu.num_adapters = 2;
  gu.num_projs = 2;
  gu.M = 16;
  gu.in_dim = 6656;
  for (int p = 0; p < 2; ++p) {
    gu.out_dims[p] = 19968;
    gu.d_y[p] = dummy_y;
    gu.slots[0][p] = {&dummy_a, &dummy_b, 16, 1, 2.0f};
    gu.slots[1][p] = {&dummy_a, &dummy_b, 1, 0, 1.0f};
  }
  const auto pg = lp::plan_packed_lora_group(gu);
  CHECK(pg.total_ops() == 3 && pg.total_kernels() == 2, "Gate+Up packed = 3 ops (2 kernels)");

  const int total_packed_ops_per_layer = pq.total_ops() + pg.total_ops() + 3 + 3;
  const int total_packed_kernels_per_layer = pq.total_kernels() + pg.total_kernels() + 2 + 2;
  CHECK(total_packed_ops_per_layer == 12, "per-layer total packed ops = 12 vs 48 legacy / 36 Part 6");
  CHECK(total_packed_kernels_per_layer == 8, "per-layer total packed kernels = 8 vs 32 legacy / 26 Part 6");
  std::printf("[PASS] launch_count_reduction (Q/K/V/G: 24->3 ops, Gate+Up: 12->3 ops, 52L total: %d->%d ops)\n",
              52 * 48, 52 * total_packed_ops_per_layer);
}

int main() {
  test_traits_and_defaults();
  test_single_lora_f16_r16();
  test_stacked_2loras_qkvg_mixed();
  test_zero_scale_hot_bypass();
  test_alignment_safety_dims();
  test_launch_count_reduction();
  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d check(s)\n", g_failures);
    return 1;
  }
  std::printf("ALL PASSED (0 failures)\n");
  return 0;
}
