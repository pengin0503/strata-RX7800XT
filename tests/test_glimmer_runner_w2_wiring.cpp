#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

#include "../engine/src/glimmer/glimmer_runner_w2_wiring.hpp"

namespace {

using strata::glimmer::lora_packed::kMaxPackedAdapters;
using strata::glimmer::lora_packed::kMaxPackedProjs;
using strata::glimmer::lora_packed::plan_packed_lora_group;
using strata::glimmer::runner_w2::PackedLoraAdapterView;
using strata::glimmer::runner_w2::PackedLoraBuildStatus;
using strata::glimmer::runner_w2::build_packed_lora_ffn_gu;
using strata::glimmer::runner_w2::build_packed_lora_qkvg;
using strata::glimmer::runner_w2::can_fuse_df2_conv_s1_res_rmsnorm;
using strata::glimmer::runner_w2::kBloraTmpFloatsPerM;
using strata::glimmer::runner_w2::kBloraTmpMaxBytes16;
using strata::glimmer::runner_w2::kBloraTmpMaxFloats16;

constexpr int kM = 16;
constexpr int kH = 6656;
constexpr int kQ = 4096;
constexpr int kKV = 256;
constexpr int kI = 19968;

int dummy_a = 1;
int dummy_b = 2;
float dummy_q[1] = {};
float dummy_k[1] = {};
float dummy_v[1] = {};
float dummy_g[1] = {};
float dummy_fg[1] = {};
float dummy_fu[1] = {};

void test_scratch_bounds() {
  static_assert(kBloraTmpFloatsPerM == 256ULL);
  static_assert(kBloraTmpMaxFloats16 == 4096ULL);
  static_assert(kBloraTmpMaxBytes16 == 16384ULL);
  static_assert(kMaxPackedAdapters == 4);
  static_assert(kMaxPackedProjs == 4);
  assert(strata::glimmer::lora_packed::GlimmerPackedLoraGroup::required_tmp_floats(4) ==
         kBloraTmpMaxFloats16);
  std::cout << "[PASS] scratch_bounds (M*256 = 4096 floats = 16 KiB)\n";
}

void test_zero_adapters() {
  const auto res = build_packed_lora_qkvg(
      0, [](std::size_t, int) { return PackedLoraAdapterView{}; },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(res.status == PackedLoraBuildStatus::kNoActiveSlots);
  std::cout << "[PASS] zero_adapters -> kNoActiveSlots\n";
}

void test_one_adapter_qkvg() {
  const auto res = build_packed_lora_qkvg(
      1,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 0.5f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(res.status == PackedLoraBuildStatus::kPacked);
  assert(res.group.num_adapters == 1);
  assert(res.group.num_projs == 4);
  assert(res.group.count_active_slots() == 4);
  assert(res.group.all_f16());
  const auto plan = plan_packed_lora_group(res.group);
  assert(!plan.skipped);
  assert(plan.total_ops() == 3);
  assert(plan.tmp_floats_needed == 1024ULL);
  std::cout << "[PASS] one_adapter_qkvg (4 slots, 1024 tmp floats, 3 ops)\n";
}

void test_two_stacked_adapters_ffn_gu_mixed() {
  const auto res = build_packed_lora_ffn_gu(
      2,
      [](std::size_t a, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, (a == 0) ? 16 : 8, (a == 0), 0.25f};
      },
      kM, kH, kI, dummy_fg, dummy_fu, kBloraTmpMaxFloats16);
  assert(res.status == PackedLoraBuildStatus::kPacked);
  assert(res.group.num_adapters == 2);
  assert(res.group.num_projs == 2);
  assert(res.group.count_active_slots() == 4);
  assert(!res.group.all_f16());
  const auto plan = plan_packed_lora_group(res.group);
  assert(!plan.skipped);
  assert(plan.total_ops() == 3);
  assert(plan.grid_b_y == 2);
  assert(plan.tmp_floats_needed == 2048ULL);
  std::cout << "[PASS] two_stacked_adapters_ffn_gu_mixed (4 slots, 2048 tmp floats, 3 ops)\n";
}

void test_four_stacked_adapters_exact_16kib() {
  const auto res = build_packed_lora_qkvg(
      4,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 1.0f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(res.status == PackedLoraBuildStatus::kPacked);
  assert(res.group.num_adapters == 4);
  assert(res.group.count_active_slots() == 16);
  const auto plan = plan_packed_lora_group(res.group);
  assert(!plan.skipped);
  assert(plan.tmp_floats_needed == 4096ULL);

  // Old M*128 = 2048 floats must cleanly fall back for 4 stacked adapters.
  const auto tiny = build_packed_lora_qkvg(
      4,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 1.0f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, 2048ULL);
  assert(tiny.status == PackedLoraBuildStatus::kFallback);
  std::cout << "[PASS] four_stacked_adapters_exact_16kib (old 2048 -> fallback)\n";
}

void test_gt_four_adapters_fallback() {
  const auto res = build_packed_lora_qkvg(
      5,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 1.0f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(res.status == PackedLoraBuildStatus::kFallback);
  std::cout << "[PASS] gt_four_adapters -> kFallback\n";
}

void test_zero_scale_skip() {
  // All zero-scale -> kNoActiveSlots (0 launches)
  const auto all_zero = build_packed_lora_qkvg(
      2,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 0.0f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(all_zero.status == PackedLoraBuildStatus::kNoActiveSlots);

  // One zero-scale, one active -> only 4 active slots packed (adapter 1)
  const auto partial = build_packed_lora_qkvg(
      2,
      [](std::size_t a, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, (a == 0) ? 0.0f : 0.75f};
      },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(partial.status == PackedLoraBuildStatus::kPacked);
  assert(partial.group.count_active_slots() == 4);
  for (int p = 0; p < 4; ++p) {
    assert(!partial.group.slot_is_active(0, p));
    assert(partial.group.slot_is_active(1, p));
  }

  // Non-finite scale is skipped safely
  const auto nan_scale = build_packed_lora_ffn_gu(
      1,
      [](std::size_t, int) {
        return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true,
                                     std::numeric_limits<float>::quiet_NaN()};
      },
      kM, kH, kI, dummy_fg, dummy_fu, kBloraTmpMaxFloats16);
  assert(nan_scale.status == PackedLoraBuildStatus::kNoActiveSlots);
  std::cout << "[PASS] zero_scale_skip (all-zero, partial, NaN)\n";
}

void test_fallback_constraints() {
  // M != 16
  const auto bad_m = build_packed_lora_qkvg(
      1, [](std::size_t, int) { return PackedLoraAdapterView{&dummy_a, &dummy_b, 16, true, 1.0f}; },
      8, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(bad_m.status == PackedLoraBuildStatus::kFallback);

  // rank > 16
  const auto bad_r = build_packed_lora_qkvg(
      1, [](std::size_t, int) { return PackedLoraAdapterView{&dummy_a, &dummy_b, 32, true, 1.0f}; },
      kM, kH, kQ, kKV, dummy_q, dummy_k, dummy_v, dummy_g, kBloraTmpMaxFloats16);
  assert(bad_r.status == PackedLoraBuildStatus::kFallback);
  std::cout << "[PASS] fallback_constraints (M!=16, rank>16)\n";
}

void test_df2_conv_s1_res_rmsnorm_eligibility() {
  float buf = 0.0f;
  uint16_t out16 = 0;

  // Happy path (both f32 and f16 outputs)
  assert(can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, &buf, &buf, &buf, &buf, &out16));
  // Final-layer happy path (f16 output only)
  assert(can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, &buf, &buf, &buf, nullptr, &out16));
  // Default disabled
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      false, kM, kH, &buf, &buf, &buf, &buf, &buf, &buf, &out16));
  // Non-multiple-of-16 H
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH + 8, &buf, &buf, &buf, &buf, &buf, &buf, &out16));
  // Zero M
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, 0, kH, &buf, &buf, &buf, &buf, &buf, &buf, &out16));
  // Missing required inputs
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, nullptr, &buf, &buf, &buf, &buf, &buf, &out16));
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, nullptr, &buf, &buf, &buf, &buf, &out16));
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, nullptr, &buf, &buf, &buf, &out16));
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, &buf, nullptr, &buf, &buf, &out16));
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, &buf, &buf, nullptr, &buf, &out16));
  // Both outputs null
  assert(!can_fuse_df2_conv_s1_res_rmsnorm(
      true, kM, kH, &buf, &buf, &buf, &buf, &buf, nullptr, nullptr));

  std::cout << "[PASS] df2_conv_s1_res_rmsnorm_eligibility\n";
}

}  // namespace

int main() {
  test_scratch_bounds();
  test_zero_adapters();
  test_one_adapter_qkvg();
  test_two_stacked_adapters_ffn_gu_mixed();
  test_four_stacked_adapters_exact_16kib();
  test_gt_four_adapters_fallback();
  test_zero_scale_skip();
  test_fallback_constraints();
  test_df2_conv_s1_res_rmsnorm_eligibility();
  std::cout << "ALL 9 TEST GROUPS PASSED\n";
  return 0;
}
