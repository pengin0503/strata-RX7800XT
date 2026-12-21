#include "glimmer_multilora_w4_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ml = strata::glimmer::multilora_w4;

namespace {

struct AdapterStorage {
  std::vector<float> a_f32;
  std::vector<float> b_f32;
  std::vector<uint16_t> a_f16;
  std::vector<uint16_t> b_f16;
  int rank = 0;
  int is_f16 = 0;
  float alpha = 1.0f;
  float user_scale = 1.0f;

  ml::MultiLoraAdapterDesc to_desc() const noexcept {
    ml::MultiLoraAdapterDesc d{};
    d.d_a = (is_f16 != 0) ? static_cast<const void*>(a_f16.data())
                          : static_cast<const void*>(a_f32.data());
    d.d_b = (is_f16 != 0) ? static_cast<const void*>(b_f16.data())
                          : static_cast<const void*>(b_f32.data());
    d.rank = rank;
    d.is_f16 = is_f16;
    d.alpha = alpha;
    d.user_scale = user_scale;
    return d;
  }
};

AdapterStorage make_adapter(
    std::mt19937& rng,
    int in_dim,
    int out_dim,
    int rank,
    float alpha,
    float user_scale,
    int is_f16) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  AdapterStorage s{};
  s.rank = rank;
  s.is_f16 = is_f16;
  s.alpha = alpha;
  s.user_scale = user_scale;
  const std::size_t n_a = static_cast<std::size_t>(rank) * static_cast<std::size_t>(in_dim);
  const std::size_t n_b = static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(rank);
  s.a_f32.resize(n_a);
  s.b_f32.resize(n_b);
  for (std::size_t i = 0; i < n_a; ++i) s.a_f32[i] = dist(rng);
  for (std::size_t i = 0; i < n_b; ++i) s.b_f32[i] = dist(rng);
  if (is_f16 != 0) {
    s.a_f16.resize(n_a);
    s.b_f16.resize(n_b);
    for (std::size_t i = 0; i < n_a; ++i) s.a_f16[i] = ml::w4_fp32_to_fp16(s.a_f32[i]);
    for (std::size_t i = 0; i < n_b; ++i) s.b_f16[i] = ml::w4_fp32_to_fp16(s.b_f32[i]);
  }
  return s;
}

void test_env_flag_default_zero() {
  assert(std::getenv("STRATA_GLIMMER_MULTILORA_W4") == nullptr);
  assert(!ml::glimmer_multilora_w4_enabled());
  assert(!ml::parse_multilora_w4_env(nullptr));
  assert(!ml::parse_multilora_w4_env(""));
  assert(!ml::parse_multilora_w4_env("0"));
  assert(!ml::parse_multilora_w4_env("n"));
  assert(ml::parse_multilora_w4_env("1"));
  assert(ml::parse_multilora_w4_env("y"));
  assert(ml::parse_multilora_w4_env("Y"));
  assert(ml::parse_multilora_w4_env("t"));
  assert(ml::parse_multilora_w4_env("T"));
#if !defined(_WIN32)
  assert(setenv("STRATA_GLIMMER_MULTILORA_W4", "1", 1) == 0);
  assert(ml::glimmer_multilora_w4_enabled());
  assert(setenv("STRATA_GLIMMER_MULTILORA_W4", "0", 1) == 0);
  assert(!ml::glimmer_multilora_w4_enabled());
  assert(unsetenv("STRATA_GLIMMER_MULTILORA_W4") == 0);
#endif
  std::printf("[PASS] env flag default=0 and parsing\n");
}

void test_lds_budget_and_validation() {
  static_assert(ml::kMaxAdapters == 4);
  static_assert(ml::kMaxRankPerAdapter == 64);
  static_assert(ml::kMaxRSum == 256);
  static_assert(ml::kMaxM == 16);
  static_assert(ml::kLdsIntermMaxBytes == 16384U);

  float dummy = 1.0f;
  ml::MultiLoraStackedDesc desc{};
  desc.num_adapters = 4;
  desc.M = 16;
  desc.in_dim = 128;
  desc.out_dim = 64;
  for (int i = 0; i < 4; ++i) {
    desc.adapters[i].d_a = &dummy;
    desc.adapters[i].d_b = &dummy;
    desc.adapters[i].rank = 64;
    desc.adapters[i].alpha = 64.0f;
    desc.adapters[i].user_scale = 1.0f;
  }
  assert(desc.active_adapter_count() == 4);
  assert(desc.active_r_sum() == 256);
  assert(desc.interm_bytes() == 16384U);
  assert(desc.fits_lds_budget());
  assert(desc.validate());

  // Exceed M > 16
  ml::MultiLoraStackedDesc bad_m = desc;
  bad_m.M = 17;
  assert(!bad_m.validate());

  // Exceed rank > 64 (adapter ignored as inactive, r_sum drops to 192)
  ml::MultiLoraStackedDesc bad_r = desc;
  bad_r.adapters[0].rank = 65;
  assert(!bad_r.adapters[0].active());
  assert(bad_r.active_adapter_count() == 3);
  assert(bad_r.active_r_sum() == 192);
  assert(bad_r.interm_bytes() == 12288U);

  // Exceed num_adapters > 4
  ml::MultiLoraStackedDesc bad_n = desc;
  bad_n.num_adapters = 5;
  assert(!bad_n.validate());

  std::printf("[PASS] LDS budget <= 16 KiB and descriptor validation\n");
}

void run_parity_case(
    const char* label,
    int M,
    int in_dim,
    int out_dim,
    const std::vector<AdapterStorage>& storages) {
  std::mt19937 rng(0xC0FFEEu + static_cast<unsigned>(storages.size() * 17 + M));
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  const std::size_t n_x = static_cast<std::size_t>(M) * static_cast<std::size_t>(in_dim);
  const std::size_t n_y = static_cast<std::size_t>(M) * static_cast<std::size_t>(out_dim);
  std::vector<float> x(n_x);
  std::vector<float> y_init(n_y);
  for (std::size_t i = 0; i < n_x; ++i) x[i] = dist(rng);
  for (std::size_t i = 0; i < n_y; ++i) y_init[i] = dist(rng);

  ml::MultiLoraStackedDesc desc{};
  desc.num_adapters = static_cast<int>(storages.size());
  desc.M = M;
  desc.in_dim = in_dim;
  desc.out_dim = out_dim;
  for (std::size_t i = 0; i < storages.size(); ++i) {
    desc.adapters[i] = storages[i].to_desc();
  }
  assert(desc.validate());
  assert(desc.fits_lds_budget());

  std::vector<float> y_seq = y_init;
  std::vector<float> y_fused = y_init;
  std::size_t seq_hbm_bytes = 0U;
  std::size_t fused_lds_bytes = 0U;

  const bool ok_seq = ml::run_sequential_multilora_ref_cpu(desc, x.data(), y_seq.data(), &seq_hbm_bytes);
  const bool ok_fused = ml::run_fused_multilora_ab_w4_cpu(desc, x.data(), y_fused.data(), &fused_lds_bytes);
  assert(ok_seq && ok_fused);

  const ml::ParityReport rep = ml::compare_fp32_bit_exact(y_seq.data(), y_fused.data(), n_y);
  assert(rep.bit_exact);
  assert(rep.mismatch_count == 0U);
  assert(rep.max_abs_err == 0.0f);

  const ml::MultiLoraSavingsStats stats = ml::compute_multilora_savings(desc);
  assert(stats.valid);
  assert(fused_lds_bytes == stats.lds_interm_bytes);
  assert(fused_lds_bytes <= ml::kLdsIntermMaxBytes);
  assert(seq_hbm_bytes == stats.hbm_tmp_roundtrip_bytes_saved);

  std::printf(
      "[PASS] %s: adapters=%d active=%d M=%d r_sum=%d LDS=%zuB HBM_saved=%zuB launches=%d->%d (%.1f%%) bit_exact=1\n",
      label,
      desc.num_adapters,
      stats.active_adapters,
      M,
      stats.r_sum,
      fused_lds_bytes,
      stats.hbm_tmp_roundtrip_bytes_saved,
      stats.sequential_launches_per_proj,
      stats.fused_launches_per_proj,
      stats.launch_reduction_pct);
}

void test_savings_math() {
  // 2 LoRAs, r=32 each (r_sum=64), M=16:
  //   LDS = 16 * 64 * 4 = 4096 B (4 KiB)
  //   HBM roundtrip eliminated = 2 * 4096 = 8192 B per projection
  //   Launches = 4 -> 1 (75.0% reduction, 4x)
  const auto s2 = ml::compute_multilora_savings_from_dims(16, 2, 64);
  assert(s2.valid);
  assert(s2.lds_interm_bytes == 4096U);
  assert(s2.hbm_tmp_write_bytes_saved == 4096U);
  assert(s2.hbm_tmp_read_bytes_saved == 4096U);
  assert(s2.hbm_tmp_roundtrip_bytes_saved == 8192U);
  assert(s2.sequential_launches_per_proj == 4);
  assert(s2.fused_launches_per_proj == 1);
  assert(s2.launches_saved_per_proj == 3);
  assert(std::fabs(s2.launch_reduction_ratio - 4.0) < 1e-9);
  assert(std::fabs(s2.launch_reduction_pct - 75.0) < 1e-9);
  // Across 40 layers x 7 projections = 280 projections:
  assert(s2.total_hbm_bytes_saved(40, 7) == 8192U * 280U);
  assert(s2.total_launches_saved(40, 7) == 3 * 280);

  // 4 LoRAs, r=64 each (r_sum=256), M=16:
  //   LDS = 16 * 256 * 4 = 16384 B (16 KiB max)
  //   HBM roundtrip eliminated = 32768 B per projection
  //   Launches = 8 -> 1 (87.5% reduction, 8x)
  const auto s4 = ml::compute_multilora_savings_from_dims(16, 4, 256);
  assert(s4.valid);
  assert(s4.lds_interm_bytes == 16384U);
  assert(s4.hbm_tmp_roundtrip_bytes_saved == 32768U);
  assert(s4.sequential_launches_per_proj == 8);
  assert(s4.fused_launches_per_proj == 1);
  assert(s4.launches_saved_per_proj == 7);
  assert(std::fabs(s4.launch_reduction_pct - 87.5) < 1e-9);

  // Invalid dimensions rejected
  assert(!ml::compute_multilora_savings_from_dims(17, 2, 64).valid);
  assert(!ml::compute_multilora_savings_from_dims(16, 2, 257).valid);
  assert(!ml::compute_multilora_savings_from_dims(16, 5, 64).valid);

  std::printf("[PASS] HBM byte-savings & launch-reduction calculator\n");
}

}  // namespace

int main() {
  test_env_flag_default_zero();
  test_lds_budget_and_validation();
  test_savings_math();

  std::mt19937 rng(0x12345678u);
  const int in_dim = 192;
  const int out_dim = 128;

  // 1 LoRA (r=16, FP32)
  run_parity_case(
      "1-LoRA (r=16, FP32)",
      16, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 16, 32.0f, 1.0f, 0)});

  // 2 LoRAs heterogeneous (r=16 FP32, r=32 FP16)
  run_parity_case(
      "2-LoRA hetero (r=16/32, mixed FP32/FP16)",
      16, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 16, 32.0f, 0.75f, 0),
       make_adapter(rng, in_dim, out_dim, 32, 64.0f, 1.25f, 1)});

  // 3 LoRAs heterogeneous (r=16, 32, 64)
  run_parity_case(
      "3-LoRA hetero (r=16/32/64, mixed FP32/FP16)",
      16, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 16, 16.0f, 0.5f, 0),
       make_adapter(rng, in_dim, out_dim, 32, 48.0f, 1.0f, 1),
       make_adapter(rng, in_dim, out_dim, 64, 128.0f, 0.8f, 0)});

  // 4 LoRAs heterogeneous with max rank mix (r=16, 32, 64, 64 -> r_sum=176)
  run_parity_case(
      "4-LoRA hetero (r=16/32/64/64)",
      16, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 16, 8.0f, 1.0f, 1),
       make_adapter(rng, in_dim, out_dim, 32, 32.0f, 0.6f, 0),
       make_adapter(rng, in_dim, out_dim, 64, 96.0f, 1.1f, 1),
       make_adapter(rng, in_dim, out_dim, 64, 64.0f, -0.4f, 0)});

  // 4 LoRAs at full LDS capacity (r=64 each -> r_sum=256, M=16 -> 16 KiB exact)
  run_parity_case(
      "4-LoRA max LDS (r=64x4, M=16 -> 16 KiB)",
      16, 64, 96,
      {make_adapter(rng, 64, 96, 64, 64.0f, 1.0f, 0),
       make_adapter(rng, 64, 96, 64, 32.0f, 0.5f, 1),
       make_adapter(rng, 64, 96, 64, 128.0f, 0.25f, 0),
       make_adapter(rng, 64, 96, 64, 16.0f, 1.5f, 1)});

  // Zero-scale hot-bypass slot among 4 adapters
  run_parity_case(
      "4-LoRA with zero-scale bypass",
      8, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 16, 32.0f, 1.0f, 0),
       make_adapter(rng, in_dim, out_dim, 32, 32.0f, 0.0f, 1),
       make_adapter(rng, in_dim, out_dim, 64, 64.0f, 0.7f, 0),
       make_adapter(rng, in_dim, out_dim, 32, 0.0f, 1.0f, 0)});

  // All zero-scale (0 launches, 0 bytes)
  run_parity_case(
      "2-LoRA all zero-scale bypass",
      16, in_dim, out_dim,
      {make_adapter(rng, in_dim, out_dim, 32, 32.0f, 0.0f, 0),
       make_adapter(rng, in_dim, out_dim, 64, 0.0f, 1.0f, 1)});

  std::printf("ALL MULTILORA W4 TESTS PASSED\n");
  return 0;
}
