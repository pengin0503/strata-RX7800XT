// ============================================================================
// Wave s11p41 Host C++20 Unit Tests (CPU-only sandbox verification)
// Covers:
//   1. Iq3I8WmmaPolicy parsing, default-OFF safety, and single-line flip semantics
//   2. Bit-exact FP16 WMMA A-swap lane pairing equivalence
//   3. Wave32 DPP row_shr bound_ctrl:0 vs bound_ctrl:1 negative-max / positive-min fix
//   4. Symmetric i8 quantization & sibling half-wave 32-elem sub-block merge
//   5. Incremental KV ring slot wrap equivalence to modulo
// ============================================================================

#include "glimmer_rx7800xt_guard.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace {

void test_iq3_i8_wmma_policy() {
  using namespace strata::glimmer::guard;

  // Hard invariant: default must remain OFF until RX 7800 XT KLD + Needle gate passes
  static_assert(kDefaultEnableIq3I8Wmma == false,
                "kDefaultEnableIq3I8Wmma must remain false before RX 7800 XT gate");

  // Parsing tests under default_enabled = false
  assert(parse_iq3_i8_wmma_mode(nullptr, false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("", false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("   ", false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("0", false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("off", false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("FALSE", false) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("1", false) == Iq3I8WmmaMode::kOn);
  assert(parse_iq3_i8_wmma_mode(" ON ", false) == Iq3I8WmmaMode::kOn);
  assert(parse_iq3_i8_wmma_mode("true", false) == Iq3I8WmmaMode::kOn);
  assert(parse_iq3_i8_wmma_mode("auto", false) == Iq3I8WmmaMode::kAuto);
  assert(parse_iq3_i8_wmma_mode("AUTO", false) == Iq3I8WmmaMode::kAuto);

  // Parsing tests under simulated single-line flip (default_enabled = true)
  assert(parse_iq3_i8_wmma_mode(nullptr, true) == Iq3I8WmmaMode::kAuto);
  assert(parse_iq3_i8_wmma_mode("0", true) == Iq3I8WmmaMode::kOff);
  assert(parse_iq3_i8_wmma_mode("1", true) == Iq3I8WmmaMode::kOn);

  Iq3I8WmmaRuntimeContext valid_ctx{};
  valid_ctx.repacked16 = true;
  valid_ctx.use_sudot4_m16 = false;
  valid_ctx.i8_buffers_ready = true;
  valid_ctx.is_verify_batch = true;
  valid_ctx.batch_m = 16;

  // Default OFF -> unset or auto stays inactive
  {
    const auto p_off = resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOff, valid_ctx, false);
    assert(!p_off.active && !p_off.requested);
    const auto p_auto = resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kAuto, valid_ctx, false);
    assert(!p_auto.active && !p_auto.requested);
    const auto p_on = resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, valid_ctx, false);
    assert(p_on.active && p_on.requested);
  }

  // Simulated flip to default_enabled = true -> auto activates, explicit 0 disables
  {
    const auto p_auto = resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kAuto, valid_ctx, true);
    assert(p_auto.active && p_auto.requested);
    const auto p_off = resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOff, valid_ctx, true);
    assert(!p_off.active && !p_off.requested);
  }

  // Guard rails: sudot4, !repacked16, !buffers, M>16, !verify_batch
  {
    auto c = valid_ctx;
    c.use_sudot4_m16 = true;
    assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, c, false).active);
  }
  {
    auto c = valid_ctx;
    c.repacked16 = false;
    assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, c, false).active);
  }
  {
    auto c = valid_ctx;
    c.i8_buffers_ready = false;
    assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, c, false).active);
  }
  {
    auto c = valid_ctx;
    c.batch_m = 32;
    assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, c, false).active);
  }
  {
    auto c = valid_ctx;
    c.is_verify_batch = false;
    assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, c, false).active);
  }
}

void test_fp16_wmma_a_swap_equivalence() {
  // Simulate 32-lane Wave32 reading 2x16 K-halves: lane<16 reads (0, 16), lane>=16 reads (16, 0).
  std::array<float, 32> x{};
  std::array<float, 32> w{};
  for (int k = 0; k < 32; ++k) {
    x[k] = static_cast<float>((k % 7) - 3) * 0.25f;
    w[k] = static_cast<float>((k % 5) - 2) * 0.5f;
  }

  for (int lane = 0; lane < 32; ++lane) {
    const bool is_hi = (lane >= 16);
    const int k0_off = is_hi ? 16 : 0;
    const int k1_off = is_hi ? 0 : 16;

    float ref_dot = 0.0f;
    for (int k = 0; k < 16; ++k) ref_dot += x[k] * w[k];
    for (int k = 16; k < 32; ++k) ref_dot += x[k] * w[k];

    float swap_dot = 0.0f;
    for (int k = 0; k < 16; ++k) swap_dot += x[k0_off + k] * w[k0_off + k];
    for (int k = 0; k < 16; ++k) swap_dot += x[k1_off + k] * w[k1_off + k];

    assert(std::fabs(ref_dot - swap_dot) == 0.0f);
  }
}

void test_wave32_dpp_bound_ctrl_zero_fix() {
  // Simulate Wave32 row_shr:8/4/2/1 reduction for max_f32 (all-negative) and min_i32 (all-positive).
  auto run_dpp_max_f32 = [](std::array<float, 32> v, bool bound_ctrl_1) {
    for (int shift : {8, 4, 2, 1}) {
      std::array<float, 32> next = v;
      for (int lane = 0; lane < 32; ++lane) {
        const int row_lane = lane & 15;
        float src = 0.0f;
        if (row_lane >= shift) {
          src = v[lane - shift];
        } else {
          // bound_ctrl:1 substitutes 0.0f; bound_ctrl:0 leaves dst unchanged (self)
          src = bound_ctrl_1 ? 0.0f : v[lane];
        }
        next[lane] = std::max(v[lane], src);
      }
      v = next;
    }
    return v;
  };

  std::array<float, 32> all_neg{};
  for (int i = 0; i < 32; ++i) all_neg[i] = -10.0f - static_cast<float>(i % 16);

  const auto fixed = run_dpp_max_f32(all_neg, false);
  const auto buggy = run_dpp_max_f32(all_neg, true);
  assert(fixed[15] == -10.0f && fixed[31] == -10.0f);
  assert(buggy[0] == 0.0f && buggy[13] == 0.0f);  // confirms bound_ctrl:1 corrupted all-negative max!

  auto run_dpp_min_i32 = [](std::array<int32_t, 32> v, bool bound_ctrl_1) {
    for (int shift : {8, 4, 2, 1}) {
      std::array<int32_t, 32> next = v;
      for (int lane = 0; lane < 32; ++lane) {
        const int row_lane = lane & 15;
        int32_t src = 0;
        if (row_lane >= shift) {
          src = v[lane - shift];
        } else {
          src = bound_ctrl_1 ? 0 : v[lane];
        }
        next[lane] = std::min(v[lane], src);
      }
      v = next;
    }
    return v;
  };

  std::array<int32_t, 32> all_pos{};
  for (int i = 0; i < 32; ++i) all_pos[i] = 5 + (i % 16);
  const auto fixed_min = run_dpp_min_i32(all_pos, false);
  const auto buggy_min = run_dpp_min_i32(all_pos, true);
  assert(fixed_min[15] == 5 && fixed_min[31] == 5);
  assert(buggy_min[0] == 0 && buggy_min[13] == 0);  // confirms bound_ctrl:1 corrupted all-positive min!
}

void test_fused_gu_silu_sibling_wave_i8_quant() {
  // Verify that splitting a 32-element Q8 sub-block across sibling 16-col waves
  // and merging amax via s_aux.amax[wave][m] matches single-pass 32-element quantization.
  std::array<float, 32> vals{};
  for (int i = 0; i < 32; ++i) {
    vals[i] = std::sin(static_cast<float>(i) * 0.37f) * (i < 16 ? 1.5f : 3.2f);
  }

  // Reference 32-element symmetric i8 quant
  float ref_amax = 0.0f;
  for (float v : vals) ref_amax = std::max(ref_amax, std::fabs(v));
  const float ref_scale = ref_amax / 127.0f;
  const float ref_inv = (ref_amax > 1e-30f) ? (127.0f / ref_amax) : 0.0f;
  std::array<int8_t, 32> ref_q{};
  for (int i = 0; i < 32; ++i) {
    int qi = static_cast<int>(std::lrintf(vals[i] * ref_inv));
    ref_q[i] = static_cast<int8_t>(std::clamp(qi, -127, 127));
  }

  // Sibling half-wave (wave 0: 0..15, wave 1: 16..31)
  float amax0 = 0.0f, amax1 = 0.0f;
  for (int i = 0; i < 16; ++i) amax0 = std::max(amax0, std::fabs(vals[i]));
  for (int i = 16; i < 32; ++i) amax1 = std::max(amax1, std::fabs(vals[i]));
  const float merged_amax = std::max(amax0, amax1);
  const float merged_scale = merged_amax / 127.0f;
  const float merged_inv = (merged_amax > 1e-30f) ? (127.0f / merged_amax) : 0.0f;

  assert(merged_scale == ref_scale);
  for (int i = 0; i < 32; ++i) {
    int qi = static_cast<int>(std::lrintf(vals[i] * merged_inv));
    assert(static_cast<int8_t>(std::clamp(qi, -127, 127)) == ref_q[i]);
  }
}

void test_incremental_kv_slot_wrap() {
  for (int kv_cap : {16, 64, 256, 2048, 4096}) {
    int slot = 0;
    for (int kp = 0; kp < kv_cap * 3 + 7; ++kp) {
      assert(slot == (kp % kv_cap));
      if (++slot == kv_cap) slot = 0;
    }
  }
}

}  // namespace

int main() {
  test_iq3_i8_wmma_policy();
  test_fp16_wmma_a_swap_equivalence();
  test_wave32_dpp_bound_ctrl_zero_fix();
  test_fused_gu_silu_sibling_wave_i8_quant();
  test_incremental_kv_slot_wrap();
  std::cout << "[PASS] All Wave s11p41 host C++20 unit tests passed!\n";
  return 0;
}
