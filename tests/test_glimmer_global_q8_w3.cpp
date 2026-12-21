#include "../engine/src/glimmer/hip/glimmer_global_q8_w3_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace w3 = strata::glimmer::df2_hip::global_q8_w3;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

void test_env_flag_default_zero() {
  unsetenv("STRATA_GLIMMER_GLOBAL_Q8_W3");
  check(!w3::is_global_q8_w3_enabled(), "env unset must default to false (0)");
  setenv("STRATA_GLIMMER_GLOBAL_Q8_W3", "0", 1);
  check(!w3::is_global_q8_w3_enabled(), "env=0 must be false");
  setenv("STRATA_GLIMMER_GLOBAL_Q8_W3", "1", 1);
  check(w3::is_global_q8_w3_enabled(), "env=1 must be true");
  unsetenv("STRATA_GLIMMER_GLOBAL_Q8_W3");
  std::printf("PASS: test_env_flag_default_zero\n");
}

void test_adaptive_splitk_selection() {
  // Unclamped (max_ws_splits = 16)
  check(w3::adaptive_global_q8_splitk(512, 16) == 1, "512 -> 1");
  check(w3::adaptive_global_q8_splitk(2048, 16) == 1, "2048 -> 1");
  check(w3::adaptive_global_q8_splitk(2049, 16) == 4, "2049 -> 4");
  check(w3::adaptive_global_q8_splitk(4096, 16) == 4, "4096 -> 4");
  check(w3::adaptive_global_q8_splitk(16384, 16) == 4, "16384 -> 4");
  check(w3::adaptive_global_q8_splitk(16385, 16) == 8, "16385 -> 8");
  check(w3::adaptive_global_q8_splitk(32768, 16) == 8, "32768 -> 8");
  check(w3::adaptive_global_q8_splitk(65536, 16) == 8, "65536 -> 8");
  check(w3::adaptive_global_q8_splitk(65537, 16) == 16, "65537 -> 16");
  check(w3::adaptive_global_q8_splitk(131072, 16) == 16, "131072 -> 16");
  check(w3::adaptive_global_q8_splitk(262144, 16) == 16, "262144 -> 16");

  // Clamped by workspace capacity (zero hipMalloc)
  check(w3::adaptive_global_q8_splitk(262144, 0) == 1, "max_ws=0 clamps to 1");
  check(w3::adaptive_global_q8_splitk(262144, 1) == 1, "max_ws=1 clamps to 1");
  check(w3::adaptive_global_q8_splitk(262144, 3) == 1, "max_ws=3 clamps to 1");
  check(w3::adaptive_global_q8_splitk(262144, 4) == 4, "max_ws=4 clamps 256K to 4");
  check(w3::adaptive_global_q8_splitk(262144, 7) == 4, "max_ws=7 clamps 256K to 4");
  check(w3::adaptive_global_q8_splitk(262144, 8) == 8, "max_ws=8 clamps 256K to 8");
  check(w3::adaptive_global_q8_splitk(262144, 12) == 8, "max_ws=12 clamps 256K to 8");
  check(w3::adaptive_global_q8_splitk(262144, 32) == 16, "max_ws=32 caps at 16");

  // Workspace float & byte sizing matches existing 66,560 B for S=4
  check(w3::q8_splitk_ws_floats(4) == 16640ULL, "S=4 ws floats == 16640");
  check(w3::q8_splitk_ws_bytes(4) == 66560ULL, "S=4 ws bytes == 66560");
  check(w3::max_splits_for_ws_floats(16640ULL) == 4, "max_splits(16640) == 4");
  check(w3::max_splits_for_ws_floats(33280ULL) == 8, "max_splits(33280) == 8");
  check(w3::max_splits_for_ws_floats(66560ULL) == 16, "max_splits(66560) == 16");
  check(w3::kScratchBytes == 0, "SCR == 0 B");
  check(w3::kKvFp8Enabled == 0, "STRATA_KV_FP8 == 0");

  std::printf("PASS: test_adaptive_splitk_selection (512..262,144 tokens)\n");
}

void test_q8_splitk_parity() {
  std::mt19937 rng(20261220U);
  std::uniform_real_distribution<float> dist_q(-1.5f, 1.5f);
  std::uniform_real_distribution<float> dist_kv(-2.0f, 2.0f);
  std::uniform_real_distribution<float> dist_g(-3.0f, 3.0f);

  const int total_elems = w3::kNumQHeads * w3::kHeadDim;
  std::vector<float> Q(total_elems);
  std::vector<float> Gate(total_elems);
  for (int i = 0; i < total_elems; ++i) {
    Q[static_cast<std::size_t>(i)] = dist_q(rng);
    Gate[static_cast<std::size_t>(i)] = dist_g(rng);
  }

  const int test_lens[] = {137, 513, 2049};
  const int test_splits[] = {1, 4, 8, 16};
  float worst_abs_f32 = 0.0f;
  int worst_fp16_ulp = 0;

  for (int ctx_len : test_lens) {
    std::vector<uint8_t> k_q8(static_cast<std::size_t>(ctx_len) * w3::kNumKvHeads * w3::kQ8HeadBytes);
    std::vector<uint8_t> v_q8(static_cast<std::size_t>(ctx_len) * w3::kNumKvHeads * w3::kQ8HeadBytes);
    std::vector<float> tmp(w3::kHeadDim);

    for (int kp = 0; kp < ctx_len; ++kp) {
      for (int kvh = 0; kvh < w3::kNumKvHeads; ++kvh) {
        const std::size_t off =
            (static_cast<std::size_t>(kp) * w3::kNumKvHeads + static_cast<std::size_t>(kvh)) * w3::kQ8HeadBytes;
        for (int d = 0; d < w3::kHeadDim; ++d) tmp[static_cast<std::size_t>(d)] = dist_kv(rng);
        w3::quantize_q8_0_head128_host(tmp.data(), k_q8.data() + off);
        for (int d = 0; d < w3::kHeadDim; ++d) tmp[static_cast<std::size_t>(d)] = dist_kv(rng);
        w3::quantize_q8_0_head128_host(tmp.data(), v_q8.data() + off);
      }
    }

    std::vector<float> ref_f32(total_elems);
    std::vector<uint16_t> ref_f16(total_elems);
    w3::global_q8_single_pass_ref(
        Q.data(), Gate.data(), k_q8.data(), v_q8.data(),
        ref_f32.data(), ref_f16.data(), ctx_len);

    for (int sk : test_splits) {
      std::vector<float> got_f32(total_elems);
      std::vector<uint16_t> got_f16(total_elems);
      w3::global_q8_splitk_sim(
          Q.data(), Gate.data(), k_q8.data(), v_q8.data(),
          got_f32.data(), got_f16.data(), ctx_len, sk);

      float max_abs = 0.0f;
      int max_ulp = 0;
      for (int i = 0; i < total_elems; ++i) {
        const float diff = std::fabs(got_f32[static_cast<std::size_t>(i)] - ref_f32[static_cast<std::size_t>(i)]);
        if (diff > max_abs) max_abs = diff;

        const int16_t r_bits = static_cast<int16_t>(ref_f16[static_cast<std::size_t>(i)]);
        const int16_t g_bits = static_cast<int16_t>(got_f16[static_cast<std::size_t>(i)]);
        const int ulp = std::abs(static_cast<int>(g_bits) - static_cast<int>(r_bits));
        if (ulp > max_ulp) max_ulp = ulp;
      }

      if (max_abs > worst_abs_f32) worst_abs_f32 = max_abs;
      if (max_ulp > worst_fp16_ulp) worst_fp16_ulp = max_ulp;

      if (!(max_abs < 1e-5f && max_ulp <= 1)) {
        std::fprintf(stderr, "FAIL: ctx=%d SK=%d max_abs=%g max_ulp=%d\n",
                     ctx_len, sk, static_cast<double>(max_abs), max_ulp);
        ++g_failures;
      }
    }
  }

  std::printf("PASS: test_q8_splitk_parity (SK=1,4,8,16 max_abs_f32=%.3e max_fp16_ulp=%d)\n",
              static_cast<double>(worst_abs_f32), worst_fp16_ulp);
}

void test_ctx_overlap_plan_invariants() {
  int dummy_main = 1, dummy_ctx = 2, dummy_ev_v = 3, dummy_ev_c = 4;
  w3::GlimmerCtxOverlapPlan plan;
  plan.bind_handles(&dummy_main, &dummy_ctx, &dummy_ev_v, &dummy_ev_c);
  check(plan.handles_bound(), "distinct handles must bind cleanly");
  check(!plan.dynamic_alloc_used, "zero dynamic allocation invariant");

  // Negative tests: out-of-order transitions must be rejected
  check(plan.launch_ctx_on_side_stream() == w3::CtxOverlapStatus::ERR_VERIFY_NOT_RECORDED,
        "cannot launch ctx before ev_verify_done");
  check(plan.wait_ctx_before_next_verify() == w3::CtxOverlapStatus::ERR_CTX_NOT_RECORDED,
        "cannot wait ctx before ev_ctx_done");
  check(plan.record_verify_done() == w3::CtxOverlapStatus::ERR_INVALID_STATE,
        "cannot record verify_done from IDLE");

  // Valid multi-round lifecycle (3 consecutive rounds)
  for (uint64_t r = 0; r < 3; ++r) {
    check(plan.begin_verify() == w3::CtxOverlapStatus::OK, "begin_verify OK");
    // Cannot start ctx while verify is still running
    check(plan.launch_ctx_on_side_stream() == w3::CtxOverlapStatus::ERR_VERIFY_NOT_RECORDED,
          "ctx blocked while verify running");
    check(plan.record_verify_done() == w3::CtxOverlapStatus::OK, "record_verify_done OK");
    check(plan.launch_ctx_on_side_stream() == w3::CtxOverlapStatus::OK, "launch_ctx OK");
    // Cannot double-launch ctx
    check(plan.launch_ctx_on_side_stream() == w3::CtxOverlapStatus::ERR_ALREADY_ACTIVE,
          "double ctx launch rejected");
    // Cannot proceed to next verify before ev_ctx_done
    check(plan.wait_ctx_before_next_verify() == w3::CtxOverlapStatus::ERR_CTX_NOT_RECORDED,
          "wait_ctx blocked before record_ctx_done");
    check(plan.record_ctx_done() == w3::CtxOverlapStatus::OK, "record_ctx_done OK");
    check(plan.wait_ctx_before_next_verify() == w3::CtxOverlapStatus::OK, "wait_ctx OK");
    check(plan.completed_overlaps == r + 1, "completed_overlaps increments");
    check(plan.state == w3::CtxOverlapState::IDLE, "state returns to IDLE");
    check(!plan.dynamic_alloc_used, "still zero dynamic alloc");
  }

  std::printf("PASS: test_ctx_overlap_plan_invariants (3 rounds, negative guards verified)\n");
}

}  // namespace

int main() {
  test_env_flag_default_zero();
  test_adaptive_splitk_selection();
  test_q8_splitk_parity();
  test_ctx_overlap_plan_invariants();
  if (g_failures != 0) {
    std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
    return 1;
  }
  std::printf("ALL TRACK 7 HOST TESTS PASS (0 failures)\n");
  return 0;
}
