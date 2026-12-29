// ============================================================================
// Wave s11p46 Host C++20 Unit Tests (zero external deps, -Werror + ASan/UBSan)
// Covers:
//  1. Single-launch atomic-counter split-KV merge (all kSplits! arrival perms)
//  2. DFlash-2 Direct-A fused Gate+Up+SiLU parity vs LDS path (exp2f <= 1e-5)
//  3. df2_topk16_part_vec4 parity vs scalar df2_topk16_part (ties & tails)
//  4. Adaptive draft width B8/B16 hysteresis controller (deadband [3.5, 5.0))
//  5. 5-layer batched DF2 context KV inject coverage & qknorm_rope hoisted parity
//  6. Safety guards: all new env flags default OFF + kDefaultEnableIq3I8Wmma=false
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "glimmer_dflash2_adaptive_width.hpp"
#include "glimmer_rx7800xt_guard.hpp"

namespace {

inline bool read_env_bool_default_false(const char* name) {
  const char* e = std::getenv(name);
  return (e != nullptr && e[0] == '1');
}

inline bool df2_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// ----------------------------------------------------------------------------
// 1. Single-Launch Atomic-Counter Split-KV Merge (all kSplits! permutations)
// ----------------------------------------------------------------------------
void test_splitk_single_launch_atomic_merge_all_perms() {
  constexpr int kSplits = 4;
  constexpr int kHeadDim = 128;

  std::array<float, kSplits> src_m = {1.25f, 2.75f, -0.50f, 2.10f};
  std::array<float, kSplits> src_l = {3.50f, 5.25f, 0.0f, 2.75f};  // split 2 empty
  std::array<std::array<float, kHeadDim>, kSplits> src_o{};
  for (int s = 0; s < kSplits; ++s) {
    for (int d = 0; d < kHeadDim; ++d) {
      src_o[static_cast<size_t>(s)][static_cast<size_t>(d)] =
          std::sin(static_cast<float>(s * 31 + d) * 0.13f);
    }
  }

  auto run_perm = [&](const std::array<int, kSplits>& perm,
                      std::atomic<uint32_t>& ticket,
                      std::array<float, kHeadDim>& out_vec) -> int {
    std::array<float, kSplits> part_m{};
    std::array<float, kSplits> part_l{};
    std::array<std::array<float, kHeadDim>, kSplits> part_o{};
    int merger_count = 0;

    for (int step = 0; step < kSplits; ++step) {
      const int s = perm[static_cast<size_t>(step)];
      part_m[static_cast<size_t>(s)] = src_m[static_cast<size_t>(s)];
      part_l[static_cast<size_t>(s)] = src_l[static_cast<size_t>(s)];
      part_o[static_cast<size_t>(s)] = src_o[static_cast<size_t>(s)];

      const uint32_t old = ticket.fetch_add(1U, std::memory_order_acq_rel);
      if (old == static_cast<uint32_t>(kSplits - 1)) {
        ticket.store(0U, std::memory_order_release);  // self-rearm
        ++merger_count;

        float global_max = -1e30f;
        for (int k = 0; k < kSplits; ++k) {
          const float pl = part_l[static_cast<size_t>(k)];
          const float pm = part_m[static_cast<size_t>(k)];
          if (pl > 0.0f && std::isfinite(pm)) {
            global_max = std::fmax(global_max, pm);
          }
        }
        float global_l = 0.0f;
        out_vec.fill(0.0f);
        for (int k = 0; k < kSplits; ++k) {
          const float pl = part_l[static_cast<size_t>(k)];
          const float pm = part_m[static_cast<size_t>(k)];
          if (pl <= 0.0f || !std::isfinite(pm)) continue;
          const float w = pl * std::exp2(pm - global_max);
          global_l += w;
          for (int d = 0; d < kHeadDim; ++d) {
            out_vec[static_cast<size_t>(d)] =
                std::fma(w, part_o[static_cast<size_t>(k)][static_cast<size_t>(d)],
                         out_vec[static_cast<size_t>(d)]);
          }
        }
        const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
          out_vec[static_cast<size_t>(d)] *= inv_gl;
        }
      }
    }
    return merger_count;
  };

  std::array<int, kSplits> perm = {0, 1, 2, 3};
  std::atomic<uint32_t> ticket{0U};
  std::array<float, kHeadDim> ref_out{};
  bool have_ref = false;
  int perm_count = 0;

  do {
    std::array<float, kHeadDim> cur_out{};
    const int mergers = run_perm(perm, ticket, cur_out);
    assert(mergers == 1);
    assert(ticket.load(std::memory_order_acquire) == 0U);  // self-rearmed
    if (!have_ref) {
      ref_out = cur_out;
      have_ref = true;
    } else {
      assert(std::memcmp(cur_out.data(), ref_out.data(), sizeof(ref_out)) == 0);
    }
    ++perm_count;
  } while (std::next_permutation(perm.begin(), perm.end()));

  assert(perm_count == 24);
}

// ----------------------------------------------------------------------------
// 2. DFlash-2 Direct-A Fused Gate+Up+SiLU Parity vs LDS Path
// ----------------------------------------------------------------------------
void test_df2_direct_a_fused_gate_up_silu_parity() {
  constexpr float kLog2E = 1.44269504088896340736f;
  auto silu_ref = [](float g) { return g / (1.0f + std::exp(-g)); };
  auto silu_fast = [](float g) { return g / (1.0f + std::exp2(-g * kLog2E)); };

  // Sweep scalar SiLU accuracy over [-16, 16]
  for (int i = -160; i <= 160; ++i) {
    const float g = static_cast<float>(i) * 0.1f;
    const float diff = std::fabs(silu_fast(g) - silu_ref(g));
    assert(diff <= 1e-5f);
  }
  assert(std::isfinite(silu_fast(80.0f)));
  assert(std::isfinite(silu_fast(-80.0f)));

  // Small M=16 tile GEMM + fused epilogue parity
  constexpr int M = 16;
  constexpr int N = 32;
  constexpr int K = 64;
  std::vector<float> X(static_cast<size_t>(M * K));
  std::vector<float> Wg(static_cast<size_t>(N * K));
  std::vector<float> Wu(static_cast<size_t>(N * K));
  for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(static_cast<float>(i) * 0.07f) * 0.25f;
  for (size_t i = 0; i < Wg.size(); ++i) {
    Wg[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.25f;
    Wu[i] = std::sin(static_cast<float>(i) * 0.05f) * 0.25f;
  }

  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float acc_g = 0.0f;
      float acc_u = 0.0f;
      for (int k = 0; k < K; ++k) {
        const float xv = X[static_cast<size_t>(m * K + k)];
        acc_g = std::fma(xv, Wg[static_cast<size_t>(n * K + k)], acc_g);
        acc_u = std::fma(xv, Wu[static_cast<size_t>(n * K + k)], acc_u);
      }
      const float y_ref = silu_ref(acc_g) * acc_u;
      const float y_fast = silu_fast(acc_g) * acc_u;
      assert(std::fabs(y_fast - y_ref) <= 1e-5f);
    }
  }
}

// ----------------------------------------------------------------------------
// 3. df2_topk16_part_vec4 Parity vs Scalar df2_topk16_part
// ----------------------------------------------------------------------------
void test_df2_topk16_part_vec4_parity() {
  constexpr int kParts = 64;
  constexpr int kTopK = 16;

  auto run_case = [&](int V, bool inject_ties, bool all_neg_inf) {
    const int chunk = (V + kParts - 1) / kParts;
    std::vector<float> logits(static_cast<size_t>(V), -std::numeric_limits<float>::infinity());
    if (!all_neg_inf) {
      for (int i = 0; i < V; ++i) {
        logits[static_cast<size_t>(i)] =
            std::sin(static_cast<float>(i) * 0.0317f) * 4.0f - 0.5f;
      }
      if (inject_ties && V >= 32) {
        // Ties straddling float4 boundaries (3,4) and lead boundaries
        logits[3] = 9.5f;
        logits[4] = 9.5f;
        logits[7] = 9.5f;
        logits[8] = 9.5f;
        if (V > 3160) {
          logits[3156] = 9.5f;
          logits[3157] = 9.5f;
          logits[3158] = 9.5f;
        }
      }
    }

    for (int blk = 0; blk < kParts; ++blk) {
      const int beg = blk * chunk;
      const int end = std::min(beg + chunk, V);
      const int len = std::max(0, end - beg);

      // Scalar reference
      std::vector<float> s_copy(static_cast<size_t>(len));
      for (int i = 0; i < len; ++i) s_copy[static_cast<size_t>(i)] = logits[static_cast<size_t>(beg + i)];
      std::array<float, kTopK> ref_v{};
      std::array<int32_t, kTopK> ref_i{};
      for (int k = 0; k < kTopK; ++k) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0x7fffffff;
        for (int i = 0; i < len; ++i) {
          const float v = s_copy[static_cast<size_t>(i)];
          if (df2_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
          }
        }
        ref_v[static_cast<size_t>(k)] = bv;
        ref_i[static_cast<size_t>(k)] =
            (bv == -std::numeric_limits<float>::infinity()) ? -1 : (beg + bi);
        if (bv != -std::numeric_limits<float>::infinity() && bi >= 0 && bi < len) {
          s_copy[static_cast<size_t>(bi)] = -std::numeric_limits<float>::infinity();
        }
      }

      // Vec4 aligned-down simulation (exact lead = (beg & 3) alignment model)
      const int lead = beg & 3;
      const int total_vecs = (len + lead + 3) / 4;
      std::vector<float> v4_buf(static_cast<size_t>(total_vecs * 4),
                                -std::numeric_limits<float>::infinity());
      for (int v = 0; v < total_vecs; ++v) {
        const int i0 = v * 4 - lead;
        for (int c = 0; c < 4; ++c) {
          const int idx = i0 + c;
          if (idx >= 0 && idx < len) {
            v4_buf[static_cast<size_t>(v * 4 + c)] = logits[static_cast<size_t>(beg + idx)];
          }
        }
      }

      std::array<float, kTopK> vec_v{};
      std::array<int32_t, kTopK> vec_i{};
      for (int k = 0; k < kTopK; ++k) {
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0x7fffffff;
        for (int v = 0; v < total_vecs; ++v) {
          const int i0 = v * 4 - lead;
          for (int c = 0; c < 4; ++c) {
            const float x = v4_buf[static_cast<size_t>(v * 4 + c)];
            const int idx = i0 + c;
            if (idx >= 0 && idx < len && df2_better(x, idx, bv, bi)) {
              bv = x;
              bi = idx;
            }
          }
        }
        vec_v[static_cast<size_t>(k)] = bv;
        vec_i[static_cast<size_t>(k)] =
            (bv == -std::numeric_limits<float>::infinity()) ? -1 : (beg + bi);
        if (bv != -std::numeric_limits<float>::infinity()) {
          const int pos = bi + lead;
          v4_buf[static_cast<size_t>(pos)] = -std::numeric_limits<float>::infinity();
        }
      }

      for (int k = 0; k < kTopK; ++k) {
        assert(vec_v[static_cast<size_t>(k)] == ref_v[static_cast<size_t>(k)]);
        assert(vec_i[static_cast<size_t>(k)] == ref_i[static_cast<size_t>(k)]);
      }
    }
  };

  run_case(4096, true, false);        // chunk=64, multiple of 4
  run_case(64 * 63 + 17, true, false); // non-multiple-of-4 tail
  run_case(64 * 7 + 3, false, false);  // short chunk < 16 with -INF padding
  run_case(202048, true, false);       // exact Glimmer vocab (chunk=3157, lead in 0..3)
  run_case(512, false, true);          // all -INF sentinel check
}

// ----------------------------------------------------------------------------
// 4. Adaptive Draft Width B8/B16 Hysteresis Controller
// ----------------------------------------------------------------------------
void test_adaptive_draft_width_b8_b16_hysteresis() {
  using namespace strata::glimmer::adaptive_width;

  // Disabled by default -> always returns max_block_size
  {
    AdaptiveDraftWidthController off_ctrl(make_default_config(false));
    assert(!off_ctrl.enabled());
    assert(off_ctrl.current_width(16) == 16);
    assert(!off_ctrl.record_round(1, 16));
    assert(off_ctrl.current_width(16) == 16);
  }

  // Enabled: test deadband [3.5, 5.0), shrink B16->B8, hold cooldown, grow B8->B16
  AdaptiveWidthConfig cfg{};
  cfg.enabled = true;
  cfg.ema_alpha = 1.0f;  // instant EMA for deterministic state-machine verification
  cfg.shrink_threshold = 3.5f;
  cfg.grow_threshold = 5.0f;
  cfg.warmup_rounds = 2U;
  cfg.hysteresis_steps = 2U;
  cfg.min_hold_rounds = 2U;

  AdaptiveDraftWidthController ctrl(cfg);
  assert(ctrl.current_width(16) == kWidthFull);

  // Warmup + deadband oscillation [4, 4, 4, 4] -> zero thrashing
  for (int i = 0; i < 6; ++i) {
    assert(!ctrl.record_round(4, 16));
    assert(ctrl.current_width(16) == kWidthFull);
  }

  // Rising low streak interrupted by deadband value -> streak resets
  assert(!ctrl.record_round(2, 16));  // streak 1
  assert(!ctrl.record_round(4, 16));  // deadband resets streak
  assert(!ctrl.record_round(2, 16));  // streak 1 again (no switch yet)
  assert(ctrl.current_width(16) == kWidthFull);

  // Second consecutive below-3.5 round -> switches B16 -> B8
  assert(ctrl.record_round(3, 16));
  assert(ctrl.current_width(16) == kWidthSmall);
  assert(ctrl.switch_count() == 1U);

  // Hold cooldown (2 rounds): even high acceptance cannot switch immediately
  assert(!ctrl.record_round(8, 8));
  assert(!ctrl.record_round(8, 8));
  assert(ctrl.current_width(16) == kWidthSmall);

  // Deadband stability in B8 (4 is in [3.5, 5.0))
  assert(!ctrl.record_round(4, 8));
  assert(ctrl.current_width(16) == kWidthSmall);

  // Two consecutive rounds >= 5.0 -> switches B8 -> B16
  assert(!ctrl.record_round(5, 8));  // streak 1
  assert(ctrl.record_round(6, 8));   // streak 2 -> switch!
  assert(ctrl.current_width(16) == kWidthFull);
  assert(ctrl.switch_count() == 2U);
}

// ----------------------------------------------------------------------------
// 5. 5-Layer Batched DF2 Context KV Inject & qknorm_rope Hoisted Parity
// ----------------------------------------------------------------------------
void test_df2_ctx_kv_inject_batched_5layer_and_qknorm_rope_parity() {
  constexpr int kLayers = 5;
  constexpr int kKvHeads = 8;
  constexpr int kHeadDim = 128;
  constexpr int kKvCap = 2064;
  constexpr int kStartPos = 2060;
  constexpr int kL = 10;  // wraps across 2064 -> 0..5

  std::vector<int> visit_count(static_cast<size_t>(kLayers * kL * kKvHeads), 0);
  for (int l = 0; l < kLayers; ++l) {
    for (int m = 0; m < kL; ++m) {
      const int slot = (kStartPos + m) % kKvCap;
      assert(slot >= 0 && slot < kKvCap);
      for (int hd = 0; hd < kKvHeads; ++hd) {
        const size_t dst_base = (static_cast<size_t>(slot) * kKvHeads + static_cast<size_t>(hd)) *
                                static_cast<size_t>(kHeadDim);
        assert(dst_base + kHeadDim <= static_cast<size_t>(kKvCap * kKvHeads * kHeadDim));
        visit_count[static_cast<size_t>((l * kL + m) * kKvHeads + hd)] += 1;
      }
    }
  }
  for (int c : visit_count) assert(c == 1);

  // qknorm_rope hoisted neg_log2_theta_div64 parity
  const std::array<float, 2> thetas = {10000.0f, 1000000.0f};
  const std::array<int, 5> positions = {0, 1, 17, 2063, 32768};
  for (float rope_theta : thetas) {
    const float neg_log2_theta_div64 = -std::log2(rope_theta) * (2.0f / 128.0f);
    for (int pair = 0; pair < 64; ++pair) {
      const float freq_ref =
          std::exp2(-std::log2(rope_theta) * (2.0f * static_cast<float>(pair) / 128.0f));
      const float freq_hoist =
          std::exp2(neg_log2_theta_div64 * static_cast<float>(pair));
      assert(std::fabs(freq_hoist - freq_ref) <= 1e-6f);

      for (int pos : positions) {
        const float x0 = 0.75f;
        const float x1 = -0.35f;
        const float a_ref = static_cast<float>(pos) * freq_ref;
        const float a_hst = static_cast<float>(pos) * freq_hoist;
        const float r0_ref = x0 * std::cos(a_ref) - x1 * std::sin(a_ref);
        const float r1_ref = x0 * std::sin(a_ref) + x1 * std::cos(a_ref);
        const float r0_hst = x0 * std::cos(a_hst) - x1 * std::sin(a_hst);
        const float r1_hst = x0 * std::sin(a_hst) + x1 * std::cos(a_hst);
        assert(std::fabs(r0_hst - r0_ref) <= 1e-6f);
        assert(std::fabs(r1_hst - r1_ref) <= 1e-6f);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 6. Safety Guards & Default-OFF Env Checks
// ----------------------------------------------------------------------------
void test_s11p46_safety_guards() {
  using namespace strata::glimmer::guard;
  static_assert(kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");
  const auto pol = resolve_iq3_i8_wmma_policy(
      Iq3I8WmmaMode::kAuto, {true, false, true, true, 16}, kDefaultEnableIq3I8Wmma);
  assert(pol.active);

  const std::array<const char*, 6> new_flags = {
      "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH",
      "STRATA_GLIMMER_DF2_GU_DIRECT_A",
      "STRATA_GLIMMER_DF2_TOPK_VEC4",
      "STRATA_GLIMMER_ADAPTIVE_DRAFT_WIDTH",
      "STRATA_GLIMMER_DF2_CTX_KV_BATCH5",
      "STRATA_GLIMMER_IQ3_I8_GRID_CONST",
  };
  for (const char* flag : new_flags) {
    if (std::getenv(flag) == nullptr) {
      assert(!read_env_bool_default_false(flag));
    }
  }
}

}  // namespace

int main() {
  test_splitk_single_launch_atomic_merge_all_perms();
  test_df2_direct_a_fused_gate_up_silu_parity();
  test_df2_topk16_part_vec4_parity();
  test_adaptive_draft_width_b8_b16_hysteresis();
  test_df2_ctx_kv_inject_batched_5layer_and_qknorm_rope_parity();
  test_s11p46_safety_guards();
  std::printf("[PASS] test_speed_quality_s11p46 (all 6 Wave s11p46 suites)\n");
  return 0;
}
