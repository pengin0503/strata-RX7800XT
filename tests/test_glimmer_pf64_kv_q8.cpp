// Host unit test for Track 8: Fused Q8_0 K+V PF64 & Display-Safe KV Auto-Grow Guard
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/glimmer/hip tests/test_glimmer_pf64_kv_q8.cpp -o /tmp/test_glimmer_pf64_kv_q8 && /tmp/test_glimmer_pf64_kv_q8

#include "glimmer_pf64_kv_q8_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace pf64kv = strata::glimmer::df2_hip::pf64_kv_q8;

namespace {

// Tile-faithful host simulation of gemm_wmma_q8_0_kv_pf64_kernel (BM=64, BN=64, BK=128).
// Counts unique X[kBM][kBK] global tile reads to verify X is read ONCE across K and V.
void sim_pf64_kv_fused(
    const uint8_t* Wk, const uint8_t* Wv, const uint16_t* X,
    float* Yk, float* Yv, int M, int N, int K,
    std::size_t* out_x_elem_loads) {
  const int nb32 = K / pf64kv::kQ8BlockElems;
  std::size_t x_loads = 0;

  std::vector<float> s_X(static_cast<std::size_t>(pf64kv::kBM) * pf64kv::kBK, 0.0f);

  for (int m_base = 0; m_base < M; m_base += pf64kv::kBM) {
    for (int n_base = 0; n_base < N; n_base += pf64kv::kBN) {
      std::vector<float> acc_k(static_cast<std::size_t>(pf64kv::kBM) * pf64kv::kBN, 0.0f);
      std::vector<float> acc_v(static_cast<std::size_t>(pf64kv::kBM) * pf64kv::kBN, 0.0f);

      for (int k_base = 0; k_base < K; k_base += pf64kv::kBK) {
        // Cooperative load of X[64, 128] ONCE into LDS for both K and V
        for (int mr = 0; mr < pf64kv::kBM; ++mr) {
          const int gm = m_base + mr;
          for (int kc = 0; kc < pf64kv::kBK; ++kc) {
            if (gm < M) {
              s_X[static_cast<std::size_t>(mr) * pf64kv::kBK + kc] =
                  pf64kv::fp16_bits_to_f32(X[static_cast<std::size_t>(gm) * K + k_base + kc]);
              ++x_loads;
            } else {
              s_X[static_cast<std::size_t>(mr) * pf64kv::kBK + kc] = 0.0f;
            }
          }
        }

        const int b0 = k_base / pf64kv::kQ8BlockElems;
        for (int ib = 0; ib < 4; ++ib) {
          for (int nr = 0; nr < pf64kv::kBN; ++nr) {
            const int gn = n_base + nr;
            if (gn >= N) continue;
            const uint8_t* bk = Wk + (static_cast<std::size_t>(gn) * nb32 + b0 + ib) * pf64kv::kQ8BlockBytes;
            const uint8_t* bv = Wv + (static_cast<std::size_t>(gn) * nb32 + b0 + ib) * pf64kv::kQ8BlockBytes;
            uint16_t dk_bits = 0, dv_bits = 0;
            std::memcpy(&dk_bits, bk, 2);
            std::memcpy(&dv_bits, bv, 2);
            const float dk = pf64kv::fp16_bits_to_f32(dk_bits);
            const float dv = pf64kv::fp16_bits_to_f32(dv_bits);
            const auto* qk = reinterpret_cast<const int8_t*>(bk + 2);
            const auto* qv = reinterpret_cast<const int8_t*>(bv + 2);

            float wkf[32], wvf[32];
            for (int j = 0; j < 32; ++j) {
              wkf[j] = pf64kv::fp16_bits_to_f32(pf64kv::f32_to_fp16_bits(dk * static_cast<float>(qk[j])));
              wvf[j] = pf64kv::fp16_bits_to_f32(pf64kv::f32_to_fp16_bits(dv * static_cast<float>(qv[j])));
            }

            for (int mr = 0; mr < pf64kv::kBM; ++mr) {
              float ak = acc_k[static_cast<std::size_t>(mr) * pf64kv::kBN + nr];
              float av = acc_v[static_cast<std::size_t>(mr) * pf64kv::kBN + nr];
              const float* xr = &s_X[static_cast<std::size_t>(mr) * pf64kv::kBK + ib * 32];
              for (int j = 0; j < 32; ++j) {
                const float xv = xr[j];
                ak += xv * wkf[j];
                av += xv * wvf[j];
              }
              acc_k[static_cast<std::size_t>(mr) * pf64kv::kBN + nr] = ak;
              acc_v[static_cast<std::size_t>(mr) * pf64kv::kBN + nr] = av;
            }
          }
        }
      }

      for (int mr = 0; mr < pf64kv::kBM; ++mr) {
        const int gm = m_base + mr;
        if (gm >= M) continue;
        for (int nr = 0; nr < pf64kv::kBN; ++nr) {
          const int gn = n_base + nr;
          if (gn >= N) continue;
          Yk[static_cast<std::size_t>(gm) * N + gn] =
              acc_k[static_cast<std::size_t>(mr) * pf64kv::kBN + nr];
          Yv[static_cast<std::size_t>(gm) * N + gn] =
              acc_v[static_cast<std::size_t>(mr) * pf64kv::kBN + nr];
        }
      }
    }
  }

  if (out_x_elem_loads) *out_x_elem_loads = x_loads;
}

void fill_q8_0(std::vector<uint8_t>& buf, int N, int K, std::mt19937& rng) {
  const int nb32 = K / pf64kv::kQ8BlockElems;
  buf.resize(static_cast<std::size_t>(N) * nb32 * pf64kv::kQ8BlockBytes);
  std::uniform_real_distribution<float> d_dist(0.002f, 0.03f);
  std::uniform_int_distribution<int> q_dist(-127, 127);
  for (int n = 0; n < N; ++n) {
    for (int ib = 0; ib < nb32; ++ib) {
      uint8_t* blk = buf.data() + (static_cast<std::size_t>(n) * nb32 + ib) * pf64kv::kQ8BlockBytes;
      const uint16_t d_bits = pf64kv::f32_to_fp16_bits(d_dist(rng));
      std::memcpy(blk, &d_bits, 2);
      auto* qs = reinterpret_cast<int8_t*>(blk + 2);
      for (int j = 0; j < 32; ++j) qs[j] = static_cast<int8_t>(q_dist(rng));
    }
  }
}

void test_env_default_and_toggle() {
  unsetenv("STRATA_GLIMMER_PF64_KV_FUSE");
  assert(!pf64kv::is_pf64_kv_fuse_enabled());
  setenv("STRATA_GLIMMER_PF64_KV_FUSE", "1", 1);
  assert(pf64kv::is_pf64_kv_fuse_enabled());  // dynamic env read (no static cache)
  unsetenv("STRATA_GLIMMER_PF64_KV_FUSE");
  assert(!pf64kv::is_pf64_kv_fuse_enabled());
  std::printf("[PASS] STRATA_GLIMMER_PF64_KV_FUSE default=0 & dynamic toggle\n");
}

void test_gemm_parity_case(int M, int N, int K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> Wk, Wv;
  fill_q8_0(Wk, N, K, rng);
  fill_q8_0(Wv, N, K, rng);

  std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);
  std::vector<uint16_t> X(static_cast<std::size_t>(M) * K);
  for (auto& v : X) v = pf64kv::f32_to_fp16_bits(x_dist(rng));

  std::vector<float> ref_k(static_cast<std::size_t>(M) * N, 0.0f);
  std::vector<float> ref_v(static_cast<std::size_t>(M) * N, 0.0f);
  std::vector<float> sim_k(static_cast<std::size_t>(M) * N, -999.0f);
  std::vector<float> sim_v(static_cast<std::size_t>(M) * N, -999.0f);

  pf64kv::gemm_q8_0_kv_pf64_ref(Wk.data(), Wv.data(), X.data(), ref_k.data(), ref_v.data(), M, N, K);

  std::size_t x_loads = 0;
  sim_pf64_kv_fused(Wk.data(), Wv.data(), X.data(), sim_k.data(), sim_v.data(), M, N, K, &x_loads);

  float max_err_k = 0.0f, max_err_v = 0.0f;
  for (std::size_t i = 0; i < ref_k.size(); ++i) {
    max_err_k = std::max(max_err_k, std::fabs(sim_k[i] - ref_k[i]));
    max_err_v = std::max(max_err_v, std::fabs(sim_v[i] - ref_v[i]));
  }

  const std::size_t n_blocks_n = static_cast<std::size_t>((N + pf64kv::kBN - 1) / pf64kv::kBN);
  const std::size_t expected_single_pass_loads = static_cast<std::size_t>(M) * K * n_blocks_n;
  assert(x_loads == expected_single_pass_loads);
  assert(max_err_k <= 1e-4f);
  assert(max_err_v <= 1e-4f);

  std::printf("[PASS] Q8_0 K+V PF64 parity M=%d N=%d K=%d max_err=(%.2e, %.2e) x_loads=%zu (1x vs 2x unfused)\n",
              M, N, K, max_err_k, max_err_v, x_loads);
}

void test_kv_auto_grow_guard_matrix() {
  // Exact RX 7800 XT resident footprint from RX7800XT_MEASURED_LEDGER.md Part 3 (line 1350):
  //   Current defaults (13 global layers, 39 SWA layers, SWA cap 2560) give
  //   1,865.5 MiB for 256K Q8_0 KV (was 1,846.6 MiB at the older SWA cap).
  //   15,360 - 1,865.5 (256K Q8_0 KV) - 1,523.1 (free) = 11,971.4 MiB (weights + drafter + runtime)
  constexpr double kTotalVram = 15360.0;
  constexpr double kWeightsMib = 10171.4;
  constexpr double kDrafterMib = 1800.0;
  const double lora_cases[3] = {0.0, 104.5, 209.0};
  const uint32_t ctx_cases[4] = {32768U, 65536U, 131072U, 262144U};

  for (bool display_mode : {true, false}) {
    const double reserve = display_mode ? 1536.0 : 512.0;
    for (int n_lora = 0; n_lora < 3; ++n_lora) {
      for (uint32_t ctx : ctx_cases) {
        pf64kv::GlimmerKvGuardConfig cfg;
        cfg.total_vram_mib = kTotalVram;
        cfg.display_mode = display_mode;
        cfg.weights_mib = kWeightsMib;
        cfg.drafter_mib = kDrafterMib;
        cfg.lora_mib = lora_cases[n_lora];
        cfg.requested_ctx = ctx;
        cfg.prealloc_requested = true;

        const auto p = pf64kv::GlimmerKvAutoGrowGuard::plan(cfg);
        assert(p.min_free_reserve_mib == reserve);
        assert(p.projected_free_vram_mib >= reserve);
        assert(p.safe);

        if (display_mode && n_lora == 2 && ctx == 262144U) {
          // Reproduce Session 11 Part 3 Display TTM eviction cliff (69 -> 284 ms/r)!
          assert(!p.can_prealloc_full);
          assert(p.eviction_cliff_risk);
          assert(p.auto_grow_enabled);
          assert(p.initial_ctx == 32768U);
          assert(std::fabs(p.requested_total_kv_mib - 1865.50) < 0.1);
          assert(std::fabs(p.initial_total_kv_mib - 318.50) < 0.1);
          assert(p.requested_free_vram_mib < 1536.0);
          assert(std::fabs(p.projected_free_vram_mib - 2861.1) < 1.0);
        }
        if (display_mode && n_lora == 0 && ctx == 262144U) {
          // With the current 1,865.5 MiB 256K Q8_0 KV footprint, 0 LoRA leaves
          // 1,523.1 MiB < 1,536.0 MiB Display reserve -> auto-grow starts at 32K.
          assert(!p.can_prealloc_full);
          assert(p.eviction_cliff_risk);
          assert(p.auto_grow_enabled);
          assert(p.initial_ctx == 32768U);
          assert(std::fabs(p.requested_total_kv_mib - 1865.50) < 0.1);
          assert(std::fabs(p.initial_total_kv_mib - 318.50) < 0.1);
          assert(p.requested_free_vram_mib < 1536.0);
          assert(std::fabs(p.projected_free_vram_mib - 3070.1) < 1.0);
        }
        if (!display_mode && n_lora == 2 && ctx == 262144U) {
          // Headless (512 MiB reserve) allows full 256K + 2 LoRAs (1,333.0 MiB >= 512.0 MiB)
          assert(p.can_prealloc_full);
          assert(!p.eviction_cliff_risk);
          assert(p.initial_ctx == 262144U);
        }
      }
    }
  }

  // Runtime tier progression & transient peak guard
  assert(pf64kv::GlimmerKvAutoGrowGuard::next_tier(32768U, 262144U) == 65536U);
  assert(pf64kv::GlimmerKvAutoGrowGuard::next_tier(65536U, 262144U) == 131072U);
  assert(pf64kv::GlimmerKvAutoGrowGuard::next_tier(131072U, 262144U) == 262144U);
  assert(pf64kv::GlimmerKvAutoGrowGuard::next_tier(262144U, 262144U) == 262144U);

  pf64kv::GlimmerKvGuardConfig dcfg;
  dcfg.display_mode = true;
  assert(pf64kv::GlimmerKvAutoGrowGuard::can_grow_safely(32768U, 65536U, 2880.0, dcfg));
  assert(!pf64kv::GlimmerKvAutoGrowGuard::can_grow_safely(131072U, 262144U, 2000.0, dcfg));

  std::printf("[PASS] GlimmerKvAutoGrowGuard 24-case matrix (Display/Headless x 0/1/2 LoRA x 32K..256K)\n");
  std::printf("       Display+2LoRA+256K cliff rejected: req_kv=1865.5 MiB req_free=1314.1 MiB < 1536 MiB -> auto-grow 32K (318.5 MiB, free=2861.1 MiB)\n");
}

}  // namespace

int main() {
  static_assert(pf64kv::kBM == 64);
  static_assert(pf64kv::kBN == 64);
  static_assert(pf64kv::kBK == 128);
  static_assert(pf64kv::kLdsBytesX == 17408ULL);
  static_assert(pf64kv::kLdsBytesX <= pf64kv::kMaxLdsBudgetBytes);

  test_env_default_and_toggle();
  test_gemm_parity_case(64, 256, 512, 20261221U);
  test_gemm_parity_case(53, 256, 512, 20261222U);
  test_kv_auto_grow_guard_matrix();
  std::printf("ALL TRACK 8 TESTS PASSED\n");
  return 0;
}
