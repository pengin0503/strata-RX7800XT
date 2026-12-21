// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Standalone host unit test for glimmer_verify_w2_gfx1101.hpp (Track 6).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "../engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp"

using namespace strata::glimmer::df2_hip::verify_w2;

namespace {

// Pack a single Q8_0 32-element block (2 B fp16 scale + 32 B int8 qs = 34 B).
void pack_q8_0_block(uint8_t* dst, uint16_t d_f16, const int8_t qs[32]) {
  std::memcpy(dst, &d_f16, sizeof(d_f16));
  std::memcpy(dst + 2, qs, 32);
}

// Reference separate Q8_0 Split-K GEMM (mirrors gemm_wmma_q8_0_m16_splitk_kernel).
void ref_q8_0_splitk_gemm(
    const uint8_t* W,
    const uint16_t* X,
    float* Y,
    int M, int N, int K, int split_k,
    std::size_t* x_element_reads_out) {
  const int nb32 = K >> 5;
  std::fill(Y, Y + static_cast<std::size_t>(M) * static_cast<std::size_t>(N), 0.0f);
  std::size_t x_reads = 0;

  for (int n_blk = 0; n_blk < (N + 15) / 16; ++n_blk) {
    for (int sk = 0; sk < split_k; ++sk) {
      int b_beg = 0;
      int b_end = 0;
      verify_w2_splitk_range(nb32, sk, split_k, b_beg, b_end);
      for (int lane = 0; lane < 32; ++lane) {
        const int lane16 = lane & 15;
        const int is_hi = lane >> 4;
        const int n_row = n_blk * 16 + lane16;
        if (n_row >= N) continue;

        // Per-lane accumulators matching WMMA output mapping gm = vg*2 + is_hi
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int ib = b_beg; ib < b_end; ++ib) {
          const uint8_t* blk = W + verify_w2_q8_0_block_offset(n_row, nb32, ib);
          uint16_t d_bits = 0;
          std::memcpy(&d_bits, blk, sizeof(d_bits));
          const float d = verify_w2_f16_to_f32_host(d_bits);
          const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
          float w[32];
          for (int j = 0; j < 32; ++j) {
            w[j] = d * static_cast<float>(qs[j]);
          }
          for (int vg = 0; vg < 8; ++vg) {
            const int gm = vg * 2 + is_hi;
            if (gm >= M) continue;
            const uint16_t* x_row =
                X + static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) +
                static_cast<std::size_t>(ib) * 32ULL;
            float sum = acc[vg];
            for (int j = 0; j < 32; ++j) {
              sum = std::fma(verify_w2_f16_to_f32_host(x_row[j]), w[j], sum);
            }
            acc[vg] = sum;
            x_reads += 32ULL;
          }
        }
        for (int vg = 0; vg < 8; ++vg) {
          const int gm = vg * 2 + is_hi;
          if (gm < M) {
            Y[static_cast<std::size_t>(gm) * static_cast<std::size_t>(N) +
              static_cast<std::size_t>(n_row)] += acc[vg];
          }
        }
      }
    }
  }
  if (x_element_reads_out) *x_element_reads_out = x_reads;
}

// Host simulation of fused gemm_wmma_q8_0_kv_pair_splitk_kernel (single X read per K-block).
void sim_fused_q8_0_kv_pair_splitk(
    const uint8_t* W_k,
    const uint8_t* W_v,
    const uint16_t* X,
    float* Y_k,
    float* Y_v,
    int M, int N, int K, int split_k,
    std::size_t* x_element_reads_out) {
  const int nb32 = K >> 5;
  const std::size_t out_n = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  std::fill(Y_k, Y_k + out_n, 0.0f);
  std::fill(Y_v, Y_v + out_n, 0.0f);
  std::size_t x_reads = 0;

  for (int n_blk = 0; n_blk < (N + 15) / 16; ++n_blk) {
    for (int sk = 0; sk < split_k; ++sk) {
      int b_beg = 0;
      int b_end = 0;
      verify_w2_splitk_range(nb32, sk, split_k, b_beg, b_end);
      for (int lane = 0; lane < 32; ++lane) {
        const int lane16 = lane & 15;
        const int is_hi = lane >> 4;
        const int n_row = n_blk * 16 + lane16;
        if (n_row >= N) continue;

        float acc_k[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float acc_v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int ib = b_beg; ib < b_end; ++ib) {
          // Single X load into registers reused for both W_k and W_v.
          float x_reg[8][32];
          for (int vg = 0; vg < 8; ++vg) {
            const int gm = vg * 2 + is_hi;
            if (gm < M) {
              const uint16_t* x_row =
                  X + static_cast<std::size_t>(gm) * static_cast<std::size_t>(K) +
                  static_cast<std::size_t>(ib) * 32ULL;
              for (int j = 0; j < 32; ++j) {
                x_reg[vg][j] = verify_w2_f16_to_f32_host(x_row[j]);
              }
              x_reads += 32ULL;
            }
          }

          // K projection
          const uint8_t* blk_k = W_k + verify_w2_q8_0_block_offset(n_row, nb32, ib);
          uint16_t dk_bits = 0;
          std::memcpy(&dk_bits, blk_k, sizeof(dk_bits));
          const float dk = verify_w2_f16_to_f32_host(dk_bits);
          const int8_t* qsk = reinterpret_cast<const int8_t*>(blk_k + 2);
          float wk[32];
          for (int j = 0; j < 32; ++j) wk[j] = dk * static_cast<float>(qsk[j]);

          // V projection
          const uint8_t* blk_v = W_v + verify_w2_q8_0_block_offset(n_row, nb32, ib);
          uint16_t dv_bits = 0;
          std::memcpy(&dv_bits, blk_v, sizeof(dv_bits));
          const float dv = verify_w2_f16_to_f32_host(dv_bits);
          const int8_t* qsv = reinterpret_cast<const int8_t*>(blk_v + 2);
          float wv[32];
          for (int j = 0; j < 32; ++j) wv[j] = dv * static_cast<float>(qsv[j]);

          for (int vg = 0; vg < 8; ++vg) {
            const int gm = vg * 2 + is_hi;
            if (gm >= M) continue;
            float sk_acc = acc_k[vg];
            float sv_acc = acc_v[vg];
            for (int j = 0; j < 32; ++j) {
              const float xv = x_reg[vg][j];
              sk_acc = std::fma(xv, wk[j], sk_acc);
              sv_acc = std::fma(xv, wv[j], sv_acc);
            }
            acc_k[vg] = sk_acc;
            acc_v[vg] = sv_acc;
          }
        }
        for (int vg = 0; vg < 8; ++vg) {
          const int gm = vg * 2 + is_hi;
          if (gm < M) {
            const std::size_t idx =
                static_cast<std::size_t>(gm) * static_cast<std::size_t>(N) +
                static_cast<std::size_t>(n_row);
            Y_k[idx] += acc_k[vg];
            Y_v[idx] += acc_v[vg];
          }
        }
      }
    }
  }
  if (x_element_reads_out) *x_element_reads_out = x_reads;
}

// Reference baseline GQA-16 SWA attention (mirrors gqa_attn_causal_gated_batched_kernel).
void ref_gqa16_swa_attention(
    const float* Q,
    const float* Gate,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out_f32,
    uint16_t* out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap) {
  for (int m = 0; m < M; ++m) {
    const int pos = start_pos + m;
    const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    for (int qh = 0; qh < kVerifyW2NumQHeads; ++qh) {
      const int kvh = qh >> 4;
      const std::size_t q_base =
          (static_cast<std::size_t>(m) * kVerifyW2NumQHeads + qh) * kVerifyW2HeadDim;
      float q[kVerifyW2HeadDim];
      for (int d = 0; d < kVerifyW2HeadDim; ++d) {
        q[d] = Q[q_base + d] * kVerifyW2AttnScale;
      }

      float m_max = -1e30f;
      float l_sum = 0.0f;
      float o[kVerifyW2HeadDim] = {};

      for (int kp = k_start; kp <= pos; ++kp) {
        const int slot = is_swa ? (kp % kv_cap) : kp;
        const std::size_t kv_base =
            (static_cast<std::size_t>(slot) * kVerifyW2NumKvHeads + kvh) * kVerifyW2HeadDim;
        float dot = 0.0f;
        for (int d = 0; d < kVerifyW2HeadDim; ++d) {
          dot += q[d] * verify_w2_f16_to_f32_host(k_cache[kv_base + d]);
        }
        const float new_max = std::fmax(m_max, dot);
        const float alpha = std::exp(m_max - new_max);
        const float p = std::exp(dot - new_max);
        l_sum = l_sum * alpha + p;
        for (int d = 0; d < kVerifyW2HeadDim; ++d) {
          o[d] = std::fma(p, verify_w2_f16_to_f32_host(v_cache[kv_base + d]), o[d] * alpha);
        }
        m_max = new_max;
      }

      const float inv_l = 1.0f / l_sum;
      for (int d = 0; d < kVerifyW2HeadDim; ++d) {
        const float g = Gate[q_base + d];
        const float sig = 1.0f / (1.0f + std::exp(-g));
        const float y = (o[d] * inv_l) * sig;
        out_f32[q_base + d] = y;
        out_f16[q_base + d] = verify_w2_f32_to_f16_host(y);
      }
    }
  }
}

// Host simulation of gqa16_swa_verify_vec4_kernel (2 Q-heads/Wave32, 8 fp16/lane uint4, branchless wrap).
void sim_gqa16_swa_verify_vec4(
    const float* Q,
    const float* Gate,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    float* out_f32,
    uint16_t* out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap) {
  for (int m = 0; m < M; ++m) {
    const int pos = start_pos + m;
    const int k_start = verify_w2_swa_k_start(pos, is_swa, swa_window);

    for (int bx = 0; bx < kVerifyW2AttnGridX; ++bx) {
      // Simulate 1 Wave32 (32 lanes = 2 Q-heads x 16 sub-lanes x 8 dims).
      float q[32][8];
      float o[32][8];
      float m_max[2] = {-1e30f, -1e30f};
      float l_sum[2] = {0.0f, 0.0f};
      int qh_pair[2] = {verify_w2_q_head_from_wave(bx, 0), verify_w2_q_head_from_wave(bx, 16)};
      assert(verify_w2_kvh_from_qh(qh_pair[0]) == verify_w2_kvh_from_qh(qh_pair[1]));
      const int kvh = verify_w2_kvh_from_qh(qh_pair[0]);

      for (int lane = 0; lane < 32; ++lane) {
        const int sub_lane = lane & 15;
        const int qh = verify_w2_q_head_from_wave(bx, lane);
        const std::size_t q_off =
            (static_cast<std::size_t>(m) * kVerifyW2NumQHeads + qh) * kVerifyW2HeadDim +
            static_cast<std::size_t>(sub_lane) * 8ULL;
        for (int j = 0; j < 8; ++j) {
          q[lane][j] = Q[q_off + j] * kVerifyW2AttnScale;
          o[lane][j] = 0.0f;
        }
      }

      int slot = verify_w2_ring_slot(k_start, is_swa, kv_cap);
      for (int kp = k_start; kp <= pos; ++kp) {
        // Verify branchless ring wrap matches exact modulo.
        assert(slot == verify_w2_ring_slot(kp, is_swa, kv_cap));

        float partial_dot[32];
        uint16_t v_vec[16][8];
        for (int sub_lane = 0; sub_lane < 16; ++sub_lane) {
          const std::size_t kv_off = verify_w2_kv_vec4_offset(slot, kvh, sub_lane);
          assert((kv_off % 8ULL) == 0ULL);  // 16-byte uint4 alignment invariant
          const uint16_t* k_ptr = k_cache + kv_off;
          const uint16_t* v_ptr = v_cache + kv_off;
          for (int j = 0; j < 8; ++j) v_vec[sub_lane][j] = v_ptr[j];
          for (int half = 0; half < 2; ++half) {
            const int lane = half * 16 + sub_lane;
            float d_acc = 0.0f;
            for (int j = 0; j < 8; ++j) {
              d_acc = std::fma(q[lane][j], verify_w2_f16_to_f32_host(k_ptr[j]), d_acc);
            }
            partial_dot[lane] = d_acc;
          }
        }

        // Simulate 16-lane warp_sum16 reduction per Q-head in Wave32.
        for (int half = 0; half < 2; ++half) {
          float dot = 0.0f;
          for (int sub_lane = 0; sub_lane < 16; ++sub_lane) {
            dot += partial_dot[half * 16 + sub_lane];
          }
          const float new_max = std::fmax(m_max[half], dot);
          const float alpha = std::exp(m_max[half] - new_max);
          const float p = std::exp(dot - new_max);
          l_sum[half] = l_sum[half] * alpha + p;
          m_max[half] = new_max;
          for (int sub_lane = 0; sub_lane < 16; ++sub_lane) {
            const int lane = half * 16 + sub_lane;
            for (int j = 0; j < 8; ++j) {
              o[lane][j] = std::fma(p, verify_w2_f16_to_f32_host(v_vec[sub_lane][j]), o[lane][j] * alpha);
            }
          }
        }

        slot = is_swa ? verify_w2_ring_step(slot, kv_cap) : (slot + 1);
      }

      for (int lane = 0; lane < 32; ++lane) {
        const int half = lane >> 4;
        const int sub_lane = lane & 15;
        const int qh = verify_w2_q_head_from_wave(bx, lane);
        const float inv_l = 1.0f / l_sum[half];
        const std::size_t q_off =
            (static_cast<std::size_t>(m) * kVerifyW2NumQHeads + qh) * kVerifyW2HeadDim +
            static_cast<std::size_t>(sub_lane) * 8ULL;
        for (int j = 0; j < 8; ++j) {
          const float g = Gate[q_off + j];
          const float sig = 1.0f / (1.0f + std::exp(-g));
          const float y = (o[lane][j] * inv_l) * sig;
          out_f32[q_off + j] = y;
          out_f16[q_off + j] = verify_w2_f32_to_f16_host(y);
        }
      }
    }
  }
}

void test_env_and_constants() {
  unsetenv("STRATA_GLIMMER_VERIFY_W2");
  assert(!verify_w2_enabled());  // default OFF
  assert(!verify_w2_parse_env(nullptr));
  assert(!verify_w2_parse_env(""));
  assert(!verify_w2_parse_env("0"));
  assert(!verify_w2_parse_env("false"));
  assert(verify_w2_parse_env("1"));
  assert(verify_w2_parse_env("true"));
  assert(verify_w2_parse_env("TRUE"));
  assert(verify_w2_parse_env("yes"));
  assert(verify_w2_parse_env("on"));

  assert(kVerifyW2Q8BlockBytes == 34ULL);
  assert(kVerifyW2DefaultSplitK == 8);
  assert(kVerifyW2KvPairLdsBytes == 0);
  assert(kVerifyW2AttnLdsBytes == 0);
  assert(kVerifyW2AttnGridX == 16);
  assert(kVerifyW2SwaWindow == 2048);

  // Split-K=8 partition check for K=6656 (nb32=208).
  const int nb32 = 6656 / 32;
  assert(nb32 == 208);
  int covered = 0;
  for (int sk = 0; sk < 8; ++sk) {
    int b_beg = 0;
    int b_end = 0;
    verify_w2_splitk_range(nb32, sk, 8, b_beg, b_end);
    assert(b_beg == covered);
    assert(b_end > b_beg);
    covered = b_end;
  }
  assert(covered == nb32);

  // Ring step check across multiple wraps for kv_cap = 2064.
  const int kv_cap = 2064;
  int slot = 0;
  for (int kp = 0; kp < 4 * kv_cap; ++kp) {
    assert(slot == verify_w2_ring_slot(kp, 1, kv_cap));
    slot = verify_w2_ring_step(slot, kv_cap);
  }
  std::printf("[PASS] env_and_constants (default=0, Split-K=8 partition, ring-step wrap)\n");
}

void test_fused_q8_0_kv_pair_splitk(int M, int N, int K, int split_k) {
  std::mt19937 rng(0xC0DE1234U + static_cast<unsigned>(M * 31 + N));
  std::uniform_int_distribution<int> q_dist(-127, 127);
  std::uniform_real_distribution<float> d_dist(0.001f, 0.02f);
  std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);

  const int nb32 = K >> 5;
  const std::size_t w_bytes = static_cast<std::size_t>(N) * verify_w2_q8_0_row_bytes(nb32);
  std::vector<uint8_t> W_k(w_bytes), W_v(w_bytes);
  for (int n = 0; n < N; ++n) {
    for (int ib = 0; ib < nb32; ++ib) {
      int8_t qsk[32], qsv[32];
      for (int j = 0; j < 32; ++j) {
        qsk[j] = static_cast<int8_t>(q_dist(rng));
        qsv[j] = static_cast<int8_t>(q_dist(rng));
      }
      pack_q8_0_block(
          W_k.data() + verify_w2_q8_0_block_offset(n, nb32, ib),
          verify_w2_f32_to_f16_host(d_dist(rng)), qsk);
      pack_q8_0_block(
          W_v.data() + verify_w2_q8_0_block_offset(n, nb32, ib),
          verify_w2_f32_to_f16_host(d_dist(rng)), qsv);
    }
  }

  std::vector<uint16_t> X(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
  for (auto& v : X) v = verify_w2_f32_to_f16_host(x_dist(rng));

  const std::size_t out_n = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  std::vector<float> ref_k(out_n), ref_v(out_n), sim_k(out_n), sim_v(out_n);
  std::size_t reads_k = 0, reads_v = 0, reads_fused = 0;

  ref_q8_0_splitk_gemm(W_k.data(), X.data(), ref_k.data(), M, N, K, split_k, &reads_k);
  ref_q8_0_splitk_gemm(W_v.data(), X.data(), ref_v.data(), M, N, K, split_k, &reads_v);
  sim_fused_q8_0_kv_pair_splitk(
      W_k.data(), W_v.data(), X.data(), sim_k.data(), sim_v.data(), M, N, K, split_k, &reads_fused);

  assert(reads_fused * 2ULL == (reads_k + reads_v));  // Exact 2x X-read reduction

  float max_abs_k = 0.0f, max_abs_v = 0.0f;
  for (std::size_t i = 0; i < out_n; ++i) {
    max_abs_k = std::max(max_abs_k, std::fabs(ref_k[i] - sim_k[i]));
    max_abs_v = std::max(max_abs_v, std::fabs(ref_v[i] - sim_v[i]));
  }
  assert(max_abs_k == 0.0f);
  assert(max_abs_v == 0.0f);
  std::printf(
      "[PASS] fused_q8_0_kv_pair_splitk M=%d N=%d K=%d split_k=%d "
      "max_abs_k=%.3e max_abs_v=%.3e x_reads=%zu (vs sep=%zu, 2.00x reduction)\n",
      M, N, K, split_k, max_abs_k, max_abs_v, reads_fused, reads_k + reads_v);
}

void test_gqa16_swa_vec4_case(const char* label, int M, int start_pos, int is_swa, int swa_window, int kv_cap) {
  std::mt19937 rng(0xBADC0DE0U + static_cast<unsigned>(start_pos + is_swa * 997));
  std::uniform_real_distribution<float> q_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> g_dist(-2.0f, 2.0f);
  std::uniform_real_distribution<float> kv_dist(-0.5f, 0.5f);

  const std::size_t q_elems =
      static_cast<std::size_t>(M) * kVerifyW2NumQHeads * kVerifyW2HeadDim;
  const std::size_t kv_elems =
      static_cast<std::size_t>(kv_cap) * kVerifyW2NumKvHeads * kVerifyW2HeadDim;

  std::vector<float> Q(q_elems), Gate(q_elems);
  std::vector<uint16_t> k_cache(kv_elems), v_cache(kv_elems);
  for (auto& v : Q) v = q_dist(rng);
  for (auto& v : Gate) v = g_dist(rng);
  for (auto& v : k_cache) v = verify_w2_f32_to_f16_host(kv_dist(rng));
  for (auto& v : v_cache) v = verify_w2_f32_to_f16_host(kv_dist(rng));

  std::vector<float> ref_f32(q_elems), sim_f32(q_elems);
  std::vector<uint16_t> ref_f16(q_elems), sim_f16(q_elems);

  ref_gqa16_swa_attention(
      Q.data(), Gate.data(), k_cache.data(), v_cache.data(),
      ref_f32.data(), ref_f16.data(), M, start_pos, is_swa, swa_window, kv_cap);
  sim_gqa16_swa_verify_vec4(
      Q.data(), Gate.data(), k_cache.data(), v_cache.data(),
      sim_f32.data(), sim_f16.data(), M, start_pos, is_swa, swa_window, kv_cap);

  float max_abs_f32 = 0.0f;
  float max_abs_f16 = 0.0f;
  int f16_mismatches = 0;
  int max_f16_ulp = 0;
  for (std::size_t i = 0; i < q_elems; ++i) {
    max_abs_f32 = std::max(max_abs_f32, std::fabs(ref_f32[i] - sim_f32[i]));
    if (ref_f16[i] != sim_f16[i]) {
      ++f16_mismatches;
      const int ulp = std::abs(static_cast<int>(ref_f16[i]) - static_cast<int>(sim_f16[i]));
      max_f16_ulp = std::max(max_f16_ulp, ulp);
      max_abs_f16 = std::max(
          max_abs_f16,
          std::fabs(verify_w2_f16_to_f32_host(ref_f16[i]) - verify_w2_f16_to_f32_host(sim_f16[i])));
    }
  }
  assert(max_abs_f32 < 1e-6f);
  assert(max_f16_ulp <= 1);
  std::printf(
      "[PASS] gqa16_swa_verify_vec4 [%s] M=%d start_pos=%d swa=%d W=%d kv_cap=%d "
      "max_abs_f32=%.3e max_abs_f16=%.3e f16_ulp_diff=%d (%d/%zu elems)\n",
      label, M, start_pos, is_swa, swa_window, kv_cap,
      max_abs_f32, max_abs_f16, max_f16_ulp, f16_mismatches, q_elems);
}

}  // namespace

int main() {
  test_env_and_constants();

  // Exact Glimmer 1.5-30B target shape: M<=16, N=256, K=6656, Split-K=8.
  test_fused_q8_0_kv_pair_splitk(16, 256, 6656, 8);
  test_fused_q8_0_kv_pair_splitk(7, 256, 6656, 8);
  test_fused_q8_0_kv_pair_splitk(1, 256, 6656, 8);

  // GQA-16 SWA ring-wrap & causal mask parity (W=2048, kv_cap=2064).
  test_gqa16_swa_vec4_case("short_causal", 16, 12, 1, 2048, 2064);
  test_gqa16_swa_vec4_case("swa_boundary_2048", 16, 2040, 1, 2048, 2064);
  test_gqa16_swa_vec4_case("ring_wrap_2064", 16, 2060, 1, 2048, 2064);
  test_gqa16_swa_vec4_case("multi_wrap_4120", 16, 4120, 1, 2048, 2064);
  test_gqa16_swa_vec4_case("global_no_swa", 16, 10, 0, 2048, 2064);

  std::printf("ALL test_glimmer_verify_w2 CHECKS PASSED.\n");
  return 0;
}
