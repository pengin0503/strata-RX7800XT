// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Standalone host unit test for glimmer_df2_draft_fused_gfx1101.hpp (Track 7).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../engine/src/glimmer/hip/glimmer_df2_draft_fused_gfx1101.hpp"

using namespace strata::glimmer::df2_hip;

namespace {

// Exact unfused reference mirroring df2_conv_kernel(side=1) + rmsnorm_batched_f16_kernel.
void unfused_conv_s1_then_rmsnorm_ref(
    const float* x,
    const float* dyn,
    const float* base,
    float* res_f32,
    const float* w_next,
    float* out_f32,
    int M,
    int H,
    float eps) {
  const int n_groups = H >> 4;
  for (int b = 0; b < M; ++b) {
    const float* d_row = dyn + static_cast<std::size_t>(b) * (4 * n_groups) + 2 * n_groups;
    const float* b_side = base + static_cast<std::size_t>(2 * H);
    for (int c = 0; c < H; ++c) {
      const int g = c >> 4;
      const float w0 = b_side[c] + d_row[g];
      float acc = w0 * x[static_cast<std::size_t>(b) * H + c];
      if (b > 0) {
        const float w1 = b_side[H + c] + d_row[n_groups + g];
        acc = std::fma(w1, x[static_cast<std::size_t>(b - 1) * H + c], acc);
      }
      res_f32[static_cast<std::size_t>(b) * H + c] += acc;
    }
  }
  for (int b = 0; b < M; ++b) {
    const float* src = res_f32 + static_cast<std::size_t>(b) * H;
    double ss = 0.0;
    for (int c = 0; c < H; ++c) ss += static_cast<double>(src[c]) * static_cast<double>(src[c]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss) / static_cast<float>(H) + eps);
    float* dst = out_f32 + static_cast<std::size_t>(b) * H;
    for (int c = 0; c < H; ++c) dst[c] = src[c] * inv * (w_next ? w_next[c] : 1.0f);
  }
}

// Exact mirror of original 8-wave df2_selector_walk_kernel (r = lane + j * 32).
void orig_selector_walk_ref(
    const float* top16_val,
    const int32_t* top16_idx,
    const float* gate,
    const uint16_t* pred_cb,
    const uint16_t* succ_cb,
    int32_t anchor_tok,
    int M_slots,
    int rank,
    int use_selector,
    int32_t* out_draft_toks) {
  out_draft_toks[0] = anchor_tok;
  int32_t pred = anchor_tok;
  for (int slot = 0; slot < M_slots; ++slot) {
    if (!use_selector) {
      out_draft_toks[slot + 1] = top16_idx[slot * 16 + 0];
      continue;
    }
    std::vector<float> ph(static_cast<std::size_t>(rank));
    for (int r = 0; r < rank; ++r) {
      ph[static_cast<std::size_t>(r)] =
          df2_bf16_to_f32_host(pred_cb[static_cast<std::size_t>(pred) * rank + r]) *
          gate[static_cast<std::size_t>(slot) * rank + r];
    }
    float scores[16];
    for (int k = 0; k < 16; ++k) {
      const int32_t cand = top16_idx[slot * 16 + k];
      if (cand < 0) {
        scores[k] = -INFINITY;
        continue;
      }
      const uint16_t* sc_row = succ_cb + static_cast<std::size_t>(cand) * rank;
      float lane_sum[32]{};
      if (rank == 256) {
        for (int lane = 0; lane < 32; ++lane) {
          float acc = 0.0f;
          for (int j = 0; j < 8; ++j) {
            const int r = lane + j * 32;
            acc = std::fma(ph[static_cast<std::size_t>(r)], df2_bf16_to_f32_host(sc_row[r]), acc);
          }
          lane_sum[lane] = acc;
        }
        for (int o = 16; o >= 1; o >>= 1) {
          float next[32];
          for (int lane = 0; lane < 32; ++lane) next[lane] = lane_sum[lane] + lane_sum[lane ^ o];
          for (int lane = 0; lane < 32; ++lane) lane_sum[lane] = next[lane];
        }
        scores[k] = top16_val[slot * 16 + k] + lane_sum[0];
      } else {
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
          acc = std::fma(ph[static_cast<std::size_t>(r)], df2_bf16_to_f32_host(sc_row[r]), acc);
        }
        scores[k] = top16_val[slot * 16 + k] + acc;
      }
    }
    int best_k = 0;
    float best_s = scores[0];
    for (int k = 1; k < 16; ++k) {
      if (scores[k] > best_s) {
        best_s = scores[k];
        best_k = k;
      }
    }
    const int32_t chosen = top16_idx[slot * 16 + best_k];
    out_draft_toks[slot + 1] = chosen;
    pred = chosen;
  }
}

void test_env_parsing() {
  assert(!df2_draft_fuse_parse_env(nullptr));
  assert(!df2_draft_fuse_parse_env(""));
  assert(!df2_draft_fuse_parse_env("0"));
  assert(!df2_draft_fuse_parse_env("false"));
  assert(df2_draft_fuse_parse_env("1"));
  assert(df2_draft_fuse_parse_env("true"));
  assert(df2_draft_fuse_parse_env("TRUE"));
  assert(df2_draft_fuse_parse_env("yes"));
  assert(df2_draft_fuse_parse_env("on"));
  std::puts("[PASS] test_env_parsing");
}

void test_fused_conv_norm_parity(int M, int H, bool with_norm_w) {
  std::mt19937 rng(42u + static_cast<unsigned>(H));
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
  const int n_groups = (H >> 4) + ((H & 15) ? 1 : 0);
  // Note: kernel assumes H % 16 == 0 for group_size=16; only pass H>=16 with n_groups = H>>4.
  const int ng = (H >= 16) ? (H >> 4) : 1;
  (void)n_groups;

  std::vector<float> x(static_cast<std::size_t>(M) * H);
  std::vector<float> dyn(static_cast<std::size_t>(M) * 4 * ng);
  std::vector<float> base(static_cast<std::size_t>(4) * H);
  std::vector<float> res0(static_cast<std::size_t>(M) * H);
  std::vector<float> w_next(static_cast<std::size_t>(H));
  for (auto& v : x) v = dist(rng);
  for (auto& v : dyn) v = dist(rng);
  for (auto& v : base) v = dist(rng);
  for (auto& v : res0) v = dist(rng);
  for (auto& v : w_next) v = dist(rng);

  auto res_ref = res0;
  auto res_fus = res0;
  std::vector<float> out_ref(static_cast<std::size_t>(M) * H, 0.0f);
  std::vector<float> out_fus(static_cast<std::size_t>(M) * H, 0.0f);
  constexpr float eps = 1e-6f;

  unfused_conv_s1_then_rmsnorm_ref(
      x.data(), dyn.data(), base.data(), res_ref.data(),
      with_norm_w ? w_next.data() : nullptr, out_ref.data(), M, H, eps);
  df2_conv_s1_res_rmsnorm_fused_host(
      x.data(), dyn.data(), base.data(), res_fus.data(),
      with_norm_w ? w_next.data() : nullptr, out_fus.data(), M, H, eps);

  float max_res_err = 0.0f;
  float max_out_err = 0.0f;
  for (std::size_t i = 0; i < out_ref.size(); ++i) {
    max_res_err = std::fmax(max_res_err, std::fabs(res_ref[i] - res_fus[i]));
    max_out_err = std::fmax(max_out_err, std::fabs(out_ref[i] - out_fus[i]));
  }
  assert(max_res_err == 0.0f);
  assert(max_out_err == 0.0f);

  // Verify conv indexing helpers match exact layout.
  for (int b = 0; b < M; ++b) {
    for (int side = 0; side < 2; ++side) {
      for (int tap = 0; tap < 2; ++tap) {
        for (int c = 0; c < H; c += 17) {
          assert(df2_conv_group_idx(c) == (c >> 4));
          const std::size_t d_off = df2_conv_dyn_offset(b, H, side, tap, c);
          const std::size_t expected_d =
              static_cast<std::size_t>(b) * (4 * (H >> 4)) +
              static_cast<std::size_t>(side) * (2 * (H >> 4)) +
              static_cast<std::size_t>(tap) * (H >> 4) +
              static_cast<std::size_t>(c >> 4);
          assert(d_off == expected_d);
          const std::size_t b_off = df2_conv_base_offset(H, side, tap, c);
          const std::size_t expected_b =
              static_cast<std::size_t>(side) * (2 * H) +
              static_cast<std::size_t>(tap) * H +
              static_cast<std::size_t>(c);
          assert(b_off == expected_b);
        }
      }
    }
  }
  std::printf("[PASS] test_fused_conv_norm_parity (M=%d, H=%d, w=%d, max_res=%g, max_out=%g)\n",
              M, H, with_norm_w ? 1 : 0, max_res_err, max_out_err);
}

void test_q4k_direct_a_indexing() {
  // Scale/min unpacking parity across all 8 sub-blocks.
  const uint8_t q[12] = {0xC1, 0x82, 0x43, 0x04, 0xD5, 0x96, 0x57, 0x18, 0x29, 0x3A, 0x4B, 0x5C};
  for (int j = 0; j < 8; ++j) {
    uint8_t sc = 0, m = 0;
    df2_q4k_scale_min(j, q, sc, m);
    uint8_t ref_sc = 0, ref_m = 0;
    if (j < 4) {
      ref_sc = static_cast<uint8_t>(q[j] & 63U);
      ref_m = static_cast<uint8_t>(q[j + 4] & 63U);
    } else {
      ref_sc = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
      ref_m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
    assert(sc == ref_sc && m == ref_m);
  }

  // Tile-SOA and row-major byte offsets for H=6656 (nb=26).
  constexpr int K = 6656;
  constexpr int nb = K / 256;
  static_assert(nb == 26);
  assert(df2_q4k_direct_a_tile_offset(0, nb, 0) == 0ULL);
  assert(df2_q4k_direct_a_tile_offset(1, nb, 0) == static_cast<std::size_t>(nb) * 2304ULL);
  assert(df2_q4k_direct_a_tile_offset(3, nb, 7) == (3ULL * nb + 7ULL) * 2304ULL);
  assert(df2_q4k_direct_a_row_offset(17, nb, 5) == (17ULL * nb + 5ULL) * 144ULL);
  assert(df2_q4k_direct_a_x_offset(15, K, 256 * 2, 3, 48) == 15ULL * K + 512ULL + 192ULL + 48ULL);

  // Verify n_row covers all 64 rows per BN_WAVES=4 block without overlap.
  bool seen[64]{};
  for (int wave = 0; wave < 4; ++wave) {
    for (int lane16 = 0; lane16 < 16; ++lane16) {
      const int r = df2_q4k_direct_a_n_row(0, wave, lane16, 4);
      assert(r >= 0 && r < 64 && !seen[r]);
      seen[r] = true;
    }
  }
  // Verify out_m covers 0..15 exactly.
  bool seen_m[16]{};
  for (int vg = 0; vg < 8; ++vg) {
    for (int is_hi = 0; is_hi < 2; ++is_hi) {
      const int m = df2_q4k_direct_a_out_m(vg, is_hi);
      assert(m >= 0 && m < 16 && !seen_m[m]);
      seen_m[m] = true;
    }
  }
  static_assert(kDf2DraftDirectALdsBytes == 0);
  static_assert(kDf2DraftOldSxLdsBytes == 8448);
  std::puts("[PASS] test_q4k_direct_a_indexing");
}

void test_selector_walk_parity_and_ties() {
  constexpr int V = 256;
  constexpr int M_slots = 15;
  constexpr int rank = 256;
  std::mt19937 rng(12345u);
  std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
  std::uniform_int_distribution<int32_t> idist(0, V - 1);

  std::vector<uint16_t> pred_cb(static_cast<std::size_t>(V) * rank);
  std::vector<uint16_t> succ_cb(static_cast<std::size_t>(V) * rank);
  std::vector<float> gate(static_cast<std::size_t>(M_slots) * rank);
  std::vector<float> top16_val(static_cast<std::size_t>(M_slots) * 16);
  std::vector<int32_t> top16_idx(static_cast<std::size_t>(M_slots) * 16);

  for (auto& b : pred_cb) b = df2_f32_to_bf16_host_trunc(fdist(rng));
  for (auto& b : succ_cb) b = df2_f32_to_bf16_host_trunc(fdist(rng));
  for (auto& g : gate) g = fdist(rng);
  for (int s = 0; s < M_slots; ++s) {
    for (int k = 0; k < 16; ++k) {
      top16_val[static_cast<std::size_t>(s) * 16 + k] = 10.0f - 0.1f * static_cast<float>(k);
      top16_idx[static_cast<std::size_t>(s) * 16 + k] = idist(rng);
    }
  }

  std::vector<int32_t> ref_out(M_slots + 1, -1);
  std::vector<int32_t> vec_out(M_slots + 1, -1);
  orig_selector_walk_ref(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/7, M_slots, rank, /*use_selector=*/1, ref_out.data());
  df2_selector_walk_w32_vec8_host(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/7, M_slots, rank, /*use_selector=*/1, vec_out.data());
  assert(ref_out == vec_out);

  // Raw argmax bypass (use_selector == 0).
  orig_selector_walk_ref(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/13, M_slots, rank, /*use_selector=*/0, ref_out.data());
  df2_selector_walk_w32_vec8_host(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/13, M_slots, rank, /*use_selector=*/0, vec_out.data());
  assert(ref_out == vec_out);

  // Exact tie-breaking test: all valid candidates have identical score (0.0 + 5.0),
  // candidate 0 is invalid (-1), so lowest valid index k=3 MUST win!
  std::fill(pred_cb.begin(), pred_cb.end(), df2_f32_to_bf16_host_trunc(0.0f));
  std::fill(succ_cb.begin(), succ_cb.end(), df2_f32_to_bf16_host_trunc(0.0f));
  for (int k = 0; k < 16; ++k) {
    top16_val[k] = 5.0f;
    top16_idx[k] = (k < 3) ? -1 : (100 + k);
  }
  std::vector<int32_t> tie_ref(2, -1), tie_vec(2, -1);
  orig_selector_walk_ref(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/0, /*M_slots=*/1, rank, /*use_selector=*/1, tie_ref.data());
  df2_selector_walk_w32_vec8_host(
      top16_val.data(), top16_idx.data(), gate.data(), pred_cb.data(), succ_cb.data(),
      /*anchor=*/0, /*M_slots=*/1, rank, /*use_selector=*/1, tie_vec.data());
  assert(tie_ref[1] == 103 && tie_vec[1] == 103);

  // Non-256 rank fallback test (rank = 96).
  constexpr int rank96 = 96;
  std::vector<uint16_t> p96(static_cast<std::size_t>(V) * rank96);
  std::vector<uint16_t> s96(static_cast<std::size_t>(V) * rank96);
  std::vector<float> g96(static_cast<std::size_t>(M_slots) * rank96);
  for (auto& b : p96) b = df2_f32_to_bf16_host_trunc(fdist(rng));
  for (auto& b : s96) b = df2_f32_to_bf16_host_trunc(fdist(rng));
  for (auto& g : g96) g = fdist(rng);
  for (int k = 0; k < 16; ++k) {
    top16_val[k] = 2.0f - 0.05f * static_cast<float>(k);
    top16_idx[k] = (k * 7) % V;
  }
  orig_selector_walk_ref(
      top16_val.data(), top16_idx.data(), g96.data(), p96.data(), s96.data(),
      /*anchor=*/5, M_slots, rank96, /*use_selector=*/1, ref_out.data());
  df2_selector_walk_w32_vec8_host(
      top16_val.data(), top16_idx.data(), g96.data(), p96.data(), s96.data(),
      /*anchor=*/5, M_slots, rank96, /*use_selector=*/1, vec_out.data());
  assert(ref_out == vec_out);

  std::puts("[PASS] test_selector_walk_parity_and_ties");
}

}  // namespace

int main() {
  test_env_parsing();
  test_fused_conv_norm_parity(16, 6656, true);
  test_fused_conv_norm_parity(16, 6656, false);
  test_fused_conv_norm_parity(4, 48, true);
  test_fused_conv_norm_parity(1, 16, true);
  test_q4k_direct_a_indexing();
  test_selector_walk_parity_and_ties();
  std::puts("ALL TRACK 7 TESTS PASSED");
  return 0;
}
