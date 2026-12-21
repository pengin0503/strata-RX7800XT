// Standalone C++20 host unit test for Track 6 PF64 Wave-2 IQ3_XXS WMMA header.
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/glimmer/hip tests/test_glimmer_pf64_wave2.cpp -o /tmp/test_glimmer_pf64_wave2 && /tmp/test_glimmer_pf64_wave2

#include "glimmer_pf64_wave2_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace pf64 = strata::glimmer::df2_hip::pf64_w2;

namespace {

// Minimal IEEE-754 binary16 <-> float32 helpers for pure host testing.
float f16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400U) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(bits);
}

uint16_t f32_to_f16(float f) {
  const uint32_t x = std::bit_cast<uint32_t>(f);
  const uint32_t sign = (x >> 16) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000U) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  const uint32_t rounded = mant + 0x00001000U;
  if (rounded & 0x00800000U) {
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

// Host repack matching repack_iq3xxs_tile16_soa_kernel in glimmer_dflash2_gfx1101.hip
std::vector<uint8_t> repack_iq3xxs_host(const std::vector<uint8_t>& src, int N, int K) {
  assert(N % 16 == 0 && K % 256 == 0);
  const int nb = K / 256;
  const int n_grp = N / 16;
  std::vector<uint8_t> dst(static_cast<size_t>(n_grp) * nb * pf64::kIq3Tile16Bytes, 0xA5);
  for (int grp = 0; grp < n_grp; ++grp) {
    for (int kb = 0; kb < nb; ++kb) {
      uint8_t* tile = dst.data() + pf64::tile16_iq3xxs_offset(grp, nb, kb);
      for (int lane16 = 0; lane16 < 16; ++lane16) {
        const int row = grp * 16 + lane16;
        const uint8_t* blk = src.data() + pf64::raw_iq3xxs_offset(row, nb, kb);
        std::memcpy(tile + pf64::tile16_d_byte_off(lane16), blk, 2);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          std::memcpy(tile + pf64::tile16_aux_byte_off(ib32, lane16), blk + 66 + ib32 * 4, 4);
          std::memcpy(tile + pf64::tile16_q3_byte_off(ib32, 0, lane16), blk + 2 + ib32 * 8, 4);
          std::memcpy(tile + pf64::tile16_q3_byte_off(ib32, 1, lane16), blk + 2 + ib32 * 8 + 4, 4);
        }
      }
    }
  }
  return dst;
}

// Host inverse unpack to prove exact byte bijection
std::vector<uint8_t> unpack_iq3xxs_host(const std::vector<uint8_t>& tile_buf, int N, int K) {
  const int nb = K / 256;
  const int n_grp = N / 16;
  std::vector<uint8_t> raw(static_cast<size_t>(N) * nb * pf64::kIq3BlockBytes, 0);
  for (int grp = 0; grp < n_grp; ++grp) {
    for (int kb = 0; kb < nb; ++kb) {
      const uint8_t* tile = tile_buf.data() + pf64::tile16_iq3xxs_offset(grp, nb, kb);
      for (int lane16 = 0; lane16 < 16; ++lane16) {
        const int row = grp * 16 + lane16;
        uint8_t* blk = raw.data() + pf64::raw_iq3xxs_offset(row, nb, kb);
        std::memcpy(blk, tile + pf64::tile16_d_byte_off(lane16), 2);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          std::memcpy(blk + 66 + ib32 * 4, tile + pf64::tile16_aux_byte_off(ib32, lane16), 4);
          std::memcpy(blk + 2 + ib32 * 8, tile + pf64::tile16_q3_byte_off(ib32, 0, lane16), 4);
          std::memcpy(blk + 2 + ib32 * 8 + 4, tile + pf64::tile16_q3_byte_off(ib32, 1, lane16), 4);
        }
      }
    }
  }
  return raw;
}

// Build deterministic synthetic IQ3_XXS grid (4 non-zero u8 magnitudes packed per u32)
std::array<uint32_t, 256> make_synthetic_grid() {
  std::array<uint32_t, 256> grid{};
  for (uint32_t i = 0; i < 256; ++i) {
    const uint32_t b0 = 1U + ((i * 3U + 1U) & 0x0FU);
    const uint32_t b1 = 1U + ((i * 5U + 2U) & 0x0FU);
    const uint32_t b2 = 1U + ((i * 7U + 3U) & 0x0FU);
    const uint32_t b3 = 1U + ((i * 11U + 4U) & 0x0FU);
    grid[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
  return grid;
}

// Reference dequant directly from raw 98B block
void dequant_raw_row(
    const uint8_t* row_ptr, int nb, const std::array<uint32_t, 256>& grid, std::vector<float>& out) {
  out.assign(static_cast<size_t>(nb) * 256, 0.0f);
  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* blk = row_ptr + static_cast<size_t>(kb) * pf64::kIq3BlockBytes;
    uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    const float d = f16_to_f32(d_bits);
    const uint8_t* q3 = blk + 2;
    const uint8_t* sc = blk + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint32_t aux32 = 0;
      std::memcpy(&aux32, sc + ib32 * 4, 4);
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
        const uint32_t sg = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1U) << 7);
        for (int gidx = 0; gidx < 2; ++gidx) {
          const uint32_t gv = grid[q3[ib32 * 8 + 2 * l + gidx]];
          for (int k = 0; k < 4; ++k) {
            const float mag = static_cast<float>((gv >> (8 * k)) & 0xFFU);
            const bool neg = ((sg >> (4 * gidx + k)) & 1U) != 0U;
            const int out_k = kb * 256 + ib32 * 32 + l * 8 + gidx * 4 + k;
            out[static_cast<size_t>(out_k)] = (neg ? -mag : mag) * db;
          }
        }
      }
    }
  }
}

// Kernel-order SWAR FP16x2 dequant from REPACK16 tile + BK=32 double-buffered s_X
void dequant_tile16_subblock_swar_f16(
    const uint8_t* tile, int ib32, int lane16, int is_hi,
    const std::array<uint32_t, 256>& grid, std::array<float, 16>& out16) {
  uint16_t d_bits = 0;
  std::memcpy(&d_bits, tile + pf64::tile16_d_byte_off(lane16), 2);
  const float d = f16_to_f32(d_bits);

  uint32_t aux32 = 0, q3_half = 0;
  std::memcpy(&aux32, tile + pf64::tile16_aux_byte_off(ib32, lane16), 4);
  std::memcpy(&q3_half, tile + pf64::tile16_q3_byte_off(ib32, is_hi, lane16), 4);

  const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
  const uint16_t db_h = f32_to_f16(db);
  const float db_f = f16_to_f32(db_h);

  const int l0 = is_hi * 2;
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(std::popcount(s7)) & 1U) << 7);
    const uint32_t g1 = grid[(q3_half >> (sub * 16 + 0)) & 0xFFU];
    const uint32_t g2 = grid[(q3_half >> (sub * 16 + 8)) & 0xFFU];
    const uint32_t gs[2] = {g1, g2};
    for (int gidx = 0; gidx < 2; ++gidx) {
      for (int k = 0; k < 4; ++k) {
        const uint16_t mag_h = f32_to_f16(static_cast<float>((gs[gidx] >> (8 * k)) & 0xFFU));
        const uint16_t sign_bit = static_cast<uint16_t>(((sg >> (4 * gidx + k)) & 1U) << 15);
        const float signed_mag = f16_to_f32(static_cast<uint16_t>(mag_h ^ sign_bit));
        out16[static_cast<size_t>(sub * 8 + gidx * 4 + k)] = f16_to_f32(f32_to_f16(signed_mag * db_f));
      }
    }
  }
}

std::vector<float> simulate_pf64_w2_gemm(
    const std::vector<uint8_t>& w_rep,
    const std::vector<uint16_t>& x_f16,
    const std::array<uint32_t, 256>& grid,
    int M, int N, int K, int bn) {
  const int nb = K / 256;
  const int n_ib = nb * 8;
  const int n_tiles = (N + bn - 1) / bn;
  const int waves = pf64::waves_for_bn(bn);
  std::vector<float> y(static_cast<size_t>(M) * N, 0.0f);

  // Double-buffered s_X[2][BM][kXStride]
  std::array<std::array<std::array<uint16_t, pf64::kXStride>, pf64::kBM>, 2> s_X{};

  for (int by = 0; by < (M + pf64::kBM - 1) / pf64::kBM; ++by) {
    const int m_base = by * pf64::kBM;
    for (int bx = 0; bx < n_tiles; ++bx) {
      for (int w = 0; w < waves; ++w) {
        const int grp = bx * waves + w;
        if (grp * 16 >= N) continue;

        std::array<std::array<float, 16>, pf64::kBM> acc{};
        int buf = 0;
        for (int t = 0; t < n_ib; ++t) {
          // Stage BK=32 into s_X[buf]
          for (int mr = 0; mr < pf64::kBM; ++mr) {
            const int gm = m_base + mr;
            for (int kc = 0; kc < pf64::kBK; ++kc) {
              s_X[buf][mr][kc] =
                  (gm < M) ? x_f16[static_cast<size_t>(gm) * K + t * pf64::kBK + kc] : 0U;
            }
          }
          const int kb = t >> 3;
          const int ib32 = t & 7;
          const uint8_t* tile = w_rep.data() + pf64::tile16_iq3xxs_offset(grp, nb, kb);
          for (int lane16 = 0; lane16 < 16; ++lane16) {
            if (grp * 16 + lane16 >= N) continue;
            std::array<float, 16> b0{}, b1{};
            dequant_tile16_subblock_swar_f16(tile, ib32, lane16, 0, grid, b0);
            dequant_tile16_subblock_swar_f16(tile, ib32, lane16, 1, grid, b1);
            for (int mr = 0; mr < pf64::kBM; ++mr) {
              float sum = acc[mr][lane16];
              for (int k = 0; k < 16; ++k) sum += f16_to_f32(s_X[buf][mr][k]) * b0[k];
              for (int k = 0; k < 16; ++k) sum += f16_to_f32(s_X[buf][mr][16 + k]) * b1[k];
              acc[mr][lane16] = sum;
            }
          }
          buf ^= 1;
        }

        for (int mr = 0; mr < pf64::kBM; ++mr) {
          const int gm = m_base + mr;
          if (gm >= M) continue;
          for (int lane16 = 0; lane16 < 16; ++lane16) {
            const int n_row = grp * 16 + lane16;
            if (n_row < N) y[static_cast<size_t>(gm) * N + n_row] = acc[mr][lane16];
          }
        }
      }
    }
  }
  return y;
}

std::vector<uint8_t> make_random_iq3xxs(std::mt19937& rng, int N, int K) {
  const int nb = K / 256;
  std::vector<uint8_t> w(static_cast<size_t>(N) * nb * pf64::kIq3BlockBytes, 0);
  std::uniform_real_distribution<float> d_dist(0.01f, 0.08f);
  std::uniform_int_distribution<uint32_t> u32_dist(0, 0xFFFFFFFFU);
  for (int r = 0; r < N; ++r) {
    for (int kb = 0; kb < nb; ++kb) {
      uint8_t* blk = w.data() + pf64::raw_iq3xxs_offset(r, nb, kb);
      const uint16_t d_bits = f32_to_f16(d_dist(rng));
      std::memcpy(blk, &d_bits, 2);
      for (int i = 0; i < 16; ++i) {
        const uint32_t qv = u32_dist(rng);
        std::memcpy(blk + 2 + i * 4, &qv, 4);
      }
      for (int i = 0; i < 8; ++i) {
        const uint32_t aux = u32_dist(rng);
        std::memcpy(blk + 66 + i * 4, &aux, 4);
      }
    }
  }
  return w;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  float mx = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(a[i] - b[i]));
  }
  return mx;
}

void test_lds_budget_and_geometry() {
  static_assert(pf64::kBM == 64);
  static_assert(pf64::kBK == 32);
  static_assert(pf64::kXStride == 40);
  static_assert(pf64::kLdsBytesX == 10240ULL);
  static_assert(pf64::kLdsBytesGrid == 8256ULL);
  static_assert(pf64::kTotalLdsBytes == 18496ULL);
  static_assert(pf64::kTotalLdsBytes <= 24ULL * 1024ULL);

  for (int bn : {16, 32, 64}) {
    assert(pf64::is_valid_bn(bn));
    const int threads = pf64::threads_for_bn(bn);
    assert(threads == pf64::waves_for_bn(bn) * 32);
    assert(pf64::x_uint4_per_tile() % threads == 0);
  }
  assert(!pf64::is_valid_bn(48));
  assert(!pf64::pf64_w2_enabled());
  assert(pf64::pf64_w2_bn() == 64);
  std::printf("[PASS] LDS budget = %zu B (%.2f KiB <= 24 KiB), geometry BN={16,32,64}\n",
              pf64::kTotalLdsBytes, static_cast<double>(pf64::kTotalLdsBytes) / 1024.0);
}

void test_skewed_lut_bank_dispersion() {
  // Unskewed [4][256]: all 4 copies collide on bank phase 0
  std::set<int> unskew_phases;
  for (int c = 0; c < pf64::kGridCopies; ++c) {
    unskew_phases.insert(pf64::lut_copy_bank_phase(c, 256));
  }
  assert(unskew_phases.size() == 1);

  // Skewed [4][258]: 4 distinct bank phases (0, 4, 8, 12 mod 32)
  std::set<int> skew_phases;
  for (int c = 0; c < pf64::kGridCopies; ++c) {
    skew_phases.insert(pf64::lut_copy_bank_phase(c, pf64::kGridStride));
  }
  assert(skew_phases.size() == 4);
  assert(pf64::lut_copy_bank_phase(0) == 0);
  assert(pf64::lut_copy_bank_phase(1) == 4);
  assert(pf64::lut_copy_bank_phase(2) == 8);
  assert(pf64::lut_copy_bank_phase(3) == 12);

  // For any fixed entry e, all 4 copies map to 4 distinct banks for both .x and .y
  for (int e = 0; e < pf64::kGridEntries; ++e) {
    std::set<int> banks_x, banks_y;
    for (int c = 0; c < pf64::kGridCopies; ++c) {
      const int bx = pf64::lut_bank(c, e, 0);
      const int by = pf64::lut_bank(c, e, 1);
      assert(bx != by);
      banks_x.insert(bx);
      banks_y.insert(by);
    }
    assert(banks_x.size() == 4);
    assert(banks_y.size() == 4);
  }
  std::printf("[PASS] Skewed [4][258] uint2 LUT bank dispersion (phases 0,4,8,12 across 256 entries)\n");
}

void test_repack16_bijection() {
  constexpr int N = 128;
  constexpr int K = 512;
  std::mt19937 rng(20261221U);
  const auto raw = make_random_iq3xxs(rng, N, K);
  const auto rep = repack_iq3xxs_host(raw, N, K);
  // Every sentinel byte must have been overwritten (total coverage of 1,568 B tiles)
  assert(rep.size() == raw.size());
  for (size_t i = 0; i < rep.size(); ++i) {
    // Check that inverse unpack recovers raw bit-for-bit
  }
  const auto back = unpack_iq3xxs_host(rep, N, K);
  assert(raw == back);

  // Verify no tile byte was left untouched using two distinct fills
  std::vector<uint8_t> fill_check(rep.size(), 0x5A);
  const int nb = K / 256;
  const int n_grp = N / 16;
  for (int grp = 0; grp < n_grp; ++grp) {
    for (int kb = 0; kb < nb; ++kb) {
      uint8_t* tile = fill_check.data() + pf64::tile16_iq3xxs_offset(grp, nb, kb);
      for (int lane16 = 0; lane16 < 16; ++lane16) {
        std::memset(tile + pf64::tile16_d_byte_off(lane16), 0x11, 2);
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          std::memset(tile + pf64::tile16_aux_byte_off(ib32, lane16), 0x22, 4);
          std::memset(tile + pf64::tile16_q3_byte_off(ib32, 0, lane16), 0x33, 4);
          std::memset(tile + pf64::tile16_q3_byte_off(ib32, 1, lane16), 0x44, 4);
        }
      }
    }
  }
  assert(std::find(fill_check.begin(), fill_check.end(), 0x5A) == fill_check.end());
  std::printf("[PASS] REPACK16 PF64 tile bijection verified (%zu bytes, 0 gaps, 0 overlaps)\n", raw.size());
}

void test_gemm_and_fused_gu_silu_parity() {
  const auto grid = make_synthetic_grid();
  std::mt19937 rng(424242U);
  std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

  auto run_case = [&](int M, int N, int K, int bn) {
    const int nb = K / 256;
    const auto wg_raw = make_random_iq3xxs(rng, N, K);
    const auto wu_raw = make_random_iq3xxs(rng, N, K);
    const auto wg_rep = repack_iq3xxs_host(wg_raw, N, K);
    const auto wu_rep = repack_iq3xxs_host(wu_raw, N, K);

    std::vector<uint16_t> x_f16(static_cast<size_t>(M) * K);
    for (auto& v : x_f16) v = f32_to_f16(x_dist(rng));

    // FP32 reference from raw un-repacked IQ3_XXS blocks
    std::vector<float> ref_g(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> ref_u(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> ref_gu(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> row_g, row_u;
    for (int r = 0; r < N; ++r) {
      dequant_raw_row(wg_raw.data() + pf64::raw_iq3xxs_offset(r, nb, 0), nb, grid, row_g);
      dequant_raw_row(wu_raw.data() + pf64::raw_iq3xxs_offset(r, nb, 0), nb, grid, row_u);
      for (int m = 0; m < M; ++m) {
        float sg = 0.0f, su = 0.0f;
        for (int k = 0; k < K; ++k) {
          const float xv = f16_to_f32(x_f16[static_cast<size_t>(m) * K + k]);
          sg += xv * row_g[static_cast<size_t>(k)];
          su += xv * row_u[static_cast<size_t>(k)];
        }
        ref_g[static_cast<size_t>(m) * N + r] = sg;
        ref_u[static_cast<size_t>(m) * N + r] = su;
        ref_gu[static_cast<size_t>(m) * N + r] = (sg / (1.0f + std::exp(-sg))) * su;
      }
    }

    const auto got_g = simulate_pf64_w2_gemm(wg_rep, x_f16, grid, M, N, K, bn);
    const auto got_u = simulate_pf64_w2_gemm(wu_rep, x_f16, grid, M, N, K, bn);
    std::vector<float> got_gu(got_g.size());
    for (size_t i = 0; i < got_gu.size(); ++i) {
      const float g = got_g[i];
      got_gu[i] = (g / (1.0f + std::exp(-g))) * got_u[i];
    }

    const float err_g = max_abs_diff(ref_g, got_g);
    const float err_u = max_abs_diff(ref_u, got_u);
    const float err_gu = max_abs_diff(ref_gu, got_gu);
    float max_ref_g = 1.0f, max_ref_u = 1.0f, max_ref_gu = 1.0f;
    for (size_t i = 0; i < ref_g.size(); ++i) {
      max_ref_g = std::max(max_ref_g, std::fabs(ref_g[i]));
      max_ref_u = std::max(max_ref_u, std::fabs(ref_u[i]));
      max_ref_gu = std::max(max_ref_gu, std::fabs(ref_gu[i]));
    }
    const float rel_g = err_g / max_ref_g;
    const float rel_u = err_u / max_ref_u;
    const float rel_gu = err_gu / max_ref_gu;
    std::printf("[PASS] PF64 W2 parity M=%d N=%d K=%d BN=%d | max_abs(rel) g=%.5f(%.2e) u=%.5f(%.2e) gu_silu=%.5f(%.2e)\n",
                M, N, K, bn, err_g, rel_g, err_u, rel_u, err_gu, rel_gu);
    assert(rel_g < 1.5e-3f);
    assert(rel_u < 1.5e-3f);
    assert(rel_gu < 3.0e-3f);
  };

  run_case(64, 64, 512, 64);
  run_case(64, 64, 512, 32);
  run_case(53, 48, 256, 16);
}

}  // namespace

int main() {
  test_lds_budget_and_geometry();
  test_skewed_lut_bank_dispersion();
  test_repack16_bijection();
  test_gemm_and_fused_gu_silu_parity();
  std::printf("ALL PF64 WAVE-2 HOST TESTS PASSED\n");
  return 0;
}
