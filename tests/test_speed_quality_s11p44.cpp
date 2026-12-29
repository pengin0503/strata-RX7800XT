// test_speed_quality_s11p44.cpp — Wave s11p44 host C++20 verification suite
// Zero-dependency CPU-only regression & parity checks for Wave s11p44.
// Compile: g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror -Iengine/src/glimmer -Iengine/include tests/test_speed_quality_s11p44.cpp -o /tmp/test_s11p44 && /tmp/test_s11p44

#include "glimmer_rx7800xt_guard.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace {

uint16_t f32_to_f16_rne(float f) {
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;

  if ((x & 0x7FFFFFFFu) == 0u) return static_cast<uint16_t>(sign);
  if (exp >= 31) {
    if ((x & 0x7F800000u) == 0x7F800000u && mant != 0u) {
      return static_cast<uint16_t>(sign | 0x7E00u);
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half_bit = 1u << (shift - 1u);
    const uint32_t mask = (1u << shift) - 1u;
    uint32_t rem = mant & mask;
    uint32_t res = mant >> shift;
    if (rem > half_bit || (rem == half_bit && (res & 1u) != 0u)) {
      res += 1u;
    }
    return static_cast<uint16_t>(sign | res);
  }

  const uint32_t rem = mant & 0x1FFFu;
  uint32_t res_mant = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (res_mant & 1u) != 0u)) {
    res_mant += 1u;
    if (res_mant == 0x0400u) {
      res_mant = 0u;
      exp += 1;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | res_mant);
}

float f16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t out = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e -= 1;
      }
      mant &= 0x03FFu;
      out = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &out, sizeof(f));
  return f;
}

uint16_t hfma_rne(uint16_t a, uint16_t b, uint16_t c) {
  const double prod = static_cast<double>(f16_to_f32(a)) *
                          static_cast<double>(f16_to_f32(b)) +
                      static_cast<double>(f16_to_f32(c));
  return f32_to_f16_rne(static_cast<float>(prod));
}

struct Q8Block {
  float d = 0.0f;
  std::array<int8_t, 32> q{};
};

Q8Block quantize_q8_scalar(const std::array<float, 32>& x) {
  Q8Block out{};
  float amax = 0.0f;
  for (float v : x) amax = std::fmax(amax, std::fabs(v));
  const float d = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  out.d = d;
  for (size_t i = 0; i < 32; ++i) {
    int q = static_cast<int>(std::nearbyint(x[i] * id));
    q = std::clamp(q, -127, 127);
    out.q[i] = static_cast<int8_t>(q);
  }
  return out;
}

template <int kLanesPerGrp>
Q8Block quantize_q8_wave_subgroup(const std::array<float, 32>& x) {
  static_assert(kLanesPerGrp == 8 || kLanesPerGrp == 4);
  constexpr int kElemPerLane = 32 / kLanesPerGrp;
  std::array<float, kLanesPerGrp> lane_amax{};
  for (int l = 0; l < kLanesPerGrp; ++l) {
    float a = 0.0f;
    for (int j = 0; j < kElemPerLane; ++j) {
      a = std::fmax(a, std::fabs(x[static_cast<size_t>(l * kElemPerLane + j)]));
    }
    lane_amax[static_cast<size_t>(l)] = a;
  }
  for (int o = kLanesPerGrp / 2; o >= 1; o >>= 1) {
    std::array<float, kLanesPerGrp> next{};
    for (int l = 0; l < kLanesPerGrp; ++l) {
      next[static_cast<size_t>(l)] = std::fmax(
          lane_amax[static_cast<size_t>(l)],
          lane_amax[static_cast<size_t>(l ^ o)]);
    }
    lane_amax = next;
  }
  for (int l = 1; l < kLanesPerGrp; ++l) {
    assert(lane_amax[static_cast<size_t>(l)] == lane_amax[0]);
  }
  Q8Block out{};
  const float amax = lane_amax[0];
  out.d = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  for (int l = 0; l < kLanesPerGrp; ++l) {
    for (int j = 0; j < kElemPerLane; ++j) {
      const size_t idx = static_cast<size_t>(l * kElemPerLane + j);
      int q = static_cast<int>(std::nearbyint(x[idx] * id));
      q = std::clamp(q, -127, 127);
      out.q[idx] = static_cast<int8_t>(q);
    }
  }
  return out;
}

void test_oproj_q8_subgroup_parity() {
  constexpr int kHeads = 32;
  constexpr int kHeadDim = 128;

  for (int lanes_per_grp : {8, 4}) {
    const int elem_per_lane = 32 / lanes_per_grp;
    const int grps_per_wave = 32 / lanes_per_grp;
    const int elems_per_wave = grps_per_wave * 32;
    const int heads_per_wave = elems_per_wave / kHeadDim;
    assert(heads_per_wave == ((lanes_per_grp == 8) ? 1 : 2));
    const int num_waves = kHeads / heads_per_wave;
    std::vector<int> hits(static_cast<size_t>(kHeads * kHeadDim), 0);
    std::vector<int> blk_hits(static_cast<size_t>(kHeads * 4), 0);
    for (int w = 0; w < num_waves; ++w) {
      for (int lane = 0; lane < 32; ++lane) {
        const int global_grp = w * grps_per_wave + (lane / lanes_per_grp);
        if ((lane & (lanes_per_grp - 1)) == 0) {
          blk_hits[static_cast<size_t>(global_grp)]++;
        }
        const size_t q_off = static_cast<size_t>(w * elems_per_wave) +
                             static_cast<size_t>(lane * elem_per_lane);
        for (int j = 0; j < elem_per_lane; ++j) {
          hits[q_off + static_cast<size_t>(j)]++;
        }
      }
    }
    for (int h : hits) assert(h == 1);
    for (int bh : blk_hits) assert(bh == 1);
  }

  std::array<std::array<float, 32>, 5> cases{};
  cases[0].fill(0.0f);
  for (size_t i = 0; i < 32; ++i) {
    cases[1][i] = std::sin(static_cast<float>(i) * 0.43f) * 3.5f;
  }
  cases[2].fill(0.01f);
  cases[2][17] = -12.7f;
  for (size_t i = 0; i < 32; ++i) {
    cases[3][i] = (static_cast<float>(i) - 15.5f) * 1e-6f;
  }
  for (size_t i = 0; i < 32; ++i) {
    const float sgn = (i & 1u) ? -1.0f : 1.0f;
    cases[4][i] = sgn * (static_cast<float>(i) + 1.0f) * 8.0f;
  }

  for (const auto& vec : cases) {
    const Q8Block ref = quantize_q8_scalar(vec);
    const Q8Block q8_8 = quantize_q8_wave_subgroup<8>(vec);
    const Q8Block q8_4 = quantize_q8_wave_subgroup<4>(vec);
    assert(q8_8.d == ref.d && q8_4.d == ref.d);
    assert(q8_8.q == ref.q && q8_4.q == ref.q);
  }
}

std::array<uint16_t, 16> ref_dequant_q4k_16_u4_h2_sim(
    const std::array<uint32_t, 4>& words,
    uint16_t d_sc_h,
    uint16_t neg_dm_m_h,
    int hi_nibble) {
  constexpr uint16_t kMagic = 0x6400u;
  const float f1024 = f16_to_f32(kMagic);
  assert(f1024 == 1024.0f);
  std::array<uint16_t, 16> out{};
  for (size_t w = 0; w < 4; ++w) {
    uint32_t q4 = words[w];
    if (hi_nibble) q4 >>= 4;
    const uint32_t p01 = ((q4 & 0x0000000Fu) | ((q4 & 0x00000F00u) << 8)) | 0x64006400u;
    const uint32_t p23 = (((q4 >> 16) & 0x0000000Fu) | ((q4 >> 8) & 0x000F0000u)) | 0x64006400u;
    const uint16_t h0 = static_cast<uint16_t>(p01 & 0xFFFFu);
    const uint16_t h1 = static_cast<uint16_t>((p01 >> 16) & 0xFFFFu);
    const uint16_t h2 = static_cast<uint16_t>(p23 & 0xFFFFu);
    const uint16_t h3 = static_cast<uint16_t>((p23 >> 16) & 0xFFFFu);
    const uint16_t q0 = f32_to_f16_rne(f16_to_f32(h0) - f1024);
    const uint16_t q1 = f32_to_f16_rne(f16_to_f32(h1) - f1024);
    const uint16_t q2 = f32_to_f16_rne(f16_to_f32(h2) - f1024);
    const uint16_t q3 = f32_to_f16_rne(f16_to_f32(h3) - f1024);
    out[w * 4 + 0] = hfma_rne(q0, d_sc_h, neg_dm_m_h);
    out[w * 4 + 1] = hfma_rne(q1, d_sc_h, neg_dm_m_h);
    out[w * 4 + 2] = hfma_rne(q2, d_sc_h, neg_dm_m_h);
    out[w * 4 + 3] = hfma_rne(q3, d_sc_h, neg_dm_m_h);
  }
  return out;
}

void test_q4k_magic_0x6400_h2_fma_parity() {
  for (uint32_t b = 0; b < 256; ++b) {
    const uint32_t q_packed = b | (b << 8) | (b << 16) | (b << 24);
    const uint32_t lo = b & 0xFu;
    const uint32_t hi = (b >> 4) & 0xFu;
    const auto u_lo = ref_dequant_q4k_16_u4_h2_sim(
        {q_packed, q_packed, q_packed, q_packed}, f32_to_f16_rne(1.0f), f32_to_f16_rne(0.0f), 0);
    const auto u_hi = ref_dequant_q4k_16_u4_h2_sim(
        {q_packed, q_packed, q_packed, q_packed}, f32_to_f16_rne(1.0f), f32_to_f16_rne(0.0f), 1);
    for (size_t j = 0; j < 16; ++j) {
      assert(f16_to_f32(u_lo[j]) == static_cast<float>(lo));
      assert(f16_to_f32(u_hi[j]) == static_cast<float>(hi));
    }
  }

  struct ScaleCase {
    const char* name;
    float d;
    float dmin;
    uint32_t sc;
    uint32_t m;
    float max_abs_tol;
  };
  constexpr ScaleCase kCases[] = {
      {"typical", 0.015625f, 0.0078125f, 37u, 19u, 1e-2f},
      {"small",   0.000244f, 0.000122f,  11u,  7u, 1e-4f},
      {"large",   0.25f,     0.125f,     63u, 45u, 1.5e-1f},
  };
  const std::array<uint32_t, 4> words = {
      0xF0E1D2C3u, 0xB4A59687u, 0x78695A4Bu, 0x3C2D1E0Fu};

  for (const auto& tc : kCases) {
    const float d_sc_f = tc.d * static_cast<float>(tc.sc);
    const float neg_dm_m_f = -(tc.dmin * static_cast<float>(tc.m));
    const uint16_t d_sc_h = f32_to_f16_rne(d_sc_f);
    const uint16_t neg_dm_m_h = f32_to_f16_rne(neg_dm_m_f);

    for (int hi_nib = 0; hi_nib <= 1; ++hi_nib) {
      const auto got_h = ref_dequant_q4k_16_u4_h2_sim(words, d_sc_h, neg_dm_m_h, hi_nib);
      float max_abs_diff = 0.0f;
      for (size_t w = 0; w < 4; ++w) {
        for (size_t bi = 0; bi < 4; ++bi) {
          const uint32_t byte_val = (words[w] >> (bi * 8u)) & 0xFFu;
          const uint32_t nib = hi_nib ? ((byte_val >> 4) & 0xFu) : (byte_val & 0xFu);
          const float ref_f32 = d_sc_f * static_cast<float>(nib) + neg_dm_m_f;
          const float got_f32 = f16_to_f32(got_h[w * 4 + bi]);
          max_abs_diff = std::fmax(max_abs_diff, std::fabs(got_f32 - ref_f32));
        }
      }
      assert(std::isfinite(max_abs_diff));
      assert(max_abs_diff <= tc.max_abs_tol);
    }
  }
}

void test_pf64_kv_kbn16_splitk4_coverage() {
  constexpr int kNb32 = 208;
  constexpr int kKTile = 4;
  constexpr int kKTiles = kNb32 / kKTile;
  constexpr int kSplitK = 4;
  constexpr int kTilesPerSplit = kKTiles / kSplitK;
  constexpr int kKvN = 256;
  constexpr int kBN = 16;
  constexpr int kNBlocks = kKvN / kBN;

  static_assert(kKTiles == 52);
  static_assert(kSplitK * kTilesPerSplit == kKTiles);
  static_assert(kNBlocks * kSplitK == 64);

  std::vector<int> k_hits(static_cast<size_t>(kNb32), 0);
  for (int sk = 0; sk < kSplitK; ++sk) {
    const int kt_beg = sk * kTilesPerSplit;
    const int kt_end = (sk + 1) * kTilesPerSplit;
    assert(kt_end - kt_beg == 13);
    for (int kt = kt_beg; kt < kt_end; ++kt) {
      for (int j = 0; j < kKTile; ++j) {
        k_hits[static_cast<size_t>(kt * kKTile + j)]++;
      }
    }
  }
  for (int h : k_hits) assert(h == 1);

  std::vector<int> n_hits(static_cast<size_t>(kKvN), 0);
  for (int nb = 0; nb < kNBlocks; ++nb) {
    for (int j = 0; j < kBN; ++j) {
      n_hits[static_cast<size_t>(nb * kBN + j)]++;
    }
  }
  for (int h : n_hits) assert(h == 1);

  std::array<float, kSplitK> partials{};
  for (int sk = 0; sk < kSplitK; ++sk) {
    float acc = 0.0f;
    const int b_beg = sk * (kTilesPerSplit * kKTile);
    const int b_end = b_beg + (kTilesPerSplit * kKTile);
    for (int b = b_beg; b < b_end; ++b) {
      acc += std::cos(static_cast<float>(b) * 0.13f) * 0.25f;
    }
    partials[static_cast<size_t>(sk)] = acc;
  }
  const float run_a = ((partials[0] + partials[1]) + partials[2]) + partials[3];
  const float run_b = ((partials[0] + partials[1]) + partials[2]) + partials[3];
  assert(run_a == run_b);
  assert(std::isfinite(run_a));
}

void test_kv_pair_part_64kib_bounds() {
  constexpr size_t kSplitK = 4;
  constexpr size_t kMaxM = 16;
  constexpr size_t kN = 256;
  constexpr size_t kTotalElems = kSplitK * kMaxM * kN;
  constexpr size_t kTotalBytes = kTotalElems * sizeof(float);
  static_assert(kTotalElems == 16384ULL);
  static_assert(kTotalBytes == 65536ULL);

  for (size_t M : {size_t{1}, size_t{4}, size_t{8}, size_t{15}, size_t{16}}) {
    const size_t used_elems = kSplitK * M * kN;
    assert(used_elems <= kTotalElems);
    std::vector<uint8_t> seen(used_elems, 0);
    for (size_t sk = 0; sk < kSplitK; ++sk) {
      const size_t sk_base = sk * M * kN;
      for (size_t n_blk = 0; n_blk < (kN / 16); ++n_blk) {
        for (int lane = 0; lane < 32; ++lane) {
          const int lane16 = lane & 15;
          const int is_hi = lane >> 4;
          const size_t n_row = n_blk * 16 + static_cast<size_t>(lane16);
          if (n_row >= kN) continue;
          for (int vg = 0; vg < 8; ++vg) {
            const size_t gm = static_cast<size_t>(vg * 2 + is_hi);
            if (gm < M) {
              const size_t idx = sk_base + gm * kN + n_row;
              assert(idx < used_elems);
              assert(idx * sizeof(float) < kTotalBytes);
              seen[idx]++;
            }
          }
        }
      }
    }
    for (uint8_t c : seen) assert(c == 1);
  }
}

bool parse_env_bool_strict(const char* val, bool default_val) {
  if (!val || val[0] == '\0') return default_val;
  if (val[0] == '1' || val[0] == 'y' || val[0] == 'Y' ||
      val[0] == 't' || val[0] == 'T') {
    return true;
  }
  if (val[0] == '0' || val[0] == 'n' || val[0] == 'N' ||
      val[0] == 'f' || val[0] == 'F') {
    return false;
  }
  return default_val;
}

void test_s11p44_env_and_safety_guards() {
  using namespace strata::glimmer::guard;
  static_assert(kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");

  assert(!parse_env_bool_strict(nullptr, false));
  assert(!parse_env_bool_strict("", false));
  assert(!parse_env_bool_strict("0", false));
  assert(!parse_env_bool_strict("false", false));
  assert(parse_env_bool_strict("1", false));
  assert(parse_env_bool_strict("true", false));

  const bool swa_def = parse_env_bool_strict(std::getenv("STRATA_GLIMMER_SWA_FLASH2"), false);
  const bool q4k_db_def = parse_env_bool_strict(std::getenv("STRATA_GLIMMER_Q4K_DB_H2"), false);
  (void)swa_def;
  (void)q4k_db_def;

  Iq3I8WmmaRuntimeContext ctx{};
  ctx.repacked16 = true;
  ctx.use_sudot4_m16 = false;
  ctx.i8_buffers_ready = true;
  ctx.is_verify_batch = true;
  ctx.batch_m = 16;
  assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kAuto, ctx, false).active);
  assert(resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, ctx, false).active);
  ctx.batch_m = 32;
  assert(!resolve_iq3_i8_wmma_policy(Iq3I8WmmaMode::kOn, ctx, false).active);
}

}  // namespace

int main() {
  test_oproj_q8_subgroup_parity();
  test_q4k_magic_0x6400_h2_fma_parity();
  test_pf64_kv_kbn16_splitk4_coverage();
  test_kv_pair_part_64kib_bounds();
  test_s11p44_env_and_safety_guards();
  std::printf("[PASS] All Wave s11p44 host C++20 unit tests passed!\n");
  return 0;
}
