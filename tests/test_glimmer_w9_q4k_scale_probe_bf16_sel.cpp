// ============================================================================
// Unit Test: Track 6 (Wave 9 / Session 11 Part 23)
// Load-Time Q4_K Uniform-Scale Super-Block Prober +
// Q8_0 -> BF16 Drafter Selector Table Converter
// ============================================================================

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../engine/src/glimmer/glimmer_w9_q4k_scale_probe_bf16_sel_gfx1101.hpp"

using namespace strata::glimmer::w9_q4k_bf16;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name, int line) {
  if (cond) {
    ++g_passed;
  } else {
    ++g_failed;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, name);
  }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

// Test-local helper: exact FP32 -> FP16 (RNE) for constructing Q8_0 test blocks.
uint16_t fp32_to_fp16_bits(float v) {
  const uint32_t f = std::bit_cast<uint32_t>(v);
  const uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = f & 0x007FFFFFu;

  if (((f >> 23) & 0xFFu) == 0xFFu) {
    return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    const uint32_t half = 1u << (shift - 1);
    uint32_t r = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
  }
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x0400u) {
      h_mant = 0;
      ++exp;
      if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | h_mant);
}

void set_env(const char* val) {
  if (val == nullptr) {
    ::unsetenv(kEnvScaleProbeBf16);
  } else {
    ::setenv(kEnvScaleProbeBf16, val, 1);
  }
}

void test_pack_unpack_roundtrip() {
  for (uint8_t base = 0; base < 64; ++base) {
    std::array<uint8_t, kQ4KSubBlocks> sc{};
    std::array<uint8_t, kQ4KSubBlocks> mn{};
    for (std::size_t j = 0; j < kQ4KSubBlocks; ++j) {
      sc[j] = static_cast<uint8_t>((base + j * 7) & 0x3Fu);
      mn[j] = static_cast<uint8_t>((base + j * 13 + 3) & 0x3Fu);
    }
    uint8_t packed[kQ4KScalesBytes]{};
    pack_q4k_scales_mins_6bit(sc, mn, packed);
    for (std::size_t j = 0; j < kQ4KSubBlocks; ++j) {
      uint8_t got_s = 0, got_m = 0;
      unpack_q4k_scale_min_6bit(j, packed, got_s, got_m);
      CHECK(got_s == sc[j]);
      CHECK(got_m == mn[j]);
    }
  }
}

void test_meta_uniform_q4k_fast_route() {
  set_env(nullptr);
  CHECK(env_w9_scale_probe_bf16_enabled());

  std::vector<BlockQ4K> blocks(64);
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const uint8_t s_val = static_cast<uint8_t>((b * 5 + 1) & 0x3Fu);
    const uint8_t m_val = static_cast<uint8_t>((b * 3 + 2) & 0x3Fu);
    std::array<uint8_t, kQ4KSubBlocks> sc{};
    std::array<uint8_t, kQ4KSubBlocks> mn{};
    sc.fill(s_val);
    mn.fill(m_val);
    blocks[b].d = fp32_to_fp16_bits(0.125f);
    blocks[b].dmin = fp32_to_fp16_bits(0.03125f);
    pack_q4k_scales_mins_6bit(sc, mn, blocks[b].scales);
  }

  const auto report =
      probe_q4k_uniform_superblocks_w9_report(blocks.data(), blocks.size());
  CHECK(report.route == Q4KDispatchRoute::kFastUniformInt8Wmma);
  CHECK(report.blocks_scanned == blocks.size());
  CHECK(!report.has_mixed_block);
  CHECK(report.env_enabled);
  CHECK(probe_q4k_uniform_superblocks_w9(blocks.data(), blocks.size()) ==
        Q4KDispatchRoute::kFastUniformInt8Wmma);
}

void test_single_block_mixed_scale_and_min() {
  set_env("1");

  // Single mixed scale at every sub-block index 1..7 in the last block.
  for (std::size_t bad_j = 1; bad_j < kQ4KSubBlocks; ++bad_j) {
    std::vector<BlockQ4K> blocks(16);
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      std::array<uint8_t, kQ4KSubBlocks> sc{};
      std::array<uint8_t, kQ4KSubBlocks> mn{};
      sc.fill(27);
      mn.fill(41);
      if (b == 15) {
        sc[bad_j] = static_cast<uint8_t>(27 ^ (bad_j >= 4 ? 0x10u : 0x01u));
      }
      pack_q4k_scales_mins_6bit(sc, mn, blocks[b].scales);
    }
    const auto report =
        probe_q4k_uniform_superblocks_w9_report(blocks.data(), blocks.size());
    CHECK(report.route == Q4KDispatchRoute::kMixedScaleF16Wmma);
    CHECK(report.has_mixed_block);
    CHECK(report.first_mixed_block == 15);
    CHECK(report.blocks_scanned == 16);
  }

  // Single mixed min at every sub-block index 1..7 in block 3.
  for (std::size_t bad_j = 1; bad_j < kQ4KSubBlocks; ++bad_j) {
    std::vector<BlockQ4K> blocks(8);
    for (std::size_t b = 0; b < blocks.size(); ++b) {
      std::array<uint8_t, kQ4KSubBlocks> sc{};
      std::array<uint8_t, kQ4KSubBlocks> mn{};
      sc.fill(19);
      mn.fill(52);
      if (b == 3) {
        mn[bad_j] = static_cast<uint8_t>(52 ^ (bad_j >= 4 ? 0x20u : 0x02u));
      }
      pack_q4k_scales_mins_6bit(sc, mn, blocks[b].scales);
    }
    const auto report =
        probe_q4k_uniform_superblocks_w9_report(blocks.data(), blocks.size());
    CHECK(report.route == Q4KDispatchRoute::kMixedScaleF16Wmma);
    CHECK(report.has_mixed_block);
    CHECK(report.first_mixed_block == 3);
    CHECK(report.blocks_scanned == 4);
  }

  // Null / empty safety
  CHECK(probe_q4k_uniform_superblocks_w9(nullptr, 4) ==
        Q4KDispatchRoute::kMixedScaleF16Wmma);
  std::vector<BlockQ4K> one(1);
  CHECK(probe_q4k_uniform_superblocks_w9(one.data(), 0) ==
        Q4KDispatchRoute::kMixedScaleF16Wmma);
}

void test_bf16_rne_corner_cases() {
  // Exact halfway ties-to-even
  CHECK(fp32_to_bf16_rne(std::bit_cast<float>(0x3F808000u)) == 0x3F80u);
  CHECK(fp32_to_bf16_rne(std::bit_cast<float>(0x3F818000u)) == 0x3F82u);
  CHECK(fp32_to_bf16_rne(std::bit_cast<float>(0x3F808001u)) == 0x3F81u);

  // Zero, negative zero, infinities, NaN, overflow
  CHECK(fp32_to_bf16_rne(0.0f) == 0x0000u);
  CHECK(fp32_to_bf16_rne(-0.0f) == 0x8000u);
  CHECK(fp32_to_bf16_rne(std::numeric_limits<float>::infinity()) == 0x7F80u);
  CHECK(fp32_to_bf16_rne(-std::numeric_limits<float>::infinity()) == 0xFF80u);
  const uint16_t nan_b16 =
      fp32_to_bf16_rne(std::numeric_limits<float>::quiet_NaN());
  CHECK((nan_b16 & 0x7F80u) == 0x7F80u && (nan_b16 & 0x007Fu) != 0u);
  CHECK(fp32_to_bf16_rne(std::bit_cast<float>(0x7F7FFFFFu)) == 0x7F80u);

  // FP16 subnormal & special values
  CHECK(fp16_bits_to_fp32(0x0000u) == 0.0f);
  CHECK(std::signbit(fp16_bits_to_fp32(0x8000u)));
  CHECK(std::isinf(fp16_bits_to_fp32(0x7C00u)));
  CHECK(std::isnan(fp16_bits_to_fp32(0x7E00u)));
  const float min_sub = fp16_bits_to_fp32(0x0001u);
  CHECK(std::fabs(min_sub - 5.960464477539063e-8f) < 1e-12f);
}

double test_q8_0_to_bf16_accuracy() {
  set_env("1");
  const float scales[] = {
      0.00025f, 0.001f, -0.0037f, 0.015625f, 0.03125f,
      -0.075f,  0.125f, 0.333f,   1.25f,     -3.5f,
      12.75f,   0.00001f,
  };
  constexpr std::size_t kNumBlocks = sizeof(scales) / sizeof(scales[0]);
  std::vector<BlockQ8_0> src(kNumBlocks);
  for (std::size_t b = 0; b < kNumBlocks; ++b) {
    src[b].d = fp32_to_fp16_bits(scales[b]);
    for (std::size_t i = 0; i < kQ8_0BlockElems; ++i) {
      // Sweep full signed int8 range [-127, 127]
      const int v = static_cast<int>(((b * 37 + i * 19) % 255)) - 127;
      src[b].qs[i] = static_cast<int8_t>(v);
    }
  }

  const std::vector<uint16_t> bf16 =
      convert_q8_0_selector_to_bf16_w9(src.data(), src.size());
  CHECK(bf16.size() == kNumBlocks * kQ8_0BlockElems);

  double max_rel_err = 0.0;
  for (std::size_t b = 0; b < kNumBlocks; ++b) {
    const float d = fp16_bits_to_fp32(src[b].d);
    for (std::size_t i = 0; i < kQ8_0BlockElems; ++i) {
      const float ref = d * static_cast<float>(src[b].qs[i]);
      const float got = bf16_bits_to_fp32(bf16[b * kQ8_0BlockElems + i]);
      if (ref == 0.0f) {
        CHECK(got == 0.0f);
      } else {
        const double rel_err =
            std::fabs(static_cast<double>(got) - static_cast<double>(ref)) /
            std::fabs(static_cast<double>(ref));
        if (rel_err > max_rel_err) {
          max_rel_err = rel_err;
        }
      }
    }
  }
  CHECK(max_rel_err <= 4e-3);

  // Insufficient output buffer capacity guard
  uint16_t tiny[4]{};
  CHECK(convert_q8_0_selector_to_bf16_w9(src.data(), src.size(), tiny, 4) == 0);
  return max_rel_err;
}

void test_kill_switch() {
  set_env("0");
  CHECK(!env_w9_scale_probe_bf16_enabled());

  // Even a strictly uniform Q4_K tensor must fall back to kMixedScaleF16Wmma.
  BlockQ4K uniform{};
  std::array<uint8_t, kQ4KSubBlocks> sc{};
  std::array<uint8_t, kQ4KSubBlocks> mn{};
  sc.fill(10);
  mn.fill(5);
  pack_q4k_scales_mins_6bit(sc, mn, uniform.scales);

  const auto report = probe_q4k_uniform_superblocks_w9_report(&uniform, 1);
  CHECK(report.route == Q4KDispatchRoute::kMixedScaleF16Wmma);
  CHECK(!report.env_enabled);
  CHECK(report.blocks_scanned == 0);

  // Q8_0 -> BF16 converter must no-op when disabled.
  BlockQ8_0 q8{};
  q8.d = fp32_to_fp16_bits(0.5f);
  q8.qs[0] = 4;
  std::vector<uint16_t> dst(kQ8_0BlockElems, 0xABCDu);
  CHECK(convert_q8_0_selector_to_bf16_w9(&q8, 1, dst.data(), dst.size()) == 0);
  CHECK(dst[0] == 0xABCDu);
  CHECK(convert_q8_0_selector_to_bf16_w9(&q8, 1).empty());

  // Restore default
  set_env(nullptr);
}

}  // namespace

int main() {
  test_pack_unpack_roundtrip();
  test_meta_uniform_q4k_fast_route();
  test_single_block_mixed_scale_and_min();
  test_bf16_rne_corner_cases();
  const double max_rel_err = test_q8_0_to_bf16_accuracy();
  test_kill_switch();

  std::printf(
      "test_glimmer_w9_q4k_scale_probe_bf16_sel: passed=%d failed=%d "
      "max_rel_err=%.6e\n",
      g_passed, g_failed, max_rel_err);
  return g_failed == 0 ? 0 : 1;
}
