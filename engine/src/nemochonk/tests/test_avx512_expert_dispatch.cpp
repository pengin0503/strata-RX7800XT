#include "../cpu/nemochonk_avx512_expert_dispatch.hpp"

#if __has_include("strata/kernels/ngq2_ple_avx512.hpp")
#include "strata/kernels/ngq2_ple_avx512.hpp"
#define NEMOCHONK_TEST_HAS_NGQ2_PLE 1
#else
#define NEMOCHONK_TEST_HAS_NGQ2_PLE 0
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk;
using namespace strata::nemochonk::cpu;

int g_failures = 0;

void check_true(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    ++g_failures;
  }
}

void check_near(float actual, float expected, float tol, const char* msg, int line) {
  const bool ok = std::isfinite(actual) && std::isfinite(expected) &&
                  std::fabs(actual - expected) <= tol;
  if (!ok) {
    std::fprintf(stderr, "[FAIL] line %d: %s (actual=%.9g expected=%.9g tol=%.3g)\n",
                 line, msg, static_cast<double>(actual), static_cast<double>(expected),
                 static_cast<double>(tol));
    ++g_failures;
  }
}

#define EXPECT_TRUE(cond) check_true((cond), #cond, __LINE__)
#define EXPECT_NEAR(a, e, tol) check_near((a), (e), (tol), #a " ~= " #e, __LINE__)

// ============================================================================
// Custom Runtime Codec for Pluggability Test: Ternary_1_58b_Custom
// 4 ternary weights per byte (2 bits each: 0->0, 1->+1, 2->-1, 3->0), block_size=32 (8 bytes/block)
// ============================================================================
float dot_row_ternary_custom(const uint8_t* weights, const float* act, uint32_t k) {
  if (!weights || !act || k == 0U) return 0.0f;
  double acc = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const uint8_t byte = weights[i >> 2U];
    const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3U) * 2U)) & 0x03U);
    const float a = sanitize_finite_f32(act[i]);
    if (code == 1U) acc += static_cast<double>(a);
    else if (code == 2U) acc -= static_cast<double>(a);
  }
  const float out = static_cast<float>(acc);
  return std::isfinite(out) ? out : 0.0f;
}

void test_lut_e8m0_fp16() {
  // Exact 16-entry FP4 E2M1 LUT check
  const float expected_lut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  for (uint32_t i = 0; i < 16U; ++i) {
    EXPECT_TRUE(std::bit_cast<uint32_t>(kFp4E2M1Lut[i]) == std::bit_cast<uint32_t>(expected_lut[i]));
    EXPECT_NEAR(static_cast<float>(kFp4E2M1Lut2xInt8[i]) * 0.5f, expected_lut[i], 0.0f);
    EXPECT_NEAR(static_cast<float>(kInt4SignedLutInt8[i]), kInt4SignedLut[i], 0.0f);
  }

  // Exact E8M0 power-of-two scales
  EXPECT_TRUE(std::bit_cast<uint32_t>(e8m0_to_fp32(0U)) == 0x00400000U); // 2^-127 subnormal
  EXPECT_TRUE(std::bit_cast<uint32_t>(e8m0_to_fp32(1U)) == 0x00800000U); // 2^-126 min normal
  EXPECT_TRUE(e8m0_to_fp32(127U) == 1.0f);
  EXPECT_TRUE(e8m0_to_fp32(128U) == 2.0f);
  EXPECT_TRUE(e8m0_to_fp32(126U) == 0.5f);
  EXPECT_TRUE(e8m0_to_fp32(255U) == 0.0f); // OCP MX NaN guarded to 0.0f
  EXPECT_TRUE(fp32_to_e8m0(1.0f) == 127U);
  EXPECT_TRUE(fp32_to_e8m0(0.25f) == 125U);
  EXPECT_TRUE(fp32_to_e8m0(8.0f) == 130U);

  // Exact FP16 conversion including subnormals and NaN/Inf guards
  EXPECT_TRUE(fp16_to_fp32(0x0000U) == 0.0f);
  EXPECT_TRUE(std::bit_cast<uint32_t>(fp16_to_fp32(0x8000U)) == 0x80000000U); // -0.0f
  EXPECT_TRUE(fp16_to_fp32(0x3C00U) == 1.0f);
  EXPECT_TRUE(fp16_to_fp32(0xBC00U) == -1.0f);
  EXPECT_TRUE(fp16_to_fp32(0x3800U) == 0.5f);
  EXPECT_NEAR(fp16_to_fp32(0x0001U), std::ldexp(1.0f, -24), 1e-12f); // smallest FP16 subnormal
  EXPECT_NEAR(fp16_to_fp32(0x03FFU), std::ldexp(1023.0f, -24), 1e-12f);
  EXPECT_TRUE(fp16_to_fp32(0x7C00U) == 0.0f); // +Inf guarded
  EXPECT_TRUE(fp16_to_fp32(0xFC00U) == 0.0f); // -Inf guarded
  EXPECT_TRUE(fp16_to_fp32(0x7E00U) == 0.0f); // NaN guarded

  // FP32 -> FP16 -> FP32 roundtrip
  const float samples[] = {0.0f, 1.0f, -2.5f, 0.125f, 65504.0f, std::ldexp(1.0f, -24)};
  for (float s : samples) {
    EXPECT_NEAR(fp16_to_fp32(fp32_to_fp16(s)), s, 1e-6f * std::max(1.0f, std::fabs(s)));
  }
}

void test_mxfp4_correctness_and_parity() {
  std::mt19937 rng(42);
  std::uniform_int_distribution<int> code_dist(0, 15);
  std::uniform_int_distribution<int> exp_dist(120, 134);
  std::uniform_real_distribution<float> act_dist(-3.0f, 3.0f);

  const uint32_t lengths[] = {1, 17, 31, 32, 33, 64, 77, 96, 128, 129, 160, 255, 768, 4096};
  for (uint32_t k : lengths) {
    const uint32_t num_blocks = (k + kMxfp4BlockSize - 1U) / kMxfp4BlockSize;
    std::vector<uint8_t> weights(static_cast<size_t>(num_blocks) * kMxfp4BytesPerBlock, 0);
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) act[i] = act_dist(rng);

    double analytic = 0.0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
      uint8_t codes[32]{};
      const uint8_t e8m0 = static_cast<uint8_t>(exp_dist(rng));
      const float scale = e8m0_to_fp32(e8m0);
      for (uint32_t j = 0; j < 32U; ++j) {
        codes[j] = static_cast<uint8_t>(code_dist(rng));
        const uint32_t idx = b * 32U + j;
        if (idx < k) {
          analytic += static_cast<double>(kFp4E2M1Lut[codes[j]] * scale) * static_cast<double>(act[idx]);
        }
      }
      pack_mxfp4_block(codes, e8m0, weights.data() + static_cast<size_t>(b) * kMxfp4BytesPerBlock);
    }

    const float ref = dot_row_mxfp4_scalar(weights.data(), act.data(), k);
    const float active = dot_row_mxfp4(weights.data(), act.data(), k);
    const float tol = 1e-4f * std::max(1.0f, std::fabs(static_cast<float>(analytic)));
    EXPECT_NEAR(ref, static_cast<float>(analytic), tol);
    EXPECT_NEAR(active, ref, 1e-5f * std::max(1.0f, std::fabs(ref)));

#if defined(__AVX2__)
    EXPECT_NEAR(dot_row_mxfp4_avx2(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
#if defined(__AVX512F__)
    EXPECT_NEAR(dot_row_mxfp4_avx512(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
  }
}

void test_int4_nibble_lut_parity() {
  std::mt19937 rng(31415);
  std::uniform_int_distribution<int> code_dist(0, 15);
  std::uniform_real_distribution<float> scale_dist(-0.5f, 0.5f);
  std::uniform_real_distribution<float> act_dist(-2.0f, 2.0f);

  // Exhaustive 16-code verification across 4 blocks (128 weights -> exercises 4-acc VBMI path)
  {
    constexpr uint32_t k = 128;
    std::vector<uint8_t> w_mxfp4(4U * kMxfp4BytesPerBlock, 0);
    std::vector<uint8_t> w_int4(4U * kInt4BytesPerBlock, 0);
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) {
      act[i] = 0.03125f * static_cast<float>(static_cast<int>(i % 13U) - 6);
    }
    for (uint32_t b = 0; b < 4U; ++b) {
      uint8_t codes[32]{};
      for (uint32_t j = 0; j < 32U; ++j) {
        codes[j] = static_cast<uint8_t>((j + b * 3U) & 0x0FU);
      }
      pack_mxfp4_block(codes, static_cast<uint8_t>(126U + (b & 1U)),
                       w_mxfp4.data() + static_cast<size_t>(b) * kMxfp4BytesPerBlock);
      pack_int4_block(codes, fp32_to_fp16(0.125f * static_cast<float>(b + 1U)),
                      w_int4.data() + static_cast<size_t>(b) * kInt4BytesPerBlock);
    }
    const float ref_fp4 = dot_row_mxfp4_scalar(w_mxfp4.data(), act.data(), k);
    const float act_fp4 = dot_row_mxfp4(w_mxfp4.data(), act.data(), k);
    EXPECT_TRUE(std::fabs(act_fp4 - ref_fp4) < 1e-5f);

    const float ref_i4 = dot_row_int4_scalar(w_int4.data(), act.data(), k);
    const float act_i4 = dot_row_int4(w_int4.data(), act.data(), k);
    EXPECT_TRUE(std::fabs(act_i4 - ref_i4) < 1e-5f);
  }

  // Randomized INT4 lengths including non-block-aligned tails and 4-block VBMI boundaries
  const uint32_t lengths[] = {1, 17, 31, 32, 33, 64, 96, 127, 128, 129, 192, 768, 4096};
  for (uint32_t k : lengths) {
    const uint32_t num_blocks = (k + kInt4BlockSize - 1U) / kInt4BlockSize;
    std::vector<uint8_t> weights(static_cast<size_t>(num_blocks) * kInt4BytesPerBlock, 0);
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) act[i] = act_dist(rng);

    double analytic = 0.0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
      uint8_t codes[32]{};
      const uint16_t s16 = fp32_to_fp16(scale_dist(rng));
      const float scale = fp16_to_fp32(s16);
      for (uint32_t j = 0; j < 32U; ++j) {
        codes[j] = static_cast<uint8_t>(code_dist(rng));
        const uint32_t idx = b * 32U + j;
        if (idx < k) {
          analytic += static_cast<double>(kInt4SignedLut[codes[j]] * scale) *
                      static_cast<double>(act[idx]);
        }
      }
      pack_int4_block(codes, s16, weights.data() + static_cast<size_t>(b) * kInt4BytesPerBlock);
    }

    const float ref = dot_row_int4_scalar(weights.data(), act.data(), k);
    const float active = dot_row_int4(weights.data(), act.data(), k);
    EXPECT_NEAR(ref, static_cast<float>(analytic),
                1e-4f * std::max(1.0f, std::fabs(static_cast<float>(analytic))));
    EXPECT_NEAR(active, ref, 1e-5f * std::max(1.0f, std::fabs(ref)));
#if defined(__AVX2__)
    EXPECT_NEAR(dot_row_int4_avx2(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
#if defined(__AVX512F__)
    EXPECT_NEAR(dot_row_int4_avx512(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
  }
}

void test_nta_prefetch_stride_safety_and_determinism() {
  // 1. Direct bounds safety on prefetch_cold_expert_nta for tiny, boundary, and null buffers
  prefetch_cold_expert_nta(nullptr, 0U, 256U);
  std::vector<uint8_t> tiny(17U, 0x5AU);
  prefetch_cold_expert_nta(tiny.data(), 0U, tiny.size());
  prefetch_cold_expert_nta(tiny.data(), tiny.size(), tiny.size());
  prefetch_cold_expert_nta(tiny.data(), tiny.size() + 64U, tiny.size());

  std::vector<uint8_t> exact_boundary(kNtaPrefetchAheadBytes, 0xA5U);
  prefetch_cold_expert_nta(exact_boundary.data(), 0U, exact_boundary.size());
  std::vector<uint8_t> one_past(kNtaPrefetchAheadBytes + 1U, 0x3CU);
  prefetch_cold_expert_nta(one_past.data(), 0U, one_past.size());
  prefetch_cold_expert_nta(one_past.data(), 1U, one_past.size());

  // 2. Exact-sized tail-block buffers (no padding past end) across all codecs + bit-exact determinism
  const uint32_t tail_lengths[] = {1, 2, 15, 31, 32, 33, 63, 64, 65, 95, 127, 128, 129, 255};
  for (uint32_t k : tail_lengths) {
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) {
      act[i] = 0.05f * static_cast<float>(static_cast<int>(i % 11U) - 5);
    }

    // MXFP4
    {
      const uint32_t nb = (k + kMxfp4BlockSize - 1U) / kMxfp4BlockSize;
      std::vector<uint8_t> w(static_cast<size_t>(nb) * kMxfp4BytesPerBlock, 0);
      uint8_t codes[32]{};
      for (uint32_t j = 0; j < 32U; ++j) codes[j] = static_cast<uint8_t>((j * 7U + k) & 0x0FU);
      for (uint32_t b = 0; b < nb; ++b) {
        pack_mxfp4_block(codes, 127U, w.data() + static_cast<size_t>(b) * kMxfp4BytesPerBlock);
      }
      const float r1 = dot_row_mxfp4(w.data(), act.data(), k);
      const float r2 = dot_row_mxfp4(w.data(), act.data(), k);
      const float ref = dot_row_mxfp4_scalar(w.data(), act.data(), k);
      EXPECT_TRUE(std::bit_cast<uint32_t>(r1) == std::bit_cast<uint32_t>(r2));
      EXPECT_TRUE(std::fabs(r1 - ref) < 1e-5f * std::max(1.0f, std::fabs(ref)));
    }

    // INT4
    {
      const uint32_t nb = (k + kInt4BlockSize - 1U) / kInt4BlockSize;
      std::vector<uint8_t> w(static_cast<size_t>(nb) * kInt4BytesPerBlock, 0);
      uint8_t codes[32]{};
      for (uint32_t j = 0; j < 32U; ++j) codes[j] = static_cast<uint8_t>((j * 3U + k) & 0x0FU);
      for (uint32_t b = 0; b < nb; ++b) {
        pack_int4_block(codes, fp32_to_fp16(0.25f),
                        w.data() + static_cast<size_t>(b) * kInt4BytesPerBlock);
      }
      const float r1 = dot_row_int4(w.data(), act.data(), k);
      const float r2 = dot_row_int4(w.data(), act.data(), k);
      const float ref = dot_row_int4_scalar(w.data(), act.data(), k);
      EXPECT_TRUE(std::bit_cast<uint32_t>(r1) == std::bit_cast<uint32_t>(r2));
      EXPECT_TRUE(std::fabs(r1 - ref) < 1e-5f * std::max(1.0f, std::fabs(ref)));
    }

    // BlockGTQ_3_0b
    {
      const uint32_t nb = (k + kBlockGtq3BlockSize - 1U) / kBlockGtq3BlockSize;
      std::vector<uint8_t> w(static_cast<size_t>(nb) * kBlockGtq3BytesPerBlock, 0);
      uint8_t codes[64]{};
      for (uint32_t j = 0; j < 64U; ++j) codes[j] = static_cast<uint8_t>((j * 5U + k) & 0x07U);
      for (uint32_t b = 0; b < nb; ++b) {
        pack_block_gtq3_block(codes, fp32_to_fp16(0.25f), fp32_to_fp16(-0.5f),
                              w.data() + static_cast<size_t>(b) * kBlockGtq3BytesPerBlock);
      }
      const float r1 = dot_row_block_gtq3(w.data(), act.data(), k);
      const float r2 = dot_row_block_gtq3(w.data(), act.data(), k);
      const float ref = dot_row_block_gtq3_scalar(w.data(), act.data(), k);
      EXPECT_TRUE(std::bit_cast<uint32_t>(r1) == std::bit_cast<uint32_t>(r2));
      EXPECT_TRUE(std::fabs(r1 - ref) < 1e-5f * std::max(1.0f, std::fabs(ref)));
    }
  }
}

#if NEMOCHONK_TEST_HAS_NGQ2_PLE
void test_qwen4_ngq2_ple_vbmi_and_4acc_fma() {
  using namespace strata::kernels::ngq2_ple;

  // 1. 64-nibble VBMI LUT unpack parity (bit-exact vs scalar)
  uint8_t packed32[32]{};
  for (size_t i = 0; i < 32U; ++i) {
    packed32[i] = static_cast<uint8_t>(((i * 7U + 3U) & 0x0FU) |
                                       (((i * 11U + 5U) & 0x0FU) << 4U));
  }
  int8_t out_vbmi[64]{};
  int8_t out_scalar[64]{};
  unpack_64_nibbles_lut(packed32, kFp4E2M1Lut2xInt8.data(), out_vbmi);
  unpack_64_nibbles_lut_scalar(packed32, kFp4E2M1Lut2xInt8.data(), out_scalar);
  for (size_t i = 0; i < 64U; ++i) {
    EXPECT_TRUE(out_vbmi[i] == out_scalar[i]);
  }

  // 2. Qwen4 PLE decode_ngq2_row + fused 4-accumulator dot_ngq2_row parity on d=160 and d=2048
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> tlut_dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> byte_dist(0, 255);

  float tlut[kTlutEntries][2]{};
  for (int i = 0; i < kTlutEntries; ++i) {
    tlut[i][0] = tlut_dist(rng);
    tlut[i][1] = tlut_dist(rng);
  }
  const uint16_t gain_bf16 = 0x3F80U; // 1.0f in bf16

  const int dims[] = {kFlashNextPleDim, kQwen4PleDim};
  for (int dim : dims) {
    const int n_bytes = dim / 4;
    std::vector<uint8_t> sym(static_cast<size_t>(n_bytes));
    for (int i = 0; i < n_bytes; ++i) sym[static_cast<size_t>(i)] = static_cast<uint8_t>(byte_dist(rng));

    std::vector<float> act(static_cast<size_t>(dim));
    for (int i = 0; i < dim; ++i) act[static_cast<size_t>(i)] = act_dist(rng);

    std::vector<float> dec_active(static_cast<size_t>(dim), 0.0f);
    std::vector<float> dec_scalar(static_cast<size_t>(dim), 0.0f);
    decode_ngq2_row(sym.data(), dim, gain_bf16, tlut, dec_active.data());
    decode_ngq2_row_scalar(sym.data(), dim, gain_bf16, tlut, dec_scalar.data());
    for (int i = 0; i < dim; ++i) {
      EXPECT_NEAR(dec_active[static_cast<size_t>(i)], dec_scalar[static_cast<size_t>(i)], 1e-6f);
    }

    const float dot_ref = dot_ngq2_row_scalar(sym.data(), dim, gain_bf16, tlut, act.data());
    const float dot_act1 = dot_ngq2_row(sym.data(), dim, gain_bf16, tlut, act.data());
    const float dot_act2 = dot_ngq2_row(sym.data(), dim, gain_bf16, tlut, act.data());
    EXPECT_TRUE(std::bit_cast<uint32_t>(dot_act1) == std::bit_cast<uint32_t>(dot_act2));
    EXPECT_NEAR(dot_act1, dot_ref, 1e-5f * std::max(1.0f, std::fabs(dot_ref)));
  }
}
#endif

void test_q8_0_correctness_and_parity() {
  std::mt19937 rng(108);
  std::uniform_int_distribution<int> q_dist(-128, 127);
  std::uniform_real_distribution<float> scale_dist(-0.25f, 0.25f);
  std::uniform_real_distribution<float> act_dist(-2.0f, 2.0f);

  const uint32_t lengths[] = {1, 19, 32, 63, 96, 128, 129, 768};
  for (uint32_t k : lengths) {
    const uint32_t num_blocks = (k + kQ8_0BlockSize - 1U) / kQ8_0BlockSize;
    std::vector<uint8_t> w_fp16(static_cast<size_t>(num_blocks) * kQ8_0BytesPerBlock, 0);
    std::vector<uint8_t> w_fp32(static_cast<size_t>(num_blocks) * kQ8_0F32BytesPerBlock, 0);
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) act[i] = act_dist(rng);

    double analytic_fp16 = 0.0;
    double analytic_fp32 = 0.0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
      int8_t qs[32]{};
      const float s_raw = scale_dist(rng);
      const uint16_t s16 = fp32_to_fp16(s_raw);
      const float s16_val = fp16_to_fp32(s16);
      for (uint32_t j = 0; j < 32U; ++j) {
        qs[j] = static_cast<int8_t>(q_dist(rng));
        const uint32_t idx = b * 32U + j;
        if (idx < k) {
          analytic_fp16 += static_cast<double>(qs[j]) * static_cast<double>(s16_val) * static_cast<double>(act[idx]);
          analytic_fp32 += static_cast<double>(qs[j]) * static_cast<double>(s_raw) * static_cast<double>(act[idx]);
        }
      }
      pack_q8_0_block(qs, s16, w_fp16.data() + static_cast<size_t>(b) * kQ8_0BytesPerBlock);
      pack_q8_0_f32_block(qs, s_raw, w_fp32.data() + static_cast<size_t>(b) * kQ8_0F32BytesPerBlock);
    }

    const float ref16 = dot_row_q8_0_scalar(w_fp16.data(), act.data(), k);
    const float act16 = dot_row_q8_0(w_fp16.data(), act.data(), k);
    EXPECT_NEAR(ref16, static_cast<float>(analytic_fp16),
                1e-4f * std::max(1.0f, std::fabs(static_cast<float>(analytic_fp16))));
    EXPECT_NEAR(act16, ref16, 1e-5f * std::max(1.0f, std::fabs(ref16)));

    const float ref32 = dot_row_q8_0_f32_scalar(w_fp32.data(), act.data(), k);
    const float act32 = dot_row_q8_0_f32(w_fp32.data(), act.data(), k);
    EXPECT_NEAR(ref32, static_cast<float>(analytic_fp32),
                1e-4f * std::max(1.0f, std::fabs(static_cast<float>(analytic_fp32))));
    EXPECT_NEAR(act32, ref32, 1e-5f * std::max(1.0f, std::fabs(ref32)));

#if defined(__AVX2__)
    EXPECT_NEAR(dot_row_q8_0_avx2(w_fp16.data(), act.data(), k), ref16,
                1e-5f * std::max(1.0f, std::fabs(ref16)));
    EXPECT_NEAR(dot_row_q8_0_f32_avx2(w_fp32.data(), act.data(), k), ref32,
                1e-5f * std::max(1.0f, std::fabs(ref32)));
#endif
#if defined(__AVX512F__)
    EXPECT_NEAR(dot_row_q8_0_avx512(w_fp16.data(), act.data(), k), ref16,
                1e-5f * std::max(1.0f, std::fabs(ref16)));
    EXPECT_NEAR(dot_row_q8_0_f32_avx512(w_fp32.data(), act.data(), k), ref32,
                1e-5f * std::max(1.0f, std::fabs(ref32)));
#endif
  }
}

void test_block_gtq3_correctness_and_parity() {
  std::mt19937 rng(777);
  std::uniform_int_distribution<int> code_dist(0, 7);
  std::uniform_real_distribution<float> scale_dist(0.05f, 0.5f);
  std::uniform_real_distribution<float> zp_dist(-1.5f, 1.5f);
  std::uniform_real_distribution<float> act_dist(-2.5f, 2.5f);

  const uint32_t lengths[] = {1, 7, 63, 64, 65, 128, 768, 4096};
  for (uint32_t k : lengths) {
    const uint32_t num_blocks = (k + kBlockGtq3BlockSize - 1U) / kBlockGtq3BlockSize;
    std::vector<uint8_t> weights(static_cast<size_t>(num_blocks) * kBlockGtq3BytesPerBlock, 0);
    std::vector<float> act(k);
    for (uint32_t i = 0; i < k; ++i) act[i] = act_dist(rng);

    double analytic = 0.0;
    for (uint32_t b = 0; b < num_blocks; ++b) {
      uint8_t codes[64]{};
      const uint16_t s16 = fp32_to_fp16(scale_dist(rng));
      const uint16_t z16 = fp32_to_fp16(zp_dist(rng));
      const float s = fp16_to_fp32(s16);
      const float z = fp16_to_fp32(z16);
      for (uint32_t j = 0; j < 64U; ++j) {
        codes[j] = static_cast<uint8_t>(code_dist(rng));
        const uint32_t idx = b * 64U + j;
        if (idx < k) {
          const float w = s * static_cast<float>(codes[j]) + z;
          analytic += static_cast<double>(w) * static_cast<double>(act[idx]);
        }
      }
      pack_block_gtq3_block(codes, s16, z16,
                            weights.data() + static_cast<size_t>(b) * kBlockGtq3BytesPerBlock);
    }

    const float ref = dot_row_block_gtq3_scalar(weights.data(), act.data(), k);
    const float active = dot_row_block_gtq3(weights.data(), act.data(), k);
    EXPECT_NEAR(ref, static_cast<float>(analytic),
                1e-4f * std::max(1.0f, std::fabs(static_cast<float>(analytic))));
    EXPECT_NEAR(active, ref, 1e-5f * std::max(1.0f, std::fabs(ref)));

#if defined(__AVX2__)
    EXPECT_NEAR(dot_row_block_gtq3_avx2(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
#if defined(__AVX512F__)
    EXPECT_NEAR(dot_row_block_gtq3_avx512(weights.data(), act.data(), k), ref,
                1e-5f * std::max(1.0f, std::fabs(ref)));
#endif
  }
}

void test_nan_inf_subnormal_parity() {
  constexpr uint32_t k = 128;
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  const float ninf = -std::numeric_limits<float>::infinity();
  const float sub = std::numeric_limits<float>::denorm_min();

  std::vector<float> act_mixed(k, 1.0f);
  act_mixed[0] = qnan;
  act_mixed[7] = pinf;
  act_mixed[15] = ninf;
  act_mixed[16] = -qnan;
  act_mixed[31] = sub;
  act_mixed[32] = -sub;
  act_mixed[63] = 1e-40f;
  act_mixed[64] = pinf;
  act_mixed[95] = qnan;

  // 1. MXFP4: block 0 normal scale, block 1 subnormal scale (e8m0=0), block 2 NaN scale (e8m0=255),
  //           block 3 huge scale (e8m0=254)
  {
    std::vector<uint8_t> w(4U * kMxfp4BytesPerBlock, 0);
    uint8_t codes[32];
    for (uint32_t i = 0; i < 32U; ++i) codes[i] = static_cast<uint8_t>(i & 0x0FU);
    pack_mxfp4_block(codes, 127U, w.data() + 0U * kMxfp4BytesPerBlock);
    pack_mxfp4_block(codes, 0U, w.data() + 1U * kMxfp4BytesPerBlock);   // 2^-127 subnormal
    pack_mxfp4_block(codes, 255U, w.data() + 2U * kMxfp4BytesPerBlock); // NaN scale -> 0
    pack_mxfp4_block(codes, 128U, w.data() + 3U * kMxfp4BytesPerBlock);

    const float sc = dot_row_mxfp4_scalar(w.data(), act_mixed.data(), k);
    const float ac = dot_row_mxfp4(w.data(), act_mixed.data(), k);
    EXPECT_TRUE(std::isfinite(sc) && std::isfinite(ac));
    EXPECT_NEAR(ac, sc, 1e-5f * std::max(1.0f, std::fabs(sc)));

    // Pure NaN scale block -> exact 0.0f
    std::vector<uint8_t> w_nan(kMxfp4BytesPerBlock, 0);
    pack_mxfp4_block(codes, 255U, w_nan.data());
    EXPECT_TRUE(dot_row_mxfp4_scalar(w_nan.data(), act_mixed.data(), 32U) == 0.0f);
    EXPECT_TRUE(dot_row_mxfp4(w_nan.data(), act_mixed.data(), 32U) == 0.0f);

    // Overflowing finite inputs -> finite guarded
    std::vector<float> act_huge(32, 1e38f);
    std::vector<uint8_t> w_huge(kMxfp4BytesPerBlock, 0);
    std::fill_n(codes, 32, uint8_t{7}); // +6.0f
    pack_mxfp4_block(codes, 254U, w_huge.data());
    const float ov_sc = dot_row_mxfp4_scalar(w_huge.data(), act_huge.data(), 32U);
    const float ov_ac = dot_row_mxfp4(w_huge.data(), act_huge.data(), 32U);
    EXPECT_TRUE(std::isfinite(ov_sc) && std::isfinite(ov_ac));
    EXPECT_TRUE(ov_sc == ov_ac);
  }

  // 2. Q8_0 (FP16) & Q8_0_F32: Inf/NaN/subnormal scales + mixed activations
  {
    std::vector<uint8_t> w16(4U * kQ8_0BytesPerBlock, 0);
    std::vector<uint8_t> w32(4U * kQ8_0F32BytesPerBlock, 0);
    int8_t qs[32];
    for (uint32_t i = 0; i < 32U; ++i) qs[i] = static_cast<int8_t>(static_cast<int>(i) - 16);

    pack_q8_0_block(qs, fp32_to_fp16(0.25f), w16.data() + 0U * kQ8_0BytesPerBlock);
    pack_q8_0_block(qs, 0x0001U, w16.data() + 1U * kQ8_0BytesPerBlock); // FP16 subnormal
    pack_q8_0_block(qs, 0x7C00U, w16.data() + 2U * kQ8_0BytesPerBlock); // FP16 +Inf -> 0
    pack_q8_0_block(qs, 0x7E00U, w16.data() + 3U * kQ8_0BytesPerBlock); // FP16 NaN -> 0

    pack_q8_0_f32_block(qs, 0.25f, w32.data() + 0U * kQ8_0F32BytesPerBlock);
    pack_q8_0_f32_block(qs, sub, w32.data() + 1U * kQ8_0F32BytesPerBlock);
    pack_q8_0_f32_block(qs, pinf, w32.data() + 2U * kQ8_0F32BytesPerBlock);
    pack_q8_0_f32_block(qs, qnan, w32.data() + 3U * kQ8_0F32BytesPerBlock);

    const float sc16 = dot_row_q8_0_scalar(w16.data(), act_mixed.data(), k);
    const float ac16 = dot_row_q8_0(w16.data(), act_mixed.data(), k);
    EXPECT_TRUE(std::isfinite(sc16) && std::isfinite(ac16));
    EXPECT_NEAR(ac16, sc16, 1e-5f * std::max(1.0f, std::fabs(sc16)));

    const float sc32 = dot_row_q8_0_f32_scalar(w32.data(), act_mixed.data(), k);
    const float ac32 = dot_row_q8_0_f32(w32.data(), act_mixed.data(), k);
    EXPECT_TRUE(std::isfinite(sc32) && std::isfinite(ac32));
    EXPECT_NEAR(ac32, sc32, 1e-5f * std::max(1.0f, std::fabs(sc32)));
  }

  // 3. BlockGTQ_3_0b: Inf/NaN/subnormal scales & zero-points + mixed activations
  {
    std::vector<uint8_t> w(2U * kBlockGtq3BytesPerBlock, 0);
    uint8_t codes[64];
    for (uint32_t i = 0; i < 64U; ++i) codes[i] = static_cast<uint8_t>(i & 7U);

    pack_block_gtq3_block(codes, 0x0001U, fp32_to_fp16(-0.5f), w.data() + 0U * kBlockGtq3BytesPerBlock);
    pack_block_gtq3_block(codes, 0x7E00U, 0x7C00U, w.data() + 1U * kBlockGtq3BytesPerBlock); // NaN/Inf -> 0

    const float sc = dot_row_block_gtq3_scalar(w.data(), act_mixed.data(), k);
    const float ac = dot_row_block_gtq3(w.data(), act_mixed.data(), k);
    EXPECT_TRUE(std::isfinite(sc) && std::isfinite(ac));
    EXPECT_NEAR(ac, sc, 1e-5f * std::max(1.0f, std::fabs(sc)));
  }
}

void test_pluggable_registry_and_custom_codec() {
  ExpertDequantDotRegistry reg;
  EXPECT_TRUE(reg.has_kernel("MXFP4"));
  EXPECT_TRUE(reg.has_kernel("INT4"));
  EXPECT_TRUE(reg.has_kernel("Q8_0"));
  EXPECT_TRUE(reg.has_kernel("Q8_0_F32"));
  EXPECT_TRUE(reg.has_kernel("BlockGTQ_3_0b"));
  EXPECT_TRUE(!reg.has_kernel("NonExistentCodec"));

  bool ok = true;
  EXPECT_TRUE(reg.dot_row("NonExistentCodec", nullptr, nullptr, 32U, &ok) == 0.0f);
  EXPECT_TRUE(!ok);

  // Register a brand-new ternary codec at runtime without touching MoE dispatch code.
  EXPECT_TRUE(reg.register_kernel("Ternary_1_58b_Custom", &dot_row_ternary_custom, 32U, 8U,
                                  &dot_row_ternary_custom, "custom_scalar"));
  EXPECT_TRUE(reg.has_kernel("Ternary_1_58b_Custom"));
  EXPECT_TRUE(reg.row_stride_bytes("Ternary_1_58b_Custom", 64U) == 16ULL);

  // Pack 2 rows x 32 ternary weights: row 0 = all +1, row 1 = all -1
  std::vector<uint8_t> mat(16U, 0);
  // 4 x code(1) per byte = 0b01_01_01_01 = 0x55; 4 x code(2) per byte = 0b10_10_10_10 = 0xAA
  std::fill(mat.begin(), mat.begin() + 8, uint8_t{0x55});
  std::fill(mat.begin() + 8, mat.end(), uint8_t{0xAA});

  std::vector<float> act(32U, 1.5f);
  float out[2] = {0.0f, 0.0f};
  EXPECT_TRUE(reg.gemv("Ternary_1_58b_Custom", mat.data(), 0ULL, act.data(), out, 2U, 32U));
  EXPECT_NEAR(out[0], 48.0f, 1e-5f);
  EXPECT_NEAR(out[1], -48.0f, 1e-5f);
}

void test_bottleneck_expert_ffn_and_routed_accumulation() {
  ExpertDequantDotRegistry reg;

  // 1. Analytic check on small bottleneck dims (latent=64, hidden=128) with BlockGTQ_3_0b
  {
    const BottleneckExpertDims dims{64U, 128U};
    const uint64_t up_stride = reg.row_stride_bytes("BlockGTQ_3_0b", dims.latent_dim);
    const uint64_t down_stride = reg.row_stride_bytes("BlockGTQ_3_0b", dims.hidden_dim);
    EXPECT_TRUE(up_stride == kBlockGtq3BytesPerBlock);
    EXPECT_TRUE(down_stride == 2ULL * kBlockGtq3BytesPerBlock);

    std::vector<uint8_t> w_up(static_cast<size_t>(dims.hidden_dim) * up_stride, 0);
    std::vector<uint8_t> w_down(static_cast<size_t>(dims.latent_dim) * down_stride, 0);
    uint8_t codes_one[64];
    std::fill_n(codes_one, 64, uint8_t{1});

    // Row j of w_up: even rows have weight +0.5 -> dot with x=1.0 is +32.0; odd rows have weight -0.5 -> -32.0
    for (uint32_t j = 0; j < dims.hidden_dim; ++j) {
      const float val = (j % 2U == 0U) ? 0.5f : -0.5f;
      pack_block_gtq3_block(codes_one, fp32_to_fp16(val), fp32_to_fp16(0.0f),
                            w_up.data() + static_cast<size_t>(j) * up_stride);
    }
    // Row i of w_down: all weights = +0.0625
    for (uint32_t i = 0; i < dims.latent_dim; ++i) {
      for (uint32_t b = 0; b < 2U; ++b) {
        pack_block_gtq3_block(
            codes_one, fp32_to_fp16(0.0625f), fp32_to_fp16(0.0f),
            w_down.data() + static_cast<size_t>(i) * down_stride + b * kBlockGtq3BytesPerBlock);
      }
    }

    std::vector<float> x_latent(dims.latent_dim, 1.0f);
    std::vector<float> y_latent(dims.latent_dim, 0.0f);
    const BottleneckExpertWeights ew{w_up.data(), w_down.data(), up_stride, down_stride};
    EXPECT_TRUE(run_bottleneck_expert_ffn(reg, "BlockGTQ_3_0b", ew, x_latent.data(), y_latent.data(), dims));

    // 64 even hidden units have pre=+32.0 -> squared_relu_tanh_clamp16(32.0), 64 odd have pre=-32.0 -> 0.0
    const float h_even = squared_relu_tanh_clamp16(32.0f);
    const float expected_y = 64.0f * h_even * 0.0625f;
    for (uint32_t i = 0; i < dims.latent_dim; ++i) {
      EXPECT_NEAR(y_latent[i], expected_y, 1e-3f);
    }

    // Test routed cold-expert weighted accumulation
    const BottleneckExpertWeights table[2] = {ew, ew};
    const RoutedExpertPick picks[2] = {{0U, 0.75f}, {1U, 0.25f}};
    std::vector<float> y_acc(dims.latent_dim, 0.0f);
    EXPECT_TRUE(accumulate_routed_cold_experts_ffn(
        reg, "BlockGTQ_3_0b", picks, 2U, table, 2U, x_latent.data(), y_acc.data(), dims));
    for (uint32_t i = 0; i < dims.latent_dim; ++i) {
      EXPECT_NEAR(y_acc[i], expected_y, 1e-3f);
    }
  }

  // 2. Production NemoChonk-Nano bottleneck dims (expert_latent=768, expert_hidden=4096) with MXFP4
  {
    const BottleneckExpertDims prod_dims{}; // 768 / 4096 defaults from nemochonk_config.hpp
    EXPECT_TRUE(prod_dims.latent_dim == 768U);
    EXPECT_TRUE(prod_dims.hidden_dim == 4096U);

    const uint64_t up_stride = reg.row_stride_bytes("MXFP4", prod_dims.latent_dim);
    const uint64_t down_stride = reg.row_stride_bytes("MXFP4", prod_dims.hidden_dim);
    EXPECT_TRUE(up_stride == (768ULL / 32ULL) * kMxfp4BytesPerBlock);
    EXPECT_TRUE(down_stride == (4096ULL / 32ULL) * kMxfp4BytesPerBlock);

    std::vector<uint8_t> w_up(static_cast<size_t>(prod_dims.hidden_dim) * up_stride, 0);
    std::vector<uint8_t> w_down(static_cast<size_t>(prod_dims.latent_dim) * down_stride, 0);

    // Populate deterministic non-trivial blocks
    uint8_t codes[32];
    for (uint32_t j = 0; j < 32U; ++j) codes[j] = static_cast<uint8_t>((j * 5U + 1U) & 0x0FU);
    for (uint32_t r = 0; r < prod_dims.hidden_dim; ++r) {
      const uint8_t e8m0 = static_cast<uint8_t>(122U + (r & 3U));
      for (uint32_t b = 0; b < prod_dims.latent_dim / 32U; ++b) {
        pack_mxfp4_block(codes, e8m0,
                         w_up.data() + static_cast<size_t>(r) * up_stride + b * kMxfp4BytesPerBlock);
      }
    }
    for (uint32_t r = 0; r < prod_dims.latent_dim; ++r) {
      const uint8_t e8m0 = static_cast<uint8_t>(118U + (r & 3U));
      for (uint32_t b = 0; b < prod_dims.hidden_dim / 32U; ++b) {
        pack_mxfp4_block(codes, e8m0,
                         w_down.data() + static_cast<size_t>(r) * down_stride + b * kMxfp4BytesPerBlock);
      }
    }

    std::vector<float> x_latent(prod_dims.latent_dim);
    for (uint32_t i = 0; i < prod_dims.latent_dim; ++i) {
      x_latent[i] = 0.01f * static_cast<float>(static_cast<int>(i % 17U) - 8);
    }

    // Compare active SIMD registry vs scalar-only registry on full 768/4096 bottleneck FFN
    ExpertDequantDotRegistry scalar_reg;
    scalar_reg.register_kernel("MXFP4", &dot_row_mxfp4_scalar, kMxfp4BlockSize,
                               kMxfp4BytesPerBlock, &dot_row_mxfp4_scalar, "scalar");

    std::vector<float> y_active(prod_dims.latent_dim, 0.0f);
    std::vector<float> y_scalar(prod_dims.latent_dim, 0.0f);
    const BottleneckExpertWeights ew{w_up.data(), w_down.data(), up_stride, down_stride};

    EXPECT_TRUE(run_bottleneck_expert_ffn(reg, "MXFP4", ew, x_latent.data(), y_active.data(), prod_dims));
    EXPECT_TRUE(run_bottleneck_expert_ffn(scalar_reg, "MXFP4", ew, x_latent.data(), y_scalar.data(), prod_dims));

    for (uint32_t i = 0; i < prod_dims.latent_dim; ++i) {
      EXPECT_TRUE(std::isfinite(y_active[i]) && std::isfinite(y_scalar[i]));
      EXPECT_NEAR(y_active[i], y_scalar[i], 1e-4f * std::max(1.0f, std::fabs(y_scalar[i])));
    }
  }
}


// A backing buffer large enough to let the old (unsafe) path return without
// reading beyond this fixture. The declared row stride is still invalid.
void test_shared_row_geometry_admission() {
  ExpertDequantDotRegistry reg;
  constexpr uint32_t k = 32;
  std::vector<uint8_t> weights(k * (kQ8_0BytesPerBlock + 8), 0U);
  std::vector<float> act(k, 1.f), out(k, 99.f);
  EXPECT_TRUE(!reg.gemv("Q8_0", weights.data(), kQ8_0BytesPerBlock-1,
                        act.data(), out.data(), k, k));
  EXPECT_TRUE(out[0] == 99.f);
  const BottleneckExpertDims dims{k,k};
  BottleneckExpertWeights ew{weights.data(), weights.data(),
                            kQ8_0BytesPerBlock-1, kQ8_0BytesPerBlock};
  EXPECT_TRUE(!run_bottleneck_expert_ffn(reg, "Q8_0", ew, act.data(), out.data(), dims));
  ew.up_row_stride_bytes = kQ8_0BytesPerBlock;
  ew.down_row_stride_bytes = kQ8_0BytesPerBlock-1;
  EXPECT_TRUE(!run_bottleneck_expert_ffn(reg, "Q8_0", ew, act.data(), out.data(), dims));
  ew.down_row_stride_bytes = kQ8_0BytesPerBlock+8;
  EXPECT_TRUE(run_bottleneck_expert_ffn(reg, "Q8_0", ew, act.data(), out.data(), dims));
  EXPECT_TRUE(reg.gemv("Q8_0", weights.data(), kQ8_0BytesPerBlock+8,
                       act.data(), out.data(), k, k));
  EXPECT_TRUE(reg.register_kernel("custom explicit stride", &dot_row_ternary_custom, k, 0));
  EXPECT_TRUE(reg.gemv("custom explicit stride", weights.data(), 8,
                       act.data(), out.data(), k, k));
}

} // namespace

int main() {
  std::printf("Running test_avx512_expert_dispatch (active ISA: %s)\n", active_simd_isa_name());
  test_lut_e8m0_fp16();
  test_mxfp4_correctness_and_parity();
  test_int4_nibble_lut_parity();
  test_nta_prefetch_stride_safety_and_determinism();
#if NEMOCHONK_TEST_HAS_NGQ2_PLE
  test_qwen4_ngq2_ple_vbmi_and_4acc_fma();
#endif
  test_q8_0_correctness_and_parity();
  test_block_gtq3_correctness_and_parity();
  test_nan_inf_subnormal_parity();
  test_pluggable_registry_and_custom_codec();
  test_shared_row_geometry_admission();
  test_bottleneck_expert_ffn_and_routed_accumulation();

  if (g_failures == 0) {
    std::printf("ALL PASSED (%s)\n", active_simd_isa_name());
    return EXIT_SUCCESS;
  }
  std::fprintf(stderr, "FAILED: %d check(s) failed (%s)\n", g_failures, active_simd_isa_name());
  return EXIT_FAILURE;
}
