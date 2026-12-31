// Standalone C++20 verification test for RDNA3 gfx1101 Wave32 fused Dequant-GEMV kernels
// specialized for NemoChonk-Nano-95B-A7B-Preview (dim=3072, hidden=12288, expert_hidden=4096,
// expert_latent=768).
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_dequant_gemv.cpp -o /tmp/test_dequant_gemv && /tmp/test_dequant_gemv

#include "hip/nemochonk_dequant_gemv_gfx1101.hip"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk::hip_gfx1101;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

uint16_t fp32_to_fp16_test(float f) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(f);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
  const uint32_t exp = (bits >> 23u) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;

  if (exp == 0xFFu) {
    return (mant != 0u) ? static_cast<uint16_t>(sign | 0x7E00u)
                        : static_cast<uint16_t>(sign | 0x7C00u);
  }
  const int32_t unbiased = static_cast<int32_t>(exp) - 127;
  if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7C00u);
  if (unbiased < -24) return sign;
  if (unbiased < -14) {
    const uint32_t full_mant = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - unbiased) + 13u;
    const uint32_t sub = full_mant >> shift;
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(sub));
  }
  const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
  const uint32_t h_mant = mant >> 13u;
  return static_cast<uint16_t>(sign | static_cast<uint16_t>(h_exp << 10u) |
                               static_cast<uint16_t>(h_mant));
}

void store_le_u16(uint8_t* dst, uint16_t v) noexcept {
  dst[0] = static_cast<uint8_t>(v & 0xFFu);
  dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

// ---------------------------------------------------------------------------
// Independent FP64 Reference Dequant-GEMV Evaluators
// ---------------------------------------------------------------------------

void ref_fp64_q4k_gemv(const uint8_t* weights,
                       const float* x,
                       std::vector<double>& y,
                       uint32_t M,
                       uint32_t K) {
  y.assign(M, 0.0);
  const uint32_t num_blocks = K / kQkK;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kQ4KBytesPerBlock;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    double acc = 0.0;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kQ4KBytesPerBlock;
      const double d = static_cast<double>(fp16_to_fp32_safe(load_le_u16_unaligned(blk)));
      const double dmin = static_cast<double>(fp16_to_fp32_safe(load_le_u16_unaligned(blk + 2u)));
      if (d == 0.0 && dmin == 0.0) continue;
      const uint8_t* scales = blk + 4u;
      const uint8_t* qs = blk + 16u;

      for (uint32_t chunk = 0u; chunk < 4u; ++chunk) {
        uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        q4k_unpack_scale_min(2u * chunk, scales, sc0, m0);
        q4k_unpack_scale_min(2u * chunk + 1u, scales, sc1, m1);

        const double scale0 = d * static_cast<double>(sc0);
        const double min0 = dmin * static_cast<double>(m0);
        const double scale1 = d * static_cast<double>(sc1);
        const double min1 = dmin * static_cast<double>(m1);

        for (uint32_t l = 0u; l < 32u; ++l) {
          const uint8_t byte = qs[chunk * 32u + l];
          const uint32_t q_lo = static_cast<uint32_t>(byte & 0x0Fu);
          const uint32_t q_hi = static_cast<uint32_t>((byte >> 4u) & 0x0Fu);

          const double w_lo = scale0 * static_cast<double>(q_lo) - min0;
          const double w_hi = scale1 * static_cast<double>(q_hi) - min1;

          const float raw_x0 = x[b * kQkK + chunk * 64u + l];
          const float raw_x1 = x[b * kQkK + chunk * 64u + 32u + l];
          const double x0 = std::isfinite(raw_x0) ? static_cast<double>(raw_x0) : 0.0;
          const double x1 = std::isfinite(raw_x1) ? static_cast<double>(raw_x1) : 0.0;

          acc += w_lo * x0 + w_hi * x1;
        }
      }
    }
    y[row] = acc;
  }
}

void ref_fp64_iq3_gemv(const uint8_t* weights,
                       const float* x,
                       std::vector<double>& y,
                       uint32_t M,
                       uint32_t K,
                       Iq3Variant variant) {
  y.assign(M, 0.0);
  const uint32_t num_blocks = K / kQkK;
  const bool is_xxs = (variant == Iq3Variant::IQ3_XXS);
  const uint32_t blk_bytes = is_xxs ? kIq3XxsBytesPerBlock : kIq3SBytesPerBlock;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * blk_bytes;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    double acc = 0.0;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * blk_bytes;
      const double d = static_cast<double>(fp16_to_fp32_safe(load_le_u16_unaligned(blk)));
      if (d == 0.0) continue;

      if (is_xxs) {
        const uint8_t* qs = blk + 2u;
        const uint8_t* sc_signs = blk + 66u;
        for (uint32_t q = 0u; q < 64u; ++q) {
          const uint32_t sb = q >> 3u;
          const uint32_t q_in_sb = q & 7u;
          const uint32_t aux32 = load_le_u32_unaligned(sc_signs + sb * 4u);
          const double sub_scale = d * (0.5 + static_cast<double>(aux32 >> 28u)) / 2.0;
          const uint32_t s7 = (aux32 >> ((q_in_sb >> 1u) * 7u)) & 0x7Fu;
          const uint8_t sign8 = iq_expand_7bit_signs(s7);
          const uint32_t sign4 = (q_in_sb & 1u) != 0u ? ((sign8 >> 4u) & 0x0Fu) : (sign8 & 0x0Fu);
          float mag[4];
          for (unsigned j=0;j<4;++j) mag[j]=float((iq3xxs_grid[qs[q]]>>(8*j))&255u);
          for (uint32_t i = 0u; i < 4u; ++i) {
            const double w = sub_scale * (((sign4 & (1u << i)) != 0u) ? -static_cast<double>(mag[i])
                                                                      : static_cast<double>(mag[i]));
            const float rx = x[b * kQkK + q * 4u + i];
            acc += w * (std::isfinite(rx) ? static_cast<double>(rx) : 0.0);
          }
        }
      } else {
        const uint8_t* qs = blk + 2u;
        const uint8_t* qh = blk + 66u;
        const uint8_t* signs = blk + 74u;
        const uint8_t* scales = blk + 106u;
        for (uint32_t q = 0u; q < 64u; ++q) {
          const uint32_t sb = q >> 3u;
          const uint32_t sc_byte = scales[sb >> 1u];
          const uint32_t sc4 = ((sb & 1u) != 0u) ? ((sc_byte >> 4u) & 0x0Fu) : (sc_byte & 0x0Fu);
          const double sub_scale = d * (1.0 + 2.0 * static_cast<double>(sc4));
          const uint32_t hbit = (static_cast<uint32_t>(qh[q >> 3u]) >> (q & 7u)) & 1u;
          const uint32_t grid9 = static_cast<uint32_t>(qs[q]) | (hbit << 8u);
          const uint8_t sbyte = signs[q >> 1u];
          const uint32_t sign4 = ((q & 1u) != 0u) ? ((sbyte >> 4u) & 0x0Fu) : (sbyte & 0x0Fu);
          float mag[4];
          for (unsigned j=0;j<4;++j) mag[j]=float((iq3s_grid[grid9]>>(8*j))&255u);
          for (uint32_t i = 0u; i < 4u; ++i) {
            const double w = sub_scale * (((sign4 & (1u << i)) != 0u) ? -static_cast<double>(mag[i])
                                                                      : static_cast<double>(mag[i]));
            const float rx = x[b * kQkK + q * 4u + i];
            acc += w * (std::isfinite(rx) ? static_cast<double>(rx) : 0.0);
          }
        }
      }
    }
    y[row] = acc;
  }
}

void ref_fp64_mxfp4_gemv(const uint8_t* weights,
                         const float* x,
                         std::vector<double>& y,
                         uint32_t M,
                         uint32_t K) {
  y.assign(M, 0.0);
  const uint32_t num_blocks = K / kMxfp4BlockElems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kMxfp4BlockBytes;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    double acc = 0.0;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kMxfp4BlockBytes;
      const double scale = static_cast<double>(e8m0_to_fp32_safe(blk[0]));
      if (scale == 0.0) continue;
      for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t p = blk[1u + i];
        const double w0 = static_cast<double>(fp4_e2m1_decode(static_cast<uint8_t>(p & 0x0Fu))) * scale;
        const double w1 =
            static_cast<double>(fp4_e2m1_decode(static_cast<uint8_t>((p >> 4u) & 0x0Fu))) * scale;
        const float rx0 = x[b * kMxfp4BlockElems + i];
        const float rx1 = x[b * kMxfp4BlockElems + 16u + i];
        acc += w0 * (std::isfinite(rx0) ? static_cast<double>(rx0) : 0.0);
        acc += w1 * (std::isfinite(rx1) ? static_cast<double>(rx1) : 0.0);
      }
    }
    y[row] = acc;
  }
}

// ---------------------------------------------------------------------------
// Custom Future-Quant Codec Example: Ternary-1.58b / 2-bit Packed Block (64 elems, 18 bytes)
//   - bytes[0..1]: FP16 scale
//   - bytes[2..17]: 64 x 2-bit codes (0 -> 0.0, 1 -> +1.0, 2 -> -1.0, 3 -> +2.0)
// ---------------------------------------------------------------------------
inline constexpr uint16_t kCustomTernaryCodecId =
    static_cast<uint16_t>(QuantCodecId::CustomBase) + 7u;
inline constexpr uint16_t kCustomTernaryBlockElems = 64u;
inline constexpr uint32_t kCustomTernaryBlockBytes = 18u;

uint32_t unpack_custom_ternary_block(const uint8_t* block_bytes,
                                     uint32_t block_byte_size,
                                     float* out_weights,
                                     uint32_t max_out) {
  if (block_bytes == nullptr || out_weights == nullptr ||
      block_byte_size < kCustomTernaryBlockBytes || max_out < kCustomTernaryBlockElems) {
    return 0u;
  }
  const float scale = fp16_to_fp32_safe(load_le_u16_unaligned(block_bytes));
  static constexpr float kCodeLut[4] = {0.0f, 1.0f, -1.0f, 2.0f};
  for (uint32_t i = 0u; i < 16u; ++i) {
    const uint8_t packed = block_bytes[2u + i];
    for (uint32_t j = 0u; j < 4u; ++j) {
      const uint32_t code = (static_cast<uint32_t>(packed) >> (2u * j)) & 0x03u;
      out_weights[i * 4u + j] = scale * kCodeLut[code];
    }
  }
  return kCustomTernaryBlockElems;
}

uint32_t unpack_custom_nan_injector(const uint8_t* /*block_bytes*/,
                                    uint32_t /*block_byte_size*/,
                                    float* out_weights,
                                    uint32_t max_out) {
  const uint32_t n = (max_out < 32u) ? max_out : 32u;
  for (uint32_t i = 0u; i < n; ++i) {
    out_weights[i] = (i % 3u == 0u) ? std::numeric_limits<float>::quiet_NaN()
                     : (i % 3u == 1u) ? std::numeric_limits<float>::infinity()
                                      : 1.5f;
  }
  return n;
}

void ref_fp64_custom_ternary_gemv(const uint8_t* weights,
                                  const float* x,
                                  std::vector<double>& y,
                                  uint32_t M,
                                  uint32_t K) {
  y.assign(M, 0.0);
  const uint32_t num_blocks = K / kCustomTernaryBlockElems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kCustomTernaryBlockBytes;
  static constexpr double kCodeLut[4] = {0.0, 1.0, -1.0, 2.0};

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    double acc = 0.0;
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kCustomTernaryBlockBytes;
      const double scale = static_cast<double>(fp16_to_fp32_safe(load_le_u16_unaligned(blk)));
      for (uint32_t i = 0u; i < 16u; ++i) {
        const uint8_t packed = blk[2u + i];
        for (uint32_t j = 0u; j < 4u; ++j) {
          const uint32_t code = (static_cast<uint32_t>(packed) >> (2u * j)) & 0x03u;
          const float rx = x[b * kCustomTernaryBlockElems + i * 4u + j];
          const double xv = std::isfinite(rx) ? static_cast<double>(rx) : 0.0;
          acc += (scale * kCodeLut[code]) * xv;
        }
      }
    }
    y[row] = acc;
  }
}

// ---------------------------------------------------------------------------
// Synthetic Data Generators
// ---------------------------------------------------------------------------

std::vector<float> make_random_x(uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
  std::vector<float> x(K);
  for (uint32_t i = 0u; i < K; ++i) {
    x[i] = dist(rng);
  }
  return x;
}

std::vector<uint8_t> make_random_q4k(uint32_t M, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.05f);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  const uint32_t num_blocks = K / kQkK;
  const uint64_t total_blocks = static_cast<uint64_t>(M) * num_blocks;
  std::vector<uint8_t> buf(total_blocks * kQ4KBytesPerBlock);

  for (uint64_t b = 0u; b < total_blocks; ++b) {
    uint8_t* blk = buf.data() + b * kQ4KBytesPerBlock;
    store_le_u16(blk, fp32_to_fp16_test(scale_dist(rng)));
    store_le_u16(blk + 2u, fp32_to_fp16_test(scale_dist(rng)));
    for (uint32_t i = 4u; i < kQ4KBytesPerBlock; ++i) {
      blk[i] = static_cast<uint8_t>(byte_dist(rng));
    }
  }
  return buf;
}

std::vector<uint8_t> make_random_iq3(uint32_t M, uint32_t K, Iq3Variant variant, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> scale_dist(0.004f, 0.03f);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  const uint32_t num_blocks = K / kQkK;
  const uint32_t blk_bytes = (variant == Iq3Variant::IQ3_XXS) ? kIq3XxsBytesPerBlock : kIq3SBytesPerBlock;
  const uint64_t total_blocks = static_cast<uint64_t>(M) * num_blocks;
  std::vector<uint8_t> buf(total_blocks * blk_bytes);

  for (uint64_t b = 0u; b < total_blocks; ++b) {
    uint8_t* blk = buf.data() + b * blk_bytes;
    store_le_u16(blk, fp32_to_fp16_test(scale_dist(rng)));
    for (uint32_t i = 2u; i < blk_bytes; ++i) {
      blk[i] = static_cast<uint8_t>(byte_dist(rng));
    }
  }
  return buf;
}

std::vector<uint8_t> make_random_mxfp4(uint32_t M, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<uint32_t> e8m0_dist(120u, 130u); // 2^-7 .. 2^3
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  const uint32_t num_blocks = K / kMxfp4BlockElems;
  const uint64_t total_blocks = static_cast<uint64_t>(M) * num_blocks;
  std::vector<uint8_t> buf(total_blocks * kMxfp4BlockBytes);

  for (uint64_t b = 0u; b < total_blocks; ++b) {
    uint8_t* blk = buf.data() + b * kMxfp4BlockBytes;
    blk[0] = static_cast<uint8_t>(e8m0_dist(rng));
    for (uint32_t i = 1u; i < kMxfp4BlockBytes; ++i) {
      blk[i] = static_cast<uint8_t>(byte_dist(rng));
    }
  }
  return buf;
}

std::vector<uint8_t> make_random_custom_ternary(uint32_t M, uint32_t K, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> scale_dist(0.01f, 0.2f);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  const uint32_t num_blocks = K / kCustomTernaryBlockElems;
  const uint64_t total_blocks = static_cast<uint64_t>(M) * num_blocks;
  std::vector<uint8_t> buf(total_blocks * kCustomTernaryBlockBytes);

  for (uint64_t b = 0u; b < total_blocks; ++b) {
    uint8_t* blk = buf.data() + b * kCustomTernaryBlockBytes;
    store_le_u16(blk, fp32_to_fp16_test(scale_dist(rng)));
    for (uint32_t i = 2u; i < kCustomTernaryBlockBytes; ++i) {
      blk[i] = static_cast<uint8_t>(byte_dist(rng));
    }
  }
  return buf;
}

void verify_against_fp64(const std::vector<float>& got,
                         const std::vector<double>& ref,
                         double rel_tol,
                         double abs_tol,
                         const std::string& label) {
  check(got.size() == ref.size(), label + ": output size mismatch");
  double max_err = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    check(std::isfinite(got[i]), label + ": non-finite output at row " + std::to_string(i));
    const double err = std::fabs(static_cast<double>(got[i]) - ref[i]);
    const double tol = abs_tol + rel_tol * std::fabs(ref[i]);
    if (err > max_err) max_err = err;
    if (err > tol) {
      check(false, label + ": row " + std::to_string(i) + " got=" + std::to_string(got[i]) +
                       " ref=" + std::to_string(ref[i]) + " err=" + std::to_string(err));
      return;
    }
  }
  std::cout << "[PASS] " << label << " (rows=" << got.size() << ", max_abs_err=" << max_err << ")\n";
}

// ---------------------------------------------------------------------------
// Test Suites
// ---------------------------------------------------------------------------

void test_nemochonk_95b_shapes() {
  struct Shape {
    const char* name;
    uint32_t M;
    uint32_t K;
  };
  // NemoChonk-Nano-95B-A7B core MoE bottleneck shapes:
  //   3072 -> 768  (M=768,  K=3072)
  //   768  -> 4096 (M=4096, K=768)
  //   4096 -> 3072 (M=3072, K=4096)
  constexpr Shape kShapes[3] = {
      {"3072->768", kNemoChonkExpertLatent, kNemoChonkDim},
      {"768->4096", kNemoChonkExpertHidden, kNemoChonkExpertLatent},
      {"4096->3072", kNemoChonkDim, kNemoChonkExpertHidden},
  };

  CustomQuantDispatchTable custom_table{};
  check(register_custom_quant_codec(custom_table, kCustomTernaryCodecId, kCustomTernaryBlockElems,
                                    kCustomTernaryBlockBytes, &unpack_custom_ternary_block),
        "register custom ternary future-quant codec");

  for (uint32_t s = 0u; s < 3u; ++s) {
    const uint32_t M = kShapes[s].M;
    const uint32_t K = kShapes[s].K;
    const std::string tag = std::string(kShapes[s].name);
    const std::vector<float> x = make_random_x(K, 100u + s);
    std::vector<float> y(M, 0.0f);
    std::vector<double> ref;

    // 1. Q4_K
    {
      const auto w = make_random_q4k(M, K, 200u + s);
      check(host_sim_dequant_gemv_q4k_wave32(w.data(), x.data(), y.data(), M, K),
            "Q4_K " + tag + " exec");
      ref_fp64_q4k_gemv(w.data(), x.data(), ref, M, K);
      verify_against_fp64(y, ref, 1e-4, 1e-3, "Q4_K " + tag);
    }

    // 2. IQ3_XXS
    {
      const auto w = make_random_iq3(M, K, Iq3Variant::IQ3_XXS, 300u + s);
      check(host_sim_dequant_gemv_iq3_wave32(w.data(), x.data(), y.data(), M, K, Iq3Variant::IQ3_XXS),
            "IQ3_XXS " + tag + " exec");
      ref_fp64_iq3_gemv(w.data(), x.data(), ref, M, K, Iq3Variant::IQ3_XXS);
      verify_against_fp64(y, ref, 1e-4, 1e-3, "IQ3_XXS " + tag);
    }

    // 3. IQ3_XS
    {
      const auto w = make_random_iq3(M, K, Iq3Variant::IQ3_XS, 400u + s);
      check(host_sim_dequant_gemv_iq3_wave32(w.data(), x.data(), y.data(), M, K, Iq3Variant::IQ3_XS),
            "IQ3_XS " + tag + " exec");
      ref_fp64_iq3_gemv(w.data(), x.data(), ref, M, K, Iq3Variant::IQ3_XS);
      verify_against_fp64(y, ref, 1e-4, 1e-3, "IQ3_XS " + tag);
    }

    // 4. MXFP4 (E2M1 + E8M0, block=32)
    {
      const auto w = make_random_mxfp4(M, K, 500u + s);
      check(host_sim_dequant_gemv_mxfp4_wave32(w.data(), x.data(), y.data(), M, K),
            "MXFP4 " + tag + " exec");
      ref_fp64_mxfp4_gemv(w.data(), x.data(), ref, M, K);
      verify_against_fp64(y, ref, 1e-4, 1e-3, "MXFP4 " + tag);
    }

    // 5. Custom Future-Quant Codec via CustomQuantUnpackFn dispatch hook
    {
      const auto w = make_random_custom_ternary(M, K, 600u + s);
      check(host_sim_dequant_gemv_custom_wave32(w.data(), x.data(), y.data(), M, K,
                                                kCustomTernaryCodecId, custom_table),
            "CustomTernary " + tag + " exec");
      ref_fp64_custom_ternary_gemv(w.data(), x.data(), ref, M, K);
      verify_against_fp64(y, ref, 1e-4, 1e-3, "CustomTernary " + tag);
    }
  }
}

void test_iq3_s_m_and_iq2_xs() {
  const uint32_t M = 32u;
  const uint32_t K = kNemoChonkExpertLatent; // 768
  const std::vector<float> x = make_random_x(K, 777u);
  std::vector<float> y(M, 0.0f);
  std::vector<double> ref;

  for (Iq3Variant v : {Iq3Variant::IQ3_S, Iq3Variant::IQ3_M}) {
    const auto w = make_random_iq3(M, K, v, 800u + static_cast<uint32_t>(v));
    check(host_sim_dequant_gemv_iq3_wave32(w.data(), x.data(), y.data(), M, K, v),
          "IQ3_S/M exec");
    ref_fp64_iq3_gemv(w.data(), x.data(), ref, M, K, v);
    verify_against_fp64(y, ref, 1e-4, 1e-3,
                        (v == Iq3Variant::IQ3_S) ? "IQ3_S 768->32" : "IQ3_M 768->32");
  }

  // IQ2_XS sanity check
  std::mt19937 rng(900u);
  std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
  const uint32_t num_blocks = K / kQkK;
  std::vector<uint8_t> w_iq2(static_cast<size_t>(M) * num_blocks * kIq2XsBytesPerBlock);
  for (uint32_t r = 0u; r < M; ++r) {
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      uint8_t* blk = w_iq2.data() + (static_cast<size_t>(r) * num_blocks + b) * kIq2XsBytesPerBlock;
      store_le_u16(blk, fp32_to_fp16_test(0.02f));
      for (uint32_t i = 2u; i < kIq2XsBytesPerBlock; ++i) {
        blk[i] = static_cast<uint8_t>(byte_dist(rng));
      }
    }
  }
  check(host_sim_dequant_gemv_iq2_xs_wave32(w_iq2.data(), x.data(), y.data(), M, K),
        "IQ2_XS exec");
  for (uint32_t r = 0u; r < M; ++r) {
    check(std::isfinite(y[r]), "IQ2_XS finite output");
  }
  std::vector<double> iq2_ref(M,0.);
  for (uint32_t r=0;r<M;++r) for (uint32_t b=0;b<K/256;++b) {
    const uint8_t* p=w_iq2.data()+(size_t(r)*(K/256)+b)*74;
    const double d=fp16_to_fp32_safe(load_le_u16_unaligned(p));
    for (uint32_t i=0;i<256;++i) {
      const uint32_t sub=i/32, l=(i%32)/8, j=i%8;
      const uint16_t packed=load_le_u16_unaligned(p+2+2*(4*sub+l));
      const uint8_t signs=ksigns_iq2xs[packed>>9];
      const double mag=double((iq2xs_grid[packed&511u]>>(8*j))&255u);
      const uint32_t sc=(p[66+sub]>>(4*(l/2)))&15u;
      const double w=d*(.5+sc)/4.*mag*((signs&(1u<<j))?-1.:1.);
      iq2_ref[r]+=w*x[b*256+i];
    }
  }
  verify_against_fp64(y,iq2_ref,1e-4,1e-3,"IQ2_XS GGUF wire");
  std::cout << "[PASS] IQ2_XS 768->32 finite & Wave32 parity\n";
}

// Independent little-endian wire fixtures; deliberately not generated from
// the candidate grid decoder or its scaling formulas.
void test_known_gguf_blocks() {
  std::vector<float> x(256,0.f);
  float y=0;
  {
    uint8_t w[98]={0,0x3c}; // d=1
    w[66]=1; w[69]=0x30; // sign index 1; scale nibble 3 (upper nibble)
    x[0]=1;
    check(host_sim_dequant_gemv_iq3_wave32(w,x.data(),&y,1,256,Iq3Variant::IQ3_XXS)&&y==-7.f,
      "IQ3_XXS upper scale nibble and low sign bits");
    x[0]=0;x[1]=1;
    check(host_sim_dequant_gemv_iq3_wave32(w,x.data(),&y,1,256,Iq3Variant::IQ3_XXS)&&y==7.f,
      "IQ3_XXS true codebook");
    x[1]=0;
  }
  {
    uint8_t w[110]={0,0x3c}; w[2]=1;w[106]=2;
    x[0]=1;
    check(host_sim_dequant_gemv_iq3_wave32(w,x.data(),&y,1,256,Iq3Variant::IQ3_S)&&y==15.f,
      "IQ3_S low index must use distinct codebook");
    x[0]=0;
  }
  {
    uint8_t w[74]={0,0x3c};w[2]=1;w[66]=2;x[0]=1;
    check(host_sim_dequant_gemv_iq2_xs_wave32(w,x.data(),&y,1,256)&&y==26.875f,
      "IQ2_XS true grid and quarter-scale");
    x[0]=0;
  }
  {
    uint8_t w[17]={127,0x72};x[0]=1;
    check(host_sim_dequant_gemv_mxfp4_wave32(w,x.data(),&y,1,32)&&y==1.f,
      "MXFP4 low-half code");
    x[0]=0;x[16]=1;
    check(host_sim_dequant_gemv_mxfp4_wave32(w,x.data(),&y,1,32)&&y==6.f,
      "MXFP4 high-half code");
    x[16]=0;
  }
}

void test_nan_inf_zero_scale_edge_cases() {
  const uint32_t M = 4u;
  const uint32_t K = 512u; // 2 super-blocks (Q4_K/IQ3) or 16 blocks (MXFP4)

  // Activation vector with NaN, +Inf, -Inf mixed with normal values.
  std::vector<float> x = make_random_x(K, 999u);
  x[0] = std::numeric_limits<float>::quiet_NaN();
  x[17] = std::numeric_limits<float>::infinity();
  x[255] = -std::numeric_limits<float>::infinity();
  x[300] = std::numeric_limits<float>::quiet_NaN();

  // 1. Q4_K: row 0 = zero scale/min, row 1 = FP16 NaN scale, row 2 = FP16 +Inf scale, row 3 = normal
  {
    auto w = make_random_q4k(M, K, 1001u);
    const size_t row_bytes = 2u * kQ4KBytesPerBlock;
    // Row 0: both blocks d=0, dmin=0
    store_le_u16(w.data() + 0u * row_bytes + 0u, 0x0000u);
    store_le_u16(w.data() + 0u * row_bytes + 2u, 0x0000u);
    store_le_u16(w.data() + 0u * row_bytes + kQ4KBytesPerBlock + 0u, 0x8000u); // -0.0
    store_le_u16(w.data() + 0u * row_bytes + kQ4KBytesPerBlock + 2u, 0x0000u);
    // Row 1: FP16 NaN d and dmin
    store_le_u16(w.data() + 1u * row_bytes + 0u, 0x7E00u);
    store_le_u16(w.data() + 1u * row_bytes + 2u, 0x7E00u);
    store_le_u16(w.data() + 1u * row_bytes + kQ4KBytesPerBlock + 0u, 0x7E01u);
    store_le_u16(w.data() + 1u * row_bytes + kQ4KBytesPerBlock + 2u, 0xFE00u);
    // Row 2: FP16 +Inf / -Inf scales
    store_le_u16(w.data() + 2u * row_bytes + 0u, 0x7C00u);
    store_le_u16(w.data() + 2u * row_bytes + 2u, 0xFC00u);
    store_le_u16(w.data() + 2u * row_bytes + kQ4KBytesPerBlock + 0u, 0xFC00u);
    store_le_u16(w.data() + 2u * row_bytes + kQ4KBytesPerBlock + 2u, 0x7C00u);

    std::vector<float> y(M, -1.0f);
    std::vector<double> ref;
    check(host_sim_dequant_gemv_q4k_wave32(w.data(), x.data(), y.data(), M, K), "Q4_K edge exec");
    ref_fp64_q4k_gemv(w.data(), x.data(), ref, M, K);
    check(y[0] == 0.0f && y[1] == 0.0f && y[2] == 0.0f, "Q4_K zero/NaN/Inf scales yield 0.0f");
    verify_against_fp64(y, ref, 1e-4, 1e-3, "Q4_K NaN/Inf/zero-scale");
  }

  // 2. IQ3_XXS & IQ3_XS: zero, NaN, Inf scales + non-finite x
  for (Iq3Variant v : {Iq3Variant::IQ3_XXS, Iq3Variant::IQ3_XS}) {
    const uint32_t blk_bytes = (v == Iq3Variant::IQ3_XXS) ? kIq3XxsBytesPerBlock : kIq3SBytesPerBlock;
    auto w = make_random_iq3(M, K, v, 1002u + static_cast<uint32_t>(v));
    const size_t row_bytes = 2u * blk_bytes;
    store_le_u16(w.data() + 0u * row_bytes, 0x0000u);
    store_le_u16(w.data() + 0u * row_bytes + blk_bytes, 0x8000u);
    store_le_u16(w.data() + 1u * row_bytes, 0x7E00u);
    store_le_u16(w.data() + 1u * row_bytes + blk_bytes, 0x7E00u);
    store_le_u16(w.data() + 2u * row_bytes, 0x7C00u);
    store_le_u16(w.data() + 2u * row_bytes + blk_bytes, 0xFC00u);

    std::vector<float> y(M, -1.0f);
    std::vector<double> ref;
    check(host_sim_dequant_gemv_iq3_wave32(w.data(), x.data(), y.data(), M, K, v),
          "IQ3 edge exec");
    ref_fp64_iq3_gemv(w.data(), x.data(), ref, M, K, v);
    check(y[0] == 0.0f && y[1] == 0.0f && y[2] == 0.0f, "IQ3 zero/NaN/Inf scales yield 0.0f");
    verify_against_fp64(y, ref, 1e-4, 1e-3,
                        (v == Iq3Variant::IQ3_XXS) ? "IQ3_XXS NaN/Inf/zero-scale"
                                                   : "IQ3_XS NaN/Inf/zero-scale");
  }

  // 3. MXFP4: E8M0=255 (NaN), E8M0=0 (2^-127 subnormal), E8M0=254 (huge scale), non-finite x
  {
    auto w = make_random_mxfp4(M, K, 1005u);
    const uint32_t num_blocks = K / kMxfp4BlockElems;
    const size_t row_bytes = static_cast<size_t>(num_blocks) * kMxfp4BlockBytes;
    // Row 0: all E8M0=255 (NaN) -> exact 0.0f
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      w[0u * row_bytes + b * kMxfp4BlockBytes] = 255u;
    }
    // Row 1: all E8M0=0 (subnormal 2^-127)
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      w[1u * row_bytes + b * kMxfp4BlockBytes] = 0u;
    }
    // Row 2: E8M0=254 (2^127) with normal x -> should remain finite (guarded if overflow)
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      w[2u * row_bytes + b * kMxfp4BlockBytes] = 254u;
    }

    std::vector<float> y(M, -1.0f);
    std::vector<double> ref;
    check(host_sim_dequant_gemv_mxfp4_wave32(w.data(), x.data(), y.data(), M, K),
          "MXFP4 edge exec");
    ref_fp64_mxfp4_gemv(w.data(), x.data(), ref, M, K);
    check(y[0] == 0.0f, "MXFP4 E8M0=255 yields 0.0f");
    check(std::isfinite(y[1]) && std::isfinite(y[2]) && std::isfinite(y[3]),
          "MXFP4 subnormal/huge/mixed rows remain finite");
    check(std::fabs(static_cast<double>(y[3]) - ref[3]) <= 1e-3 + 1e-4 * std::fabs(ref[3]),
          "MXFP4 mixed non-finite x row matches FP64 reference");
    std::cout << "[PASS] MXFP4 NaN(E8M0=255)/subnormal(E8M0=0)/huge/non-finite-x\n";
  }

  // 4. Custom codec dispatch contract: invalid registrations, unregistered lookup, NaN-injecting unpacker
  {
    CustomQuantDispatchTable table{};
    check(!register_custom_quant_codec(table, 12u, 32u, 16u, &unpack_custom_ternary_block),
          "Reject custom codec ID below CustomBase");
    check(!register_custom_quant_codec(table, 1001u, 0u, 16u, &unpack_custom_ternary_block),
          "Reject zero block_elems");
    check(!register_custom_quant_codec(table, 1001u, 512u, 16u, &unpack_custom_ternary_block),
          "Reject block_elems > 256");
    check(!register_custom_quant_codec(table, 1001u, 32u, 16u, nullptr),
          "Reject null unpack_fn");

    const uint16_t nan_codec = static_cast<uint16_t>(QuantCodecId::CustomBase) + 1u;
    check(register_custom_quant_codec(table, nan_codec, 32u, 4u, &unpack_custom_nan_injector),
          "Register NaN-injecting custom codec");
    check(lookup_custom_quant_codec(table, nan_codec) != nullptr, "Lookup registered custom codec");
    check(lookup_custom_quant_codec(table, nan_codec + 1u) == nullptr,
          "Lookup unregistered codec returns nullptr");

    std::vector<uint8_t> dummy_w(static_cast<size_t>(M) * (K / 32u) * 4u, 0u);
    std::vector<float> y(M, -1.0f);
    check(host_sim_dequant_gemv_custom_wave32(dummy_w.data(), x.data(), y.data(), M, K, nan_codec,
                                              table),
          "Custom NaN-injecting codec exec");
    for (uint32_t r = 0u; r < M; ++r) {
      check(std::isfinite(y[r]), "Custom NaN/Inf weights sanitized to finite output");
    }
    check(!host_sim_dequant_gemv_custom_wave32(dummy_w.data(), x.data(), y.data(), M, K,
                                               nan_codec + 99u, table),
          "Unregistered custom codec fails cleanly");
    std::cout << "[PASS] CustomQuantUnpackFn dispatch contract & NaN/Inf guard\n";
  }
}

} // namespace

int main() {
  test_nemochonk_95b_shapes();
  test_iq3_s_m_and_iq2_xs();
  test_nan_inf_zero_scale_edge_cases();
  test_known_gguf_blocks();

  if (g_failures != 0) {
    std::cerr << "FAILED with " << g_failures << " error(s).\n";
    return 1;
  }
  std::cout << "ALL DEQUANT-GEMV TESTS PASSED.\n";
  return 0;
}
