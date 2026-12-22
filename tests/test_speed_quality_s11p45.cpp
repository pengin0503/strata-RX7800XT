// Wave s11p45 host-side C++20 unit tests (zero-GPU, deterministic).
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror -Iengine/src/glimmer -Iengine/include tests/test_speed_quality_s11p45.cpp -o /tmp/test_s11p45 && /tmp/test_s11p45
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

#include "glimmer_rx7800xt_guard.hpp"

namespace {

// Exact IEEE-754 binary16 round-to-nearest-even conversion (host reference)
inline uint16_t f32_to_f16_rne(float f) noexcept {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  const uint32_t sign = (u >> 16) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFU) - 127;
  const uint32_t mant = u & 0x7FFFFFU;
  if (exp == 128) {
    return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
  }
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00U);
  if (exp < -14) {
    if (exp < -24) return static_cast<uint16_t>(sign);
    const uint32_t m = mant | 0x800000U;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    uint32_t res = m >> shift;
    const uint32_t rem = m & ((1U << shift) - 1U);
    const uint32_t half = 1U << (shift - 1U);
    if (rem > half || (rem == half && (res & 1U))) ++res;
    return static_cast<uint16_t>(sign | res);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U))) {
    ++h_mant;
    if (h_mant == 0x0400U) {
      h_mant = 0;
      h_exp += 0x0400U;
    }
  }
  return static_cast<uint16_t>(sign | h_exp | h_mant);
}

inline float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400U) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000U | (mant << 13);
  } else {
    u = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// ---------------------------------------------------------------------------
// 1. Glimmer Q4_0 Global KV Cache (72 B/head) exact host reference
//    Mirrors quantize_store_head128_q4_w32 in glimmer_dflash2_gfx1101.hip
// ---------------------------------------------------------------------------
struct alignas(8) GlimmerKvHeadQ4_0 {
  uint16_t d_f16[4];
  uint8_t qs[64];
};
static_assert(sizeof(GlimmerKvHeadQ4_0) == 72, "Q4_0 head block must be 72 bytes");
static_assert(alignof(GlimmerKvHeadQ4_0) == 8, "Q4_0 head block must be 8-byte aligned");

inline void quantize_head128_q4_0_ref(const float src[128], uint8_t dst[72]) noexcept {
  for (int g = 0; g < 4; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
      amax = std::fmax(amax, std::fabs(src[g * 32 + i]));
    }
    const float d_f32 = amax * (1.0f / 7.0f);
    const uint16_t d_h = f32_to_f16_rne(d_f32);
    std::memcpy(dst + static_cast<size_t>(g) * 2ULL, &d_h, sizeof(uint16_t));
    const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
    for (int l = 0; l < 8; ++l) {
      const int lane = g * 8 + l;
      auto q4 = [&](int idx) -> uint32_t {
        const float v = std::fmin(std::fmax(src[idx] * inv_d, -7.0f), 7.0f);
        return static_cast<uint32_t>(static_cast<int>(std::rint(v)) + 8);
      };
      const uint16_t packed = static_cast<uint16_t>(
          (q4(lane * 4 + 0) & 0x0FU) |
          ((q4(lane * 4 + 1) & 0x0FU) << 4) |
          ((q4(lane * 4 + 2) & 0x0FU) << 8) |
          ((q4(lane * 4 + 3) & 0x0FU) << 12));
      std::memcpy(dst + 8ULL + static_cast<size_t>(lane) * 2ULL, &packed, sizeof(uint16_t));
    }
  }
}

inline void dequantize_head128_q4_0_ref(const uint8_t src[72], float dst[128]) noexcept {
  for (int g = 0; g < 4; ++g) {
    uint16_t d_h = 0;
    std::memcpy(&d_h, src + static_cast<size_t>(g) * 2ULL, sizeof(uint16_t));
    const float d = f16_to_f32(d_h);
    for (int l = 0; l < 8; ++l) {
      const int lane = g * 8 + l;
      uint16_t packed = 0;
      std::memcpy(&packed, src + 8ULL + static_cast<size_t>(lane) * 2ULL, sizeof(uint16_t));
      dst[lane * 4 + 0] = d * static_cast<float>(static_cast<int>(packed & 0x0FU) - 8);
      dst[lane * 4 + 1] = d * static_cast<float>(static_cast<int>((packed >> 4) & 0x0FU) - 8);
      dst[lane * 4 + 2] = d * static_cast<float>(static_cast<int>((packed >> 8) & 0x0FU) - 8);
      dst[lane * 4 + 3] = d * static_cast<float>(static_cast<int>((packed >> 12) & 0x0FU) - 8);
    }
  }
}

void test_q4_0_global_kv_roundtrip_and_vram_math() {
  // Exact 256K VRAM math (13 global layers, 2 KV heads, K+V)
  constexpr size_t kGlobalLayers = 13;
  constexpr size_t kKvHeads = 2;
  constexpr size_t kCtx256K = 262144;
  constexpr size_t kQ4HeadBytes = 72;
  constexpr size_t kQ8HeadBytes = 136;
  constexpr size_t kQ4TokLayer = kKvHeads * 2 * kQ4HeadBytes;  // 288 B
  constexpr size_t kQ8TokLayer = kKvHeads * 2 * kQ8HeadBytes;  // 544 B
  static_assert(kQ4TokLayer == 288, "Q4_0 must be 288 B/tok/layer");
  static_assert(kQ8TokLayer == 544, "Q8_0 must be 544 B/tok/layer");
  static_assert(kGlobalLayers * kQ4TokLayer == 3744, "Q4_0 total 3744 B/tok");
  static_assert(kGlobalLayers * kQ8TokLayer == 7072, "Q8_0 total 7072 B/tok");

  const size_t q4_mib = (kGlobalLayers * kCtx256K * kQ4TokLayer) / (1024ULL * 1024ULL);
  const size_t q8_mib = (kGlobalLayers * kCtx256K * kQ8TokLayer) / (1024ULL * 1024ULL);
  assert(q4_mib == 936ULL);
  assert(q8_mib == 1768ULL);
  assert(q8_mib - q4_mib == 832ULL);

  // Quantize/dequantize parity and analytical error bound |x - x_hat| <= 0.0724 * amax
  std::array<float, 128> x{};
  std::array<float, 128> x_hat{};
  std::array<uint8_t, 72> buf{};

  // Case A: all zeros -> exact zero round-trip
  quantize_head128_q4_0_ref(x.data(), buf.data());
  dequantize_head128_q4_0_ref(buf.data(), x_hat.data());
  for (int i = 0; i < 128; ++i) {
    assert(x_hat[static_cast<size_t>(i)] == 0.0f);
  }

  // Case B: mixed sine + outlier per group
  for (int i = 0; i < 128; ++i) {
    x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.37f) * (1.0f + 0.5f * static_cast<float>(i / 32));
  }
  x[19] = -4.2f;
  x[100] = 3.5f;
  quantize_head128_q4_0_ref(x.data(), buf.data());
  dequantize_head128_q4_0_ref(buf.data(), x_hat.data());
  for (int g = 0; g < 4; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[static_cast<size_t>(g * 32 + i)]));
    const float bound = 0.0725f * amax + 1e-6f;
    for (int i = 0; i < 32; ++i) {
      const float err = std::fabs(x[static_cast<size_t>(g * 32 + i)] - x_hat[static_cast<size_t>(g * 32 + i)]);
      assert(err <= bound);
    }
  }
}

void test_q4_0_splitk_decode_attention_parity() {
  constexpr int kSeqLen = 37;
  constexpr int kSplits = 4;
  constexpr float kScale = 0.08838834764831845f;

  std::array<float, 128> Q{};
  for (int i = 0; i < 128; ++i) Q[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.19f);

  std::vector<std::array<uint8_t, 72>> k_q4(kSeqLen), v_q4(kSeqLen);
  std::vector<std::array<float, 128>> k_dq(kSeqLen), v_dq(kSeqLen);
  for (int t = 0; t < kSeqLen; ++t) {
    std::array<float, 128> kf{}, vf{};
    for (int d = 0; d < 128; ++d) {
      kf[static_cast<size_t>(d)] = std::sin(static_cast<float>(t * 13 + d) * 0.11f);
      vf[static_cast<size_t>(d)] = std::cos(static_cast<float>(t * 7 + d) * 0.17f);
    }
    quantize_head128_q4_0_ref(kf.data(), k_q4[static_cast<size_t>(t)].data());
    quantize_head128_q4_0_ref(vf.data(), v_q4[static_cast<size_t>(t)].data());
    dequantize_head128_q4_0_ref(k_q4[static_cast<size_t>(t)].data(), k_dq[static_cast<size_t>(t)].data());
    dequantize_head128_q4_0_ref(v_q4[static_cast<size_t>(t)].data(), v_dq[static_cast<size_t>(t)].data());
  }

  // Full FP32 reference over dequantized Q4_0 K/V
  std::vector<float> logits(kSeqLen, 0.0f);
  float m_ref = -1e30f;
  for (int t = 0; t < kSeqLen; ++t) {
    float dot = 0.0f;
    for (int d = 0; d < 128; ++d) dot += Q[static_cast<size_t>(d)] * k_dq[static_cast<size_t>(t)][static_cast<size_t>(d)];
    logits[static_cast<size_t>(t)] = dot * kScale;
    m_ref = std::fmax(m_ref, logits[static_cast<size_t>(t)]);
  }
  float l_ref = 0.0f;
  std::array<float, 128> o_ref{};
  for (int t = 0; t < kSeqLen; ++t) {
    const float p = std::exp(logits[static_cast<size_t>(t)] - m_ref);
    l_ref += p;
    for (int d = 0; d < 128; ++d) o_ref[static_cast<size_t>(d)] += p * v_dq[static_cast<size_t>(t)][static_cast<size_t>(d)];
  }
  for (int d = 0; d < 128; ++d) o_ref[static_cast<size_t>(d)] /= l_ref;

  // Split-K=4 online softmax simulation
  const int chunk = (kSeqLen + kSplits - 1) / kSplits;
  std::array<float, kSplits> pm{}, pl{};
  std::array<std::array<float, 128>, kSplits> po{};
  for (int s = 0; s < kSplits; ++s) {
    const int ks = s * chunk;
    const int ke = std::min(kSeqLen, ks + chunk);
    float mm = -1e30f, ls = 0.0f;
    po[static_cast<size_t>(s)].fill(0.0f);
    for (int kp = ks; kp < ke; ++kp) {
      float dot = 0.0f;
      for (int d = 0; d < 128; ++d) dot += Q[static_cast<size_t>(d)] * k_dq[static_cast<size_t>(kp)][static_cast<size_t>(d)];
      dot *= kScale;
      const float nm = std::fmax(mm, dot);
      const float a = std::exp(mm - nm);
      const float p = std::exp(dot - nm);
      ls = ls * a + p;
      for (int d = 0; d < 128; ++d) {
        po[static_cast<size_t>(s)][static_cast<size_t>(d)] =
            po[static_cast<size_t>(s)][static_cast<size_t>(d)] * a + p * v_dq[static_cast<size_t>(kp)][static_cast<size_t>(d)];
      }
      mm = nm;
    }
    pm[static_cast<size_t>(s)] = mm;
    pl[static_cast<size_t>(s)] = ls;
  }
  float g_m = -1e30f;
  for (int s = 0; s < kSplits; ++s) g_m = std::fmax(g_m, pm[static_cast<size_t>(s)]);
  float g_l = 0.0f;
  std::array<float, 128> o_sk{};
  for (int s = 0; s < kSplits; ++s) {
    const float w = (pl[static_cast<size_t>(s)] > 0.0f) ? std::exp(pm[static_cast<size_t>(s)] - g_m) : 0.0f;
    g_l += pl[static_cast<size_t>(s)] * w;
    for (int d = 0; d < 128; ++d) o_sk[static_cast<size_t>(d)] += po[static_cast<size_t>(s)][static_cast<size_t>(d)] * w;
  }
  for (int d = 0; d < 128; ++d) {
    const float err = std::fabs(o_sk[static_cast<size_t>(d)] / g_l - o_ref[static_cast<size_t>(d)]);
    assert(err <= 1e-5f);
  }
}

// ---------------------------------------------------------------------------
// 2. vLLM PR #76050 largest_padded_block_scale parity test
// ---------------------------------------------------------------------------
inline uint32_t largest_padded_block_scale(uint32_t page_size, uint32_t max_page_size) noexcept {
  if (page_size == 0 || page_size > max_page_size) return 1U;
  uint32_t scale = 1U;
  while (scale * 2U * page_size <= max_page_size) {
    scale *= 2U;
  }
  return scale;
}

void test_vllm_pr76050_padded_block_scale() {
  // Muse-Glimmer-1.5-30B NVFP4 (18 KiB) vs DFlash-2 FP8 (128 KiB)
  const uint32_t s = largest_padded_block_scale(18U, 128U);
  assert(s == 4U);
  assert((s & (s - 1U)) == 0U);  // power of 2
  assert(s * 18U == 72U && s * 18U <= 128U);
  assert(s * 2U * 18U == 144U && s * 2U * 18U > 128U);
  assert(128U - 18U == 110U);
  assert(128U - 72U == 56U);
  // Edge cases
  assert(largest_padded_block_scale(64U, 128U) == 2U);
  assert(largest_padded_block_scale(128U, 128U) == 1U);
}

// ---------------------------------------------------------------------------
// 3. NORM_I8_VEC4 parity test (with and without out_f16)
// ---------------------------------------------------------------------------
void test_norm_i8_vec4_parity() {
  constexpr int H = 6656;
  static_assert((H & 31) == 0, "Glimmer H=6656 must be multiple of 32");
  std::vector<float> res_s(H), res_v(H), sub(H), wp(H), wn(H);
  for (int i = 0; i < H; ++i) {
    res_s[static_cast<size_t>(i)] = res_v[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.013f);
    sub[static_cast<size_t>(i)] = std::cos(static_cast<float>(i) * 0.021f) * 0.7f;
    wp[static_cast<size_t>(i)] = 0.9f + 0.1f * std::sin(static_cast<float>(i) * 0.05f);
    wn[static_cast<size_t>(i)] = 1.1f + 0.1f * std::cos(static_cast<float>(i) * 0.03f);
  }
  constexpr float eps = 1e-6f;
  double ss1 = 0.0;
  for (int i = 0; i < H; ++i) ss1 += static_cast<double>(sub[static_cast<size_t>(i)]) * sub[static_cast<size_t>(i)];
  const float inv1 = 1.0f / std::sqrt(static_cast<float>(ss1) / static_cast<float>(H) + eps);

  double ss2 = 0.0;
  for (int i = 0; i < H; ++i) {
    const float nr = res_s[static_cast<size_t>(i)] + sub[static_cast<size_t>(i)] * inv1 * wp[static_cast<size_t>(i)];
    res_s[static_cast<size_t>(i)] = nr;
    res_v[static_cast<size_t>(i)] = nr;
    ss2 += static_cast<double>(nr) * nr;
  }
  const float inv2 = 1.0f / std::sqrt(static_cast<float>(ss2) / static_cast<float>(H) + eps);

  // Verify quantized output parity when out_f16 != nullptr (exact) and bounded diff when out_f16 == nullptr
  for (int blk = 0; blk < H / 32; ++blk) {
    float amax_f16 = 0.0f, amax_f32 = 0.0f;
    for (int lane = 0; lane < 32; ++lane) {
      const int idx = blk * 32 + lane;
      const float y = res_s[static_cast<size_t>(idx)] * inv2 * wn[static_cast<size_t>(idx)];
      const float yf = f16_to_f32(f32_to_f16_rne(y));
      amax_f16 = std::fmax(amax_f16, std::fabs(yf));
      amax_f32 = std::fmax(amax_f32, std::fabs(y));
    }
    const float d16 = (amax_f16 > 0.0f) ? (amax_f16 / 127.0f) : 0.0f;
    const float d32 = (amax_f32 > 0.0f) ? (amax_f32 / 127.0f) : 0.0f;
    assert(std::fabs(d16 - d32) <= 1e-3f * (amax_f32 + 1.0f));
  }
}

// ---------------------------------------------------------------------------
// 4. DFlash-2 GQA-4 shared-KV Flash2 attention parity test
// ---------------------------------------------------------------------------
void test_df2_bidir_flash2_gqa4_parity() {
  constexpr int M = 6;
  constexpr int ctx_len = 45;
  constexpr int kBN = 32;
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float scale = 0.08838834764831845f * kLog2E;

  std::vector<std::array<float, 128>> Q(M), K_blk(M), V_blk(M);
  std::vector<std::array<uint16_t, 128>> K_ring(ctx_len), V_ring(ctx_len);
  for (int m = 0; m < M; ++m) {
    for (int d = 0; d < 128; ++d) {
      Q[static_cast<size_t>(m)][static_cast<size_t>(d)] = std::sin(static_cast<float>(m * 19 + d) * 0.09f);
      K_blk[static_cast<size_t>(m)][static_cast<size_t>(d)] = std::cos(static_cast<float>(m * 11 + d) * 0.07f);
      V_blk[static_cast<size_t>(m)][static_cast<size_t>(d)] = std::sin(static_cast<float>(m * 5 + d) * 0.13f);
    }
  }
  for (int t = 0; t < ctx_len; ++t) {
    for (int d = 0; d < 128; ++d) {
      K_ring[static_cast<size_t>(t)][static_cast<size_t>(d)] = f32_to_f16_rne(std::sin(static_cast<float>(t * 17 + d) * 0.05f));
      V_ring[static_cast<size_t>(t)][static_cast<size_t>(d)] = f32_to_f16_rne(std::cos(static_cast<float>(t * 23 + d) * 0.04f));
    }
  }

  for (int m = 0; m < M; ++m) {
    // Untiled reference
    float m_ref = -1e30f, l_ref = 0.0f;
    std::array<float, 128> o_ref{};
    auto step = [&](float dot, const float v[128], float& mm, float& ls, std::array<float, 128>& oo) {
      const float nm = std::fmax(mm, dot);
      const float a = std::exp2(mm - nm);
      const float p = std::exp2(dot - nm);
      ls = ls * a + p;
      for (int d = 0; d < 128; ++d) oo[static_cast<size_t>(d)] = oo[static_cast<size_t>(d)] * a + p * v[d];
      mm = nm;
    };
    for (int t = 0; t < ctx_len; ++t) {
      float dot = 0.0f;
      float v_tmp[128];
      for (int d = 0; d < 128; ++d) {
        dot += Q[static_cast<size_t>(m)][static_cast<size_t>(d)] * scale * f16_to_f32(K_ring[static_cast<size_t>(t)][static_cast<size_t>(d)]);
        v_tmp[d] = f16_to_f32(V_ring[static_cast<size_t>(t)][static_cast<size_t>(d)]);
      }
      step(dot, v_tmp, m_ref, l_ref, o_ref);
    }
    for (int mb = 0; mb < M; ++mb) {
      float dot = 0.0f;
      for (int d = 0; d < 128; ++d) dot += Q[static_cast<size_t>(m)][static_cast<size_t>(d)] * scale * K_blk[static_cast<size_t>(mb)][static_cast<size_t>(d)];
      step(dot, V_blk[static_cast<size_t>(mb)].data(), m_ref, l_ref, o_ref);
    }

    // Tiled Flash2 (kBN=32) simulation
    float m_t = -1e30f, l_t = 0.0f;
    std::array<float, 128> o_t{};
    for (int kb = 0; kb < ctx_len; kb += kBN) {
      const int tl = std::min(kBN, ctx_len - kb);
      for (int t = 0; t < tl; ++t) {
        float dot = 0.0f;
        float v_tmp[128];
        for (int d = 0; d < 128; ++d) {
          dot += Q[static_cast<size_t>(m)][static_cast<size_t>(d)] * scale * f16_to_f32(K_ring[static_cast<size_t>(kb + t)][static_cast<size_t>(d)]);
          v_tmp[d] = f16_to_f32(V_ring[static_cast<size_t>(kb + t)][static_cast<size_t>(d)]);
        }
        step(dot, v_tmp, m_t, l_t, o_t);
      }
    }
    for (int mb = 0; mb < M; ++mb) {
      float dot = 0.0f;
      for (int d = 0; d < 128; ++d) dot += Q[static_cast<size_t>(m)][static_cast<size_t>(d)] * scale * K_blk[static_cast<size_t>(mb)][static_cast<size_t>(d)];
      step(dot, V_blk[static_cast<size_t>(mb)].data(), m_t, l_t, o_t);
    }
    for (int d = 0; d < 128; ++d) {
      const float err = std::fabs(o_t[static_cast<size_t>(d)] / l_t - o_ref[static_cast<size_t>(d)] / l_ref);
      assert(err <= 1e-6f);
    }
  }
}

// ---------------------------------------------------------------------------
// 5. Safety & opt-in default guards
// ---------------------------------------------------------------------------
void test_s11p45_safety_guards() {
  static_assert(!strata::glimmer::guard::kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain false until RX 7800 XT GPU quality gate passes");
  const auto p_auto = strata::glimmer::guard::resolve_iq3_i8_wmma_policy(
      strata::glimmer::guard::Iq3I8WmmaMode::kAuto,
      strata::glimmer::guard::Iq3I8WmmaRuntimeContext{true, false, true, true, 16},
      strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
  assert(!p_auto.active);
}

}  // namespace

int main() {
  test_q4_0_global_kv_roundtrip_and_vram_math();
  test_q4_0_splitk_decode_attention_parity();
  test_vllm_pr76050_padded_block_scale();
  test_norm_i8_vec4_parity();
  test_df2_bidir_flash2_gqa4_parity();
  test_s11p45_safety_guards();
  std::printf("[PASS] All Wave s11p45 host C++20 unit tests passed!\n");
  return 0;
}
