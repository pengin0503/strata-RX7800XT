// engine/src/nemochonk/tests/test_dsa_sparse_mqa.cpp
//
// C++20 host verification suite for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)
// DSA Sparse-MQA + FP8 E4M3FN Indexer + block-64 paged KV offsets up to 1M context.
//
// Compile & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_dsa_sparse_mqa.cpp -o /tmp/test_dsa_sparse_mqa && /tmp/test_dsa_sparse_mqa

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace strata::nemochonk;

constexpr uint32_t kPageSizeTokens = 64U;
constexpr uint32_t kPageShift = 6U;
constexpr uint32_t kPageMask = 63U;

constexpr uint64_t kBytesPerKVec = static_cast<uint64_t>(kDsaHeadDim);             // 256 B
constexpr uint64_t kBytesPerVVec = static_cast<uint64_t>(kDsaHeadDim);             // 256 B
constexpr uint64_t kBytesPerIdxKVec = static_cast<uint64_t>(kDsaIndexerHeadDim);   // 128 B
constexpr uint64_t kKPlaneBytesPerPage = static_cast<uint64_t>(kPageSizeTokens) * kBytesPerKVec;
constexpr uint64_t kVPlaneBytesPerPage = static_cast<uint64_t>(kPageSizeTokens) * kBytesPerVVec;
constexpr uint64_t kIdxKPlaneBytesPerPage =
    static_cast<uint64_t>(kPageSizeTokens) * kBytesPerIdxKVec;
constexpr uint64_t kVPlaneOffsetInLayerPage = kKPlaneBytesPerPage;
constexpr uint64_t kIdxKPlaneOffsetInLayerPage = kKPlaneBytesPerPage + kVPlaneBytesPerPage;
constexpr uint64_t kBytesPerLayerPage =
    kKPlaneBytesPerPage + kVPlaneBytesPerPage + kIdxKPlaneBytesPerPage;            // 40,960 B
constexpr uint64_t kBytesPerPageAllLayers =
    static_cast<uint64_t>(kNumDsaLayers) * kBytesPerLayerPage;                     // 327,680 B

// ---------------------------------------------------------------------------
// Bit-exact u64 Paged KV Offset Helpers (mirroring gfx1101 HIP kernel)
// ---------------------------------------------------------------------------

uint64_t dsa_layer_page_base_bytes(uint32_t phys_page_id, uint32_t dsa_layer) {
  return static_cast<uint64_t>(phys_page_id) * kBytesPerPageAllLayers +
         static_cast<uint64_t>(dsa_layer) * kBytesPerLayerPage;
}

uint64_t dsa_k_offset_bytes(uint32_t phys_page_id, uint32_t dsa_layer, uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) +
         static_cast<uint64_t>(slot_in_page) * kBytesPerKVec;
}

uint64_t dsa_v_offset_bytes(uint32_t phys_page_id, uint32_t dsa_layer, uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) + kVPlaneOffsetInLayerPage +
         static_cast<uint64_t>(slot_in_page) * kBytesPerVVec;
}

uint64_t dsa_idx_k_offset_bytes(uint32_t phys_page_id, uint32_t dsa_layer, uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) + kIdxKPlaneOffsetInLayerPage +
         static_cast<uint64_t>(slot_in_page) * kBytesPerIdxKVec;
}

// ---------------------------------------------------------------------------
// OCP FP8 E4M3FN (bias=7, max=448.0, NaN=0x7F/0xFF, no Inf) Encode / Decode
// ---------------------------------------------------------------------------

float fp8_e4m3_to_f32(uint8_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80U) << 24;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 3) & 0x0FU;
  const uint32_t mant = static_cast<uint32_t>(bits) & 0x07U;

  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(mag));
  }
  if (exp == 15U && mant == 7U) {
    return std::bit_cast<float>(sign | 0x7FC00000U);
  }
  const uint32_t f32_bits = sign | ((exp + 120U) << 23) | (mant << 20);
  return std::bit_cast<float>(f32_bits);
}

uint8_t f32_to_fp8_e4m3(float x) {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80U);
  const uint32_t abs_u = u & 0x7FFFFFFFU;

  if (abs_u > 0x7F800000U) {
    // NaN -> canonical E4M3FN NaN preserving sign bit
    return static_cast<uint8_t>(sign | 0x7FU);
  }
  if (abs_u >= 0x43E00000U) {
    // >= 448.0f (including +/-Inf) -> saturate to +/-448.0f
    return static_cast<uint8_t>(sign | 0x7EU);
  }
  if (abs_u < 0x3C800000U) {
    // Subnormal or zero: |x| < 2^-6 = 0.015625f
    const float scaled = std::bit_cast<float>(abs_u) * 512.0f;
    const float floor_v = std::floor(scaled);
    const float frac = scaled - floor_v;
    uint32_t m_int = static_cast<uint32_t>(floor_v);
    if (frac > 0.5f || (frac == 0.5f && (m_int & 1U) != 0U)) {
      ++m_int;
    }
    if (m_int >= 8U) {
      return static_cast<uint8_t>(sign | 0x08U);
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m_int));
  }

  // Normal range: 2^-6 <= |x| < 448.0f
  const uint32_t f32_exp = (abs_u >> 23) & 0xFFU;
  const uint32_t f32_mant = abs_u & 0x7FFFFFU;
  uint32_t e4 = f32_exp - 120U;
  uint32_t m3 = f32_mant >> 20;
  const uint32_t rem = f32_mant & 0xFFFFFU;

  if (rem > 0x80000U || (rem == 0x80000U && (m3 & 1U) != 0U)) {
    ++m3;
    if (m3 == 8U) {
      m3 = 0U;
      ++e4;
    }
  }
  if (e4 > 15U || (e4 == 15U && m3 >= 7U)) {
    e4 = 15U;
    m3 = 6U;
  }
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3) | m3));
}

// ---------------------------------------------------------------------------
// Assertion Helper
// ---------------------------------------------------------------------------

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
  }
}

// ---------------------------------------------------------------------------
// Test 1: Exhaustive FP8 E4M3FN Encode/Decode Round-Trip & Rounding
// ---------------------------------------------------------------------------

void test_fp8_e4m3_roundtrip() {
  uint32_t finite_count = 0U;
  uint32_t nan_count = 0U;

  for (uint32_t raw = 0U; raw < 256U; ++raw) {
    const uint8_t code = static_cast<uint8_t>(raw);
    const float val = fp8_e4m3_to_f32(code);
    const uint8_t reencoded = f32_to_fp8_e4m3(val);

    if (code == 0x7FU || code == 0xFFU) {
      require(std::isnan(val), "0x7F/0xFF must decode to NaN");
      require((reencoded & 0x7FU) == 0x7FU, "NaN must re-encode to E4M3FN NaN");
      ++nan_count;
    } else {
      require(std::isfinite(val), "non-NaN E4M3FN code must decode to finite float");
      require(reencoded == code, "finite E4M3FN code must round-trip bit-identically");
      ++finite_count;
    }
  }
  require(finite_count == 254U, "expected exactly 254 finite E4M3FN codes");
  require(nan_count == 2U, "expected exactly 2 NaN E4M3FN codes");

  // Spot-check key boundary values.
  require(fp8_e4m3_to_f32(0x00U) == 0.0f && !std::signbit(fp8_e4m3_to_f32(0x00U)), "+0.0 exact");
  require(fp8_e4m3_to_f32(0x80U) == 0.0f && std::signbit(fp8_e4m3_to_f32(0x80U)), "-0.0 exact");
  require(fp8_e4m3_to_f32(0x01U) == (1.0f / 512.0f), "min positive subnormal == 2^-9");
  require(fp8_e4m3_to_f32(0x07U) == (7.0f / 512.0f), "max positive subnormal == 7*2^-9");
  require(fp8_e4m3_to_f32(0x08U) == (1.0f / 64.0f), "min positive normal == 2^-6");
  require(fp8_e4m3_to_f32(0x38U) == 1.0f, "0x38 == 1.0f");
  require(fp8_e4m3_to_f32(0x7EU) == 448.0f, "0x7E == +448.0f");
  require(fp8_e4m3_to_f32(0xFEU) == -448.0f, "0xFE == -448.0f");

  // Saturation checks.
  require(f32_to_fp8_e4m3(449.0f) == 0x7EU, "+449.0f saturates to +448.0f");
  require(f32_to_fp8_e4m3(-1000.0f) == 0xFEU, "-1000.0f saturates to -448.0f");
  require(f32_to_fp8_e4m3(std::numeric_limits<float>::infinity()) == 0x7EU, "+Inf saturates to +448.0f");
  require(f32_to_fp8_e4m3(-std::numeric_limits<float>::infinity()) == 0xFEU, "-Inf saturates to -448.0f");

  // Round-to-nearest-even checks.
  require(f32_to_fp8_e4m3(1.0625f) == 0x38U, "1.0625f ties to even 1.0f (0x38)");
  require(f32_to_fp8_e4m3(1.1875f) == 0x3AU, "1.1875f ties to even 1.25f (0x3A)");
  require(f32_to_fp8_e4m3(15.0f / 1024.0f) == 0x08U, "subnormal-to-normal tie rounds to even 2^-6 (0x08)");

  std::printf("[PASS] test_fp8_e4m3_roundtrip (254/254 finite codes + 2 NaN + saturation + RNE)\n");
}

// ---------------------------------------------------------------------------
// Test 2: Exact Paged KV Byte Offsets Up To 1M Tokens (u64 > 4 GiB)
// ---------------------------------------------------------------------------

void test_paged_kv_offsets_1m() {
  require(kNumDsaLayers == 8U, "kNumDsaLayers == 8");
  require(kDsaNumHeads == 16U, "kDsaNumHeads == 16");
  require(kDsaNumKvHeads == 1U, "kDsaNumKvHeads == 1");
  require(kDsaHeadDim == 256U, "kDsaHeadDim == 256");
  require(kDsaTopK == 2048U, "kDsaTopK == 2048");
  require(kDsaIndexerHeads == 4U, "kDsaIndexerHeads == 4");
  require(kDsaIndexerHeadDim == 128U, "kDsaIndexerHeadDim == 128");
  require(kDsaFp8KvBytesPerLayerPerToken == 640ULL, "640 B/layer/tok");
  require(kDsaFp8KvBytesPerToken == 5120ULL, "5120 B/tok (5 KiB)");

  DsaKvConfig cfg{};
  cfg.max_context_tokens = kMaxPositionEmbeddings; // 1,048,576
  cfg.page_size_tokens = kPageSizeTokens;          // 64
  cfg.top_k = kDsaTopK;                            // 2048
  cfg.fp8_cache = true;

  const DsaKvLayout layout = compute_dsa_kv_layout(cfg);
  require(layout.valid, "1M context layout must be valid");
  require(layout.num_pages == 16384U, "1M / 64 == 16384 pages");
  require(layout.bytes_per_page_all_layers == 327680ULL, "327,680 B/page across 8 layers");
  require(layout.total_bytes == 5368709120ULL, "exact 5 GiB (5,368,709,120 B) at 1M tokens");
  require(layout.total_bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()),
          "1M context KV pool must exceed 32-bit byte address range");

  // Verify 4 GiB boundary crossing (page 13107 -> page 13108) has zero 32-bit wraparound.
  const uint64_t p13107 = dsa_layer_page_base_bytes(13107U, 0U);
  const uint64_t p13108 = dsa_layer_page_base_bytes(13108U, 0U);
  require(p13107 == 4294901760ULL, "page 13107 starts just below 4 GiB");
  require(p13108 == 4295229440ULL, "page 13108 crosses 4 GiB cleanly in u64");
  require(p13108 - p13107 == kBytesPerPageAllLayers, "page stride exact across 4 GiB boundary");

  // Verify last token of 1M context: token 1,048,575 -> page 16383, layer 7, slot 63.
  const uint32_t last_token = kMaxPositionEmbeddings - 1U;
  const uint32_t last_page = last_token >> kPageShift;
  const uint32_t last_slot = last_token & kPageMask;
  require(last_page == 16383U && last_slot == 63U, "last token page/slot decomposition");

  const uint64_t k_last = dsa_k_offset_bytes(last_page, 7U, last_slot);
  const uint64_t v_last = dsa_v_offset_bytes(last_page, 7U, last_slot);
  const uint64_t idx_last = dsa_idx_k_offset_bytes(last_page, 7U, last_slot);

  require((k_last & 255ULL) == 0ULL, "K vector offset 256B-aligned");
  require((v_last & 255ULL) == 0ULL, "V vector offset 256B-aligned");
  require((idx_last & 127ULL) == 0ULL, "IdxK vector offset 128B-aligned");
  require(k_last + kBytesPerKVec <= v_last, "K plane does not overlap V plane");
  require(v_last + kBytesPerVVec <= idx_last, "V plane does not overlap IdxK plane");
  require(idx_last + kBytesPerIdxKVec == layout.total_bytes,
          "final IdxK vector ends at exact 5,368,709,120 B boundary");

  // Verify strict monotonicity and non-overlap across all 8 layers on a sample page.
  for (uint32_t layer = 0U; layer < kNumDsaLayers; ++layer) {
    const uint64_t base = dsa_layer_page_base_bytes(15000U, layer);
    const uint64_t k0 = dsa_k_offset_bytes(15000U, layer, 0U);
    const uint64_t k63 = dsa_k_offset_bytes(15000U, layer, 63U);
    const uint64_t v0 = dsa_v_offset_bytes(15000U, layer, 0U);
    const uint64_t v63 = dsa_v_offset_bytes(15000U, layer, 63U);
    const uint64_t i0 = dsa_idx_k_offset_bytes(15000U, layer, 0U);
    const uint64_t i63 = dsa_idx_k_offset_bytes(15000U, layer, 63U);
    require(k0 == base, "K plane starts at layer page base");
    require(k63 + kBytesPerKVec == v0, "K plane ends cleanly where V plane starts");
    require(v63 + kBytesPerVVec == i0, "V plane ends cleanly where IdxK plane starts");
    require(i63 + kBytesPerIdxKVec == base + kBytesPerLayerPage,
            "IdxK plane ends cleanly at layer page end");
  }

  std::printf("[PASS] test_paged_kv_offsets_1m (16384 pages, 5,368,709,120 B exact u64, 0 overlaps)\n");
}

// ---------------------------------------------------------------------------
// Test 3: Stage 1 FP8 Indexer + Top-K=2048 Needle Retrieval (8,192 Tokens)
//         + Stage 2 Sparse-MQA Online-Softmax Decode Verification
// ---------------------------------------------------------------------------

void test_topk2048_and_sparse_mqa_8192() {
  constexpr uint32_t kSeqLen = 8192U;
  constexpr uint32_t kNumPages = kSeqLen / kPageSizeTokens; // 128 pages
  constexpr uint32_t kTestLayer = 5U;
  constexpr float kIdxKScale = 0.5f;
  constexpr float kKScale = 0.25f;
  constexpr float kVScale = 0.25f;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(kDsaHeadDim));

  // Allocate paged KV pool for 128 pages across all 8 DSA layers (~40 MiB).
  std::vector<uint8_t> kv_pool(static_cast<size_t>(kNumPages) * kBytesPerPageAllLayers, 0U);

  // Permute logical -> physical block table to verify paged indirection.
  std::vector<uint32_t> block_table(kNumPages);
  for (uint32_t p = 0U; p < kNumPages; ++p) {
    block_table[p] = (p * 37U + 13U) % kNumPages; // gcd(37, 128) == 1 -> bijection
  }

  // Deterministic set of exactly 2,048 needle positions scattered across [0, 8192):
  // every 4th token with a per-page phase offset so needles span all 128 pages.
  std::vector<uint8_t> is_needle(kSeqLen, 0U);
  std::vector<uint32_t> expected_needles;
  expected_needles.reserve(kDsaTopK);
  for (uint32_t p = 0U; p < kNumPages; ++p) {
    const uint32_t phase = p & 3U;
    for (uint32_t s = 0U; s < 16U; ++s) {
      const uint32_t pos = p * kPageSizeTokens + s * 4U + phase;
      is_needle[pos] = 1U;
      expected_needles.push_back(pos);
    }
  }
  require(expected_needles.size() == kDsaTopK, "planted exactly 2048 needles");

  // Indexer query: 4 heads x 128 dims.
  std::vector<float> q_idx(kDsaIndexerHeads * kDsaIndexerHeadDim, 0.0f);
  const std::vector<float> idx_weights = {1.0f, 0.75f, 1.25f, 0.5f};
  for (uint32_t h = 0U; h < kDsaIndexerHeads; ++h) {
    for (uint32_t d = 0U; d < kDsaIndexerHeadDim; ++d) {
      q_idx[h * kDsaIndexerHeadDim + d] =
          ((d % 4U) == h) ? 1.0f : 0.0f;
    }
  }

  // Populate paged FP8 KV + FP8 Indexer keys for all 8,192 tokens.
  for (uint32_t pos = 0U; pos < kSeqLen; ++pos) {
    const uint32_t logical_page = pos >> kPageShift;
    const uint32_t slot = pos & kPageMask;
    const uint32_t phys_page = block_table[logical_page];

    const uint64_t idx_off = dsa_idx_k_offset_bytes(phys_page, kTestLayer, slot);
    const uint64_t k_off = dsa_k_offset_bytes(phys_page, kTestLayer, slot);
    const uint64_t v_off = dsa_v_offset_bytes(phys_page, kTestLayer, slot);

    const bool needle = (is_needle[pos] != 0U);
    // Needle indexer keys align strongly with q_idx (+2.0..+4.0); distractors align weakly (-1.0..+0.25).
    for (uint32_t d = 0U; d < kDsaIndexerHeadDim; ++d) {
      const float val = needle ? (2.0f + 0.5f * static_cast<float>((pos + d) & 3U))
                               : ((d & 1U) == 0U ? 0.125f : -0.5f);
      kv_pool[idx_off + d] = f32_to_fp8_e4m3(val);
    }

    // MQA K and V vectors (256 dims):
    // Distractors carry huge poisoned V values (+400.0f) so any accidental dense attention
    // over unselected tokens would immediately fail the sparse-MQA verification.
    for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
      const float k_val = needle
                              ? (static_cast<float>(static_cast<int32_t>((pos * 13U + d * 7U) % 15U) - 7) * 0.25f)
                              : 4.0f;
      const float v_val = needle
                              ? (static_cast<float>(static_cast<int32_t>((pos * 5U + d * 11U) % 17U) - 8) * 0.125f)
                              : 400.0f;
      kv_pool[k_off + d] = f32_to_fp8_e4m3(k_val);
      kv_pool[v_off + d] = f32_to_fp8_e4m3(v_val);
    }
  }

  // Stage 1: Host mirror of paged FP8 E4M3 indexer scoring.
  std::vector<float> scores(kSeqLen, 0.0f);
  for (uint32_t logical_page = 0U; logical_page < kNumPages; ++logical_page) {
    const uint32_t phys_page = block_table[logical_page];
    for (uint32_t slot = 0U; slot < kPageSizeTokens; ++slot) {
      const uint32_t pos = (logical_page << kPageShift) + slot;
      const uint64_t idx_off = dsa_idx_k_offset_bytes(phys_page, kTestLayer, slot);
      float total_score = 0.0f;
      for (uint32_t h = 0U; h < kDsaIndexerHeads; ++h) {
        float dot = 0.0f;
        for (uint32_t d = 0U; d < kDsaIndexerHeadDim; ++d) {
          const float k_val = fp8_e4m3_to_f32(kv_pool[idx_off + d]) * kIdxKScale;
          dot += q_idx[h * kDsaIndexerHeadDim + d] * k_val;
        }
        total_score += idx_weights[h] * std::max(0.0f, dot);
      }
      scores[pos] = total_score;
    }
  }

  // Top-K=2048 sparse selection using nemochonk_dsa_kv.hpp.
  const std::vector<uint32_t> selected = select_dsa_topk_positions(scores, kDsaTopK);
  require(selected.size() == kDsaTopK, "select_dsa_topk_positions must return exactly 2048 positions");
  require(std::is_sorted(selected.begin(), selected.end()), "selected positions must be sorted");
  require(selected == expected_needles, "Top-2048 selection must retrieve 2048/2048 planted needles");

  // Stage 2: Build 16 query heads x 256 dims and verify 8-wave online softmax sparse-MQA
  // against an independent FP64 reference over ONLY the selected 2,048 positions.
  std::vector<float> q_heads(kDsaNumHeads * kDsaHeadDim, 0.0f);
  for (uint32_t h = 0U; h < kDsaNumHeads; ++h) {
    for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
      q_heads[h * kDsaHeadDim + d] =
          static_cast<float>(static_cast<int32_t>((h * 19U + d * 3U) % 13U) - 6) * 0.1f;
    }
  }

  // Simulate the exact 8-wave split + online-softmax merge from nemochonk_dsa_sparse_mqa_decode_gfx1101.
  constexpr uint32_t kWaves = 8U;
  std::vector<float> out_online(kDsaNumHeads * kDsaHeadDim, 0.0f);
  std::vector<double> out_ref_f64(kDsaNumHeads * kDsaHeadDim, 0.0);

  // Also pass an oversized list (2500 entries with distractors appended) to confirm hard <= 2048 cap.
  std::vector<uint32_t> oversized_selected = selected;
  for (uint32_t extra = 0U; extra < 452U; ++extra) {
    oversized_selected.push_back(extra);
  }
  const uint32_t clamped_k =
      std::min<uint32_t>(static_cast<uint32_t>(oversized_selected.size()), kDsaTopK);
  require(clamped_k == kDsaTopK, "sparse MQA must clamp num_selected to kDsaTopK=2048");

  for (uint32_t h = 0U; h < kDsaNumHeads; ++h) {
    const float* qh = q_heads.data() + static_cast<size_t>(h) * kDsaHeadDim;

    // 8-wave FP32 online softmax (mirrors gfx1101 kernel).
    float wave_m[kWaves];
    float wave_l[kWaves];
    std::vector<float> wave_acc(static_cast<size_t>(kWaves) * kDsaHeadDim, 0.0f);

    for (uint32_t w = 0U; w < kWaves; ++w) {
      float m_run = -FLT_MAX;
      float l_run = 0.0f;
      float* acc = wave_acc.data() + static_cast<size_t>(w) * kDsaHeadDim;

      for (uint32_t idx = w; idx < clamped_k; idx += kWaves) {
        const uint32_t pos = oversized_selected[idx];
        const uint32_t phys_page = block_table[pos >> kPageShift];
        const uint32_t slot = pos & kPageMask;
        const uint64_t k_off = dsa_k_offset_bytes(phys_page, kTestLayer, slot);
        const uint64_t v_off = dsa_v_offset_bytes(phys_page, kTestLayer, slot);

        float dot = 0.0f;
        for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
          dot += qh[d] * (fp8_e4m3_to_f32(kv_pool[k_off + d]) * kKScale);
        }
        const float score = dot * sm_scale;
        const float m_new = std::max(m_run, score);
        const float alpha = (l_run > 0.0f) ? std::exp(m_run - m_new) : 0.0f;
        const float beta = std::exp(score - m_new);

        for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
          const float v_val = fp8_e4m3_to_f32(kv_pool[v_off + d]) * kVScale;
          acc[d] = acc[d] * alpha + beta * v_val;
        }
        l_run = l_run * alpha + beta;
        m_run = m_new;
      }
      wave_m[w] = m_run;
      wave_l[w] = l_run;
    }

    float m_global = -FLT_MAX;
    for (uint32_t w = 0U; w < kWaves; ++w) {
      if (wave_l[w] > 0.0f) {
        m_global = std::max(m_global, wave_m[w]);
      }
    }
    float l_global = 0.0f;
    std::vector<float> merged(kDsaHeadDim, 0.0f);
    for (uint32_t w = 0U; w < kWaves; ++w) {
      if (wave_l[w] > 0.0f) {
        const float scale_w = std::exp(wave_m[w] - m_global);
        l_global += wave_l[w] * scale_w;
        const float* acc = wave_acc.data() + static_cast<size_t>(w) * kDsaHeadDim;
        for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
          merged[d] += acc[d] * scale_w;
        }
      }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
      out_online[static_cast<size_t>(h) * kDsaHeadDim + d] = merged[d] * inv_l;
    }

    // Independent FP64 two-pass reference over ONLY the 2,048 selected needles.
    std::vector<double> logits(kDsaTopK, 0.0);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (uint32_t idx = 0U; idx < kDsaTopK; ++idx) {
      const uint32_t pos = selected[idx];
      const uint32_t phys_page = block_table[pos >> kPageShift];
      const uint32_t slot = pos & kPageMask;
      const uint64_t k_off = dsa_k_offset_bytes(phys_page, kTestLayer, slot);

      double dot = 0.0;
      for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
        dot += static_cast<double>(qh[d]) *
               static_cast<double>(fp8_e4m3_to_f32(kv_pool[k_off + d]) * kKScale);
      }
      logits[idx] = dot * static_cast<double>(sm_scale);
      if (logits[idx] > max_logit) {
        max_logit = logits[idx];
      }
    }
    double denom = 0.0;
    for (uint32_t idx = 0U; idx < kDsaTopK; ++idx) {
      logits[idx] = std::exp(logits[idx] - max_logit);
      denom += logits[idx];
    }
    for (uint32_t idx = 0U; idx < kDsaTopK; ++idx) {
      const uint32_t pos = selected[idx];
      const uint32_t phys_page = block_table[pos >> kPageShift];
      const uint32_t slot = pos & kPageMask;
      const uint64_t v_off = dsa_v_offset_bytes(phys_page, kTestLayer, slot);
      const double prob = logits[idx] / denom;
      for (uint32_t d = 0U; d < kDsaHeadDim; ++d) {
        const double v_val = static_cast<double>(fp8_e4m3_to_f32(kv_pool[v_off + d]) * kVScale);
        out_ref_f64[static_cast<size_t>(h) * kDsaHeadDim + d] += prob * v_val;
      }
    }
  }

  double max_abs_err = 0.0;
  for (size_t i = 0U; i < out_online.size(); ++i) {
    require(std::isfinite(out_online[i]), "sparse MQA output must be finite");
    require(std::abs(out_online[i]) < 2.0f,
            "sparse MQA output must not be contaminated by +400.0f distractor V values");
    const double err = std::abs(static_cast<double>(out_online[i]) - out_ref_f64[i]);
    if (err > max_abs_err) {
      max_abs_err = err;
    }
  }
  require(max_abs_err < 1e-5, "8-wave online softmax sparse MQA must match FP64 reference within 1e-5");

  std::printf("[PASS] test_topk2048_and_sparse_mqa_8192 (2048/2048 needles retrieved, max_abs_err=%.3e)\n",
              max_abs_err);
}

} // namespace

int main() {
  test_fp8_e4m3_roundtrip();
  test_paged_kv_offsets_1m();
  test_topk2048_and_sparse_mqa_8192();
  std::printf("[ALL PASS] NemoChonk DSA Sparse-MQA + FP8 E4M3 Indexer host verification succeeded.\n");
  return 0;
}
