#undef NDEBUG
// Wave s11p57: Strict C++20 (-Werror, ASan+UBSan) Host Unit Tests
// Verifies GSQ-RCO 14-Type Mixed-Precision GGUF Support for
// ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF on RX 7800 XT (gfx1101).

#include "glimmer/glimmer_fused_down_residual.hpp"
#include "glimmer/glimmer_gguf_schema.hpp"
#include "glimmer/glimmer_mckp_quant_dispatch.hpp"
#include "glimmer/glimmer_memory_planner.hpp"
#include "glimmer/glimmer_quant_dequant.hpp"
#include "glimmer/glimmer_vocab_shortlist_lmhead.hpp"
#include "glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp"
#include "glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using namespace strata::glimmer;

void test_gsq_rco_14_type_specs_and_alignment() {
  static_assert(static_cast<uint32_t>(mckp::GgmlType::kQ2_0) == 42U);
  static_assert(mckp::quant_spec(static_cast<mckp::GgmlType>(42)).block_bytes == 18U);
  struct ExpectedSpec {
    mckp::GgmlType type;
    uint32_t raw_id;
    uint16_t qk;
    uint16_t bytes;
  };
  constexpr std::array<ExpectedSpec, 14> kExpected{{
      {mckp::GgmlType::kIQ1_S,   19U, 256U,  50U},
      {mckp::GgmlType::kIQ1_M,   29U, 256U,  56U},
      {mckp::GgmlType::kIQ2_XXS, 16U, 256U,  66U},
      {mckp::GgmlType::kQ2_0,    42U,  64U,  18U},
      {mckp::GgmlType::kIQ2_XS,  17U, 256U,  74U},
      {mckp::GgmlType::kIQ2_S,   22U, 256U,  82U},
      {mckp::GgmlType::kQ2_K,    10U, 256U,  84U},
      {mckp::GgmlType::kIQ3_XXS, 18U, 256U,  98U},
      {mckp::GgmlType::kIQ3_S,   21U, 256U, 110U},
      {mckp::GgmlType::kQ3_K,    11U, 256U, 110U},
      {mckp::GgmlType::kIQ4_XS,  23U, 256U, 136U},
      {mckp::GgmlType::kQ4_K,    12U, 256U, 144U},
      {mckp::GgmlType::kQ5_K,    13U, 256U, 176U},
      {mckp::GgmlType::kQ6_K,    14U, 256U, 210U},
  }};

  constexpr std::array<std::size_t, 4> kGlimmerDims{6656U, 19968U, 4096U, 256U};

  for (const auto& e : kExpected) {
    assert(static_cast<uint32_t>(e.type) == e.raw_id);
    assert(mckp::is_supported_ggml_type(e.raw_id));
    assert(mckp::is_gsq_rco_14_type(e.type));
    const auto spec = mckp::quant_spec(e.type);
    assert(spec.qk == e.qk);
    assert(spec.block_bytes == e.bytes);
    assert((spec.block_bytes % 2U) == 0U);
    for (std::size_t dim : kGlimmerDims) {
      assert((dim % spec.qk) == 0U);
      const std::size_t rb = mckp::row_bytes(e.type, dim);
      assert(rb == (dim / spec.qk) * spec.block_bytes);
      assert(rb > 0U);
    }
  }
  assert(!mckp::is_supported_ggml_type(999U));
  assert(!mckp::is_gsq_rco_14_type(mckp::GgmlType::kF32));
}

void test_gsq_rco_dequant_and_unaligned_safety() {
  // Exercise all 8 newly added types through both mckp::dequantize_row_f32 and quant::dequantize_row
  // at an intentionally 2-byte aligned offset (offset +2) to verify zero UB under UBSan+ASan.
  constexpr std::array<mckp::GgmlType, 8> kNewTypes{
      mckp::GgmlType::kQ2_0,
      mckp::GgmlType::kQ2_K,
      mckp::GgmlType::kIQ2_XXS,
      mckp::GgmlType::kIQ2_XS,
      mckp::GgmlType::kIQ2_S,
      mckp::GgmlType::kIQ1_S,
      mckp::GgmlType::kIQ1_M,
      mckp::GgmlType::kIQ4_XS,
  };

  for (const auto t : kNewTypes) {
    const auto spec = mckp::quant_spec(t);
    const std::size_t n = spec.qk;
    const std::size_t rb = spec.block_bytes;
    // Allocate with +2 prefix to force non-4-byte/non-8-byte alignment.
    std::vector<uint8_t> raw(rb + 2U, 0U);
    uint8_t* blk = raw.data() + 2U;
    // Set valid FP16 scale 1.0f (0x3C00) in the appropriate header position where applicable.
    const uint16_t one_f16 = 0x3C00U;
    if (t == mckp::GgmlType::kQ2_K) {
      std::memcpy(blk + 80U, &one_f16, 2U);
      blk[0] = 0x11U;
      blk[16] = 0x55U;
    } else if (t == mckp::GgmlType::kIQ1_M) {
      // Pack 0x3C00 across top 4 bits of sc[0..3]
      uint16_t sc[4] = {0x0000U, 0x0000U, 0xC000U, 0x3000U};
      std::memcpy(blk + 48U, sc, 8U);
    } else {
      std::memcpy(blk, &one_f16, 2U);
      if (rb > 4U) blk[2] = 0x55U;
    }

    std::vector<float> out1(n, -999.0f);
    std::vector<float> out2(n, -999.0f);
    assert(mckp::dequantize_row_f32(t, std::span<const uint8_t>(blk, rb), out1));
    assert(quant::dequantize_row(t, blk, rb, out2.data(), n));
    for (std::size_t i = 0; i < n; ++i) {
      assert(std::isfinite(out1[i]));
      assert(std::isfinite(out2[i]));
      assert(std::fabs(out1[i] - out2[i]) <= 1e-6f);
    }

    // Verify exact Q2_0 mapping: 0xE4 = 0b11_10_01_00 -> codes {0,1,2,3} -> {-1, 0, +1, +2} * 1.0f
    if (t == mckp::GgmlType::kQ2_0) {
      std::memset(blk, 0, rb);
      std::memcpy(blk, &one_f16, 2U);
      blk[2] = 0xE4U;
      assert(quant::dequantize_row(t, blk, rb, out2.data(), n));
      assert(std::fabs(out2[0] - (-1.0f)) < 1e-6f);
      assert(std::fabs(out2[1] - ( 0.0f)) < 1e-6f);
      assert(std::fabs(out2[2] - ( 1.0f)) < 1e-6f);
      assert(std::fabs(out2[3] - ( 2.0f)) < 1e-6f);
    }
  }
}

void test_q2_0_non_256_multiple_vec_dot() {
  // K = 128 is a multiple of Q2_0 qk=64, NOT a multiple of 256.
  constexpr std::size_t K = 128U;
  constexpr std::size_t rb = mckp::row_bytes(mckp::GgmlType::kQ2_0, K);
  assert(rb == 36U);
  std::vector<uint8_t> w(rb, 0U);
  const uint16_t one_f16 = 0x3C00U;
  std::memcpy(w.data() + 0U, &one_f16, 2U);
  std::memcpy(w.data() + 18U, &one_f16, 2U);
  // Set all 2-bit codes to 2 (0b10101010 = 0xAA) -> value = (2 - 1) * 1.0 = +1.0f
  std::memset(w.data() + 2U, 0xAA, 16U);
  std::memset(w.data() + 20U, 0xAA, 16U);

  std::vector<float> x(K, 1.5f);
  float dot = 0.0f;
  assert(quant::vec_dot_quant_f32(mckp::GgmlType::kQ2_0, w.data(), rb, x.data(), K, dot));
  assert(std::fabs(dot - 192.0f) < 1e-4f);  // 128 * 1.0 * 1.5 = 192.0
}

void test_token_embd_cpu_resident_and_vram_headroom() {
  // Verify exact BF16 token_embd size = 202,048 * 6,656 * 2 = 2,689,662,976 B
  assert(mem::ModelParams::kEmbedBf16Bytes == 2689662976ULL);
  assert(mem::kDFlash2Q4_KBytes == 1650000000ULL);

  // Verify 9.94 GB + 1.65 GB < 16 GiB with exact headroom 5,589,869,184 B
  constexpr uint64_t k16GiB = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kModelGpu = 9940000000ULL;
  constexpr uint64_t kDFlashGpu = 1650000000ULL;
  assert(kModelGpu + kDFlashGpu < k16GiB);
  assert(k16GiB - (kModelGpu + kDFlashGpu) == 5589869184ULL);

  // Compare CPU-resident vs GPU-resident token_embd accounting in planner
  auto req_cpu = mem::preset_7800xt_gsq_rco_iq3xxs(131072U);
  const auto plan_cpu = mem::plan_0ssd(mem::kRx7800XtDesktop, req_cpu);
  assert(plan_cpu.feasible);
  assert(plan_cpu.gpu_layers == 52U);
  assert(plan_cpu.ram_layers == 0U);
  assert(plan_cpu.ram_pinned >= mem::ModelParams::kEmbedBf16Bytes);

  auto req_no_embd_ram = req_cpu;
  req_no_embd_ram.token_embd = mem::Residency::kGpuVram;
  const auto plan_no_ram = mem::plan_0ssd(mem::kRx7800XtDesktop, req_no_embd_ram);
  // CPU-resident embd adds 0 to GPU VRAM; moving it to kGpuVram charges the
  // full BF16 embedding once (Wave s11p62 token_embd residency accounting).
  assert(plan_no_ram.vram_used - plan_cpu.vram_used == mem::ModelParams::kEmbedBf16Bytes);
  assert(plan_cpu.ram_pinned - plan_no_ram.ram_pinned == mem::ModelParams::kEmbedBf16Bytes);

  mem::WeightQuant parsed = mem::WeightQuant::kQ4_K;
  assert(mem::parse_weight_quant("GSQ-RCO-IQ3_XXS", parsed));
  assert(parsed == mem::WeightQuant::kGsqRcoIq3Xxs);
}

void test_lmhead_iq4xs_iq3s_q3k_and_softcap() {
  using namespace strata::glimmer::df2_hip::lmhead_w3;
  assert(lmhead_w3_block_bytes(LmHeadQuantW3::kQ4K) == 144U);
  assert(lmhead_w3_block_bytes(LmHeadQuantW3::kIQ4XS) == 136U);
  assert(lmhead_w3_block_bytes(LmHeadQuantW3::kIQ3S) == 110U);
  assert(lmhead_w3_block_bytes(LmHeadQuantW3::kQ3K) == 110U);

  assert(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ4XS, 6656) == 3536U);
  assert(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ3S, 6656) == 2860U);
  assert(lmhead_w3_row_bytes(LmHeadQuantW3::kQ3K, 6656) == 2860U);
  // Non-multiple of 256 must be rejected (0)
  assert(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ4XS, 6655) == 0U);
  assert(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ3S, 0) == 0U);

  // Softcap NaN / +Inf / -Inf / extreme finite safety
  const float cap = 20.0f;
  const float s_nan = apply_softcap_f32(std::numeric_limits<float>::quiet_NaN(), cap);
  const float s_pinf = apply_softcap_f32(std::numeric_limits<float>::infinity(), cap);
  const float s_ninf = apply_softcap_f32(-std::numeric_limits<float>::infinity(), cap);
  const float s_big = apply_softcap_f32(1e6f, cap);
  assert(std::isfinite(s_nan) && s_nan <= -cap + 1e-4f);
  assert(std::isfinite(s_pinf) && s_pinf <= -cap + 1e-4f);
  assert(std::isfinite(s_ninf) && s_ninf <= -cap + 1e-4f);
  assert(std::isfinite(s_big) && s_big >= -cap && s_big <= cap);

  // Vocab shortlist row byte helper
  assert(lmhead::lmhead_row_bytes_for_ggml_type(23U) == 3536U);
  assert(lmhead::lmhead_row_bytes_for_ggml_type(21U) == 2860U);
  assert(lmhead::lmhead_row_bytes_for_ggml_type(11U) == 2860U);
  assert(lmhead::lmhead_row_bytes_for_ggml_type(99U) == 0U);
}

void test_gsq_rco_hip_opt_in_default_off_and_host_gemv() {
  using namespace strata::glimmer::df2_hip::gsq_rco_mixed;
  static_assert(!kDefaultGsqRcoMixedEnabled);
  static_assert(!kDefaultGsqRcoFusedEnabled);

  assert(!parse_strict_opt_in_one(nullptr));
  assert(!parse_strict_opt_in_one(""));
  assert(!parse_strict_opt_in_one("0"));
  assert(!parse_strict_opt_in_one("true"));
  assert(!parse_strict_opt_in_one("yes"));
  assert(!parse_strict_opt_in_one("2"));
  assert(parse_strict_opt_in_one("1"));

  assert(select_gsq_rco_route(mckp::GgmlType::kQ2_0, 64, 256, false) ==
         GsqRcoRoute::kCpuSafeFallback);
  assert(select_gsq_rco_route(mckp::GgmlType::kQ2_0, 64, 256, true) ==
         GsqRcoRoute::kGsqRcoMixedWave32);
  assert(select_gsq_rco_route(mckp::GgmlType::kQ2_0, 64, 65, true) ==
         GsqRcoRoute::kReject);
  assert(select_gsq_rco_route(mckp::GgmlType::kIQ3_XXS, 64, 256, false) ==
         GsqRcoRoute::kExistingNative);

  // Host reference GEMV on 2x64 Q2_0
  const std::size_t rb = mckp::row_bytes(mckp::GgmlType::kQ2_0, 64U);
  std::vector<uint8_t> w(2U * rb, 0U);
  const uint16_t one_f16 = 0x3C00U;
  std::memcpy(w.data(), &one_f16, 2U);
  std::memset(w.data() + 2U, 0xAA, 16U);  // row 0: all +1.0
  std::memcpy(w.data() + rb, &one_f16, 2U);
  std::memset(w.data() + rb + 2U, 0x00, 16U);  // row 1: all -1.0
  std::vector<float> x(64U, 2.0f);
  std::vector<float> y(2U, 0.0f);
  assert(gemv_mixed_host_ref(mckp::GgmlType::kQ2_0, w.data(), w.size(), x.data(), y.data(), 2, 64));
  assert(std::fabs(y[0] - 128.0f) < 1e-4f);
  assert(std::fabs(y[1] - (-128.0f)) < 1e-4f);
}

void test_fused_down_residual_generic_quant() {
  constexpr std::size_t H = 32U;
  constexpr std::size_t I = 256U;
  const std::size_t rb = mckp::row_bytes(mckp::GgmlType::kIQ4_XS, I);
  assert(rb == 136U);
  std::vector<uint8_t> w_down(H * rb, 0U);
  std::vector<float> ffn_mid(I, 0.25f);
  std::vector<float> residual(H, 1.0f);
  std::vector<float> norm_w(H, 0.0f);
  std::vector<block_q8_1> out_q8_1(H / 32U);

  assert(fused_down::fused_down_residual_rmsnorm_q8_1_quant(
      mckp::GgmlType::kIQ4_XS, w_down, ffn_mid, residual, norm_w, out_q8_1));
  for (float v : residual) {
    assert(std::isfinite(v));
  }
}

}  // namespace

int main() {
  test_gsq_rco_14_type_specs_and_alignment();
  test_gsq_rco_dequant_and_unaligned_safety();
  test_q2_0_non_256_multiple_vec_dot();
  test_token_embd_cpu_resident_and_vram_headroom();
  test_lmhead_iq4xs_iq3s_q3k_and_softcap();
  test_gsq_rco_hip_opt_in_default_off_and_host_gemv();
  test_fused_down_residual_generic_quant();
  std::printf("[PASS] test_speed_quality_s11p57 (7/7 GSQ-RCO 14-type mixed-precision checks)\n");
  return 0;
}
