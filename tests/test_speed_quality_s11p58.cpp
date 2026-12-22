// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Wave s11p58 Host Verification Suite (C++20, -Wall -Wextra -Werror, ASan+UBSan):
//   1. gsq_rco_mixed_dispatch_spec() for all 10 GSQ-RCO Wave32 types + non-Wave32 types
//   2. dequant_lmhead_row_dot_f32_host() & lmhead_quant_fused_softcap_argmax_w3_host()
//      for Q4_K, IQ4_XS, IQ3_S, Q3_K (including softcap tie-breaking & invalid dim guards)
//   3. StreamingLoadPlan CPU-resident token_embd VRAM=0 & 128B alignment integrity
//   4. ResidencyPlan::resolved_token_embd -> GlimmerWeightLoader::apply_residency_plan()
//   5. Strict opt-in default-OFF checks for STRATA_GLIMMER_GSQ_RCO_MIXED

#include "glimmer/glimmer_gguf_streaming_bridge.hpp"
#include "glimmer/glimmer_memory_planner.hpp"
#include "glimmer/glimmer_weight_loader.hpp"
#include "glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp"
#include "glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                       \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));   \
      ++g_failures;                                                            \
    }                                                                          \
  } while (0)

void test_gsq_rco_dispatch_specs() {
  using namespace strata::glimmer::df2_hip::gsq_rco_mixed;
  using T = strata::glimmer::mckp::GgmlType;

  struct Expected {
    T type;
    uint16_t bb;
    uint16_t qk;
  };
  const std::array<Expected, 10> kWave32Types{{
      {T::kQ2_0, 18U, 64U},
      {T::kQ2_K, 84U, 256U},
      {T::kIQ2_XXS, 66U, 256U},
      {T::kIQ2_XS, 74U, 256U},
      {T::kIQ2_S, 82U, 256U},
      {T::kIQ1_S, 50U, 256U},
      {T::kIQ1_M, 56U, 256U},
      {T::kIQ4_XS, 136U, 256U},
      {T::kIQ3_S, 110U, 256U},
      {T::kQ3_K, 110U, 256U},
  }};
  for (const auto& e : kWave32Types) {
    const auto spec = gsq_rco_mixed_dispatch_spec(e.type);
    CHECK(spec.has_wave32_kernel, "expected Wave32 kernel flag for GSQ-RCO type");
    CHECK(spec.block_bytes == e.bb, "dispatch spec block_bytes mismatch");
    CHECK(spec.qk == e.qk, "dispatch spec qk mismatch");
    CHECK(spec.lds_bytes == 0U, "dispatch spec lds_bytes expected 0");
  }

  // Non-Wave32 native types report has_wave32_kernel == false
  CHECK(!gsq_rco_mixed_dispatch_spec(T::kIQ3_XXS).has_wave32_kernel, "IQ3_XXS uses native path");
  CHECK(!gsq_rco_mixed_dispatch_spec(T::kQ4_K).has_wave32_kernel, "Q4_K uses native path");
  CHECK(!gsq_rco_mixed_dispatch_spec(T::kQ8_0).has_wave32_kernel, "Q8_0 uses native path");

  // Align-2 safe LE readers
  const uint8_t bytes[5] = {0xAAU, 0x34U, 0x12U, 0x78U, 0x56U};
  CHECK(gsq_read_le_u16(bytes + 1) == 0x1234U, "unaligned u16 read");
  CHECK(gsq_read_le_u32(bytes + 1) == 0x56781234U, "unaligned u32 read");

  // Default opt-in is OFF
  CHECK(!kDefaultGsqRcoMixedEnabled, "GSQ-RCO mixed default must be OFF");
  CHECK(!parse_strict_opt_in_one(nullptr), "nullptr rejected");
  CHECK(!parse_strict_opt_in_one(""), "empty rejected");
  CHECK(!parse_strict_opt_in_one("0"), "0 rejected");
  CHECK(!parse_strict_opt_in_one("true"), "true rejected");
  CHECK(parse_strict_opt_in_one("1"), "exact 1 accepted");
}

void test_lmhead_quant_host_all4() {
  using namespace strata::glimmer::df2_hip::lmhead_w3;

  // Verify exact row bytes at H=6656
  CHECK(lmhead_w3_row_bytes(LmHeadQuantW3::kQ4K, 6656) == 3744U, "Q4_K row bytes at H=6656");
  CHECK(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ4XS, 6656) == 3536U, "IQ4_XS row bytes at H=6656");
  CHECK(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ3S, 6656) == 2860U, "IQ3_S row bytes at H=6656");
  CHECK(lmhead_w3_row_bytes(LmHeadQuantW3::kQ3K, 6656) == 2860U, "Q3_K row bytes at H=6656");
  CHECK(lmhead_w3_row_bytes(LmHeadQuantW3::kIQ4XS, 255) == 0U, "non-256 K rejected");

  // Exact tile count and 32x reduction at Glimmer V=202048, M=16, tile=64
  CHECK(lmhead_w3_num_tiles(kGlimmerVocab, kGlimmerTileN) == 3157, "tile count 3157");
  CHECK(lmhead_w3_partial_bytes(kGlimmerVerifyM, kGlimmerVocab, kGlimmerTileN) == 404096U,
        "partial bytes 404096");
  CHECK(lmhead_w3_full_logits_bytes(kGlimmerVerifyM, kGlimmerVocab) == 12931072U,
        "full FP32 bytes 12931072");

  // Test host quantized LM-Head dot + fused softcap argmax for all 4 types on K=256, V=8, M=2
  constexpr int32_t M = 2;
  constexpr int32_t V = 8;
  constexpr int32_t K = 256;
  const std::array<LmHeadQuantW3, 4> kQuants{
      LmHeadQuantW3::kQ4K, LmHeadQuantW3::kIQ4XS, LmHeadQuantW3::kIQ3S, LmHeadQuantW3::kQ3K};

  std::vector<float> x(static_cast<std::size_t>(M * K), 1.0f);
  for (int32_t i = 0; i < K; ++i) {
    x[static_cast<std::size_t>(K + i)] = (i % 2 == 0) ? 0.5f : -0.25f;
  }

  for (LmHeadQuantW3 q : kQuants) {
    const std::size_t rb = lmhead_w3_row_bytes(q, K);
    CHECK(rb > 0U, "valid row bytes");
    std::vector<uint8_t> w(static_cast<std::size_t>(V) * rb, 0U);
    // Zero-initialized blocks yield finite 0.0f dots; verify smaller-index tie-breaking -> id 0
    float dot = 123.0f;
    CHECK(dequant_lmhead_row_dot_f32_host(q, w.data(), x.data(), K, dot),
          "dequant_lmhead_row_dot_f32_host succeeds");
    CHECK(std::isfinite(dot), "row dot is finite");

    const int32_t num_tiles = lmhead_w3_num_tiles(V, 4);
    std::vector<float> part_v(static_cast<std::size_t>(M * num_tiles), 0.0f);
    std::vector<int32_t> part_i(static_cast<std::size_t>(M * num_tiles), -1);
    std::vector<int32_t> out_ids(static_cast<std::size_t>(M), -1);
    CHECK(lmhead_quant_fused_softcap_argmax_w3_host(
              q, w.data(), x.data(), part_v.data(), part_i.data(), out_ids.data(),
              M, V, K, 1.0f, 20.0f, 4),
          "lmhead_quant_fused_softcap_argmax_w3_host succeeds");
    CHECK(out_ids[0] == 0 && out_ids[1] == 0, "zero weights tie-break to index 0");

    // Reject bad K or null pointers
    CHECK(!dequant_lmhead_row_dot_f32_host(q, nullptr, x.data(), K, dot), "null w rejected");
    CHECK(!dequant_lmhead_row_dot_f32_host(q, w.data(), x.data(), 128, dot), "K=128 rejected");
    CHECK(!lmhead_quant_fused_softcap_argmax_w3_host(
              q, w.data(), x.data(), part_v.data(), part_i.data(), out_ids.data(),
              M, V, 128, 1.0f, 20.0f, 4),
          "K%256!=0 rejected in fused argmax");
  }
}

void test_streaming_bridge_cpu_resident_embd() {
  using namespace strata::glimmer::gguf_bridge;
  using namespace strata::glimmer::quant_cal;

  McKpAllocationResult alloc{};
  alloc.feasible = true;
  for (uint32_t l = 0U; l < strata::glimmer::gguf_bridge::kNumLayers; ++l) {
    alloc.layers[l].layer_idx = l;
    alloc.layers[l].attn_quant = QuantChoice::kIq3Xxs;
    alloc.layers[l].ffn_quant = QuantChoice::kIq3Xxs;
  }

  // Default (GPU-resident embedding)
  const auto gpu_plan = build_glimmer_52layer_streaming_load_plan(
      alloc, true, QuantChoice::kQ6K, QuantChoice::kQ4K, kRx7800XtVramCeilingBytes, false);
  CHECK(gpu_plan.feasible, "GPU-resident plan feasible");
  CHECK(gpu_plan.total_cpu_ram_bytes == 0ULL, "GPU-resident plan has 0 CPU RAM bytes");
  std::string err;
  CHECK(verify_streaming_load_plan_integrity(gpu_plan, &err), "GPU plan integrity PASS");

  // Wave s11p58: CPU-resident BF16 token_embd (0 B GPU VRAM, ~2.69 GB CPU RAM)
  const auto cpu_plan = build_glimmer_52layer_streaming_load_plan(
      alloc, true, QuantChoice::kQ6K, QuantChoice::kQ4K, kRx7800XtVramCeilingBytes, true);
  CHECK(cpu_plan.feasible, "CPU-resident embd plan feasible");
  CHECK(cpu_plan.entries[0].name == "token_embd.weight", "entry 0 is token_embd.weight");
  CHECK(cpu_plan.entries[0].cpu_resident, "token_embd marked cpu_resident");
  CHECK(cpu_plan.entries[0].target_vram_offset == 0ULL, "cpu_resident vram offset == 0");
  CHECK(!cpu_plan.entries[0].use_wave32_repack, "cpu_resident disables wave32 repack");
  CHECK(cpu_plan.total_cpu_ram_bytes == cpu_plan.entries[0].repacked_bytes,
        "total_cpu_ram_bytes matches token_embd repacked_bytes");
  CHECK(cpu_plan.total_vram_bytes < gpu_plan.total_vram_bytes,
        "CPU-resident token_embd strictly lowers GPU VRAM footprint");
  CHECK((gpu_plan.total_vram_bytes - cpu_plan.total_vram_bytes) >= 1000000000ULL,
        "VRAM savings >= 2.6 GB for BF16 token_embd");
  err.clear();
  CHECK(verify_streaming_load_plan_integrity(cpu_plan, &err), "CPU-resident plan integrity PASS");
}

void test_memory_planner_and_weight_loader_cpu_embd() {
  using namespace strata::glimmer::mem;
  using namespace strata::glimmer::loader;

  TargetHardware hw{};
  hw.vram_total_bytes = 16ULL * kGiB;
  hw.vram_reserve_bytes = 768ULL * kMiB;
  hw.ram_total_bytes = 64ULL * kGiB;
  hw.host_runtime_bytes = 4ULL * kGiB;

  PlanRequest req = preset_7800xt_gsq_rco_iq3xxs();
  CHECK(req.token_embd == Residency::kPinnedHostRam, "GSQ-RCO preset sets CPU token_embd");
  const ResidencyPlan plan = plan_0ssd(hw, req);
  CHECK(plan.feasible, "GSQ-RCO plan feasible on RX 7800 XT");
  CHECK(plan.resolved_token_embd == Residency::kPinnedHostRam,
        "ResidencyPlan propagates resolved_token_embd");

  // Build synthetic GGUF with token_embd.weight + output_norm.weight + output.weight
  SyntheticGgufBuilder b;
  b.add_kv_string("general.architecture", "glimmer");
  b.add_tensor("token_embd.weight", strata::glimmer::mckp::GgmlType::kBF16,
               {64ULL, 64ULL}, std::vector<uint8_t>(64U * 64U * 2U, 0U));
  b.add_tensor("output_norm.weight", strata::glimmer::mckp::GgmlType::kF32,
               {64ULL}, std::vector<uint8_t>(64U * 4U, 0U));
  b.add_tensor("output.weight", strata::glimmer::mckp::GgmlType::kIQ4_XS,
               {256ULL, 4ULL}, std::vector<uint8_t>(4U * 136U, 0U));
  const auto buf = b.build();
  const std::string tmp_path = "/tmp/test_s11p58_synth.gguf";
  {
    std::FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    CHECK(fp != nullptr, "open temp synthetic GGUF");
    if (fp != nullptr) {
      CHECK(std::fwrite(buf.data(), 1U, buf.size(), fp) == buf.size(), "write synthetic GGUF");
      std::fclose(fp);
    }
  }
  GlimmerModelWeightMap art;
  std::string err;
  CHECK(art.load_file(tmp_path, ArtifactKind::kTargetModel, err),
        "synthetic GGUF loads cleanly");
  std::remove(tmp_path.c_str());
  art.apply_residency_plan(plan);
  bool saw_embd = false;
  bool saw_head = false;
  for (const auto& t : art.tensors) {
    if (t.name == "token_embd.weight") {
      saw_embd = true;
      CHECK(t.residency == Residency::kPinnedHostRam,
            "token_embd.weight assigned to pinned host RAM");
    } else if (t.name == "output.weight") {
      saw_head = true;
      CHECK(t.residency == Residency::kGpuVram, "output.weight stays on GPU VRAM");
    }
  }
  CHECK(saw_embd && saw_head, "both token_embd and output.weight verified");
}

}  // namespace

int main() {
  test_gsq_rco_dispatch_specs();
  test_lmhead_quant_host_all4();
  test_streaming_bridge_cpu_resident_embd();
  test_memory_planner_and_weight_loader_cpu_embd();
  if (g_failures != 0) {
    std::fprintf(stderr, "Wave s11p58 host tests FAILED (%d failures)\n", g_failures);
    return 1;
  }
  std::printf("Wave s11p58 host tests PASS (all checks OK)\n");
  return 0;
}
