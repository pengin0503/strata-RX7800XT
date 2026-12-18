// Standalone C++20 host verification tests for Phase 7 NemoChonk-Nano-95B-A7B
// RDNA3 (gfx1101) MXFP4/INT4 W4A16 WMMA Grouped MoE GEMM:
//   - vllm#69480: Hybrid Producer/Consumer crossover routing thresholds & tile warmup
//   - Mistral5#13: Zero-HBM-materialization register-level MXFP4 E2M1+E8M0 & INT4
//                  G32/G64/G128 dequantization + exact CLAMPED_RELU2_NO_MUL
//   - vllm#68201: 64-row sorted blocks x 64/128 cols, K-step 64 XOR-swizzled LDS
//                 bank-conflict-free bijection, GEMM1 + GEMM2 numerical parity vs FP64

#include "hip/nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

using namespace strata::nemochonk::hip;

int g_tests_run = 0;
int g_tests_passed = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

uint32_t next_rng(uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state;
}

float det_uniform(uint32_t& state, float lo, float hi) {
  const float u = static_cast<float>(next_rng(state) >> 8u) / 16777216.0f;
  return lo + u * (hi - lo);
}

// FP64 reference implementation for MXFP4 and INT4 grouped MoE GEMM.
void reference_fp64_moe_gemm(
    const float* activations,
    const MoeGroupedWeightsView& weights,
    const int32_t* routed_expert_ids,
    const int32_t* routed_token_ids,
    const float* router_weights,
    const MoeWmmaParams& params,
    std::vector<double>* out_ref) {
  const int32_t routed_rows =
      (params.routed_rows > 0) ? params.routed_rows : (params.num_tokens * params.top_k);
  const uint32_t group_size = moe_quant_group_size(params.quant_format);
  const uint32_t n_dim_u = static_cast<uint32_t>(params.n_dim);
  const uint32_t k_dim_u = static_cast<uint32_t>(params.k_dim);
  const uint32_t k_packed_stride = k_dim_u >> 1u;
  const uint32_t k_scale_stride = k_dim_u / group_size;

  out_ref->assign(static_cast<size_t>(routed_rows) * static_cast<size_t>(n_dim_u), 0.0);

  for (int32_t r = 0; r < routed_rows; ++r) {
    const int32_t eid = routed_expert_ids[r];
    const int32_t src_row = (params.stage == MoeGemmStage::kGemm1ClampedRelu2NoMul)
                                ? routed_token_ids[r]
                                : r;
    const float* act = activations + static_cast<size_t>(src_row) * static_cast<size_t>(k_dim_u);
    for (uint32_t n = 0u; n < n_dim_u; ++n) {
      const size_t w_row =
          (static_cast<size_t>(eid) * static_cast<size_t>(n_dim_u) + n) * k_packed_stride;
      const size_t s_row =
          (static_cast<size_t>(eid) * static_cast<size_t>(n_dim_u) + n) * k_scale_stride;
      double acc = 0.0;
      for (uint32_t k = 0u; k < k_dim_u; ++k) {
        const uint8_t packed_byte = weights.packed_weights[w_row + (k >> 1u)];
        const uint8_t nib = ((k & 1u) == 0u) ? static_cast<uint8_t>(packed_byte & 0x0fu)
                                             : static_cast<uint8_t>((packed_byte >> 4u) & 0x0fu);
        const size_t s_idx = s_row + (k / group_size);
        double w_val = 0.0;
        if (params.quant_format == MoeQuantFormat::kMxfp4E2M1) {
          w_val = static_cast<double>(moe_fp4_e2m1_decode(nib)) *
                  static_cast<double>(moe_e8m0_to_f32_safe(weights.mxfp4_scales[s_idx]));
        } else {
          const double zp = (weights.int4_zero_points != nullptr)
                                ? static_cast<double>(weights.int4_zero_points[s_idx])
                                : 8.0;
          w_val = (static_cast<double>(nib) - zp) * static_cast<double>(weights.int4_scales[s_idx]);
        }
        acc += static_cast<double>(act[k]) * w_val;
      }
      if (params.stage == MoeGemmStage::kGemm1ClampedRelu2NoMul) {
        const double limit = static_cast<double>(params.clamp_limit);
        const double clamped = (acc <= 0.0) ? 0.0 : ((acc < limit) ? acc : limit);
        acc = clamped * clamped;
      } else if (params.apply_router_weights && router_weights != nullptr) {
        acc *= static_cast<double>(router_weights[r]);
      }
      (*out_ref)[static_cast<size_t>(r) * static_cast<size_t>(n_dim_u) + n] = acc;
    }
  }
}

void test_crossover_routing_thresholds() {
  const int before = g_failures;
  ++g_tests_run;

  // M=1, 5 -> kSkinnyDecodeGemv
  check(select_rdna3_moe_path(1, 10) == MoeKernelPath::kSkinnyDecodeGemv,
        "M=1, routed_rows=10 must select kSkinnyDecodeGemv");
  check(select_rdna3_moe_path(5, 50) == MoeKernelPath::kSkinnyDecodeGemv,
        "M=5, routed_rows=50 must select kSkinnyDecodeGemv");

  // M=6, 15 -> kNarrowTiledW4A16
  check(select_rdna3_moe_path(6, 60) == MoeKernelPath::kNarrowTiledW4A16,
        "M=6, routed_rows=60 must select kNarrowTiledW4A16");
  check(select_rdna3_moe_path(15, 150) == MoeKernelPath::kNarrowTiledW4A16,
        "M=15, routed_rows=150 must select kNarrowTiledW4A16");

  // M=16, 64 -> kWmma16x16x16Grouped
  check(select_rdna3_moe_path(16, 160) == MoeKernelPath::kWmma16x16x16Grouped,
        "M=16, routed_rows=160 must select kWmma16x16x16Grouped");
  check(select_rdna3_moe_path(64, 640) == MoeKernelPath::kWmma16x16x16Grouped,
        "M=64, routed_rows=640 must select kWmma16x16x16Grouped");

  // routed_rows=256 -> kWmma16x16x16Grouped even when M < 16
  check(select_rdna3_moe_path(4, 256) == MoeKernelPath::kWmma16x16x16Grouped,
        "M=4, routed_rows=256 must select kWmma16x16x16Grouped");
  check(select_rdna3_moe_path(10, 256) == MoeKernelPath::kWmma16x16x16Grouped,
        "M=10, routed_rows=256 must select kWmma16x16x16Grouped");
  check(select_rdna3_moe_path(15, 255) == MoeKernelPath::kNarrowTiledW4A16,
        "M=15, routed_rows=255 must remain kNarrowTiledW4A16");

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_crossover_routing_thresholds\n");
  }
}

void test_clamped_relu2_no_mul_exact_parity() {
  const int before = g_failures;
  ++g_tests_run;

  const float limit = 16.0f;
  const float samples[] = {
      -100.0f, -16.0f, -0.0001f, -0.0f, 0.0f, 0.25f, 1.5f, 7.75f, 15.999f,
      16.0f, 16.001f, 42.5f, 1.0e6f,
      std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };

  float max_abs_err = 0.0f;
  for (float x : samples) {
    const float got = moe_clamped_relu2_no_mul(x, limit);
    float ref = 0.0f;
    if (!std::isnan(x) && x > 0.0f) {
      const float c = (x < limit) ? x : limit;
      ref = c * c;
    }
    const float err = std::fabs(got - ref);
    if (err > max_abs_err) {
      max_abs_err = err;
    }
  }
  check(max_abs_err == 0.0f, "CLAMPED_RELU2_NO_MUL must have exact max_abs_err == 0.0f");
  check(moe_clamped_relu2_no_mul(5.0f, 0.0f) == 0.0f, "limit == 0 must return 0.0f");
  check(moe_clamped_relu2_no_mul(5.0f, -3.0f) == 0.0f, "negative limit must return 0.0f");
  check(moe_clamped_relu2_no_mul(5.0f, std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "NaN limit must return 0.0f");

  // 1024 deterministic values across [-25, 25]
  uint32_t rng = 0x13579bdfu;
  float sweep_max_err = 0.0f;
  for (int i = 0; i < 1024; ++i) {
    const float x = det_uniform(rng, -25.0f, 25.0f);
    const float got = moe_clamped_relu2_no_mul(x, limit);
    const float r = (x > 0.0f) ? x : 0.0f;
    const float c = (r < limit) ? r : limit;
    const float ref = c * c;
    const float err = std::fabs(got - ref);
    if (err > sweep_max_err) {
      sweep_max_err = err;
    }
  }
  check(sweep_max_err == 0.0f, "CLAMPED_RELU2_NO_MUL 1024-sample sweep max_abs_err == 0.0f");

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_clamped_relu2_no_mul_exact_parity\n");
  }
}

void test_lds_xor_swizzle_bijection_and_bank_conflict_free() {
  const int before = g_failures;
  ++g_tests_run;

  const uint32_t strides[2] = {64u, 128u};
  const uint32_t rows_list[2] = {64u, 128u};

  for (uint32_t stride : strides) {
    for (uint32_t num_rows : rows_list) {
      const uint32_t total = num_rows * stride;
      std::vector<uint8_t> seen(total, 0u);
      bool bijective = true;
      bool invertible = true;
      bool chunk_aligned = true;

      for (uint32_t r = 0u; r < num_rows; ++r) {
        for (uint32_t c = 0u; c < stride; ++c) {
          const uint32_t idx = lds_swizzle_idx(r, c, stride);
          if (idx >= total || seen[idx] != 0u) {
            bijective = false;
          } else {
            seen[idx] = 1u;
          }
          const uint32_t sw_col = idx - r * stride;
          if ((sw_col & 7u) != (c & 7u)) {
            chunk_aligned = false;
          }
          if (lds_unswizzle_col(r, sw_col, stride) != c) {
            invertible = false;
          }
        }
      }
      check(bijective, "lds_swizzle_idx must be a strict bijection on [0, rows*stride)");
      check(invertible, "lds_unswizzle_col must invert lds_swizzle_idx exactly");
      check(chunk_aligned, "lds_swizzle_idx must preserve 8-elem (16B) chunk contiguity");
    }
  }

  // Verify bank-conflict freedom on K=64 (128B/row = 32 banks):
  // Across 8 consecutive rows reading the same 16B chunk (col = chunk * 8),
  // the starting banks must be 8 distinct 4-bank groups (0,4,8,12,16,20,24,28).
  bool conflict_free = true;
  for (uint32_t chunk = 0u; chunk < 8u; ++chunk) {
    uint32_t bank_mask = 0u;
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t sw_idx = lds_swizzle_idx(r, chunk * 8u, 64u);
      const uint32_t bank = lds_bank_for_elem(sw_idx, 2u);
      if ((bank & 3u) != 0u || (bank_mask & (1u << bank)) != 0u) {
        conflict_free = false;
      }
      bank_mask |= (1u << bank);
    }
    if (bank_mask != 0x11111111u) {
      conflict_free = false;
    }
  }
  check(conflict_free, "XOR-swizzled LDS K=64 must cover all 8 distinct 4-bank groups without conflicts");

  // LDS footprint check: N=64 -> 16 KiB, N=128 -> 24 KiB, both <= 32 KiB sweetspot.
  check(compute_moe_wmma_lds_bytes(64u, 64u, 64u) == 16384u, "N=64 LDS must be 16 KiB");
  check(compute_moe_wmma_lds_bytes(64u, 128u, 64u) == 24576u, "N=128 LDS must be 24 KiB");
  check(compute_moe_wmma_lds_bytes(64u, 128u, 64u) <= kMoeSweetspotLdsBytes,
        "Max LDS must fit within 32 KiB gfx1101 sweetspot");

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_lds_xor_swizzle_bijection_and_bank_conflict_free\n");
  }
}

void test_mxfp4_accuracy_and_zero_hbm_materialization() {
  const int before = g_failures;
  ++g_tests_run;

  // Verify E8M0 edge cases and E2M1 decode table first.
  check(moe_e8m0_to_f32_safe(255u) == 0.0f, "E8M0 NaN (255) must guard to 0.0f");
  check(moe_e8m0_to_f32_safe(127u) == 1.0f, "E8M0 127 must decode to 1.0f");
  check(moe_e8m0_to_f32_safe(126u) == 0.5f, "E8M0 126 must decode to 0.5f");
  check(moe_e8m0_to_f32_safe(0u) > 0.0f, "E8M0 0 must decode to positive subnormal 2^-127");
  check(moe_fp4_e2m1_decode(0x07u) == 6.0f && moe_fp4_e2m1_decode(0x0fu) == -6.0f,
        "E2M1 +/-6.0f decode mismatch");

  // Multi-block grouped MoE test: 20 tokens, top_k=4 -> 80 routed rows across 4 experts
  // (forces >64 rows in expert 0 -> 2 sorted 64-row blocks), N=128, K=128.
  uint32_t rng = 0x2468ace1u;
  constexpr int32_t kTokens = 20;
  constexpr int32_t kTopK = 4;
  constexpr int32_t kRoutedRows = kTokens * kTopK;
  constexpr int32_t kExperts = 4;
  constexpr int32_t kN = 128;
  constexpr int32_t kK = 128;

  std::vector<float> act(static_cast<size_t>(kTokens * kK));
  for (float& v : act) {
    v = det_uniform(rng, -0.5f, 0.5f);
  }

  std::vector<uint8_t> packed_w(static_cast<size_t>(kExperts * kN * (kK / 2)));
  for (uint8_t& b : packed_w) {
    b = static_cast<uint8_t>(next_rng(rng) & 0xffu);
  }

  std::vector<uint8_t> scales(static_cast<size_t>(kExperts * kN * (kK / 32)));
  for (uint8_t& s : scales) {
    // Exponents in [123, 127] => scales in [2^-4, 1.0]
    s = static_cast<uint8_t>(123u + (next_rng(rng) % 5u));
  }

  std::vector<int32_t> expert_ids(static_cast<size_t>(kRoutedRows));
  std::vector<int32_t> token_ids(static_cast<size_t>(kRoutedRows));
  std::vector<float> r_weights(static_cast<size_t>(kRoutedRows));
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t slot = 0; slot < kTopK; ++slot) {
      const size_t idx = static_cast<size_t>(t * kTopK + slot);
      token_ids[idx] = t;
      // Skew expert 0 to receive 70 rows (>64 -> splits into 2 sorted blocks)
      expert_ids[idx] = (slot < 3 || (t % 2 == 0)) ? 0 : (1 + (t % 3));
      r_weights[idx] = 0.25f + 0.1f * static_cast<float>(slot);
    }
  }

  MoeGroupedWeightsView view{};
  view.packed_weights = packed_w.data();
  view.mxfp4_scales = scales.data();

  MoeTileWarmupState warmup{};
  check(warmup_rdna3_moe_tiles(&warmup), "Tile warmup must succeed");

  // Pass 0: GEMM1 FP32 scalar emulation vs FP64
  // Pass 1: GEMM1 FP16 WMMA (block_n=128) vs FP64
  // Pass 2: GEMM2 BF16 WMMA (block_n=64) with router weights vs FP64
  for (int pass = 0; pass < 3; ++pass) {
    MoeWmmaParams p{};
    p.num_tokens = kTokens;
    p.top_k = kTopK;
    p.routed_rows = kRoutedRows;
    p.num_experts = kExperts;
    p.n_dim = kN;
    p.k_dim = kK;
    p.quant_format = MoeQuantFormat::kMxfp4E2M1;
    p.clamp_limit = 16.0f;

    std::vector<float> act_for_stage;
    if (pass == 0) {
      p.block_n = kMoeWmmaBlockN128;
      p.wmma_dtype = MoeWmmaDtype::kFp16;
      p.stage = MoeGemmStage::kGemm1ClampedRelu2NoMul;
      p.force_scalar_emulation = true;
      act_for_stage = act;
    } else if (pass == 1) {
      p.block_n = kMoeWmmaBlockN128;
      p.wmma_dtype = MoeWmmaDtype::kFp16;
      p.stage = MoeGemmStage::kGemm1ClampedRelu2NoMul;
      p.force_scalar_emulation = false;
      act_for_stage = act;
    } else {
      p.block_n = kMoeWmmaBlockN64;
      p.wmma_dtype = MoeWmmaDtype::kBf16;
      p.stage = MoeGemmStage::kGemm2Linear;
      p.apply_router_weights = true;
      p.force_scalar_emulation = false;
      act_for_stage.resize(static_cast<size_t>(kRoutedRows * kK));
      for (float& v : act_for_stage) {
        v = det_uniform(rng, -0.5f, 0.5f);
      }
    }

    std::vector<float> out(static_cast<size_t>(kRoutedRows * kN), 0.0f);
    std::vector<double> ref;
    MoeWmmaTelemetry tel{};
    check(moe_w4a16_prefill_rdna3(act_for_stage.data(), view, expert_ids.data(),
                                  token_ids.data(), r_weights.data(), p, out.data(),
                                  &warmup, &tel),
          "moe_w4a16_prefill_rdna3 MXFP4 execution must succeed");

    check(tel.hbm_bf16_materialized_bytes == 0u,
          "MXFP4 hbm_bf16_materialized_bytes must be strictly 0");
    check(tel.zero_weight_repack, "zero_weight_repack must be true");
    check(tel.selected_path == MoeKernelPath::kWmma16x16x16Grouped,
          "M=20 must route to kWmma16x16x16Grouped");
    check(tel.tile_warmup_completed, "Telemetry must reflect tile_warmup_completed == true");
    check(tel.active_expert_blocks >= 5u,
          "Expert 0 with 70 rows must split into 2 sorted 64-row blocks");

    reference_fp64_moe_gemm(act_for_stage.data(), view, expert_ids.data(),
                            token_ids.data(), r_weights.data(), p, &ref);

    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    for (size_t i = 0u; i < ref.size(); ++i) {
      const double e = std::fabs(static_cast<double>(out[i]) - ref[i]);
      if (e > max_abs_err) {
        max_abs_err = e;
      }
      const double denom = std::max(1.0, std::fabs(ref[i]));
      const double rel = e / denom;
      if (rel > max_rel_err) {
        max_rel_err = rel;
      }
    }
    // Note: GEMM1 squares activations (range [0, 256]), so relative error is the
    // scale-invariant metric alongside absolute error.
    const double rel_tol = (pass == 0) ? 1e-5 : ((pass == 1) ? 1e-2 : 2.5e-2);
    if (max_rel_err > rel_tol) {
      std::fprintf(stderr, "  [DETAIL] MXFP4 pass=%d max_abs_err=%.6g max_rel_err=%.6g tol=%.6g\n",
                   pass, max_abs_err, max_rel_err, rel_tol);
    }
    check(max_rel_err <= rel_tol, "MXFP4 output must match FP64 reference within tolerance");
  }

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_mxfp4_accuracy_and_zero_hbm_materialization\n");
  }
}

void test_int4_g32_g64_g128_accuracy_and_zero_points() {
  const int before = g_failures;
  ++g_tests_run;

  uint32_t rng = 0x9e3779b9u;
  constexpr int32_t kTokens = 16;
  constexpr int32_t kTopK = 2;
  constexpr int32_t kRoutedRows = kTokens * kTopK;
  constexpr int32_t kExperts = 2;
  constexpr int32_t kN = 64;
  constexpr int32_t kK = 128;

  std::vector<float> act(static_cast<size_t>(kTokens * kK));
  for (float& v : act) {
    v = det_uniform(rng, -0.4f, 0.4f);
  }
  std::vector<uint8_t> packed_w(static_cast<size_t>(kExperts * kN * (kK / 2)));
  for (uint8_t& b : packed_w) {
    b = static_cast<uint8_t>(next_rng(rng) & 0xffu);
  }
  std::vector<int32_t> expert_ids(static_cast<size_t>(kRoutedRows));
  std::vector<int32_t> token_ids(static_cast<size_t>(kRoutedRows));
  for (int32_t t = 0; t < kTokens; ++t) {
    for (int32_t s = 0; s < kTopK; ++s) {
      const size_t idx = static_cast<size_t>(t * kTopK + s);
      token_ids[idx] = t;
      expert_ids[idx] = (t + s) % kExperts;
    }
  }

  const MoeQuantFormat formats[3] = {
      MoeQuantFormat::kInt4G32,
      MoeQuantFormat::kInt4G64,
      MoeQuantFormat::kInt4G128,
  };

  for (MoeQuantFormat fmt : formats) {
    const uint32_t gs = moe_quant_group_size(fmt);
    const size_t num_scales = static_cast<size_t>(kExperts * kN) * (static_cast<size_t>(kK) / gs);
    std::vector<float> scales(num_scales);
    std::vector<float> zps(num_scales);
    for (size_t i = 0u; i < num_scales; ++i) {
      scales[i] = det_uniform(rng, 0.02f, 0.08f);
      zps[i] = det_uniform(rng, 6.0f, 10.0f);
    }

    // Test both asymmetric explicit zero-points and symmetric nullptr zero-points.
    for (int use_zp = 0; use_zp < 2; ++use_zp) {
      MoeGroupedWeightsView view{};
      view.packed_weights = packed_w.data();
      view.int4_scales = scales.data();
      view.int4_zero_points = (use_zp != 0) ? zps.data() : nullptr;

      MoeWmmaParams p{};
      p.num_tokens = kTokens;
      p.top_k = kTopK;
      p.routed_rows = kRoutedRows;
      p.num_experts = kExperts;
      p.n_dim = kN;
      p.k_dim = kK;
      p.block_n = kMoeWmmaBlockN64;
      p.quant_format = fmt;
      p.wmma_dtype = MoeWmmaDtype::kFp16;
      p.stage = MoeGemmStage::kGemm1ClampedRelu2NoMul;
      p.clamp_limit = 16.0f;
      p.force_scalar_emulation = false;

      std::vector<float> out(static_cast<size_t>(kRoutedRows * kN), 0.0f);
      std::vector<double> ref;
      MoeWmmaTelemetry tel{};
      check(moe_w4a16_prefill_rdna3(act.data(), view, expert_ids.data(), token_ids.data(),
                                    nullptr, p, out.data(), nullptr, &tel),
            "INT4 moe_w4a16_prefill_rdna3 must succeed");
      check(tel.hbm_bf16_materialized_bytes == 0u,
            "INT4 hbm_bf16_materialized_bytes must be strictly 0");

      reference_fp64_moe_gemm(act.data(), view, expert_ids.data(), token_ids.data(),
                              nullptr, p, &ref);
      double max_err = 0.0;
      for (size_t i = 0u; i < ref.size(); ++i) {
        const double e = std::fabs(static_cast<double>(out[i]) - ref[i]);
        if (e > max_err) {
          max_err = e;
        }
      }
      check(max_err <= 2e-2, "INT4 G32/G64/G128 output must match FP64 reference");
    }
  }

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_int4_g32_g64_g128_accuracy_and_zero_points\n");
  }
}

void test_tile_warmup_state_transition_and_stall_guard() {
  const int before = g_failures;
  ++g_tests_run;

  MoeTileWarmupState state{};
  check(!state.tile_warmup_completed, "Initial tile_warmup_completed must be false");
  check(!state.latency_stall_guarded, "Initial latency_stall_guarded must be false");
  check(state.warmed_tile_configs == 0u, "Initial warmed_tile_configs must be 0");
  check(state.estimated_first_prefill_stall_ms == kMoeUnwarmedFirstPrefillStallMs,
        "Initial stall estimate must be 250.0 ms");

  check(!warmup_rdna3_moe_tiles(nullptr), "Null state must return false");

  check(warmup_rdna3_moe_tiles(&state), "First warmup_rdna3_moe_tiles call must succeed");
  check(state.tile_warmup_completed, "tile_warmup_completed must transition to true");
  check(state.latency_stall_guarded, "latency_stall_guarded must transition to true");
  check(state.warmed_tile_configs == 32u, "All 32 active tile configs must be warmed");
  check(state.warmup_invocations == 1u, "warmup_invocations must be 1");
  check(state.hbm_bf16_materialized_bytes == 0u,
        "Warmup must materialize 0 bytes of BF16 weights in HBM");
  check(state.estimated_first_prefill_stall_ms == 0.0,
        "First-prefill stall estimate must drop to 0.0 ms after warmup");

  // Idempotent second call
  check(warmup_rdna3_moe_tiles(&state), "Second warmup call must succeed idempotently");
  check(state.warmup_invocations == 2u, "warmup_invocations must increment to 2");
  check(state.warmed_tile_configs == 32u, "warmed_tile_configs must remain 32");

  // Validation negative tests
  MoeWmmaParams bad_p{};
  MoeGroupedWeightsView empty_v{};
  check(!validate_moe_wmma_params(bad_p, empty_v), "Empty params/weights must fail validation");
  bad_p.num_tokens = 16;
  bad_p.top_k = 1;
  bad_p.num_experts = 1;
  bad_p.n_dim = 64;
  bad_p.k_dim = 96; // Not divisible by G128
  bad_p.block_n = kMoeWmmaBlockN64;
  bad_p.quant_format = MoeQuantFormat::kInt4G128;
  uint8_t dummy_b = 0u;
  float dummy_f = 1.0f;
  empty_v.packed_weights = &dummy_b;
  empty_v.int4_scales = &dummy_f;
  check(!validate_moe_wmma_params(bad_p, empty_v),
        "K not divisible by group_size=128 must fail validation");

  if (g_failures == before) {
    ++g_tests_passed;
    std::printf("[PASS] test_tile_warmup_state_transition_and_stall_guard\n");
  }
}

} // namespace

int main() {
  test_crossover_routing_thresholds();
  test_clamped_relu2_no_mul_exact_parity();
  test_lds_xor_swizzle_bijection_and_bank_conflict_free();
  test_mxfp4_accuracy_and_zero_hbm_materialization();
  test_int4_g32_g64_g128_accuracy_and_zero_points();
  test_tile_warmup_state_transition_and_stall_guard();

  std::printf("Summary: %d/%d test suites passed (failures=%d)\n",
              g_tests_passed, g_tests_run, g_failures);
  return (g_failures == 0) ? 0 : 1;
}
