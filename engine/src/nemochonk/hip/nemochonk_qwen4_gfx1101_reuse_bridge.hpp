// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/nemochonk/hip/nemochonk_qwen4_gfx1101_reuse_bridge.hpp
//
// Qwen4 / RX 7800 XT (gfx1101, RDNA3 Wave32) existing Tier-S/Tier-A HIP kernel reuse bridge
// + ggml-org/llama.cpp#31802 inline quantized KV (Q8_0, Q4_0, F8_E4M3) dequant-in-attention
// adapter with #29510/#31802 unified multi-slot `kv_rows` row-list gather for
// NemoChonk-Nano-95B-A7B.
//
// Adapts existing read-only headers (zero modifications to upstream Tier-S kernels):
//   - engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh     (Lane L1, Tier S)
//   - engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh (Lane L2, Tier S)
//   - engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh       (Lane L3, Tier S)
//   - engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh (Lane L4, Tier S)
//   - engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh     (Lane L8, Tier A)
//
// Invariants:
//   - Explicit runtime opt-in config structs (NO static getenv, NO raw atoi).
//   - Delta-KLD = 0.0 (bit-exact / <1e-5f vs unfused FP16-materialized dequant-then-attend).
//   - Compiles cleanly on CPU-only C++20 hosts and under ROCm HIP (__HIPCC__).
#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <string_view>
#include <vector>

#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__) &&                          \
    __has_include("../../kernels/hip/gfx1101_fused_dequant_gemv.cuh") &&            \
    __has_include("../../kernels/hip/gfx1101_universal_wmma_prefill.cuh") &&        \
    __has_include("../../kernels/hip/gfx1101_kv_k8v4_hadamard.cuh") &&              \
    __has_include("../../kernels/hip/gfx1101_spec_verify_smallbatch.cuh") &&        \
    __has_include("../../kernels/hip/gfx1101_hybrid_attn_traits.cuh")
#define NEMOCHONK_HAS_UPSTREAM_GFX1101_HEADERS 1
#include "../../kernels/hip/gfx1101_fused_dequant_gemv.cuh"
#include "../../kernels/hip/gfx1101_hybrid_attn_traits.cuh"
#include "../../kernels/hip/gfx1101_kv_k8v4_hadamard.cuh"
#include "../../kernels/hip/gfx1101_spec_verify_smallbatch.cuh"
#include "../../kernels/hip/gfx1101_universal_wmma_prefill.cuh"
#else
#define NEMOCHONK_HAS_UPSTREAM_GFX1101_HEADERS 0
#endif

namespace strata::nemochonk::hip {

// ============================================================================
// 1. Hardware Constants & Architecture Guards (gfx1101 / RX 7800 XT)
// ============================================================================

inline constexpr uint32_t kReuseWaveSize = 32U;
inline constexpr uint32_t kReuseCuCount = 60U;
inline constexpr uint32_t kReuseTargetWmmaBlocks = kReuseCuCount * 2U;  // 120 blocks (2/CU)
inline constexpr uint32_t kReuseTargetSplitKvWgs = kReuseCuCount * 4U;  // 240 WGs (4/CU)
inline constexpr std::size_t kReuseMaxLdsBytes = 65536U;                // 64 KiB/CU
inline constexpr uint64_t kReuseMallBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB MALL

// Lane L2 WMMA 16x16x16 prefill tile constants (gfx1101_universal_wmma_prefill.cuh)
inline constexpr uint32_t kWmmaInstM = 16U;
inline constexpr uint32_t kWmmaInstN = 16U;
inline constexpr uint32_t kWmmaInstK = 16U;
inline constexpr uint32_t kWmmaTileM = 64U;
inline constexpr uint32_t kWmmaTileN = 64U;
inline constexpr uint32_t kWmmaTileK = 32U;
inline constexpr uint32_t kWmmaThreads = 128U;
inline constexpr uint32_t kWmmaMinBlocksPerCu = 2U;
inline constexpr uint32_t kWmmaSwizzleGroupM = 4U;
inline constexpr std::size_t kWmmaDoubleBufLdsBytes = 16384U;

// Lane L3 K8V4 Hadamard constants (gfx1101_kv_k8v4_hadamard.cuh)
inline constexpr uint32_t kK8GroupSize = 64U;
inline constexpr uint32_t kV4GroupSize = 32U;
inline constexpr uint32_t kMaxKvSplits = 128U;
inline constexpr uint32_t kK8V4Threads = 32U;
inline constexpr uint32_t kK8V4MinBlocksPerCu = 8U;
inline constexpr float kK8V4Fp16MinSubnormal = 5.960464477539063e-8f;
inline constexpr float kK8ScaleMaxFinite = 515.5f;
inline constexpr float kV4ScaleMaxFinite = 8188.0f;

// Lane L4 Small-Batch MTP Verify constants (gfx1101_spec_verify_smallbatch.cuh)
inline constexpr uint32_t kMtpVerifyMinN = 2U;
inline constexpr uint32_t kMtpVerifyMaxN = 5U;
inline constexpr uint32_t kMtpVerifyThreads = 256U;
inline constexpr uint32_t kMtpVerifyMinBlocksPerCu = 2U;
inline constexpr uint32_t kMtpVerifyRowsPerBlock = 16U;  // 8 Wave32s x 2 rows/wave
inline constexpr uint32_t kMtpVerifyMaxTopK = 64U;

// Lane L8 Hybrid Attention Trait constants (gfx1101_hybrid_attn_traits.cuh)
inline constexpr uint32_t kHybridChunkSize = 16U;
inline constexpr uint32_t kHybridLdsPadHalfs = 8U;

#if NEMOCHONK_HAS_UPSTREAM_GFX1101_HEADERS
static_assert(kReuseCuCount == static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kGfx1101CuCount));
static_assert(kReuseTargetWmmaBlocks ==
              static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kGfx1101TargetBlocks));
static_assert(kReuseMaxLdsBytes == strata::kernels::gfx1101_wmma::kGfx1101MaxLds);
static_assert(kWmmaTileM == static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kTileM));
static_assert(kWmmaTileN == static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kTileN));
static_assert(kWmmaTileK == static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kTileK));
static_assert(kWmmaThreads == static_cast<uint32_t>(strata::kernels::gfx1101_wmma::kThreads));
static_assert(kK8GroupSize == static_cast<uint32_t>(strata::kernels::hip_k8v4::kK8Group));
static_assert(kV4GroupSize == static_cast<uint32_t>(strata::kernels::hip_k8v4::kV4Group));
static_assert(kMaxKvSplits == static_cast<uint32_t>(strata::kernels::hip_k8v4::kMaxKvSplits));
static_assert(kMtpVerifyMaxN ==
              static_cast<uint32_t>(strata::kernels::hip_gfx1101_verify::kMaxSmallBatchN));
static_assert(kHybridChunkSize ==
              static_cast<uint32_t>(strata::kernels::hip::hybrid_attn::hw::kWmmaTileM));
static_assert(kHybridLdsPadHalfs ==
              static_cast<uint32_t>(strata::kernels::hip::hybrid_attn::hw::kLdsPadHalfs));
#endif

/// Exact gfx11* WMMA architecture match (handles ":sramecc-:xnack-" suffixes).
inline bool is_gfx11_wmma_arch_name(std::string_view gcn) noexcept {
  auto eq = [gcn](std::string_view target) noexcept {
    if (gcn.size() < target.size()) return false;
    if (gcn.substr(0, target.size()) != target) return false;
    return gcn.size() == target.size() || gcn[target.size()] == ':';
  };
  return eq("gfx1100") || eq("gfx1101") || eq("gfx1102") || eq("gfx1103") || eq("gfx1150") ||
         eq("gfx1151");
}

// ============================================================================
// 2. Quantization Format Contracts (IQ2_S=22, IQ3_XXS=18, Q4_K=12, Q8_0=8, F16, BF16)
// ============================================================================

enum class GgmlQuantId : int32_t {
  F16 = 1,
  Q4_0 = 2,
  Q8_0 = 8,
  Q4_K = 12,
  IQ3_XXS = 18,
  IQ2_S = 22,
  BF16 = 30,
  F8_E4M3 = 39,
};

struct QuantKernelContract {
  GgmlQuantId id = GgmlQuantId::F16;
  std::string_view name = "F16";
  uint32_t qk = 1U;             // weights per quantization block
  uint32_t block_bytes = 2U;    // bytes per block
  uint32_t l1_ipb = 0U;         // items/block in gfx1101_fused_dequant_gemv.cuh
  std::size_t l1_lds_bytes = 0; // LDS grid table bytes in Lane L1
  bool supports_l1_fused_gemv = false;
  bool supports_l2_wmma_prefill = false;
  int32_t l2_weight_format_code = -1;  // gfx1101_wmma::WeightFormat code
  uint32_t l2_k_align = 32U;
  bool supports_l4_spec_verify = false;
  int32_t l4_verify_quant_code = -1;   // hip_gfx1101_verify::VerifyQuantType code
};

constexpr QuantKernelContract get_quant_kernel_contract(GgmlQuantId id) noexcept {
  switch (id) {
    case GgmlQuantId::IQ2_S:
      return QuantKernelContract{
          GgmlQuantId::IQ2_S, "IQ2_S", 256U, 82U, 8U, 1024U * sizeof(uint64_t),
          true, false, -1, 256U, false, -1};
    case GgmlQuantId::IQ3_XXS:
      return QuantKernelContract{
          GgmlQuantId::IQ3_XXS, "IQ3_XXS", 256U, 98U, 8U, 128U * sizeof(uint64_t),
          true, false, -1, 256U, false, -1};
    case GgmlQuantId::Q4_K:
      return QuantKernelContract{
          GgmlQuantId::Q4_K, "Q4_K", 256U, 144U, 16U, 0U,
          true, true, 112, 256U, true, 12};
    case GgmlQuantId::Q8_0:
      return QuantKernelContract{
          GgmlQuantId::Q8_0, "Q8_0", 32U, 34U, 0U, 0U,
          false, true, 108, 32U, true, 8};
    case GgmlQuantId::F16:
      return QuantKernelContract{
          GgmlQuantId::F16, "F16", 1U, 2U, 0U, 0U,
          false, true, 0, 32U, false, -1};
    case GgmlQuantId::BF16:
      return QuantKernelContract{
          GgmlQuantId::BF16, "BF16", 1U, 2U, 0U, 0U,
          false, true, 1, 32U, false, -1};
    case GgmlQuantId::Q4_0:
      return QuantKernelContract{
          GgmlQuantId::Q4_0, "Q4_0", 32U, 18U, 0U, 0U,
          false, false, -1, 32U, false, -1};
    case GgmlQuantId::F8_E4M3:
      return QuantKernelContract{
          GgmlQuantId::F8_E4M3, "F8_E4M3", 1U, 1U, 0U, 0U,
          false, false, -1, 32U, false, -1};
  }
  return QuantKernelContract{};
}

// ============================================================================
// 3. Explicit Runtime Opt-In Configuration (NO static getenv, NO raw atoi)
// ============================================================================

struct SpecVerifyGuardrailConfig {
  bool enable_smallbatch_verify = false;  // Explicit opt-in (default OFF)
  bool force_wave32_non_gfx1101 = false;
  // PR #8737 Win11 HIP hard-prohibition flags (must all remain false):
  bool mtp_cond_graph = false;
  bool mtp_dual_stream = false;
  bool mtp_fast_prob_sample = false;
  bool verify_async_launch = false;
  // Probability gating: when tau > 0.0f, prob_gate_is_top must be true.
  float tau = 0.0f;
  bool prob_gate_is_top = true;
};

struct Gfx1101ReuseBridgeConfig {
  bool enable_l1_fused_gemv = false;
  bool enable_l2_wmma_prefill = false;
  bool enable_l3_k8v4_hadamard = false;
  bool enable_l8_hybrid_traits = false;
  uint32_t l2_splitk_max = 4U;
  uint64_t l2_splitk_vram_budget_bytes = 64ULL * 1024ULL * 1024ULL;
  SpecVerifyGuardrailConfig l4_verify{};
  std::string_view gcn_arch_name = "gfx1101";
  uint32_t warp_size = kReuseWaveSize;
};

// ============================================================================
// 4. Existing Tier-S / Tier-A Launch-Bound Planners for NemoChonk-95B Shapes
// ============================================================================

// --- 4a. Lane L1: Wave32 Subwarp Fused Dequant-GEMV (IQ2_S=22, IQ3_XXS=18, Q4_K=12) ---
struct FusedGemvLaunchPlan {
  bool valid = false;
  GgmlQuantId quant = GgmlQuantId::Q4_K;
  uint32_t n_in = 0U;
  uint32_t n_out = 0U;
  uint32_t ncols = 0U;
  uint32_t subwarp = 0U;            // 8, 16, or 32
  uint32_t rows_per_block = 0U;     // 256 / subwarp
  uint32_t threads_per_block = 256U;
  uint32_t min_blocks_per_cu = 4U;  // __launch_bounds__(256, 4)
  uint32_t grid_x = 0U;
  uint32_t col_launches = 0U;       // ceil(ncols / 4)
  std::size_t lds_bytes = 0U;
  std::size_t row_bytes = 0U;
};

inline FusedGemvLaunchPlan plan_l1_fused_gemv(const Gfx1101ReuseBridgeConfig& cfg,
                                              GgmlQuantId quant,
                                              uint32_t n_in,
                                              uint32_t n_out,
                                              uint32_t ncols = 1U) noexcept {
  FusedGemvLaunchPlan plan{};
  plan.quant = quant;
  plan.n_in = n_in;
  plan.n_out = n_out;
  plan.ncols = ncols;

  if (!cfg.enable_l1_fused_gemv || cfg.warp_size != kReuseWaveSize ||
      !is_gfx11_wmma_arch_name(cfg.gcn_arch_name)) {
    return plan;
  }
  const QuantKernelContract qc = get_quant_kernel_contract(quant);
  if (!qc.supports_l1_fused_gemv || n_in == 0U || (n_in & 255U) != 0U || n_out == 0U ||
      ncols == 0U) {
    return plan;
  }
  const uint32_t n_blocks = n_in / qc.qk;
  const uint32_t n_items = n_blocks * qc.l1_ipb;
  if (n_items <= 32U) {
    plan.subwarp = 8U;
  } else if (n_items <= 96U) {
    plan.subwarp = 16U;
  } else {
    plan.subwarp = 32U;
  }
  plan.rows_per_block = plan.threads_per_block / plan.subwarp;
  plan.grid_x = (n_out + plan.rows_per_block - 1U) / plan.rows_per_block;
  plan.col_launches = (ncols + 3U) / 4U;
  plan.lds_bytes = qc.l1_lds_bytes;
  plan.row_bytes = static_cast<std::size_t>(n_blocks) * static_cast<std::size_t>(qc.block_bytes);
  plan.valid = (plan.lds_bytes <= kReuseMaxLdsBytes && plan.grid_x > 0U);
  return plan;
}

// --- 4b. Lane L2: Universal Wave32 16x16x16 FP16 WMMA Prefill (F16, BF16, Q8_0, Q4_K) ---
struct WmmaPrefillLaunchPlan {
  bool valid = false;
  GgmlQuantId quant = GgmlQuantId::F16;
  int32_t weight_format_code = -1;
  uint32_t T = 0U;
  uint32_t N = 0U;
  uint32_t K = 0U;
  uint32_t wmma_m = kWmmaInstM;
  uint32_t wmma_n = kWmmaInstN;
  uint32_t wmma_k = kWmmaInstK;
  uint32_t tile_m = kWmmaTileM;
  uint32_t tile_n = kWmmaTileN;
  uint32_t tile_k = kWmmaTileK;
  uint32_t threads_per_block = kWmmaThreads;
  uint32_t min_blocks_per_cu = kWmmaMinBlocksPerCu;
  std::size_t lds_bytes = kWmmaDoubleBufLdsBytes;
  uint32_t grid_x = 0U;
  uint32_t grid_z = 1U;  // deterministic Split-K factor
  uint64_t splitk_scratch_used_bytes = 0ULL;
};

inline WmmaPrefillLaunchPlan plan_l2_wmma_prefill(const Gfx1101ReuseBridgeConfig& cfg,
                                                  GgmlQuantId quant,
                                                  uint32_t T,
                                                  uint32_t N,
                                                  uint32_t K,
                                                  uint64_t caller_scratch_bytes = 0ULL) noexcept {
  WmmaPrefillLaunchPlan plan{};
  plan.quant = quant;
  plan.T = T;
  plan.N = N;
  plan.K = K;

  if (!cfg.enable_l2_wmma_prefill || cfg.warp_size != kReuseWaveSize ||
      !is_gfx11_wmma_arch_name(cfg.gcn_arch_name)) {
    return plan;
  }
  const QuantKernelContract qc = get_quant_kernel_contract(quant);
  if (!qc.supports_l2_wmma_prefill || T == 0U || N == 0U || K == 0U) {
    return plan;
  }
  if ((K % qc.l2_k_align) != 0U || (K % kWmmaTileK) != 0U) {
    return plan;
  }
  plan.weight_format_code = qc.l2_weight_format_code;

  const uint32_t num_m = (T + kWmmaTileM - 1U) / kWmmaTileM;
  const uint32_t num_n = (N + kWmmaTileN - 1U) / kWmmaTileN;
  const uint64_t base_blocks = static_cast<uint64_t>(num_m) * static_cast<uint64_t>(num_n);
  if (base_blocks == 0ULL || base_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    return plan;
  }
  plan.grid_x = static_cast<uint32_t>(base_blocks);

  const uint32_t max_z = std::clamp(cfg.l2_splitk_max, 1U, 8U);
  const uint64_t budget = std::min(caller_scratch_bytes, cfg.l2_splitk_vram_budget_bytes);
  const uint64_t slice_elems = static_cast<uint64_t>(T) * static_cast<uint64_t>(N);
  const uint32_t k_chunks = K / std::max(qc.l2_k_align, kWmmaTileK);

  uint32_t nz = 1U;
  if (budget > 0ULL && max_z > 1U && plan.grid_x < kReuseTargetWmmaBlocks && slice_elems > 0ULL) {
    while (nz * 2U <= max_z && plan.grid_x * nz < kReuseTargetWmmaBlocks &&
           (k_chunks % (nz * 2U)) == 0U && (k_chunks / (nz * 2U)) >= 2U &&
           slice_elems <= budget / (static_cast<uint64_t>(nz * 2U) * sizeof(float))) {
      nz *= 2U;
    }
  }
  plan.grid_z = nz;
  plan.splitk_scratch_used_bytes =
      (nz > 1U) ? (static_cast<uint64_t>(nz) * slice_elems * sizeof(float)) : 0ULL;
  plan.valid = (plan.lds_bytes <= kReuseMaxLdsBytes);
  return plan;
}

// --- 4c. Lane L3: K8V4 Hadamard & 60-CU Split-KV Flash-Decoding ---
struct K8V4SplitKvLaunchPlan {
  bool valid = false;
  uint32_t seq_len = 0U;
  uint32_t n_head = 0U;
  uint32_t n_kv_heads = 0U;
  uint32_t head_dim = 0U;
  bool rotate_k = false;
  bool rotate_v = true;
  uint32_t num_splits = 0U;
  uint32_t stage1_grid_x = 0U;
  uint32_t stage1_grid_y = 0U;
  uint32_t stage2_grid_x = 0U;
  uint32_t threads_per_block = kK8V4Threads;
  uint32_t min_blocks_per_cu = kK8V4MinBlocksPerCu;
  std::size_t lds_bytes = 0U;
  std::size_t scratch_floats = 0U;
  float fwht_inv_sqrt_n = 0.0f;
};

inline uint32_t compute_gfx1101_kv_splits(uint32_t seq_len, uint32_t n_head) noexcept {
  if (seq_len <= 128U || n_head == 0U) return 1U;
  constexpr uint32_t kMinTokensPerSplit = 64U;
  const uint32_t max_by_len = (seq_len + kMinTokensPerSplit - 1U) / kMinTokensPerSplit;
  uint32_t splits = (kReuseTargetSplitKvWgs + n_head - 1U) / n_head;
  if (splits < 1U) splits = 1U;
  if (splits > max_by_len) splits = max_by_len;
  if (splits > kMaxKvSplits) splits = kMaxKvSplits;
  return splits;
}

inline K8V4SplitKvLaunchPlan plan_l3_k8v4_split_kv(const Gfx1101ReuseBridgeConfig& cfg,
                                                   uint32_t seq_len,
                                                   uint32_t n_head,
                                                   uint32_t n_kv_heads,
                                                   uint32_t head_dim,
                                                   bool rotate_k = false,
                                                   bool rotate_v = true) noexcept {
  K8V4SplitKvLaunchPlan plan{};
  plan.seq_len = seq_len;
  plan.n_head = n_head;
  plan.n_kv_heads = n_kv_heads;
  plan.head_dim = head_dim;
  plan.rotate_k = rotate_k;
  plan.rotate_v = rotate_v;

  if (!cfg.enable_l3_k8v4_hadamard || cfg.warp_size != kReuseWaveSize ||
      !is_gfx11_wmma_arch_name(cfg.gcn_arch_name)) {
    return plan;
  }
  if (seq_len == 0U || n_head == 0U || n_kv_heads == 0U || (n_head % n_kv_heads) != 0U) {
    return plan;
  }
  if (head_dim != 64U && head_dim != 128U && head_dim != 256U) {
    return plan;
  }
  plan.num_splits = compute_gfx1101_kv_splits(seq_len, n_head);
  plan.stage1_grid_x = plan.num_splits;
  plan.stage1_grid_y = n_head;
  plan.stage2_grid_x = n_head;
  plan.scratch_floats = static_cast<std::size_t>(plan.num_splits) *
                        static_cast<std::size_t>(n_head) *
                        static_cast<std::size_t>(head_dim + 2U);
  plan.fwht_inv_sqrt_n =
      (head_dim == 64U) ? 0.125f : ((head_dim == 128U) ? 0.08838834764831845f : 0.0625f);
  plan.valid = true;
  return plan;
}

// --- 4d. Lane L4: Small-Batch N=2..5 MTP Speculative Verification (Q8_0=8, Q4_K=12) ---
struct SpecVerifyLaunchPlan {
  bool valid = false;
  bool guardrails_ok = false;
  std::string_view reason = "uninitialized";
  GgmlQuantId quant = GgmlQuantId::Q8_0;
  int32_t verify_quant_code = -1;
  uint32_t n_in = 0U;
  uint32_t n_out = 0U;
  uint32_t n_tok = 0U;  // N in [2..5]
  uint32_t grid_x = 0U;
  uint32_t threads_per_block = kMtpVerifyThreads;
  uint32_t min_blocks_per_cu = kMtpVerifyMinBlocksPerCu;
  std::size_t lds_bytes = 0U;
};

inline SpecVerifyLaunchPlan plan_l4_spec_verify_smallbatch(const Gfx1101ReuseBridgeConfig& cfg,
                                                           GgmlQuantId quant,
                                                           uint32_t n_in,
                                                           uint32_t n_out,
                                                           uint32_t n_tok) noexcept {
  SpecVerifyLaunchPlan plan{};
  plan.quant = quant;
  plan.n_in = n_in;
  plan.n_out = n_out;
  plan.n_tok = n_tok;

  const SpecVerifyGuardrailConfig& g = cfg.l4_verify;
  if (!g.enable_smallbatch_verify) {
    plan.reason = "smallbatch verify disabled in config (default OFF)";
    return plan;
  }
  if (g.mtp_cond_graph) {
    plan.reason = "blocked: mtp_cond_graph forbidden on Win11 HIP (PR #8737)";
    return plan;
  }
  if (g.mtp_dual_stream) {
    plan.reason = "blocked: mtp_dual_stream forbidden on Win11 HIP (PR #8737)";
    return plan;
  }
  if (g.mtp_fast_prob_sample) {
    plan.reason = "blocked: mtp_fast_prob_sample CUDA-only path forbidden (PR #8737)";
    return plan;
  }
  if (g.verify_async_launch) {
    plan.reason = "blocked: verify_async_launch must be false on Win11 HIP (PR #8737)";
    return plan;
  }
  if (g.tau > 0.0f && !g.prob_gate_is_top) {
    plan.reason = "blocked: prob_gate must be 'top' when tau > 0 (PR #8737)";
    return plan;
  }
  if (cfg.warp_size != kReuseWaveSize) {
    plan.reason = "device is not Wave32";
    return plan;
  }
  const bool is_gfx1101 = (cfg.gcn_arch_name == "gfx1101") ||
                          (cfg.gcn_arch_name.size() > 7U &&
                           cfg.gcn_arch_name.substr(0, 8) == "gfx1101:");
  if (!is_gfx1101 && !g.force_wave32_non_gfx1101) {
    plan.reason = "device is not gfx1101 and force_wave32_non_gfx1101 is false";
    return plan;
  }
  plan.guardrails_ok = true;

  const QuantKernelContract qc = get_quant_kernel_contract(quant);
  if (!qc.supports_l4_spec_verify) {
    plan.reason = "unsupported quant format for L4 small-batch verify (requires Q8_0 or Q4_K)";
    return plan;
  }
  if (n_tok < kMtpVerifyMinN || n_tok > kMtpVerifyMaxN || n_in == 0U || n_out == 0U) {
    plan.reason = "invalid N (must be 2..5) or zero matrix dimensions";
    return plan;
  }
  if ((n_in % qc.qk) != 0U) {
    plan.reason = "n_in not aligned to quant block size";
    return plan;
  }

  plan.verify_quant_code = qc.l4_verify_quant_code;
  plan.grid_x = (n_out + kMtpVerifyRowsPerBlock - 1U) / kMtpVerifyRowsPerBlock;
  // LDS staging matches verify_mmvq_q4k_w32_kernel / verify_mmvq_q80_w32_kernel:
  // Q4_K: sx_ds[N_TOK][16] (4 B) + sx_qs[N_TOK][16][10] (4 B)
  // Q8_0: sx_ds[N_TOK][8]  (4 B) + sx_qs[N_TOK][8][8]   (4 B)
  if (quant == GgmlQuantId::Q4_K) {
    plan.lds_bytes = static_cast<std::size_t>(n_tok) * (16U * 4U + 16U * 10U * 4U);
  } else {
    plan.lds_bytes = static_cast<std::size_t>(n_tok) * (8U * 4U + 8U * 8U * 4U);
  }
  plan.valid = (plan.lds_bytes <= kReuseMaxLdsBytes);
  plan.reason = plan.valid ? "enabled" : "LDS budget exceeded";
  return plan;
}

// --- 4e. Lane L8: Hybrid Linear-State (GDP) + INT8 Block-Indexer (DSA) Traits ---
struct HybridAttnReuseSummary {
  bool valid = false;
  // GDP linear attention (head_dim = 128, chunk = 16)
  uint32_t gdp_state_dim = kGdpQkDim;        // 128
  uint32_t gdp_chunk_size = kHybridChunkSize; // 16
  uint32_t gdp_tiles_per_state = kGdpQkDim / kWmmaInstM;  // 8
  uint32_t gdp_threads_per_block = (kGdpQkDim / kWmmaInstM) * kReuseWaveSize;  // 256
  std::size_t gdp_scan_lds_bytes = 0U;
  // DSA block indexer (idx_dim = 128, idx_heads = 4, top_k = 2048)
  uint32_t dsa_idx_dim = kDsaIndexerHeadDim;  // 128
  uint32_t dsa_idx_heads = kDsaIndexerHeads;  // 4
  uint32_t dsa_active_lanes = kReuseWaveSize; // 32
  uint32_t dsa_dot4_iters = kDsaIndexerHeadDim / 128U;  // 1
  uint32_t dsa_top_k = kDsaTopK;              // 2048
  std::size_t dsa_query_lds_bytes = 0U;
};

inline HybridAttnReuseSummary build_l8_hybrid_attn_reuse_summary(
    const Gfx1101ReuseBridgeConfig& cfg) noexcept {
  HybridAttnReuseSummary s{};
  if (!cfg.enable_l8_hybrid_traits || cfg.warp_size != kReuseWaveSize ||
      !is_gfx11_wmma_arch_name(cfg.gcn_arch_name)) {
    return s;
  }
  const std::size_t k_stride = static_cast<std::size_t>(s.gdp_state_dim + kHybridLdsPadHalfs);
  const std::size_t chunk = static_cast<std::size_t>(s.gdp_chunk_size);
  const std::size_t sdim = static_cast<std::size_t>(s.gdp_state_dim);
  const std::size_t waves = static_cast<std::size_t>(s.gdp_tiles_per_state);
  s.gdp_scan_lds_bytes =
      sizeof(uint16_t) * (2U * chunk * k_stride + sdim * chunk + 2U * chunk * chunk) +
      sizeof(float) * (2U * chunk * sdim + chunk * waves + 2U * chunk + sdim);

  // Matches BlockIndexerQueryInt8<4, 128> layout in gfx1101_hybrid_attn_traits.cuh
  s.dsa_query_lds_bytes = static_cast<std::size_t>(s.dsa_idx_heads) *
                              static_cast<std::size_t>(s.dsa_idx_dim) * sizeof(int8_t) +
                          static_cast<std::size_t>(s.dsa_idx_heads) * 2U * sizeof(float) +
                          2U * sizeof(float);
  s.valid = (s.gdp_scan_lds_bytes <= kReuseMaxLdsBytes) &&
            (s.dsa_query_lds_bytes <= kReuseMaxLdsBytes / 2U);
  return s;
}

// --- 4f. NemoChonk-95B Canonical Shape Descriptor Catalog ---
struct NemoChonkProjectionShape {
  std::string_view name;
  uint32_t n_in = 0U;
  uint32_t n_out = 0U;
};

inline constexpr std::array<NemoChonkProjectionShape, 6> kNemoChonk95BProjectionShapes = {{
    {"trunk_attn_qkv", kDim, kDim},                          // 3072 -> 3072
    {"moe_expert_in_latent", kDim, kMoeExpertLatentDim},     // 3072 -> 768
    {"moe_expert_gate_up", kMoeExpertLatentDim, kMoeExpertHiddenDim},  // 768 -> 4096
    {"moe_expert_down_latent", kMoeExpertHiddenDim, kMoeExpertLatentDim},  // 4096 -> 768
    {"moe_expert_out_proj", kMoeExpertLatentDim, kDim},      // 768 -> 3072
    {"mtp_lm_head_verify", kDim, kVocabSize},                // 3072 -> 262144
}};

// ============================================================================
// 5. ggml-org/llama.cpp#31802 Inline Quantized KV Dequant-in-Attention Adapter
//    + #29510/#31802 Unified Multi-Slot `kv_rows` Row-List Gather
// ============================================================================

enum class KvCacheQuantType : uint8_t {
  F16 = 0,
  Q8_0 = 1,
  Q4_0 = 2,
  F8_E4M3 = 3,
};

enum class InlineKvAttnStatus : uint8_t {
  Ok = 0,
  DisabledByConfig = 1,
  InvalidArgument = 2,
  InvalidKvRowIndex = 3,
  UnsupportedHeadDim = 4,
};

struct InlineQuantKvAttnConfig {
  bool enable_inline_dequant_attn = false;  // Explicit opt-in toggle (NO static getenv)
  bool enable_multislot_kv_rows = true;     // #29510/#31802 row-list gather
  bool wmma_fp16_fragment_round = true;     // Rounds inline-dequantized KV to FP16 WMMA fragment
  KvCacheQuantType k_type = KvCacheQuantType::F8_E4M3;
  KvCacheQuantType v_type = KvCacheQuantType::F8_E4M3;
};

// --- 5a. Exact IEEE-754 FP16 & OCP FP8 E4M3FN Scalar Conversion Helpers ---

inline uint16_t f32_to_f16_bits(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  const uint32_t abs_bits = bits & 0x7FFFFFFFU;

  if (abs_bits >= 0x7F800000U) {
    // Inf or NaN
    if (abs_bits > 0x7F800000U) {
      return static_cast<uint16_t>(sign | 0x7E00U | ((bits >> 13U) & 0x01FFU));
    }
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  if (abs_bits >= 0x477FE000U) {
    // Overflow to +/- Inf (round-to-nearest-even boundary at 65520.0f)
    if (abs_bits >= 0x47800000U) {
      return static_cast<uint16_t>(sign | 0x7C00U);
    }
  }
  const int32_t exp = static_cast<int32_t>((abs_bits >> 23U) & 0xFFU) - 127;
  uint32_t mant = abs_bits & 0x007FFFFFU;

  if (exp < -24) {
    return static_cast<uint16_t>(sign);
  }
  if (exp < -14) {
    // Subnormal FP16
    const uint32_t shift = static_cast<uint32_t>(-14 - exp);
    const uint32_t full_mant = 0x00800000U | mant;
    const uint32_t half_lsb = 1U << (shift + 12U);
    const uint32_t rem_mask = (1U << (shift + 13U)) - 1U;
    uint32_t sub = full_mant >> (shift + 13U);
    const uint32_t rem = full_mant & rem_mask;
    if (rem > half_lsb || (rem == half_lsb && (sub & 1U) != 0U)) {
      ++sub;
    }
    return static_cast<uint16_t>(sign | sub);
  }
  if (exp > 15) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  uint32_t h_exp = static_cast<uint32_t>(exp + 15);
  uint32_t h_mant = mant >> 13U;
  const uint32_t rem = mant & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h_mant & 1U) != 0U)) {
    ++h_mant;
    if (h_mant == 0x0400U) {
      h_mant = 0U;
      ++h_exp;
      if (h_exp >= 31U) {
        return static_cast<uint16_t>(sign | 0x7C00U);
      }
    }
  }
  return static_cast<uint16_t>(sign | (h_exp << 10U) | h_mant);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);

  uint32_t fbits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      fbits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      fbits = sign | (static_cast<uint32_t>(e + 127) << 23U) | (m << 13U);
    }
  } else if (exp == 31U) {
    fbits = sign | 0x7F800000U | (mant << 13U);
  } else {
    fbits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  return std::bit_cast<float>(fbits);
}

inline float round_f32_to_f16_value(float x) noexcept {
  return f16_bits_to_f32(f32_to_f16_bits(x));
}

// OCP FP8 E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa; no Inf, NaN = 0x7F/0xFF, max = 448.0f.
inline constexpr float kFp8E4M3MaxFinite = 448.0f;

inline uint8_t f32_to_f8_e4m3(float value) noexcept {
  if (!std::isfinite(value)) {
    return std::signbit(value) ? 0xFFU : 0x7FU;
  }
  const uint8_t sign = std::signbit(value) ? 0x80U : 0x00U;
  float ax = std::fabs(value);
  if (ax > kFp8E4M3MaxFinite) {
    ax = kFp8E4M3MaxFinite;
  }
  if (ax == 0.0f) {
    return sign;
  }

  const uint32_t bits = std::bit_cast<uint32_t>(ax);
  const int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127;
  const uint32_t mant = bits & 0x007FFFFFU;

  if (exp < -9) {
    return sign;
  }
  if (exp < -6) {
    // Subnormal E4M3: value = (sub / 8) * 2^-6 = sub * 2^-9
    const uint32_t shift = static_cast<uint32_t>(-6 - exp);
    const uint32_t full_mant = 0x00800000U | mant;
    const uint32_t rshift = shift + 20U;
    uint32_t sub = full_mant >> rshift;
    const uint32_t rem = full_mant & ((1U << rshift) - 1U);
    const uint32_t half = 1U << (rshift - 1U);
    if (rem > half || (rem == half && (sub & 1U) != 0U)) {
      ++sub;
    }
    if (sub >= 8U) {
      return static_cast<uint8_t>(sign | 0x08U);  // smallest normal (exp=1, mant=0)
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(sub));
  }

  uint32_t e4 = static_cast<uint32_t>(exp + 7);
  uint32_t m3 = mant >> 20U;
  const uint32_t rem = mant & 0xFFFFFU;
  if (rem > 0x80000U || (rem == 0x80000U && (m3 & 1U) != 0U)) {
    ++m3;
    if (m3 == 8U) {
      m3 = 0U;
      ++e4;
    }
  }
  if (e4 > 15U || (e4 == 15U && m3 >= 7U)) {
    // Clamp to max finite 448.0f (exp=15, mant=6 -> 0x7E)
    return static_cast<uint8_t>(sign | 0x7EU);
  }
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3U) | m3));
}

inline float f8_e4m3_to_f32(uint8_t code) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(code) & 0x80U) << 24U;
  const uint32_t exp = (static_cast<uint32_t>(code) >> 3U) & 0x0FU;
  const uint32_t mant = static_cast<uint32_t>(code) & 0x07U;

  if (exp == 15U && mant == 7U) {
    return 0.0f;
  }
  if (exp == 0U) {
    if (mant == 0U) {
      return std::bit_cast<float>(sign);
    }
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);  // mant * 2^-9
    return (sign != 0U) ? -mag : mag;
  }
  const uint32_t f_exp = (exp + 120U) << 23U;  // exp - 7 + 127 = exp + 120
  const uint32_t f_mant = mant << 20U;
  return std::bit_cast<float>(sign | f_exp | f_mant);
}

// --- 5b. Binary-Compatible Quantized KV Block Layouts (32-Element Blocks) ---

inline constexpr uint32_t kKvQuantBlockSize = 32U;

struct BlockKvQ8_0 {
  uint16_t d = 0U;              // FP16 scale
  int8_t qs[kKvQuantBlockSize]{};
};
static_assert(sizeof(BlockKvQ8_0) == 34U, "BlockKvQ8_0 must match GGML block_q8_0 (34 B)");

struct BlockKvQ4_0 {
  uint16_t d = 0U;                   // FP16 scale
  uint8_t qs[kKvQuantBlockSize / 2]{};  // lo nibble = elem j, hi nibble = elem j + 16
};
static_assert(sizeof(BlockKvQ4_0) == 18U, "BlockKvQ4_0 must match GGML block_q4_0 (18 B)");

struct BlockKvF8E4M3 {
  uint16_t d = 0U;               // FP16 per-block scale (1.0f when unscaled)
  uint8_t qs[kKvQuantBlockSize]{};  // OCP FP8 E4M3FN codes
};
static_assert(sizeof(BlockKvF8E4M3) == 34U, "BlockKvF8E4M3 must be 34 B (FP16 scale + 32x FP8)");

// Quantize a single 32-element slice into Q8_0 / Q4_0 / F8_E4M3.
inline BlockKvQ8_0 quantize_block_q8_0(const float* src) noexcept {
  BlockKvQ8_0 blk{};
  float amax = 0.0f;
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float ax = std::isfinite(src[i]) ? std::fabs(src[i]) : 0.0f;
    if (ax > amax) amax = ax;
  }
  const float d = amax / 127.0f;
  blk.d = f32_to_f16_bits(d);
  const float df = f16_bits_to_f32(blk.d);
  const float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
    const long q = std::lround(static_cast<double>(v * inv_d));
    const long clamped = std::clamp(q, -127L, 127L);
    blk.qs[i] = static_cast<int8_t>(clamped);
  }
  return blk;
}

inline BlockKvQ4_0 quantize_block_q4_0(const float* src) noexcept {
  BlockKvQ4_0 blk{};
  float amax = 0.0f;
  float max_signed = 0.0f;
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
    const float ax = std::fabs(v);
    if (ax > amax) {
      amax = ax;
      max_signed = v;
    }
  }
  const float d = max_signed / -8.0f;
  blk.d = f32_to_f16_bits(d);
  const float df = f16_bits_to_f32(blk.d);
  const float inv_d = (df != 0.0f) ? (1.0f / df) : 0.0f;

  for (uint32_t j = 0U; j < 16U; ++j) {
    const float v0 = std::isfinite(src[j]) ? src[j] : 0.0f;
    const float v1 = std::isfinite(src[j + 16U]) ? src[j + 16U] : 0.0f;
    const int q0 = std::clamp(static_cast<int>(std::trunc(v0 * inv_d + 8.5f)), 0, 15);
    const int q1 = std::clamp(static_cast<int>(std::trunc(v1 * inv_d + 8.5f)), 0, 15);
    blk.qs[j] = static_cast<uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
  }
  return blk;
}

inline BlockKvF8E4M3 quantize_block_f8_e4m3(const float* src) noexcept {
  BlockKvF8E4M3 blk{};
  float amax = 0.0f;
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float ax = std::isfinite(src[i]) ? std::fabs(src[i]) : 0.0f;
    if (ax > amax) amax = ax;
  }
  const float d = amax / kFp8E4M3MaxFinite;
  blk.d = f32_to_f16_bits(d);
  const float df = f16_bits_to_f32(blk.d);
  const float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float v = std::isfinite(src[i]) ? src[i] : 0.0f;
    blk.qs[i] = f32_to_f8_e4m3(v * inv_d);
  }
  return blk;
}

// --- 5c. Exact VRAM Scratch Savings Calculation (llama.cpp#31802) ---

struct KvScratchSavingsReport {
  KvCacheQuantType k_type = KvCacheQuantType::F16;
  KvCacheQuantType v_type = KvCacheQuantType::F16;
  uint64_t k_scratch_saved_bytes = 0ULL;
  uint64_t v_scratch_saved_bytes = 0ULL;
  uint64_t total_scratch_saved_bytes = 0ULL;
  double total_scratch_saved_mib = 0.0;
  uint64_t quantized_kv_pool_bytes = 0ULL;
  uint64_t fp16_kv_pool_bytes = 0ULL;
};

inline uint64_t kv_plane_storage_bytes(KvCacheQuantType type,
                                       uint64_t total_rows,
                                       uint32_t head_dim) noexcept {
  const uint64_t elems = total_rows * static_cast<uint64_t>(head_dim);
  const uint64_t blocks =
      total_rows * static_cast<uint64_t>((head_dim + kKvQuantBlockSize - 1U) / kKvQuantBlockSize);
  switch (type) {
    case KvCacheQuantType::F16:
      return elems * sizeof(uint16_t);
    case KvCacheQuantType::Q8_0:
      return blocks * sizeof(BlockKvQ8_0);
    case KvCacheQuantType::Q4_0:
      return blocks * sizeof(BlockKvQ4_0);
    case KvCacheQuantType::F8_E4M3:
      return blocks * sizeof(BlockKvF8E4M3);
  }
  return 0ULL;
}

/// Computes exact FP16 KV scratch materialization VRAM saved by inline quantized KV
/// dequant-in-attention (llama.cpp#31802):
///   - F16 KV: 0 bytes (0.0 MiB) delta because no separate FP16 materialization is needed.
///   - Q8_0 / Q4_0 / F8_E4M3 KV: eliminates the entire FP16 scratch plane for K and/or V.
inline KvScratchSavingsReport compute_inline_kv_scratch_savings(KvCacheQuantType k_type,
                                                                KvCacheQuantType v_type,
                                                                uint32_t n_layers,
                                                                uint32_t n_slots,
                                                                uint32_t n_kv_heads,
                                                                uint32_t kv_len,
                                                                uint32_t head_dim) noexcept {
  KvScratchSavingsReport r{};
  r.k_type = k_type;
  r.v_type = v_type;

  const uint64_t total_rows = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(n_slots) *
                              static_cast<uint64_t>(n_kv_heads) * static_cast<uint64_t>(kv_len);
  const uint64_t fp16_plane_bytes = total_rows * static_cast<uint64_t>(head_dim) * sizeof(uint16_t);

  r.k_scratch_saved_bytes = (k_type == KvCacheQuantType::F16) ? 0ULL : fp16_plane_bytes;
  r.v_scratch_saved_bytes = (v_type == KvCacheQuantType::F16) ? 0ULL : fp16_plane_bytes;
  r.total_scratch_saved_bytes = r.k_scratch_saved_bytes + r.v_scratch_saved_bytes;
  r.total_scratch_saved_mib =
      static_cast<double>(r.total_scratch_saved_bytes) / (1024.0 * 1024.0);
  r.quantized_kv_pool_bytes =
      kv_plane_storage_bytes(k_type, total_rows, head_dim) +
      kv_plane_storage_bytes(v_type, total_rows, head_dim);
  r.fp16_kv_pool_bytes = fp16_plane_bytes * 2ULL;
  return r;
}

// --- 5d. Unified Quantized KV Pool + Multi-Slot `kv_rows` Gather Reference Kernel ---

struct QuantizedKvPool {
  KvCacheQuantType k_type = KvCacheQuantType::F16;
  KvCacheQuantType v_type = KvCacheQuantType::F16;
  uint32_t total_pool_rows = 0U;  // physical slots x seq positions
  uint32_t n_kv_heads = 1U;
  uint32_t head_dim = kDsaHeadDim;

  // Row index layout: row_idx = phys_row * n_kv_heads + kv_head
  std::vector<uint16_t> k_f16;
  std::vector<uint16_t> v_f16;
  std::vector<BlockKvQ8_0> k_q8_0;
  std::vector<BlockKvQ8_0> v_q8_0;
  std::vector<BlockKvQ4_0> k_q4_0;
  std::vector<BlockKvQ4_0> v_q4_0;
  std::vector<BlockKvF8E4M3> k_f8;
  std::vector<BlockKvF8E4M3> v_f8;

  bool init(KvCacheQuantType kt,
            KvCacheQuantType vt,
            uint32_t pool_rows,
            uint32_t kv_heads,
            uint32_t hdim) {
    if (pool_rows == 0U || kv_heads == 0U || hdim == 0U || (hdim % kKvQuantBlockSize) != 0U) {
      return false;
    }
    k_type = kt;
    v_type = vt;
    total_pool_rows = pool_rows;
    n_kv_heads = kv_heads;
    head_dim = hdim;

    const std::size_t rows =
        static_cast<std::size_t>(pool_rows) * static_cast<std::size_t>(kv_heads);
    const std::size_t blocks_per_row = static_cast<std::size_t>(hdim / kKvQuantBlockSize);

    k_f16.clear();
    v_f16.clear();
    k_q8_0.clear();
    v_q8_0.clear();
    k_q4_0.clear();
    v_q4_0.clear();
    k_f8.clear();
    v_f8.clear();

    if (kt == KvCacheQuantType::F16) k_f16.resize(rows * hdim, 0U);
    if (kt == KvCacheQuantType::Q8_0) k_q8_0.resize(rows * blocks_per_row);
    if (kt == KvCacheQuantType::Q4_0) k_q4_0.resize(rows * blocks_per_row);
    if (kt == KvCacheQuantType::F8_E4M3) k_f8.resize(rows * blocks_per_row);

    if (vt == KvCacheQuantType::F16) v_f16.resize(rows * hdim, 0U);
    if (vt == KvCacheQuantType::Q8_0) v_q8_0.resize(rows * blocks_per_row);
    if (vt == KvCacheQuantType::Q4_0) v_q4_0.resize(rows * blocks_per_row);
    if (vt == KvCacheQuantType::F8_E4M3) v_f8.resize(rows * blocks_per_row);
    return true;
  }

  bool write_row(uint32_t phys_row,
                 uint32_t kv_head,
                 const float* k_fp32,
                 const float* v_fp32) noexcept {
    if (phys_row >= total_pool_rows || kv_head >= n_kv_heads || !k_fp32 || !v_fp32) {
      return false;
    }
    const std::size_t row =
        static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(n_kv_heads) +
        static_cast<std::size_t>(kv_head);
    const std::size_t blocks_per_row = static_cast<std::size_t>(head_dim / kKvQuantBlockSize);

    auto write_plane = [&](KvCacheQuantType ty,
                           const float* src,
                           std::vector<uint16_t>& p_f16,
                           std::vector<BlockKvQ8_0>& p_q8,
                           std::vector<BlockKvQ4_0>& p_q4,
                           std::vector<BlockKvF8E4M3>& p_f8) {
      if (ty == KvCacheQuantType::F16) {
        for (uint32_t d = 0U; d < head_dim; ++d) {
          p_f16[row * head_dim + d] = f32_to_f16_bits(src[d]);
        }
      } else if (ty == KvCacheQuantType::Q8_0) {
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
          p_q8[row * blocks_per_row + b] = quantize_block_q8_0(src + b * kKvQuantBlockSize);
        }
      } else if (ty == KvCacheQuantType::Q4_0) {
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
          p_q4[row * blocks_per_row + b] = quantize_block_q4_0(src + b * kKvQuantBlockSize);
        }
      } else if (ty == KvCacheQuantType::F8_E4M3) {
        for (std::size_t b = 0U; b < blocks_per_row; ++b) {
          p_f8[row * blocks_per_row + b] = quantize_block_f8_e4m3(src + b * kKvQuantBlockSize);
        }
      }
    };

    write_plane(k_type, k_fp32, k_f16, k_q8_0, k_q4_0, k_f8);
    write_plane(v_type, v_fp32, v_f16, v_q8_0, v_q4_0, v_f8);
    return true;
  }
};

/// Inline per-32-element block dequantizer into register array (zero VRAM scratch).
inline void inline_dequant_kv_block_32(const QuantizedKvPool& pool,
                                       bool is_v,
                                       std::size_t row,
                                       std::size_t blk_idx,
                                       bool wmma_fp16_round,
                                       float (&reg)[kKvQuantBlockSize]) noexcept {
  const KvCacheQuantType ty = is_v ? pool.v_type : pool.k_type;
  const std::size_t blocks_per_row = static_cast<std::size_t>(pool.head_dim / kKvQuantBlockSize);
  const std::size_t flat_blk = row * blocks_per_row + blk_idx;

  if (ty == KvCacheQuantType::F16) {
    const auto& buf = is_v ? pool.v_f16 : pool.k_f16;
    const std::size_t base = row * static_cast<std::size_t>(pool.head_dim) +
                             blk_idx * static_cast<std::size_t>(kKvQuantBlockSize);
    for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
      reg[i] = f16_bits_to_f32(buf[base + i]);
    }
    return;
  }
  if (ty == KvCacheQuantType::Q8_0) {
    const BlockKvQ8_0& b = (is_v ? pool.v_q8_0 : pool.k_q8_0)[flat_blk];
    const float d = f16_bits_to_f32(b.d);
    for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
      const float val = d * static_cast<float>(b.qs[i]);
      reg[i] = wmma_fp16_round ? round_f32_to_f16_value(val) : val;
    }
    return;
  }
  if (ty == KvCacheQuantType::Q4_0) {
    const BlockKvQ4_0& b = (is_v ? pool.v_q4_0 : pool.k_q4_0)[flat_blk];
    const float d = f16_bits_to_f32(b.d);
    for (uint32_t j = 0U; j < 16U; ++j) {
      const uint8_t packed = b.qs[j];
      const int q0 = static_cast<int>(packed & 0x0FU) - 8;
      const int q1 = static_cast<int>(packed >> 4U) - 8;
      const float v0 = d * static_cast<float>(q0);
      const float v1 = d * static_cast<float>(q1);
      reg[j] = wmma_fp16_round ? round_f32_to_f16_value(v0) : v0;
      reg[j + 16U] = wmma_fp16_round ? round_f32_to_f16_value(v1) : v1;
    }
    return;
  }
  // F8_E4M3
  const BlockKvF8E4M3& b = (is_v ? pool.v_f8 : pool.k_f8)[flat_blk];
  const float d = f16_bits_to_f32(b.d);
  for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
    const float val = d * f8_e4m3_to_f32(b.qs[i]);
    reg[i] = wmma_fp16_round ? round_f32_to_f16_value(val) : val;
  }
}

/// Host-runnable reference implementation of ggml-org/llama.cpp#31802 inline fused
/// quantized KV dequant-in-attention with #29510/#31802 multi-slot `kv_rows` gather.
///
/// Zero FP16 KV scratch materialization: dequantizes each 32-element block inline in
/// registers during Flash-Attention online softmax accumulation.
inline InlineKvAttnStatus flash_attention_inline_quant_kv_ref(
    const InlineQuantKvAttnConfig& cfg,
    const float* q_in,                 // [n_head, head_dim]
    const QuantizedKvPool& pool,       // physical multi-slot KV pool
    std::span<const int32_t> kv_rows,  // empty => contiguous [0, n_kv_active)
    uint32_t n_kv_active,
    uint32_t n_head,
    float attn_scale,
    float* out,                        // [n_head, head_dim]
    KvScratchSavingsReport* savings_out = nullptr) {
  if (!cfg.enable_inline_dequant_attn) {
    return InlineKvAttnStatus::DisabledByConfig;
  }
  if (!q_in || !out || n_head == 0U || pool.n_kv_heads == 0U || (n_head % pool.n_kv_heads) != 0U ||
      n_kv_active == 0U || pool.head_dim == 0U || (pool.head_dim % kKvQuantBlockSize) != 0U) {
    return InlineKvAttnStatus::InvalidArgument;
  }
  if (!kv_rows.empty()) {
    if (!cfg.enable_multislot_kv_rows || kv_rows.size() < static_cast<std::size_t>(n_kv_active)) {
      return InlineKvAttnStatus::InvalidArgument;
    }
    for (uint32_t i = 0U; i < n_kv_active; ++i) {
      if (kv_rows[i] < 0 || static_cast<uint32_t>(kv_rows[i]) >= pool.total_pool_rows) {
        return InlineKvAttnStatus::InvalidKvRowIndex;
      }
    }
  } else if (n_kv_active > pool.total_pool_rows) {
    return InlineKvAttnStatus::InvalidKvRowIndex;
  }

  const uint32_t gqa_group = n_head / pool.n_kv_heads;
  const std::size_t blocks_per_row = static_cast<std::size_t>(pool.head_dim / kKvQuantBlockSize);
  std::vector<float> o_acc(pool.head_dim, 0.0f);

  for (uint32_t qh = 0U; qh < n_head; ++qh) {
    const uint32_t kvh = qh / gqa_group;
    const float* q_row = q_in + static_cast<std::size_t>(qh) * static_cast<std::size_t>(pool.head_dim);

    float m_run = -std::numeric_limits<float>::infinity();
    float l_run = 0.0f;
    std::fill(o_acc.begin(), o_acc.end(), 0.0f);

    for (uint32_t t = 0U; t < n_kv_active; ++t) {
      const uint32_t phys_row = kv_rows.empty() ? t : static_cast<uint32_t>(kv_rows[t]);
      const std::size_t row =
          static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(pool.n_kv_heads) +
          static_cast<std::size_t>(kvh);

      // Inline per-block K dequant + Q*K dot in registers (no FP16 scratch buffer)
      float dot = 0.0f;
      for (std::size_t b = 0U; b < blocks_per_row; ++b) {
        float k_reg[kKvQuantBlockSize];
        inline_dequant_kv_block_32(pool, false, row, b, cfg.wmma_fp16_fragment_round, k_reg);
        const float* qb = q_row + b * static_cast<std::size_t>(kKvQuantBlockSize);
        for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
          dot += qb[i] * k_reg[i];
        }
      }
      const float score = dot * attn_scale;

      // Online softmax update
      const float m_new = std::max(m_run, score);
      const float alpha = std::isfinite(m_run) ? std::exp(m_run - m_new) : 0.0f;
      const float p_wt = std::exp(score - m_new);

      // Inline per-block V dequant + O accumulation in registers (no FP16 scratch buffer)
      for (std::size_t b = 0U; b < blocks_per_row; ++b) {
        float v_reg[kKvQuantBlockSize];
        inline_dequant_kv_block_32(pool, true, row, b, cfg.wmma_fp16_fragment_round, v_reg);
        float* ob = o_acc.data() + b * static_cast<std::size_t>(kKvQuantBlockSize);
        for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
          ob[i] = ob[i] * alpha + p_wt * v_reg[i];
        }
      }
      l_run = l_run * alpha + p_wt;
      m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f && std::isfinite(l_run)) ? (1.0f / l_run) : 0.0f;
    float* dst = out + static_cast<std::size_t>(qh) * static_cast<std::size_t>(pool.head_dim);
    for (uint32_t d = 0U; d < pool.head_dim; ++d) {
      dst[d] = o_acc[d] * inv_l;
    }
  }

  if (savings_out) {
    *savings_out = compute_inline_kv_scratch_savings(
        pool.k_type, pool.v_type, 1U, 1U, pool.n_kv_heads, n_kv_active, pool.head_dim);
  }
  return InlineKvAttnStatus::Ok;
}

/// Unfused FP16-materialized reference path (pre-#31802 baseline):
/// Materializes separate FP16 K and V scratch buffers for the active KV rows, then runs
/// exact 2-pass softmax attention over those FP16 buffers.
inline InlineKvAttnStatus flash_attention_unfused_fp16_materialized_ref(
    const float* q_in,
    const QuantizedKvPool& pool,
    std::span<const int32_t> kv_rows,
    uint32_t n_kv_active,
    uint32_t n_head,
    float attn_scale,
    float* out,
    uint64_t* materialized_scratch_bytes_out = nullptr) {
  if (!q_in || !out || n_head == 0U || pool.n_kv_heads == 0U || (n_head % pool.n_kv_heads) != 0U ||
      n_kv_active == 0U || pool.head_dim == 0U || (pool.head_dim % kKvQuantBlockSize) != 0U) {
    return InlineKvAttnStatus::InvalidArgument;
  }
  if (!kv_rows.empty()) {
    if (kv_rows.size() < static_cast<std::size_t>(n_kv_active)) {
      return InlineKvAttnStatus::InvalidArgument;
    }
    for (uint32_t i = 0U; i < n_kv_active; ++i) {
      if (kv_rows[i] < 0 || static_cast<uint32_t>(kv_rows[i]) >= pool.total_pool_rows) {
        return InlineKvAttnStatus::InvalidKvRowIndex;
      }
    }
  } else if (n_kv_active > pool.total_pool_rows) {
    return InlineKvAttnStatus::InvalidKvRowIndex;
  }

  const std::size_t blocks_per_row = static_cast<std::size_t>(pool.head_dim / kKvQuantBlockSize);
  const std::size_t plane_elems = static_cast<std::size_t>(n_kv_active) *
                                  static_cast<std::size_t>(pool.n_kv_heads) *
                                  static_cast<std::size_t>(pool.head_dim);

  // Materialize separate FP16 K/V scratch buffers (only when plane is quantized, else read directly)
  std::vector<uint16_t> k_f16_scratch(plane_elems, 0U);
  std::vector<uint16_t> v_f16_scratch(plane_elems, 0U);

  for (uint32_t t = 0U; t < n_kv_active; ++t) {
    const uint32_t phys_row = kv_rows.empty() ? t : static_cast<uint32_t>(kv_rows[t]);
    for (uint32_t kvh = 0U; kvh < pool.n_kv_heads; ++kvh) {
      const std::size_t src_row =
          static_cast<std::size_t>(phys_row) * static_cast<std::size_t>(pool.n_kv_heads) +
          static_cast<std::size_t>(kvh);
      const std::size_t dst_base =
          (static_cast<std::size_t>(t) * static_cast<std::size_t>(pool.n_kv_heads) +
           static_cast<std::size_t>(kvh)) *
          static_cast<std::size_t>(pool.head_dim);

      for (std::size_t b = 0U; b < blocks_per_row; ++b) {
        float k_reg[kKvQuantBlockSize];
        float v_reg[kKvQuantBlockSize];
        inline_dequant_kv_block_32(pool, false, src_row, b, false, k_reg);
        inline_dequant_kv_block_32(pool, true, src_row, b, false, v_reg);
        for (uint32_t i = 0U; i < kKvQuantBlockSize; ++i) {
          k_f16_scratch[dst_base + b * kKvQuantBlockSize + i] = f32_to_f16_bits(k_reg[i]);
          v_f16_scratch[dst_base + b * kKvQuantBlockSize + i] = f32_to_f16_bits(v_reg[i]);
        }
      }
    }
  }

  if (materialized_scratch_bytes_out) {
    const uint64_t plane_bytes = static_cast<uint64_t>(plane_elems) * sizeof(uint16_t);
    *materialized_scratch_bytes_out =
        ((pool.k_type == KvCacheQuantType::F16) ? 0ULL : plane_bytes) +
        ((pool.v_type == KvCacheQuantType::F16) ? 0ULL : plane_bytes);
  }

  const uint32_t gqa_group = n_head / pool.n_kv_heads;
  std::vector<float> scores(n_kv_active, 0.0f);

  for (uint32_t qh = 0U; qh < n_head; ++qh) {
    const uint32_t kvh = qh / gqa_group;
    const float* q_row = q_in + static_cast<std::size_t>(qh) * static_cast<std::size_t>(pool.head_dim);

    float max_score = -std::numeric_limits<float>::infinity();
    for (uint32_t t = 0U; t < n_kv_active; ++t) {
      const std::size_t base =
          (static_cast<std::size_t>(t) * static_cast<std::size_t>(pool.n_kv_heads) +
           static_cast<std::size_t>(kvh)) *
          static_cast<std::size_t>(pool.head_dim);
      float dot = 0.0f;
      for (uint32_t d = 0U; d < pool.head_dim; ++d) {
        dot += q_row[d] * f16_bits_to_f32(k_f16_scratch[base + d]);
      }
      scores[t] = dot * attn_scale;
      if (scores[t] > max_score) max_score = scores[t];
    }

    float sum_exp = 0.0f;
    for (uint32_t t = 0U; t < n_kv_active; ++t) {
      scores[t] = std::exp(scores[t] - max_score);
      sum_exp += scores[t];
    }
    const float inv_sum = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;

    float* dst = out + static_cast<std::size_t>(qh) * static_cast<std::size_t>(pool.head_dim);
    std::fill(dst, dst + pool.head_dim, 0.0f);
    for (uint32_t t = 0U; t < n_kv_active; ++t) {
      const float w = scores[t] * inv_sum;
      const std::size_t base =
          (static_cast<std::size_t>(t) * static_cast<std::size_t>(pool.n_kv_heads) +
           static_cast<std::size_t>(kvh)) *
          static_cast<std::size_t>(pool.head_dim);
      for (uint32_t d = 0U; d < pool.head_dim; ++d) {
        dst[d] += w * f16_bits_to_f32(v_f16_scratch[base + d]);
      }
    }
  }
  return InlineKvAttnStatus::Ok;
}

}  // namespace strata::nemochonk::hip
