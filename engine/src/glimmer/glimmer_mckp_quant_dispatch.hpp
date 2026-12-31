#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Mixed-Quantization Dispatch & Reference
//
// Targets:
//   - magnitudedev/Muse-Glimmer-1.5-30B-GGUF:
//       * Magnitude IQ3_XXS (11.29 GB, Eval KL 0.06468 vs Q4_K QAT 0.09468,
//         Top-1 92.481%, IQ3_XXS trunk + Q8_0 KV + Q6_K embd/head + scale-only QAD)
//   - Akahsizrr/Muse-Glimmer-1.5-30B-KLDQ-v4-GGUF:
//       * MCKP-Q3_K_M (12.74 GiB, Mean KL 0.0309, Top-1 92.98%)
//       * MCKP-IQ3_S  (11.66 GiB, pairs with dflash-Q4_0 1.48 GiB = 13.14 GiB)
//   - Unsloth UD-Q3_K_XL (13.15 GiB, Mean KL 0.0309, Top-1 92.33%)
//   - bartowski dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf (1.48 GiB)
//
// Reuses:
//   - strata/artifact/dequant.hpp (scalar Q3_K, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32)
//   - strata/quant/strata-quant-common.h (exact ggml block layouts + iq3s_grid/iq3xxs_grid/ksigns_iq2xs)
// ============================================================================

#include "glimmer_config.hpp"
#include "strata/artifact/dequant.hpp"
#include "strata/quant/types.hpp"

#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#ifndef GGML_COMMON_IMPL_CPP
#define GGML_COMMON_IMPL_CPP
#endif
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace strata::glimmer::mckp {

// Canonical GGML tensor type IDs matching strata/artifact/gguf_reader.hpp
enum class GgmlType : int32_t {
  kF32 = static_cast<int32_t>(quant::Type::F32),
  kF16 = static_cast<int32_t>(quant::Type::F16),
  kQ4_1 = static_cast<int32_t>(quant::Type::Q4_1),
  kQ5_0 = static_cast<int32_t>(quant::Type::Q5_0),
  kQ5_1 = static_cast<int32_t>(quant::Type::Q5_1),
  kIQ4_NL = static_cast<int32_t>(quant::Type::IQ4_NL),
  kQ4_0 = static_cast<int32_t>(quant::Type::Q4_0),
  kQ8_0 = static_cast<int32_t>(quant::Type::Q8_0),
  kQ2_K = static_cast<int32_t>(quant::Type::Q2_K),
  kQ3_K = static_cast<int32_t>(quant::Type::Q3_K),
  kQ4_K = static_cast<int32_t>(quant::Type::Q4_K),
  kQ5_K = static_cast<int32_t>(quant::Type::Q5_K),
  kQ6_K = static_cast<int32_t>(quant::Type::Q6_K),
  kIQ2_XXS = static_cast<int32_t>(quant::Type::IQ2_XXS),
  kIQ2_XS = static_cast<int32_t>(quant::Type::IQ2_XS),
  kIQ3_XXS = static_cast<int32_t>(quant::Type::IQ3_XXS),
  kIQ1_S = static_cast<int32_t>(quant::Type::IQ1_S),
  kIQ3_S = static_cast<int32_t>(quant::Type::IQ3_S),
  kIQ2_S = static_cast<int32_t>(quant::Type::IQ2_S),
  kIQ4_XS = static_cast<int32_t>(quant::Type::IQ4_XS),
  kIQ1_M = static_cast<int32_t>(quant::Type::IQ1_M),
  kBF16 = static_cast<int32_t>(quant::Type::BF16),
  kQ2_0 = static_cast<int32_t>(quant::Type::Q2_0),
};

struct QuantBlockSpec {
  GgmlType type;
  uint16_t qk;             // elements per block (1, 32, or 256)
  uint16_t block_bytes;    // exact sizeof(block_*)
  uint16_t align_bytes;    // safe natural row alignment (2 B for 18/34/98/110/210 B)
  uint16_t lds_lut_bytes;  // LDS codebook bytes on gfx1101 (1152 B IQ3_XXS, 2048 B IQ3_S)
  bool has_dmin;
};

[[nodiscard]] constexpr QuantBlockSpec quant_spec(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::kQ4_0:
    case GgmlType::kIQ4_NL:
      return {t, 32, 18, 2, 0, false};
    case GgmlType::kQ4_1:
      return {t, 32, 20, 2, 0, true};
    case GgmlType::kQ5_0:
      return {t, 32, 22, 2, 0, false};
    case GgmlType::kQ5_1:
      return {t, 32, 24, 2, 0, true};
    case GgmlType::kQ8_0:
      return {t, 32, 34, 2, 0, false};
    case GgmlType::kQ2_K:
      return {t, 256, 84, 4, 0, true};
    case GgmlType::kQ3_K:
      return {t, 256, 110, 2, 0, false};
    case GgmlType::kQ4_K:
      return {t, 256, 144, 16, 0, true};
    case GgmlType::kQ5_K:
      return {t, 256, 176, 16, 0, true};
    case GgmlType::kQ6_K:
      return {t, 256, 210, 2, 0, false};
    case GgmlType::kIQ2_XXS:
      return {t, 256, 66, 2, 2176, false};   // 2048 B iq2xxs_grid[256] + 128 B ksigns_iq2xs[128]
    case GgmlType::kIQ2_XS:
      return {t, 256, 74, 2, 4224, false};   // 4096 B iq2xs_grid[512] + 128 B ksigns_iq2xs[128]
    case GgmlType::kIQ3_XXS:
      return {t, 256, 98, 2, 1152, false};   // 1024 B iq3xxs_grid[256] + 128 B ksigns_iq2xs[128]
    case GgmlType::kIQ1_S:
      return {t, 256, 50, 2, 16384, false};  // 16384 B iq1s_grid[2048]
    case GgmlType::kIQ3_S:
      return {t, 256, 110, 2, 2048, false};
    case GgmlType::kIQ2_S:
      return {t, 256, 82, 2, 8192, false};   // 8192 B iq2s_grid[1024]
    case GgmlType::kIQ4_XS:
      return {t, 256, 136, 2, 0, false};
    case GgmlType::kIQ1_M:
      return {t, 256, 56, 1, 16384, false};  // 16384 B iq1s_grid[2048]
    case GgmlType::kQ2_0:
      return {t, 64, 18, 2, 0, false};       // Strata GSQ-RCO Q2_0 (64 elems / 18 B)
    case GgmlType::kF16:
      return {t, 1, 2, 2, 0, false};
    case GgmlType::kBF16:
      return {t, 1, 2, 2, 0, false};
    case GgmlType::kF32:
      return {t, 1, 4, 4, 0, false};
  }
  return {t, 0, 0, 0, 0, false};
}

static_assert(quant_spec(GgmlType::kQ4_0).block_bytes == sizeof(block_q4_0));
static_assert(quant_spec(GgmlType::kQ8_0).block_bytes == sizeof(block_q8_0));
static_assert(quant_spec(GgmlType::kQ3_K).block_bytes == sizeof(block_q3_K));
static_assert(quant_spec(GgmlType::kQ4_K).block_bytes == sizeof(block_q4_K));
static_assert(quant_spec(GgmlType::kQ5_K).block_bytes == sizeof(block_q5_K));
static_assert(quant_spec(GgmlType::kQ6_K).block_bytes == sizeof(block_q6_K));
static_assert(quant_spec(GgmlType::kIQ3_XXS).block_bytes == sizeof(block_iq3_xxs));
static_assert(quant_spec(GgmlType::kIQ3_S).block_bytes == sizeof(block_iq3_s));
static_assert(quant_spec(GgmlType::kIQ4_XS).block_bytes == sizeof(block_iq4_xs));
static_assert(quant_spec(GgmlType::kQ2_K).block_bytes == sizeof(block_q2_K));
static_assert(quant_spec(GgmlType::kIQ2_XXS).block_bytes == sizeof(block_iq2_xxs));
static_assert(quant_spec(GgmlType::kIQ2_XS).block_bytes == sizeof(block_iq2_xs));
static_assert(quant_spec(GgmlType::kIQ1_S).block_bytes == sizeof(block_iq1_s));
static_assert(quant_spec(GgmlType::kIQ2_S).block_bytes == sizeof(block_iq2_s));
static_assert(quant_spec(GgmlType::kIQ1_M).block_bytes == sizeof(block_iq1_m));
static_assert(quant_spec(GgmlType::kQ2_0).block_bytes == sizeof(block_q2_0));

// Verify Muse Glimmer 1.5 30B zero-tail geometry across all K-quant and Q4_0/Q8_0 dims
static_assert(GlimmerConfig::kHiddenSize % 256U == 0U);
static_assert(GlimmerConfig::kIntermediateSize % 256U == 0U);
static_assert(GlimmerConfig::kQDim % 256U == 0U);
static_assert(GlimmerConfig::kKvDim % 256U == 0U);

[[nodiscard]] constexpr bool is_gsq_rco_14_type(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::kIQ1_S:
    case GgmlType::kIQ1_M:
    case GgmlType::kIQ2_XXS:
    case GgmlType::kQ2_0:
    case GgmlType::kIQ2_XS:
    case GgmlType::kIQ2_S:
    case GgmlType::kQ2_K:
    case GgmlType::kIQ3_XXS:
    case GgmlType::kIQ3_S:
    case GgmlType::kQ3_K:
    case GgmlType::kIQ4_XS:
    case GgmlType::kQ4_K:
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool is_supported_ggml_type(uint32_t raw_type) noexcept {
  const auto spec=quant_spec(static_cast<GgmlType>(raw_type));
  return spec.qk!=0 && spec.block_bytes!=0;
}

[[nodiscard]] constexpr std::size_t row_bytes(GgmlType t, std::size_t n_in) noexcept {
  const auto s = quant_spec(t);
  if (s.qk == 0U || (n_in % s.qk) != 0U) return 0U;
  const std::size_t blocks = n_in / s.qk;
  const std::size_t bb = static_cast<std::size_t>(s.block_bytes);
  if (bb > 0U && blocks > (std::numeric_limits<std::size_t>::max() / bb)) {
    return 0U;
  }
  return blocks * bb;
}

// Per-tensor binding populated once at GGUF load time (zero string lookup on hot path).
struct TensorQuantBinding {
  const uint8_t* weight_ptr = nullptr;
  std::size_t row_stride = 0;  // bytes per output row
  int32_t n_in = 0;            // K
  int32_t n_out = 0;           // N
  GgmlType type = GgmlType::kF16;
  float global_scale = 1.0f;

  [[nodiscard]] bool valid() const noexcept {
    if (weight_ptr == nullptr || n_in <= 0 || n_out <= 0) return false;
    if (!std::isfinite(global_scale)) return false;
    const std::size_t expected = row_bytes(type, static_cast<std::size_t>(n_in));
    if (expected == 0U || row_stride < expected) return false;
    const std::size_t n_out_sz = static_cast<std::size_t>(n_out);
    if (n_out_sz > (std::numeric_limits<std::size_t>::max() / row_stride)) {
      return false;
    }
    return true;
  }
};

// RX 7800 XT (gfx1101) Wave32 kernel routing table
enum class KernelRoute : uint8_t {
  kReject = 0,
  // Decode (M = 1) / micro-batch (M <= 4): Wave32 dp4a GEMV (X quantized as block_q8_1)
  kGfx1101FusedGemvQ4K,      // Reuse: gfx1101_fused_dequant_gemv.cuh::launch_ggml_gemv(12)
  kHipUnslothDp4aMmvq,       // Reuse: hip_unsloth_dp4a.cu (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ3_XXS=18)
  kGlimmerDp4aMmvqQ3K,       // Align-2 safe Q3_K (110 B) Wave32 dp4a GEMV
  kGlimmerDp4aMmvqIQ3S,      // Align-2 safe IQ3_S (110 B) + 2 KiB LDS iq3s_grid Wave32 GEMV
  kGlimmerDp4aMmvqQ40,       // Align-2 safe Q4_0 (18 B) Wave32 GEMV (DFlash-2 drafter)
  // Phase 4 Fused Decode Kernels (Magnitude IQ3_XXS single-dispatch fusion: -260 launches/tok)
  kGlimmerFusedGateUpSwigluIQ3XXS,  // Single X_q8_1 LDS load + fused silu(gate)*up (-104 launches/tok)
  kGlimmerFusedQkvGateIQ3XXSQ80,    // Heterogeneous Q/Gate (IQ3_XXS) + K/V (Q8_0) (-156 launches/tok)
  // DFlash-2 verify (M = 16) / prefill (M > 4): Wave32 16x16x16 FP16 WMMA
  kGfx1101UniversalWmma,     // Reuse: gfx1101_universal_wmma_prefill.cuh (F16, BF16, Q8_0, Q4_K)
  kHipUnslothWmmaQ80Mmvq,    // Reuse: hip_unsloth_wmma.cu::hip_unsloth_wmma_q80_mmvq (M=8..16)
  kHipUnslothWmmaPrefill,    // Reuse: hip_unsloth_wmma.cu (Q8_0, Q4_K, Q5_K, Q6_K)
  kGlimmerWmmaPrefillQ3K,    // Wave32 WMMA 16x16x16 Q3_K
  kGlimmerWmmaPrefillIQ3S,   // Wave32 WMMA 16x16x16 IQ3_S (2 KiB LDS iq3s_grid LUT)
  kGlimmerWmmaPrefillIQ3XXS, // Wave32 WMMA 16x16x16 IQ3_XXS (1.125 KiB LDS iq3xxs_grid + ksigns_iq2xs)
  kGlimmerWmmaPrefillQ40,    // Wave32 WMMA 16x16x16 Q4_0 (DFlash-2 M=16 block diffusion)
  kGlimmerFusedCenteredRmsNormQ81,
  kGlimmerFusedPostFfwNormResCvecHookQ81,
  // Phase 6 External-Repo Fusion & MALL-Bypass Kernels (-208 additional launches/tok)
  kGlimmerFusedFfnGateUpSiluNt,      // MALL-bypass NT-load Gate+Up+SiLU (Q3_K / IQ3_XXS)
  kGlimmerFusedQkvAttnGateNt,        // MALL-bypass NT-load Q+K+V+AttnGate single-dispatch
  kGlimmerFlashDecodeTurbo3,         // Wave32 FWHT + 2-bit PolarQuant + 1-bit QJL FlashDecode
  kGlimmerGpuZeroSyncSampler,        // GPU-resident Top-K/Top-P/Min-P + DFlash-2 verify (68 B D2H)
  // Phase 7 Fused Down+Res+Norm, Split-K K/V, and Tree-Spec Masked Attention
  kGlimmerFusedDownResRmsNormQ81,    // FFN Down-proj + Res + CV + partial_sq (-52 launches/tok)
  kGlimmerSplitKKvProjNt,            // Split-K=8 small-N (N=256) K/V GEMV for 60-CU saturation
  kGlimmerTreeVerifyMaskAttn,        // M=16 Tree-Speculative uint16_t bitmask attention
  // Phase 8 Block-Sparse FFN Down, Tiled Top-1 Q6_K LM-Head & Zero-LDS Q8_1 Quant
  kGlimmerFfnDownBlockSparseNt,      // 78-bit active_mask super-block skip (K=19968)
  kGlimmerLmHeadTiledTopK,           // Tiled Q6_K LM-head emitting per-WG (val, idx) (no 808 KB logits)
  kGlimmerFastQ81QuantWave32,        // Zero-LDS Wave32 FP16 -> block_q8_1 quantizer
  // Phase 9 Prefill WMMA Tile, Online-Softmax FlashAttention-2 & Fused RoPE+QK-RMSNorm
  kGlimmerWmmaPrefillFp16,       // BM=32, BN=32, BK=16 FP16->FP32 prefill GEMM (+8 half LDS pad)
  kGlimmerFlashPrefillSwaGate,   // Online-softmax FlashAttn-2 (head_dim=128, causal+SWA-4096+gate)
  kGlimmerRopeFusedQkvPrefill,   // Fused RoPE (theta=10000, NoPE bypass) + Centered QK-RMSNorm (M<=512)
  // Phase 10 PagedAttention v2 Decode, Batched LoRA SGMV & Grammar Bitmask
  kGlimmerPagedAttnDecodeGqa16,  // Wave32 PagedAttn v2 (head_dim=128, page=64, GQA 16:1) + gate
  kGlimmerBatchedLoraSgmvQ8,     // Wave32 SGMV batched LoRA (max_rank=64, Q8_1/Q8_0, LDS s_mid[64])
  kGlimmerGrammarBitmaskApply,   // Wave32 coalesced vocab=202048 (3157 u64 words) logit masker
  // Phase 11 ROCm 10.2 RDNA3 ISA Kernels (VOPD Dual-FMAC, Swizzle RMSNorm, WMMA ISA)
  kGlimmerRdna3VopdDualFmacGemv,  // Wave32 FP16 dual-issue VOPD GEMV (2 rows/wave, 0 B LDS)
  kGlimmerRdna3SwizzleRmsNorm,    // Zero-LDS Wave32 swizzle Centered RMSNorm (w + 1.0f)
  kGlimmerRdna3WmmaIsaPrefill,    // BM=32, BN=32, BK=16 RDNA3 WMMA ISA prefill (s_clause/s_waitcnt)
  // Phase 12 ROCm 10.2 RDNA3 DPP/Dot2 ISA Kernels (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3Dot2Fp16Gemv,       // Wave32 packed-FP16 v_dot2_f32_f16 GEMV (64 FP16/cyc/Wave32, 0 B LDS)
  kGlimmerRdna3DppOnlineSoftmax,   // Zero-LDS Wave32 DPP online-softmax (VOPD dual-max + NaN/Inf safe)
  // Phase 13 ROCm 10.2 RDNA3 Bpermute RoPE & VOPD SwiGLU (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3BpermuteRope,       // Zero-LDS Wave32 interleaved RoPE (ds_bpermute_b32 pair-swap)
  kGlimmerRdna3VopdFusedSwiglu,    // Zero-LDS Wave32 VOPD fused SwiGLU + residual (FFN_DIM=19968)
  // Phase 14 ROCm 10.2 RDNA3 Dual-Dot2 & Hardware-BFE Q4_K (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3VopdDualDot2Gemv,   // Zero-LDS Wave32 v_dual_dot2acc_f32_f16 GEMV (128 FP16 ops/cyc)
  kGlimmerRdna3BfeQ4kGemv,         // Zero-LDS Wave32 v_bfe_u32 Q4_K GEMV (144 B / 256 elems)
  // Phase 15 ROCm 10.2 RDNA3 Hardware-BFE Q6_K & DPP Wave32 Softmax (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3BfeQ6kGemv,         // Zero-LDS Wave32 v_bfe_u32 Q6_K GEMV (210 B / 256 elems)
  kGlimmerRdna3DppWave32Softmax,   // Zero-LDS Wave32 DPP row-wise softmax (arbitrary N)
  // Phase 16 ROCm 10.2 RDNA3 Hardware-BFE IQ4_XS & DPP LayerNorm+GELU (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3BfeIq4xsGemv,       // Zero-LDS Wave32 v_bfe_u32 IQ4_XS GEMV (136 B / 256 elems)
  kGlimmerRdna3DppLayerNormGelu,   // Zero-LDS Wave32 DPP fused LayerNorm + GELU (arbitrary N)
  // Phase 17 ROCm 10.2 RDNA3 Fused QK-Norm+RoPE (GQA 16:1) & Gated-Attn SWA-4096 (zero LDS, zero v_dot4_i32_i8)
  kGlimmerRdna3FusedQkNormRopeGqa16,     // Zero-LDS Wave32 DPP QK-Norm (D=128, 4/lane) + cond. RoPE (32Q+2KV)
  kGlimmerRdna3FusedGatedAttnSwaDecode,  // Zero-LDS Wave32 Gated-Attn + SWA-4096 ring slot (-39 launches/tok)
  // Wave s11p57: GSQ-RCO 14-Type Mixed-Precision Wave32 GEMV (opt-in)
  kGlimmerGsqRcoMixedGemv,               // Opt-in Wave32 mixed-precision GEMV (IQ1_S/IQ1_M/IQ2_*/Q2_0/Q2_K/IQ4_XS)
  kCpuFallback,              // Scalar reference via strata/artifact/dequant.hpp + IQ3_S/IQ3_XXS
};

[[nodiscard]] constexpr KernelRoute select_gfx1101_route(
    GgmlType type,
    int32_t m_tokens,
    int32_t k_dim,
    bool has_q8_1_act,
    bool fused_gemv_opt_in = false) noexcept {
  const auto spec = quant_spec(type);
  if (spec.qk == 0U || m_tokens <= 0 || k_dim <= 0 ||
      (k_dim % static_cast<int32_t>(spec.qk)) != 0) {
    return KernelRoute::kReject;
  }

  // Decode (M = 1) and micro-batch (M <= 4)
  if (m_tokens <= 4) {
    if (!has_q8_1_act) return KernelRoute::kCpuFallback;
    switch (type) {
      case GgmlType::kQ4_K:
        return (fused_gemv_opt_in && (k_dim % 256) == 0)
                   ? KernelRoute::kGfx1101FusedGemvQ4K
                   : KernelRoute::kHipUnslothDp4aMmvq;
      case GgmlType::kQ8_0:
      case GgmlType::kQ5_K:
      case GgmlType::kQ6_K:
      case GgmlType::kIQ3_XXS:  // Native Strata hip_unsloth_dp4a.cu (type 18 + 3-op hip_iq_sign_negate!)
        return KernelRoute::kHipUnslothDp4aMmvq;
      case GgmlType::kQ3_K:
        return KernelRoute::kGlimmerDp4aMmvqQ3K;
      case GgmlType::kIQ3_S:
        return KernelRoute::kGlimmerDp4aMmvqIQ3S;
      case GgmlType::kQ4_0:
        return KernelRoute::kGlimmerDp4aMmvqQ40;
      default:
        return KernelRoute::kCpuFallback;
    }
  }

  // DFlash-2 verify (M = 16) and prefill (M > 4)
  if (type == GgmlType::kQ8_0 && m_tokens <= 16 && has_q8_1_act) {
    return KernelRoute::kHipUnslothWmmaQ80Mmvq;
  }
  switch (type) {
    case GgmlType::kF16:
    case GgmlType::kBF16:
      if ((k_dim % 16) != 0) {
        return KernelRoute::kCpuFallback;
      }
      return KernelRoute::kGfx1101UniversalWmma;
    case GgmlType::kQ8_0:
    case GgmlType::kQ4_K:
      return KernelRoute::kGfx1101UniversalWmma;
    case GgmlType::kQ5_K:
    case GgmlType::kQ6_K:
      return KernelRoute::kHipUnslothWmmaPrefill;
    case GgmlType::kQ3_K:
      return KernelRoute::kGlimmerWmmaPrefillQ3K;
    case GgmlType::kIQ3_S:
      return KernelRoute::kGlimmerWmmaPrefillIQ3S;
    case GgmlType::kIQ3_XXS:
      return KernelRoute::kGlimmerWmmaPrefillIQ3XXS;
    case GgmlType::kQ4_0:
      return KernelRoute::kGlimmerWmmaPrefillQ40;
    default:
      return KernelRoute::kCpuFallback;
  }
}

[[nodiscard]] constexpr KernelRoute select_fused_gate_up_route(
    GgmlType gate_type,
    GgmlType up_type,
    int32_t m_tokens,
    int32_t k_dim,
    bool has_q8_1_act) noexcept {
  if (m_tokens == 1 && has_q8_1_act && k_dim == static_cast<int32_t>(GlimmerConfig::kHiddenSize) &&
      gate_type == GgmlType::kIQ3_XXS && up_type == GgmlType::kIQ3_XXS) {
    return KernelRoute::kGlimmerFusedGateUpSwigluIQ3XXS;
  }
  return select_gfx1101_route(gate_type, m_tokens, k_dim, has_q8_1_act);
}

[[nodiscard]] constexpr KernelRoute select_fused_qkv_gate_route(
    GgmlType q_type,
    GgmlType k_type,
    GgmlType v_type,
    GgmlType gate_type,
    int32_t m_tokens,
    int32_t k_dim,
    bool has_q8_1_act) noexcept {
  if (m_tokens == 1 && has_q8_1_act && k_dim == static_cast<int32_t>(GlimmerConfig::kHiddenSize) &&
      q_type == GgmlType::kIQ3_XXS && gate_type == GgmlType::kIQ3_XXS &&
      k_type == GgmlType::kQ8_0 && v_type == GgmlType::kQ8_0) {
    return KernelRoute::kGlimmerFusedQkvGateIQ3XXSQ80;
  }
  return select_gfx1101_route(q_type, m_tokens, k_dim, has_q8_1_act);
}

// ============================================================================
// Scalar IQ3_S Reference Dequantizer (110 B / 256 elems, iq3s_grid[512])
// ============================================================================
inline void dequantize_iq3_s_block(const uint8_t* blk, float* y) noexcept {
  if (blk == nullptr || y == nullptr) return;
  const uint16_t d_bits = strata::read_u16(blk);
  const float d = strata::fp16_to_fp32(d_bits);
  const uint8_t* qs = blk + 2;
  const uint8_t* qh = blk + 66;
  const uint8_t* signs = blk + 74;
  const uint8_t* scales = blk + 106;

  for (int ib32 = 0; ib32 < 8; ib32 += 2) {
    const float db1 = d * static_cast<float>(1 + 2 * static_cast<int>(scales[ib32 / 2] & 0x0FU));
    const float db2 = d * static_cast<float>(1 + 2 * static_cast<int>(scales[ib32 / 2] >> 4U));

    for (int l = 0; l < 4; ++l) {
      const uint8_t sign = signs[l];
      const uint32_t idx1 =
          static_cast<uint32_t>(qs[2 * l]) | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256U);
      const uint32_t idx2 =
          static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256U);
      const uint32_t g1 = iq3s_grid[idx1];
      const uint32_t g2 = iq3s_grid[idx2];
      for (int j = 0; j < 4; ++j) {
        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
        const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
        y[j + 0] = db1 * v1 * (((sign & (1U << j)) != 0U) ? -1.0f : 1.0f);
        y[j + 4] = db1 * v2 * (((sign & (1U << (j + 4))) != 0U) ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qs += 8;
    signs += 4;
    qh += 1;

    for (int l = 0; l < 4; ++l) {
      const uint8_t sign = signs[l];
      const uint32_t idx1 =
          static_cast<uint32_t>(qs[2 * l]) | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256U);
      const uint32_t idx2 =
          static_cast<uint32_t>(qs[2 * l + 1]) | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256U);
      const uint32_t g1 = iq3s_grid[idx1];
      const uint32_t g2 = iq3s_grid[idx2];
      for (int j = 0; j < 4; ++j) {
        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
        const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
        y[j + 0] = db2 * v1 * (((sign & (1U << j)) != 0U) ? -1.0f : 1.0f);
        y[j + 4] = db2 * v2 * (((sign & (1U << (j + 4))) != 0U) ? -1.0f : 1.0f);
      }
      y += 8;
    }
    qs += 8;
    signs += 4;
    qh += 1;
  }
}

// ============================================================================
// Scalar IQ3_XXS Reference Dequantizer (98 B / 256 elems, Magnitude IQ3_XXS)
// Exact ggml block_iq3_xxs layout:
//   [0..1]   ggml_half d
//   [2..65]  uint8_t qs[64] (8-bit indices into iq3xxs_grid[256], 2 per 8 elems)
//   [66..97] uint32_t scales_and_signs[8] (7-bit sign indices x4 + 4-bit scale)
// ============================================================================
inline void dequantize_iq3_xxs_block(const uint8_t* blk, float* y) noexcept {
  if (blk == nullptr || y == nullptr) return;
  const uint16_t d_bits = strata::read_u16(blk);
  const float d = strata::fp16_to_fp32(d_bits);
  const uint8_t* q3 = blk + 2;
  const uint8_t* scales_and_signs = blk + 66;  // 8 x uint32_t (align-2 safe via memcpy)

  for (int ib32 = 0; ib32 < 8; ++ib32) {
    uint32_t aux32 = 0U;
    std::memcpy(&aux32, scales_and_signs + static_cast<std::size_t>(ib32) * 4U, sizeof(uint32_t));
    const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    for (int l = 0; l < 4; ++l) {
      const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 0x7FU];
      const uint32_t g1 = iq3xxs_grid[q3[2 * l]];
      const uint32_t g2 = iq3xxs_grid[q3[2 * l + 1]];
      for (int j = 0; j < 4; ++j) {
        const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
        const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
        y[j + 0] = db * v1 * (((signs & kmask_iq2xs[j + 0]) != 0U) ? -1.0f : 1.0f);
        y[j + 4] = db * v2 * (((signs & kmask_iq2xs[j + 4]) != 0U) ? -1.0f : 1.0f);
      }
      y += 8;
    }
    q3 += 8;
  }
}

// Bounds-checked span overload (prevents OOB reads on truncated GGUF buffers)
[[nodiscard]] inline bool dequantize_row_f32(GgmlType type,
                                             std::span<const uint8_t> src,
                                             std::span<float> dst) noexcept {
  if (src.empty() || dst.empty()) return false;
  if (dst.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
  const std::size_t need = row_bytes(type, dst.size());
  if (need == 0U || src.size() < need) return false;

  const auto spec = quant_spec(type);
  const std::size_t nb = dst.size() / spec.qk;
  const int n_int = static_cast<int>(dst.size());
  const uint8_t* p = src.data();

  switch (type) {
    case GgmlType::kF32:
      strata::dequantize_f32(p, dst.data(), n_int);
      return true;
    case GgmlType::kF16:
      strata::dequantize_f16(p, dst.data(), n_int);
      return true;
    case GgmlType::kBF16:
      strata::dequantize_bf16(p, dst.data(), n_int);
      return true;
    case GgmlType::kQ4_0:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q4_0(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ4_1:
      for (size_t b = 0; b < nb; ++b) {
        const uint8_t* blk=p+b*spec.block_bytes;
        const float d=strata::fp16_to_fp32(strata::read_u16(blk));
        const float m=strata::fp16_to_fp32(strata::read_u16(blk+2));
        float* y=dst.data()+b*spec.qk;
        for(size_t j=0;j<16;++j) {
          y[j]=d*float(blk[4+j]&15u)+m;
          y[j+16]=d*float(blk[4+j]>>4u)+m;
        }
      }
      return true;
    case GgmlType::kQ5_0:
      for (size_t b=0;b<nb;++b)
        strata::dequantize_q5_0(p+b*spec.block_bytes,dst.data()+b*spec.qk);
      return true;
    case GgmlType::kQ5_1:
      for (size_t b=0;b<nb;++b)
        strata::dequantize_q5_1(p+b*spec.block_bytes,dst.data()+b*spec.qk);
      return true;
    case GgmlType::kIQ4_NL:
      for (size_t b=0;b<nb;++b)
        strata::dequantize_iq4_nl(p+b*spec.block_bytes,dst.data()+b*spec.qk);
      return true;
    case GgmlType::kQ8_0:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q8_0(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ3_K:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q3_K(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ4_K:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q4_K(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ5_K:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q5_K(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ6_K:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q6_K(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kIQ3_XXS:
      for (std::size_t b = 0; b < nb; ++b) {
        dequantize_iq3_xxs_block(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kIQ3_S:
      for (std::size_t b = 0; b < nb; ++b) {
        dequantize_iq3_s_block(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ2_0:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_q2_0(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
    case GgmlType::kQ2_K:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const uint8_t* sc = blk;
        const uint8_t* q = blk + 16U;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk + 80U));
        const float minv = strata::fp16_to_fp32(strata::read_u16(blk + 82U));
        float* y = dst.data() + b * spec.qk;
        std::size_t is = 0U;
        for (std::size_t n128 = 0; n128 < 256U; n128 += 128U, q += 32U) {
          for (int j = 0, shift = 0; j < 4; ++j, shift += 2) {
            uint8_t s = sc[is++];
            float dl = d * static_cast<float>(s & 0x0FU);
            float ml = minv * static_cast<float>(s >> 4U);
            for (std::size_t l = 0; l < 16U; ++l) {
              *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l] >> shift) & 3U)) - ml;
            }
            s = sc[is++];
            dl = d * static_cast<float>(s & 0x0FU);
            ml = minv * static_cast<float>(s >> 4U);
            for (std::size_t l = 0; l < 16U; ++l) {
              *y++ = dl * static_cast<float>(static_cast<int8_t>((q[l + 16U] >> shift) & 3U)) - ml;
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ2_XXS:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk));
        const uint8_t* qs = blk + 2U;
        float* y = dst.data() + b * spec.qk;
        for (std::size_t ib32 = 0; ib32 < 8U; ++ib32) {
          uint32_t aux32[2] = {};
          std::memcpy(aux32, qs + ib32 * 8U, 8U);
          uint8_t aux8[4] = {};
          std::memcpy(aux8, &aux32[0], 4U);
          const float db = d * (0.5f + static_cast<float>(aux32[1] >> 28U)) * 0.25f;
          for (std::size_t l = 0; l < 4U; ++l, y += 8U) {
            uint8_t grid[8] = {};
            std::memcpy(grid, iq2xxs_grid + aux8[l], 8U);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7U * l)) & 0x7FU];
            for (std::size_t j = 0; j < 8U; ++j) {
              y[j] = db * static_cast<float>(grid[j]) *
                     (((signs & kmask_iq2xs[j]) != 0U) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ2_XS:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk));
        const uint8_t* qs = blk + 2U;
        const uint8_t* sc = blk + 66U;
        float* y = dst.data() + b * spec.qk;
        for (std::size_t ib32 = 0; ib32 < 8U; ++ib32) {
          const float db[2] = {
              d * (0.5f + static_cast<float>(sc[ib32] & 0x0FU)) * 0.25f,
              d * (0.5f + static_cast<float>(sc[ib32] >> 4U)) * 0.25f,
          };
          for (std::size_t l = 0; l < 4U; ++l, y += 8U) {
            const uint16_t q16 = strata::read_u16(qs + (4U * ib32 + l) * 2U);
            uint8_t grid[8] = {};
            std::memcpy(grid, iq2xs_grid + (q16 & 511U), 8U);
            const uint8_t signs = ksigns_iq2xs[(q16 >> 9U) & 0x7FU];
            for (std::size_t j = 0; j < 8U; ++j) {
              y[j] = db[l / 2U] * static_cast<float>(grid[j]) *
                     (((signs & kmask_iq2xs[j]) != 0U) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ2_S:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk));
        const uint8_t* qs = blk + 2U;
        const uint8_t* signs = blk + 34U;
        const uint8_t* qh = blk + 66U;
        const uint8_t* sc = blk + 74U;
        float* y = dst.data() + b * spec.qk;
        for (std::size_t ib32 = 0; ib32 < 8U; ++ib32, qs += 4U, signs += 4U) {
          const float db[2] = {
              d * (0.5f + static_cast<float>(sc[ib32] & 0x0FU)) * 0.25f,
              d * (0.5f + static_cast<float>(sc[ib32] >> 4U)) * 0.25f,
          };
          for (std::size_t l = 0; l < 4U; ++l, y += 8U) {
            const uint32_t gidx = static_cast<uint32_t>(qs[l]) |
                                  ((static_cast<uint32_t>(qh[ib32]) << (8U - 2U * l)) & 0x300U);
            uint8_t grid[8] = {};
            std::memcpy(grid, iq2s_grid + (gidx & 1023U), 8U);
            for (std::size_t j = 0; j < 8U; ++j) {
              y[j] = db[l / 2U] * static_cast<float>(grid[j]) *
                     (((signs[l] & kmask_iq2xs[j]) != 0U) ? -1.0f : 1.0f);
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ1_S:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const float d = strata::fp16_to_fp32(strata::read_u16(blk));
        const uint8_t* qs = blk + 2U;
        const uint8_t* qh = blk + 34U;
        float* y = dst.data() + b * spec.qk;
        for (std::size_t ib = 0; ib < 8U; ++ib, qs += 4U) {
          const uint16_t qh_ib = strata::read_u16(qh + ib * 2U);
          const float dl = d * static_cast<float>(2 * static_cast<int>((qh_ib >> 12U) & 7U) + 1);
          const float delta = ((qh_ib & 0x8000U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA;
          for (std::size_t l = 0; l < 4U; ++l, y += 8U) {
            const uint32_t gidx = static_cast<uint32_t>(qs[l]) |
                                  ((static_cast<uint32_t>((qh_ib >> (3U * l)) & 7U)) << 8U);
            int8_t grid[8] = {};
            std::memcpy(grid, iq1s_grid + (gidx & 2047U), 8U);
            for (std::size_t j = 0; j < 8U; ++j) {
              y[j] = dl * (static_cast<float>(grid[j]) + delta);
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ1_M:
      for (std::size_t b = 0; b < nb; ++b) {
        const uint8_t* blk = p + b * spec.block_bytes;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32U;
        uint16_t sc[4] = {};
        std::memcpy(sc, blk + 48U, 8U);
        const uint16_t d16 = static_cast<uint16_t>(
            (sc[0] >> 12U) | ((sc[1] >> 8U) & 0x00F0U) |
            ((sc[2] >> 4U) & 0x0F00U) | (sc[3] & 0xF000U));
        const float d = strata::fp16_to_fp32(d16);
        float* y = dst.data() + b * spec.qk;
        for (std::size_t ib = 0; ib < 8U; ++ib, qs += 4U, qh += 2U) {
          const float dl1 = d * static_cast<float>(
              2 * static_cast<int>((sc[ib / 2U] >> (6U * (ib % 2U) + 0U)) & 7U) + 1);
          const float dl2 = d * static_cast<float>(
              2 * static_cast<int>((sc[ib / 2U] >> (6U * (ib % 2U) + 3U)) & 7U) + 1);
          const uint32_t idx[4] = {
              static_cast<uint32_t>(qs[0]) | ((static_cast<uint32_t>(qh[0]) << 8U) & 0x700U),
              static_cast<uint32_t>(qs[1]) | ((static_cast<uint32_t>(qh[0]) << 4U) & 0x700U),
              static_cast<uint32_t>(qs[2]) | ((static_cast<uint32_t>(qh[1]) << 8U) & 0x700U),
              static_cast<uint32_t>(qs[3]) | ((static_cast<uint32_t>(qh[1]) << 4U) & 0x700U),
          };
          const float delta[4] = {
              ((qh[0] & 0x08U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA,
              ((qh[0] & 0x80U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA,
              ((qh[1] & 0x08U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA,
              ((qh[1] & 0x80U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA,
          };
          for (std::size_t l = 0; l < 4U; ++l, y += 8U) {
            const float dl = (l < 2U) ? dl1 : dl2;
            int8_t grid[8] = {};
            std::memcpy(grid, iq1s_grid + (idx[l] & 2047U), 8U);
            for (std::size_t j = 0; j < 8U; ++j) {
              y[j] = dl * (static_cast<float>(grid[j]) + delta[l]);
            }
          }
        }
      }
      return true;
    case GgmlType::kIQ4_XS:
      for (std::size_t b = 0; b < nb; ++b) {
        strata::dequantize_iq4_xs(p + b * spec.block_bytes, dst.data() + b * spec.qk);
      }
      return true;
  }
  return false;
}

// Legacy pointer overload (forwards to bounds-checked span overload)
[[nodiscard]] inline bool dequantize_row_f32(GgmlType type,
                                             const uint8_t* src,
                                             std::span<float> dst) noexcept {
  if (src == nullptr || dst.empty()) return false;
  const std::size_t need = row_bytes(type, dst.size());
  if (need == 0U) return false;
  return dequantize_row_f32(type, std::span<const uint8_t>(src, need), dst);
}


[[nodiscard]] constexpr KernelRoute select_centered_rmsnorm_q8_1_route(
    uint32_t hidden_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && hidden_size == GlimmerConfig::kHiddenSize) {
    return KernelRoute::kGlimmerFusedCenteredRmsNormQ81;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_post_ffw_norm_res_cvec_hook_route(
    uint32_t hidden_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && hidden_size == GlimmerConfig::kHiddenSize) {
    return KernelRoute::kGlimmerFusedPostFfwNormResCvecHookQ81;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 6 Launch-Count Reduction Ledger & Route Selectors (gfx1101, 52 layers)
// ============================================================================
struct Phase6LaunchReductionLedger {
  uint32_t baseline_attn_ffn_launches = 364U;   // 52 layers * (4 attn + 3 ffn)
  uint32_t phase6_fused_launches = 156U;        // 52 * (1 QKV+Gate + 1 GateUpSiLU + 1 Down)
  uint32_t launches_saved_qkv_attngate = 156U;  // 52 * (4 -> 1)
  uint32_t launches_saved_ffn_gate_up = 52U;    // 52 * (2 -> 1)
  uint32_t total_launches_saved = 208U;         // 156 + 52 = 208 fewer launches/tok

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (launches_saved_qkv_attngate + launches_saved_ffn_gate_up == total_launches_saved) &&
           (baseline_attn_ffn_launches - total_launches_saved == phase6_fused_launches);
  }
};

[[nodiscard]] constexpr KernelRoute select_phase6_ffn_gate_up_silu_nt_route(
    GgmlType type, uint32_t hidden_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && hidden_size == GlimmerConfig::kHiddenSize &&
      (type == GgmlType::kQ3_K || type == GgmlType::kIQ3_XXS)) {
    return KernelRoute::kGlimmerFusedFfnGateUpSiluNt;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase6_qkv_attngate_nt_route(
    GgmlType type, uint32_t hidden_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && hidden_size == GlimmerConfig::kHiddenSize &&
      type == GgmlType::kIQ3_XXS) {
    return KernelRoute::kGlimmerFusedQkvAttnGateNt;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase6_turbo3_flashdecode_route(
    uint32_t head_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && head_dim == GlimmerConfig::kHeadDim) {
    return KernelRoute::kGlimmerFlashDecodeTurbo3;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase6_gpu_sampler_route(
    uint32_t vocab_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && vocab_size == GlimmerConfig::kVocabSize) {
    return KernelRoute::kGlimmerGpuZeroSyncSampler;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 7 Launch-Count Reduction Ledger & Route Selectors (gfx1101, 52 layers)
// ============================================================================
struct Phase7LaunchReductionLedger {
  uint32_t baseline_attn_ffn_launches = 364U;     // 52 layers * (4 attn + 3 ffn)
  uint32_t phase7_fused_launches = 104U;          // 364 - 260 = 104 launches/tok
  uint32_t launches_saved_qkv_attngate = 156U;    // 52 * (4 -> 1)
  uint32_t launches_saved_ffn_gate_up = 52U;      // 52 * (2 -> 1)
  uint32_t launches_saved_down_res_norm = 52U;    // 52 * fused Down+Res+CV+partial_sq
  uint32_t total_launches_saved = 260U;           // 156 + 52 + 52 = 260 fewer launches/tok

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (launches_saved_qkv_attngate + launches_saved_ffn_gate_up +
            launches_saved_down_res_norm == total_launches_saved) &&
           (baseline_attn_ffn_launches - total_launches_saved == phase7_fused_launches);
  }
};

[[nodiscard]] constexpr KernelRoute select_phase7_fused_down_res_rmsnorm_route(
    GgmlType type, uint32_t k_dim, uint32_t n_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kIQ3_XXS &&
      k_dim == GlimmerConfig::kIntermediateSize &&
      n_dim == GlimmerConfig::kHiddenSize) {
    return KernelRoute::kGlimmerFusedDownResRmsNormQ81;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase7_splitk_kv_proj_route(
    GgmlType type, uint32_t k_dim, uint32_t n_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kIQ3_XXS &&
      k_dim == GlimmerConfig::kHiddenSize &&
      n_dim == GlimmerConfig::kKvDim) {
    return KernelRoute::kGlimmerSplitKKvProjNt;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase7_tree_verify_mask_attn_route(
    uint32_t tree_nodes, uint32_t head_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && tree_nodes >= 1U && tree_nodes <= 16U &&
      head_dim == GlimmerConfig::kHeadDim) {
    return KernelRoute::kGlimmerTreeVerifyMaskAttn;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 8 Optimization Summary & Route Selectors (gfx1101, 52 layers)
// ============================================================================
struct Phase8OptimizationSummary {
  uint32_t lmhead_full_logits_bytes = GlimmerConfig::kVocabSize * 4U;  // 808,192 B
  uint32_t lmhead_tiled_max_wgs = 240U;                                // 4 waves/CU across 60 CUs
  uint32_t lmhead_tiled_out_bytes = 240U * 8U;                         // 1,920 B (float + int32)
  uint32_t ffn_down_superblocks = GlimmerConfig::kIntermediateSize / 256U;  // 78 bits -> uint64_t[2]
  uint32_t ffn_down_mask_words = 2U;

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (ffn_down_superblocks == 78U) &&
           (ffn_down_mask_words * 64U >= ffn_down_superblocks) &&
           (lmhead_tiled_out_bytes < lmhead_full_logits_bytes / 100U);
  }
};

[[nodiscard]] constexpr KernelRoute select_phase8_ffn_down_block_sparse_route(
    GgmlType type, uint32_t k_dim, float sparse_tau, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kIQ3_XXS &&
      k_dim == GlimmerConfig::kIntermediateSize &&
      sparse_tau > 0.0f && sparse_tau <= 1.0f) {
    return KernelRoute::kGlimmerFfnDownBlockSparseNt;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase8_lmhead_tiled_topk_route(
    GgmlType type, uint32_t k_dim, uint32_t vocab_size, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kQ6_K &&
      k_dim == GlimmerConfig::kHiddenSize &&
      vocab_size == GlimmerConfig::kVocabSize) {
    return KernelRoute::kGlimmerLmHeadTiledTopK;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase8_fast_q8_1_quant_route(
    uint32_t n_elems, bool is_gfx1101) noexcept {
  if (is_gfx1101 && n_elems > 0U && (n_elems % 32U) == 0U) {
    return KernelRoute::kGlimmerFastQ81QuantWave32;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 9 Optimization Summary & Route Selectors (gfx1101, 52 layers)
// ============================================================================
struct Phase9OptimizationSummary {
  uint32_t prefill_tile_bm = 32U;
  uint32_t prefill_tile_bn = 32U;
  uint32_t prefill_tile_bk = 16U;
  uint32_t prefill_lds_pad_half = 8U;
  uint32_t flash_head_dim = GlimmerConfig::kHeadDim;        // 128
  uint32_t flash_swa_window = 4096U;                        // SWA-4096 mask
  uint32_t rope_max_prefill_chunk = 512U;                   // M <= 512
  float rope_theta = 10000.0f;

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (prefill_tile_bm == 32U) &&
           (prefill_tile_bn == 32U) &&
           (prefill_tile_bk == 16U) &&
           (prefill_lds_pad_half == 8U) &&
           (flash_head_dim == 128U) &&
           (flash_swa_window == 4096U) &&
           (rope_max_prefill_chunk == 512U) &&
           (rope_theta == 10000.0f);
  }
};

[[nodiscard]] constexpr KernelRoute select_phase9_wmma_prefill_fp16_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kF16 && m_tokens > 4 &&
      k_dim > 0U && (k_dim % 16U) == 0U) {
    return KernelRoute::kGlimmerWmmaPrefillFp16;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase9_flash_prefill_swa_gate_route(
    int32_t m_tokens, uint32_t head_dim, uint32_t swa_window, bool is_gfx1101) noexcept {
  if (is_gfx1101 && m_tokens > 0 && head_dim == GlimmerConfig::kHeadDim &&
      (swa_window == 0U || swa_window <= 4096U)) {
    return KernelRoute::kGlimmerFlashPrefillSwaGate;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase9_rope_fused_qkv_prefill_route(
    int32_t m_tokens, uint32_t head_dim, bool is_global_layer, bool is_gfx1101) noexcept {
  (void)is_global_layer;  // Centered QK-RMSNorm still runs on Global NoPE layers; RoPE is bypassed in-kernel
  if (is_gfx1101 && m_tokens > 0 && m_tokens <= 512 && head_dim == GlimmerConfig::kHeadDim) {
    return KernelRoute::kGlimmerRopeFusedQkvPrefill;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 10 Optimization Summary & Route Selectors (gfx1101, 52 layers)
// ============================================================================
struct Phase10OptimizationSummary {
  uint32_t paged_attn_head_dim = GlimmerConfig::kHeadDim;         // 128
  uint32_t paged_attn_page_tokens = 64U;                          // 64 tokens/page
  uint32_t paged_attn_gqa_ratio = 16U;                            // 16:1 GQA
  uint32_t lora_sgmv_max_rank = 64U;                              // LDS s_mid[64]
  uint32_t grammar_vocab_size = GlimmerConfig::kVocabSize;        // 202048
  uint32_t grammar_bitmask_words = (GlimmerConfig::kVocabSize + 63U) / 64U;  // 3157

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (paged_attn_head_dim == 128U) &&
           (paged_attn_page_tokens == 64U) &&
           (paged_attn_gqa_ratio == 16U) &&
           (lora_sgmv_max_rank == 64U) &&
           (grammar_vocab_size == 202048U) &&
           (grammar_bitmask_words == 3157U) &&
           (grammar_bitmask_words * 64U == grammar_vocab_size);
  }
};

[[nodiscard]] constexpr KernelRoute select_phase10_paged_attn_decode_gqa16_route(
    uint32_t head_dim, uint32_t page_tokens, uint32_t num_q_heads,
    uint32_t num_kv_heads, bool is_gfx1101) noexcept {
  if (is_gfx1101 && head_dim == GlimmerConfig::kHeadDim && page_tokens == 64U &&
      num_kv_heads > 0U && num_q_heads == num_kv_heads * 16U) {
    return KernelRoute::kGlimmerPagedAttnDecodeGqa16;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase10_batched_lora_sgmv_q8_route(
    int32_t batch_size, uint32_t rank, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && batch_size > 0 && rank > 0U && rank <= 64U &&
      k_dim > 0U && (k_dim % 32U) == 0U) {
    return KernelRoute::kGlimmerBatchedLoraSgmvQ8;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase10_grammar_bitmask_apply_route(
    uint32_t vocab_size, uint32_t num_words, bool is_gfx1101) noexcept {
  if (is_gfx1101 && vocab_size == GlimmerConfig::kVocabSize &&
      num_words == (GlimmerConfig::kVocabSize + 63U) / 64U) {
    return KernelRoute::kGlimmerGrammarBitmaskApply;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 11 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 RDNA3 ISA)
// ============================================================================
struct Phase11OptimizationSummary {
  uint32_t vopd_gemv_k_dim = GlimmerConfig::kHiddenSize;          // 6656
  uint32_t vopd_gemv_rows_per_wave = 2U;                          // dual-issue VOPD
  uint32_t swizzle_rmsnorm_hidden = GlimmerConfig::kHiddenSize;   // 6656
  uint32_t swizzle_rmsnorm_lds_bytes = 0U;                        // zero LDS
  uint32_t wmma_isa_tile_bm = 32U;
  uint32_t wmma_isa_tile_bn = 32U;
  uint32_t wmma_isa_tile_bk = 16U;
  bool uses_raw_v_dot4_i32_i8 = false;                            // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (vopd_gemv_k_dim == 6656U) &&
           ((vopd_gemv_k_dim % 32U) == 0U) &&
           (vopd_gemv_rows_per_wave == 2U) &&
           (swizzle_rmsnorm_hidden == 6656U) &&
           (swizzle_rmsnorm_lds_bytes == 0U) &&
           (wmma_isa_tile_bm == 32U) &&
           (wmma_isa_tile_bn == 32U) &&
           (wmma_isa_tile_bk == 16U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase11_rdna3_vopd_gemv_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kF16 && m_tokens >= 1 && m_tokens <= 4 &&
      k_dim > 0U && (k_dim % 32U) == 0U) {
    return KernelRoute::kGlimmerRdna3VopdDualFmacGemv;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase11_rdna3_swizzle_rmsnorm_route(
    uint32_t hidden_dim, bool centered_norm, bool is_gfx1101) noexcept {
  if (is_gfx1101 && centered_norm &&
      hidden_dim == GlimmerConfig::kHiddenSize && (hidden_dim % 32U) == 0U) {
    return KernelRoute::kGlimmerRdna3SwizzleRmsNorm;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase11_rdna3_wmma_isa_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kF16 && m_tokens > 4 &&
      k_dim > 0U && (k_dim % 16U) == 0U) {
    return KernelRoute::kGlimmerRdna3WmmaIsaPrefill;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 12 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 DPP/Dot2)
// ============================================================================
struct Phase12OptimizationSummary {
  uint32_t dot2_gemv_k_dim = GlimmerConfig::kHiddenSize;            // 6656
  uint32_t dot2_fp16_per_wave_cycle = 64U;                          // 32 lanes x 2 FP16/lane
  uint32_t dot2_gemv_lds_bytes = 0U;                                // zero LDS
  uint32_t dpp_softmax_vocab_tile = 1024U;                          // 1024 logits/Wave32 tile
  uint32_t dpp_softmax_lds_bytes = 0U;                              // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                              // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (dot2_gemv_k_dim == 6656U) &&
           ((dot2_gemv_k_dim % 64U) == 0U) &&
           (dot2_fp16_per_wave_cycle == 64U) &&
           (dot2_gemv_lds_bytes == 0U) &&
           (dpp_softmax_vocab_tile == 1024U) &&
           ((dpp_softmax_vocab_tile % 64U) == 0U) &&
           (dpp_softmax_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase12_rdna3_dot2_gemv_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kF16 && m_tokens >= 1 && m_tokens <= 4 &&
      k_dim > 0U && (k_dim % 64U) == 0U) {
    return KernelRoute::kGlimmerRdna3Dot2Fp16Gemv;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase12_rdna3_dpp_softmax_route(
    uint32_t vocab_tile, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U && vocab_tile > 0U &&
      (vocab_tile % 64U) == 0U) {
    return KernelRoute::kGlimmerRdna3DppOnlineSoftmax;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 13 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 Bpermute/VOPD)
// ============================================================================
struct Phase13OptimizationSummary {
  uint32_t bpermute_rope_head_dim = GlimmerConfig::kHeadDim;         // 128
  uint32_t bpermute_rope_lds_bytes = 0U;                             // zero LDS
  uint32_t vopd_swiglu_ffn_dim = GlimmerConfig::kIntermediateSize;   // 19968
  uint32_t vopd_swiglu_elems_per_lane = 2U;                          // dual-issue VOPD pair
  uint32_t vopd_swiglu_lds_bytes = 0U;                               // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                               // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (bpermute_rope_head_dim == 128U) &&
           ((bpermute_rope_head_dim % 64U) == 0U) &&
           (bpermute_rope_lds_bytes == 0U) &&
           (vopd_swiglu_ffn_dim == 19968U) &&
           ((vopd_swiglu_ffn_dim % 64U) == 0U) &&
           (vopd_swiglu_elems_per_lane == 2U) &&
           (vopd_swiglu_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase13_rdna3_bpermute_rope_route(
    uint32_t head_dim, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U && head_dim == GlimmerConfig::kHeadDim &&
      (head_dim % 64U) == 0U) {
    return KernelRoute::kGlimmerRdna3BpermuteRope;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase13_rdna3_vopd_swiglu_route(
    uint32_t ffn_dim, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U && ffn_dim == GlimmerConfig::kIntermediateSize &&
      (ffn_dim % 64U) == 0U) {
    return KernelRoute::kGlimmerRdna3VopdFusedSwiglu;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 14 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 Dual-Dot2/BFE)
// ============================================================================
struct Phase14OptimizationSummary {
  uint32_t dual_dot2_gemv_k_dim = GlimmerConfig::kHiddenSize;        // 6656
  uint32_t dual_dot2_fp16_per_wave_cycle = 128U;                     // 32 lanes x 4 FP16/lane
  uint32_t dual_dot2_gemv_lds_bytes = 0U;                            // zero LDS
  uint32_t bfe_q4k_k_dim = GlimmerConfig::kHiddenSize;               // 6656
  uint32_t bfe_q4k_block_bytes = 144U;                               // sizeof(block_q4_K)
  uint32_t bfe_q4k_lds_bytes = 0U;                                   // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                               // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (dual_dot2_gemv_k_dim == 6656U) &&
           ((dual_dot2_gemv_k_dim % 128U) == 0U) &&
           (dual_dot2_fp16_per_wave_cycle == 128U) &&
           (dual_dot2_gemv_lds_bytes == 0U) &&
           (bfe_q4k_k_dim == 6656U) &&
           ((bfe_q4k_k_dim % 256U) == 0U) &&
           (bfe_q4k_block_bytes == 144U) &&
           (bfe_q4k_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase14_rdna3_dual_dot2_gemv_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kF16 && m_tokens >= 1 && m_tokens <= 4 &&
      k_dim > 0U && (k_dim % 128U) == 0U) {
    return KernelRoute::kGlimmerRdna3VopdDualDot2Gemv;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase14_rdna3_bfe_q4k_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, uint32_t lds_bytes,
    bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kQ4_K && m_tokens >= 1 && m_tokens <= 4 &&
      lds_bytes == 0U && k_dim > 0U && (k_dim % 256U) == 0U) {
    return KernelRoute::kGlimmerRdna3BfeQ4kGemv;
  }
  return KernelRoute::kCpuFallback;
}

// ============================================================================
// Phase 15 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 BFE Q6_K / DPP Softmax)
// ============================================================================
struct Phase15OptimizationSummary {
  uint32_t bfe_q6k_k_dim = GlimmerConfig::kHiddenSize;               // 6656
  uint32_t bfe_q6k_block_bytes = 210U;                               // sizeof(block_q6_K)
  uint32_t bfe_q6k_lds_bytes = 0U;                                   // zero LDS
  uint32_t dpp_softmax_wave_size = 32U;                              // Wave32 DPP block
  uint32_t dpp_softmax_lds_bytes = 0U;                               // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                               // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (bfe_q6k_k_dim == 6656U) &&
           ((bfe_q6k_k_dim % 256U) == 0U) &&
           (bfe_q6k_block_bytes == 210U) &&
           (bfe_q6k_lds_bytes == 0U) &&
           (dpp_softmax_wave_size == 32U) &&
           (dpp_softmax_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase15_rdna3_bfe_q6k_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, uint32_t lds_bytes,
    bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kQ6_K && m_tokens >= 1 && m_tokens <= 4 &&
      lds_bytes == 0U && k_dim > 0U && (k_dim % 256U) == 0U) {
    return KernelRoute::kGlimmerRdna3BfeQ6kGemv;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase15_rdna3_dpp_softmax_route(
    uint32_t row_len, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U && row_len > 0U) {
    return KernelRoute::kGlimmerRdna3DppWave32Softmax;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 16 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 BFE IQ4_XS / DPP LN+GELU)
// ============================================================================
struct Phase16OptimizationSummary {
  uint32_t bfe_iq4xs_k_dim = GlimmerConfig::kHiddenSize;             // 6656
  uint32_t bfe_iq4xs_block_bytes = 136U;                             // sizeof(block_iq4_xs)
  uint32_t bfe_iq4xs_lds_bytes = 0U;                                 // zero LDS
  uint32_t dpp_ln_gelu_wave_size = 32U;                              // Wave32 DPP block
  uint32_t dpp_ln_gelu_lds_bytes = 0U;                               // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                               // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (bfe_iq4xs_k_dim == 6656U) &&
           ((bfe_iq4xs_k_dim % 256U) == 0U) &&
           (bfe_iq4xs_block_bytes == 136U) &&
           (bfe_iq4xs_lds_bytes == 0U) &&
           (dpp_ln_gelu_wave_size == 32U) &&
           (dpp_ln_gelu_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase16_rdna3_bfe_iq4xs_route(
    GgmlType type, int32_t m_tokens, uint32_t k_dim, uint32_t lds_bytes,
    bool is_gfx1101) noexcept {
  if (is_gfx1101 && type == GgmlType::kIQ4_XS && m_tokens >= 1 && m_tokens <= 4 &&
      lds_bytes == 0U && k_dim > 0U && (k_dim % 256U) == 0U) {
    return KernelRoute::kGlimmerRdna3BfeIq4xsGemv;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase16_rdna3_dpp_ln_gelu_route(
    uint32_t norm_dim, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U && norm_dim > 0U) {
    return KernelRoute::kGlimmerRdna3DppLayerNormGelu;
  }
  return KernelRoute::kCpuFallback;
}


// ============================================================================
// Phase 17 Optimization Summary & Route Selectors (gfx1101, ROCm 10.2 QK-Norm/Gated-SWA)
// ============================================================================
struct Phase17OptimizationSummary {
  uint32_t qknorm_head_dim = GlimmerConfig::kHeadDim;                // 128
  uint32_t qknorm_num_q_heads = GlimmerConfig::kNumQHeads;           // 32
  uint32_t qknorm_num_kv_heads = GlimmerConfig::kNumKvHeads;         // 2
  uint32_t qknorm_elems_per_lane = 4U;                               // 32 lanes x 4 = 128
  uint32_t qknorm_lds_bytes = 0U;                                    // zero LDS
  uint32_t swa_layers = GlimmerConfig::kNumSwaLayers;                // 39 (RoPE + SWA ring)
  uint32_t global_nope_layers = GlimmerConfig::kNumGlobalLayers;     // 13 (NoPE bypass)
  uint32_t swa_ring_window = 4096U;                                  // SWA-4096 power-of-2 ring buffer
  uint32_t gated_swa_gqa_ratio = GlimmerConfig::kGqaGroupSize;       // 16:1 GQA
  uint32_t gated_swa_launches_saved = GlimmerConfig::kNumSwaLayers;  // 39 launches saved/token
  uint32_t gated_swa_lds_bytes = 0U;                                 // zero LDS
  bool uses_raw_v_dot4_i32_i8 = false;                               // forbidden on RDNA3

  [[nodiscard]] constexpr bool consistent() const noexcept {
    return (qknorm_head_dim == 128U) &&
           (qknorm_num_q_heads == 32U) &&
           (qknorm_num_kv_heads == 2U) &&
           (qknorm_elems_per_lane * 32U == qknorm_head_dim) &&
           (qknorm_lds_bytes == 0U) &&
           (swa_layers + global_nope_layers == GlimmerConfig::kNumLayers) &&
           (swa_ring_window == 4096U) &&
           ((swa_ring_window & (swa_ring_window - 1U)) == 0U) &&
           (gated_swa_gqa_ratio == 16U) &&
           (gated_swa_launches_saved == swa_layers) &&
           (gated_swa_lds_bytes == 0U) &&
           !uses_raw_v_dot4_i32_i8;
  }
};

[[nodiscard]] constexpr KernelRoute select_phase17_rdna3_qknorm_gqa16_route(
    uint32_t head_dim, uint32_t num_q_heads, uint32_t num_kv_heads,
    uint32_t lds_bytes, bool is_gfx1101) noexcept {
  if (is_gfx1101 && lds_bytes == 0U &&
      head_dim == GlimmerConfig::kHeadDim &&
      num_kv_heads > 0U &&
      num_q_heads == num_kv_heads * GlimmerConfig::kGqaGroupSize) {
    return KernelRoute::kGlimmerRdna3FusedQkNormRopeGqa16;
  }
  return KernelRoute::kCpuFallback;
}

[[nodiscard]] constexpr KernelRoute select_phase17_rdna3_gated_swa_route(
    uint32_t head_dim, uint32_t swa_window, uint32_t num_q_heads,
    uint32_t num_kv_heads, uint32_t lds_bytes, bool is_gfx1101) noexcept {
  const bool pow2_swa = (swa_window > 0U) &&
                        ((swa_window & (swa_window - 1U)) == 0U) &&
                        (swa_window <= 4096U);
  if (is_gfx1101 && lds_bytes == 0U && pow2_swa &&
      head_dim == GlimmerConfig::kHeadDim &&
      num_kv_heads > 0U &&
      num_q_heads == num_kv_heads * GlimmerConfig::kGqaGroupSize) {
    return KernelRoute::kGlimmerRdna3FusedGatedAttnSwaDecode;
  }
  return KernelRoute::kCpuFallback;
}

}  // namespace strata::glimmer::mckp
