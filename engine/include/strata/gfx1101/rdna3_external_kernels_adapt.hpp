#pragma once
// Wave s11p71: Clean-room RDNA3 (gfx1101, Wave32, 60 CUs, 64 KiB LDS/CU, 64 MiB MALL)
// kernel, quantization, and attention adaptations from external upstream repositories:
//   - Track 1: ggml-org/llama.cpp (RDNA3 J=32 MMQ unroll, mmf cutoff=14, small_k MMVQ, sparse FA break-even)
//   - Track 2: vllm-project/vllm & ROCm/vllm (wvSplitK sYT/MALL guard, PagedAttn Wave32 stride+scale hoist)
//   - Track 3: ROCm/aiter (kAmaxFloor, SwiGLU clamp, O(E) MoE LDS sort, packed IDs, 32B PaWorkInfo)
//   - Track 7: turboderp-org/exllamav3 (LMQ Cubic Compander, power-of-2 bitplanes, factored H32)
//   - Track 8: ROCm/composable_kernel (zero-LDS WMMA C->A byte_sel, bank-staggered LDS pitch, 60-CU Stream-K)
//   - Track 9: Dao-AILab/flash-attention & ROCm/flash-attention (FA2/FA3 Split-KV, reverse causal bounds, sink, softcap)
//
// Zero runtime env calls, zero duplicate SSOT helpers, pure C++20 constexpr/inline.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave4_adapt.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_EXT_HD __host__ __device__
#else
#define STRATA_EXT_HD
#endif

namespace strata::gfx1101::ext_kernels {

// ============================================================================
// Hardware constants for AMD RX 7800 XT (gfx1101, Navi 32)
// ============================================================================
inline constexpr uint32_t kNumCus = 60U;
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kLdsBytesPerCu = 65536U;              // 64 KiB
inline constexpr uint64_t kMallBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB
static_assert(kNumCus == ::strata::gfx1101::ext_wave4::kNumCUs, "CU count mismatch");
static_assert(kWaveSize == ::strata::gfx1101::ext_wave4::kWaveSize, "Wave size mismatch");
static_assert(kLdsBytesPerCu == ::strata::gfx1101::ext_wave4::kLdsBytesPerCU, "LDS size mismatch");
static_assert(kMallBytes == ::strata::gfx1101::ext_wave4::kMallBytes, "MALL size mismatch");
inline constexpr float kLog2E = 1.44269504088896340736f;

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
  return (b == 0U) ? 0U : (a + b - 1U) / b;
}

// ============================================================================
// Track 1: ggml-org/llama.cpp RDNA3 Dispatch & Unroll Heuristics
// ============================================================================
[[nodiscard]] STRATA_EXT_HD constexpr int rdna3_mmf_max_ncols() noexcept {
  return 14;  // ggml-org/llama.cpp commit e73bdeb3 (bumped from 8 -> 14 on RDNA3.0)
}

[[nodiscard]] STRATA_EXT_HD constexpr int rdna3_mmq_k01_unroll(int j_tile, int mmq_tile_ne_k, int qi8_0) noexcept {
  if (qi8_0 <= 0) return 1;
  return (j_tile < 32) ? (mmq_tile_ne_k / qi8_0) : 1;  // commit b0681917 zero-spill guard
}

[[nodiscard]] STRATA_EXT_HD constexpr bool should_use_small_k_mmvq(uint32_t ne00, uint32_t max_small_k) noexcept {
  return ne00 <= max_small_k;  // commit 8142a9c7: '<' -> '<=' for fused gate/up split reads
}

// Sparse FlashAttention break-even heuristic (Wave s11p74: wired to ext_wave3).
// Full 5-arg overload delegates to ext_wave3::should_use_sparse_fa_rdna3; 2/3-arg wrapper preserved.
[[nodiscard]] STRATA_EXT_HD constexpr bool should_use_sparse_fa_gfx1101(
    uint32_t nq, uint32_t n_kv, uint32_t n_kv_max, bool is_quant_kv,
    uint32_t min_total_blocks) noexcept {
  if (n_kv_max < min_total_blocks || n_kv == 0U) return false;
  return ::strata::gfx1101::ext_wave3::should_use_sparse_fa_rdna3(nq, n_kv, n_kv_max, is_quant_kv);
}

[[nodiscard]] STRATA_EXT_HD constexpr bool should_use_sparse_fa_gfx1101(
    uint32_t active_kv_blocks, uint32_t total_kv_blocks, uint32_t min_total_blocks = 16U) noexcept {
  if (total_kv_blocks < min_total_blocks || active_kv_blocks == 0U) return false;
  return ::strata::gfx1101::ext_wave3::should_use_sparse_fa_rdna3(
      1U, active_kv_blocks, total_kv_blocks, false);
}

// Wave s11p75 (Wave 4 Track 7): default-ON RDNA3 MMVQ/MMQ/Split-K dispatch helpers.
[[nodiscard]] STRATA_EXT_HD constexpr ::strata::gfx1101::ext_wave4::Rdna3MmPolicy
select_rdna3_mm_policy_gfx1101(uint32_t batch_n, uint32_t n_interleaved = 1U) noexcept {
  return ::strata::gfx1101::ext_wave4::select_rdna3_mm_policy(batch_n, n_interleaved);
}

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t compute_rdna3_split_k_gfx1101(
    uint32_t out_tiles_mn, uint32_t k_blocks,
    uint32_t target_waves_per_cu = 2U, uint32_t max_split_k = 8U) noexcept {
  return ::strata::gfx1101::ext_wave4::compute_rdna3_split_k(
      out_tiles_mn, k_blocks, target_waves_per_cu, max_split_k);
}

// ============================================================================
// Track 2: vllm-project/vllm & ROCm/vllm Skinny GEMM & PagedAttn Wave32
// ============================================================================
struct WvSplitKPlan {
  uint32_t threads_per_wave = 32U;
  uint32_t waves_per_group = 16U;
  uint32_t s_yt = 1U;
  uint32_t max_lds_fp16 = 32768U;  // 64 KiB LDS / 2 B
  bool use_skinny_path = true;
};

[[nodiscard]] STRATA_EXT_HD constexpr WvSplitKPlan plan_wv_splitk_gfx1101(
    uint32_t m_out_rows, uint32_t n_batch, uint64_t weight_bytes) noexcept {
  WvSplitKPlan p{};
  // Bypass skinny path for small-batch huge weights (e.g. LM head V=202,048 > 64 MiB MALL).
  if (n_batch > 1U && n_batch <= 5U && weight_bytes > kMallBytes) {
    p.use_skinny_path = false;
    return p;
  }
  // sYT = ceil(M / (CuCount * 4)) = ceil(M / 240) for 60 CUs.
  p.s_yt = std::max(1U, ceil_div_u32(m_out_rows, kNumCus * 4U));
  return p;
}

// Bank-conflict-free LDS slice stride for Wave32 PagedAttention: kDimsPerLane + 1.
[[nodiscard]] STRATA_EXT_HD constexpr uint32_t paged_attn_wave32_slice_stride(uint32_t dims_per_lane) noexcept {
  return dims_per_lane + 1U;
}

// Hoist attn_scale * k_scale * log2(e) before softmax; defer v_scale to post-softmax accumulator.
[[nodiscard]] STRATA_EXT_HD constexpr float fused_qk_scale_log2(float attn_scale, float k_scale) noexcept {
  return attn_scale * k_scale * kLog2E;
}

// ============================================================================
// Track 3: ROCm/aiter Wave32 Quantization, SwiGLU Clamp, O(E) MoE Sort & PA
// ============================================================================
inline constexpr float kAmaxFloor = 1e-10f;

// Safe reciprocal scale with aiter's 1e-10 floor to prevent Inf/NaN on silent channels.
[[nodiscard]] inline float safe_rcp_scale_f32(float amax, float qmax) noexcept {
  const float safe_amax = (amax > kAmaxFloor) ? amax : kAmaxFloor;
  return qmax / safe_amax;
}

// Clamped SwiGLU matching RDNA3 v_med3_f32(-limit, up, limit).
[[nodiscard]] inline float clamped_swiglu_f32(float gate, float up, float limit) noexcept {
  const float g_clamped = (gate > limit) ? limit : gate;
  const float u_clamped = std::clamp(up, -limit, limit);
  const float silu_g = g_clamped / (1.0f + std::exp(-g_clamped));
  return silu_g * u_clamped;
}

// O(E) LDS MoE sorting buffer size: (3 * E + 1) * 4 bytes (6,148 B for E=512).
[[nodiscard]] STRATA_EXT_HD constexpr uint32_t moe_sort_lds_bytes(uint32_t num_experts) noexcept {
  return (3U * num_experts + 1U) * 4U;
}

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t pack_moe_sorted_id(uint32_t topk_id, uint32_t token_id) noexcept {
  return ((topk_id & 0xFFU) << 24U) | (token_id & 0x00FFFFFFU);
}

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t unpack_moe_topk_id(uint32_t packed) noexcept {
  return (packed >> 24U) & 0xFFU;
}

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t unpack_moe_token_id(uint32_t packed) noexcept {
  return packed & 0x00FFFFFFU;
}

// 32-byte cache-line-friendly persistent PagedAttention work descriptor.
struct alignas(32) PaWorkInfo {
  uint32_t seq_idx = 0U;
  uint32_t kv_head_idx = 0U;
  uint32_t split_idx = 0U;
  uint32_t num_splits = 1U;
  uint32_t kv_start_tok = 0U;
  uint32_t kv_end_tok = 0U;
  uint32_t q_head_base = 0U;
  uint32_t flags = 0U;
};
static_assert(sizeof(PaWorkInfo) == 32U, "PaWorkInfo must be exactly 32 bytes");

enum class Wave32LseReduceTier : uint8_t {
  kSingleWave = 0,     // num_splits <= 32
  kQuadWave = 1,       // num_splits <= 128
  kMultiPass = 2       // num_splits > 128
};

[[nodiscard]] STRATA_EXT_HD constexpr Wave32LseReduceTier select_lse_reduce_tier(uint32_t num_splits) noexcept {
  if (num_splits <= kWaveSize) return Wave32LseReduceTier::kSingleWave;
  if (num_splits <= 4U * kWaveSize) return Wave32LseReduceTier::kQuadWave;
  return Wave32LseReduceTier::kMultiPass;
}

// ============================================================================
// Track 7: turboderp-org/exllamav3 LMQ Cubic Compander, Bitplanes & H32
// ============================================================================
struct LmqCubicCompander {
  static constexpr float kA = 0.65f;
  static constexpr float kB = 0.35f;  // a + b = 1.0 -> f(+-1) = +-1

  // 3-op zero-LUT decode: f(t) = t * (a + b * t^2) for t in [-1, 1].
  [[nodiscard]] static constexpr float decode(float t) noexcept {
    return t * (kA + kB * t * t);
  }

  // Exact closed-form Cardano inverse for depressed cubic: b*t^3 + a*t - y = 0.
  [[nodiscard]] static inline float encode(float y) noexcept {
    const float yc = std::clamp(y, -1.0f, 1.0f);
    constexpr float p = kA / kB;                 // 0.65 / 0.35
    constexpr float p3_27 = (p * p * p) / 27.0f;
    const float q_half = -yc / (2.0f * kB);
    const float disc = std::sqrt(q_half * q_half + p3_27);
    return std::cbrt(-q_half + disc) + std::cbrt(-q_half - disc);
  }
};

// Power-of-two bitplane decomposition (e.g. 5-bit -> 4+1, 6-bit -> 4+2, 3-bit -> 2+1).
struct BitplaneSplit {
  uint8_t primary_bits = 0U;
  uint8_t secondary_bits = 0U;
};

[[nodiscard]] STRATA_EXT_HD constexpr BitplaneSplit decompose_bitplanes(uint8_t bits) noexcept {
  switch (bits) {
    case 2U: return {2U, 0U};
    case 3U: return {2U, 1U};
    case 4U: return {4U, 0U};
    case 5U: return {4U, 1U};
    case 6U: return {4U, 2U};
    case 8U: return {8U, 0U};
    default: return {bits, 0U};
  }
}

// Factored H32 Walsh-Hadamard transform metadata: in-register H4 x 3-round shfl_xor H8.
struct FactoredH32Meta {
  static constexpr uint32_t kDim = 32U;
  static constexpr uint32_t kShflOpsPerWarp = 12U;   // vs 40 for unfactored butterfly
  static constexpr float kInvSqrt32 = 0.17677669529663688f;
};

// Wave s11p75 (Wave 4 Track 7): Trellis3 LCG step & byte-sum offset forwarding.
inline constexpr int32_t kTrellis3ByteSumOffset =
    ::strata::gfx1101::ext_wave4::kTrellis3ByteSumOffset;
[[nodiscard]] STRATA_EXT_HD constexpr uint32_t trellis3_lcg_next(uint32_t seed) noexcept {
  return ::strata::gfx1101::ext_wave4::trellis3_lcg_next(seed);
}

// ============================================================================
// Track 8: ROCm/composable_kernel (ck_tile) gfx11 WMMA, LDS Pitch & Stream-K
// ============================================================================
// Zero-LDS PermuteWarpGemmCToA v_perm_b32 selectors for gfx11 Wave32 WMMA.
[[nodiscard]] STRATA_EXT_HD constexpr uint32_t ck_wmma_c_to_a_byte_sel0(uint32_t lane) noexcept {
  return (lane < 16U) ? 0x05040100U : 0x01000504U;
}

[[nodiscard]] STRATA_EXT_HD constexpr uint32_t ck_wmma_c_to_a_byte_sel1(uint32_t lane) noexcept {
  return (lane < 16U) ? 0x07060302U : 0x03020706U;
}

// Bank-staggered LDS 2D epilogue padding: guarantees (row_bytes + pad) % 128 == 32.
[[nodiscard]] STRATA_EXT_HD constexpr uint32_t lds_shuffle_2d_pad_bytes(uint32_t row_bytes) noexcept {
  const int rem = (32 - static_cast<int>(row_bytes % 128U));
  return static_cast<uint32_t>((rem % 128 + 128) % 128);
}

// Stream-K 60-CU partitioner with DP-balanced bypass.
struct StreamK60CuPlan {
  uint32_t max_active_wgs = kNumCus;
  uint32_t dp_tiles = 0U;
  uint32_t sk_tiles = 0U;
  bool use_dp_only = true;
  bool use_glc_dlc_coherency = false;  // gfx11 requires glc_dlc on Stream-K partial flags/stores
};

[[nodiscard]] STRATA_EXT_HD constexpr StreamK60CuPlan plan_streamk_60cu(
    uint32_t total_tiles, uint32_t wgs_per_cu = 1U) noexcept {
  StreamK60CuPlan plan{};
  const uint32_t max_wgs = kNumCus * std::clamp(wgs_per_cu, 1U, 2U);
  plan.max_active_wgs = max_wgs;
  if (total_tiles == 0U) return plan;

  // DP-balanced bypass: when tiles cleanly fill waves on 60 CUs, skip Stream-K reduction overhead.
  const uint32_t rem = total_tiles % max_wgs;
  if (rem == 0U || total_tiles <= max_wgs) {
    plan.dp_tiles = total_tiles;
    plan.sk_tiles = 0U;
    plan.use_dp_only = true;
    plan.use_glc_dlc_coherency = false;
    return plan;
  }

  // Keep full DP waves and split the trailing 1 wave + remainder via Stream-K.
  const uint32_t full_waves = total_tiles / max_wgs;
  const uint32_t dp_waves = (full_waves > 1U) ? (full_waves - 1U) : 0U;
  plan.dp_tiles = dp_waves * max_wgs;
  plan.sk_tiles = total_tiles - plan.dp_tiles;
  plan.use_dp_only = false;
  plan.use_glc_dlc_coherency = true;
  return plan;
}

// ============================================================================
// Track 9: Dao-AILab/flash-attention & ROCm/flash-attention Formulas
// ============================================================================
struct ReverseCausalBounds {
  int n_block_min = 0;
  int n_block_max = 0;
  int n_masking_steps = 0;
};

[[nodiscard]] STRATA_EXT_HD constexpr ReverseCausalBounds compute_reverse_causal_bounds(
    int m_block, int k_block_m, int k_block_n, int sq, int sk,
    int window_left, int window_right, bool is_local) noexcept {
  ReverseCausalBounds b{};
  if (k_block_m <= 0 || k_block_n <= 0 || sk <= 0) return b;
  const int n_min_raw = is_local ? ((m_block * k_block_m + sk - sq - window_left) / k_block_n) : 0;
  b.n_block_min = (n_min_raw > 0) ? n_min_raw : 0;
  const int max_by_sk = (sk + k_block_n - 1) / k_block_n;
  const int max_by_causal = ((m_block + 1) * k_block_m + sk - sq + window_right + k_block_n - 1) / k_block_n;
  b.n_block_max = (max_by_sk < max_by_causal) ? max_by_sk : max_by_causal;
  if (b.n_block_max < b.n_block_min) b.n_block_max = b.n_block_min;
  const int total_steps = b.n_block_max - b.n_block_min;
  const int mask_span = (k_block_m + k_block_n - 1) / k_block_n + 1;
  b.n_masking_steps = (total_steps < mask_span) ? total_steps : mask_span;
  return b;
}

// FA3 L2/MALL-oversize Split-KV override + FA2 wave-efficiency heuristic.
[[nodiscard]] STRATA_EXT_HD constexpr int fa3_num_splits_gfx1101(
    int total_mblocks, int num_n_blocks, uint64_t size_one_kv_head_bytes,
    bool is_causal_or_local, int max_splits = 64) noexcept {
  if (total_mblocks <= 0 || num_n_blocks <= 4 || max_splits <= 1) return 1;
  // FA3 MALL oversize override: split when a single KV head exceeds 64 MiB MALL.
  if (!is_causal_or_local && size_one_kv_head_bytes > kMallBytes &&
      total_mblocks >= static_cast<int>(kNumCus * 2U)) {
    const uint64_t ratio = (size_one_kv_head_bytes + kMallBytes - 1ULL) / kMallBytes;
    const int s = static_cast<int>(ratio);
    return (s < max_splits) ? s : max_splits;
  }
  if (total_mblocks >= static_cast<int>((kNumCus * 4U) / 5U)) return 1;
  const int cap = (num_n_blocks < max_splits) ? num_n_blocks : max_splits;
  float max_eff = 0.0f;
  for (int s = 1; s <= cap; ++s) {
    const int c_cur = (num_n_blocks + s - 1) / s;
    const int c_prev = (s == 1) ? 0 : (num_n_blocks + s - 2) / (s - 1);
    if (s > 1 && c_cur == c_prev) continue;
    const int wgs = total_mblocks * s;
    const int waves = (wgs + static_cast<int>(kNumCus) - 1) / static_cast<int>(kNumCus);
    const float eff = static_cast<float>(wgs) / static_cast<float>(waves * static_cast<int>(kNumCus));
    if (eff > max_eff) max_eff = eff;
  }
  const float threshold = 0.85f * max_eff;
  for (int s = 1; s <= cap; ++s) {
    const int c_cur = (num_n_blocks + s - 1) / s;
    const int c_prev = (s == 1) ? 0 : (num_n_blocks + s - 2) / (s - 1);
    if (s > 1 && c_cur == c_prev) continue;
    const int wgs = total_mblocks * s;
    const int waves = (wgs + static_cast<int>(kNumCus) - 1) / static_cast<int>(kNumCus);
    const float eff = static_cast<float>(wgs) / static_cast<float>(waves * static_cast<int>(kNumCus));
    if (eff >= threshold) return s;
  }
  return 1;
}

// Denominator-only learnable attention sink fold in base-2 LSE domain (zero inner-loop cost).
struct SoftmaxLog2State {
  float row_max_log2 = -std::numeric_limits<float>::infinity();
  float row_sum = 0.0f;
  float acc_scale = 1.0f;  // caller multiplies output accumulator by acc_scale
};

[[nodiscard]] STRATA_EXT_HD inline SoftmaxLog2State fold_attention_sink_log2(
    float row_max_log2, float row_sum, float sink_logit_nat) noexcept {
  SoftmaxLog2State st{row_max_log2, row_sum, 1.0f};
#if defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
  if (!isfinite(sink_logit_nat)) return st;
  const float sink_log2 = sink_logit_nat * kLog2E;
  if (sink_log2 > row_max_log2) {
    const float corr = isfinite(row_max_log2) ? exp2f(row_max_log2 - sink_log2) : 0.0f;
    st.row_sum = row_sum * corr + 1.0f;
    st.row_max_log2 = sink_log2;
    st.acc_scale = corr;
  } else {
    st.row_sum = row_sum + exp2f(sink_log2 - row_max_log2);
  }
#else
  if (!std::isfinite(sink_logit_nat)) return st;
  const float sink_log2 = sink_logit_nat * kLog2E;
  if (sink_log2 > row_max_log2) {
    const float corr = std::isfinite(row_max_log2) ? std::exp2(row_max_log2 - sink_log2) : 0.0f;
    st.row_sum = row_sum * corr + 1.0f;
    st.row_max_log2 = sink_log2;
    st.acc_scale = corr;
  } else {
    st.row_sum = row_sum + std::exp2(sink_log2 - row_max_log2);
  }
#endif
  return st;
}

struct PreFoldedSoftcap {
  float pre_tanh_scale = 1.0f;
  float post_tanh_scale_log2 = kLog2E;
};

[[nodiscard]] STRATA_EXT_HD constexpr PreFoldedSoftcap prefold_logit_softcap(
    float softmax_scale, float softcap) noexcept {
  if (softcap <= 0.0f) return {softmax_scale, kLog2E};
  return {softmax_scale / softcap, softcap * kLog2E};
}

}  // namespace strata::gfx1101::ext_kernels
