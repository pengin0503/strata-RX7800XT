// engine/src/nemochonk/hip/nemochonk_dsa_indexer_topk2048_gfx1101.hip
//
// Dedicated RDNA3 gfx1101 (RX 7800 XT) Wave32 HIP kernels for Mistral 5 Nano
// (NemoChonk-Nano-95B-A7B-Preview) DSA Sparse-MQA + FP8 E4M3 Indexer.
//
// Architectural invariants (matching nemochonk_config.hpp & nemochonk_dsa_kv.hpp):
//   - 8 DSA layers, n_heads = 16, n_kv_heads = 1 (MQA), head_dim = 256
//   - topk = 2048 (never full-context dense attention beyond 2048 tokens)
//   - indexer_heads = 4, indexer_head_dim = 128
//   - FP8 E4M3FN KV + FP8 E4M3FN Indexer cache:
//       Per layer/token: K(256 B) + V(256 B) + IdxK(128 B) = 640 B
//       Across 8 DSA layers: 5,120 B (5 KiB/tok) -> 5 GiB at 1,048,576 tokens
//       Block-64 paged layout: 40,960 B/layer/page, 327,680 B/page (all 8 layers)
//   - Phase 10 RDNA3 (__GFX11__) inline ISA:
//       * global_load_b128 dlc for streaming cold FP8 indexer keys without
//         polluting the 64 MiB MALL
//       * Wave32 zero-LDS v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp
//         (bound_ctrl=true, zero mov_dpp)
//       * Wave32 __ballot + __builtin_amdgcn_mbcnt_lo top-K threshold compaction
//       * Single-instruction v_exp_f32 (exp2(x * log2(e))) for online softmax
//   - Strict Wave32, __launch_bounds__, 16B-aligned padded LDS (zero bank
//     conflicts), safe u64 byte offsets up to 1M context.
//   - Zero static getenv, zero raw atoi, zero hipGraph, zero nontemporal loads.

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstdint>

#include "gfx1101_rdna3_isa_primitives.cuh"

namespace strata::nemochonk::hip_gfx1101 {

// Compile-time architectural constants synchronized with nemochonk_config.hpp.
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumDsaLayers = 8U;
inline constexpr uint32_t kDsaNumHeads = 16U;
inline constexpr uint32_t kDsaNumKvHeads = 1U;
inline constexpr uint32_t kDsaHeadDim = 256U;
inline constexpr uint32_t kDsaTopK = 2048U;
inline constexpr uint32_t kDsaIndexerHeads = 4U;
inline constexpr uint32_t kDsaIndexerHeadDim = 128U;
inline constexpr uint32_t kPageSizeTokens = 64U;
inline constexpr uint32_t kPageShift = 6U;
inline constexpr uint32_t kPageMask = 63U;
inline constexpr uint32_t kMaxContextTokens = 1048576U;

// Exact u64 byte strides for block-64 paged FP8 KV + FP8 Indexer cache.
inline constexpr uint64_t kBytesPerKVec = static_cast<uint64_t>(kDsaHeadDim);        // 256 B
inline constexpr uint64_t kBytesPerVVec = static_cast<uint64_t>(kDsaHeadDim);        // 256 B
inline constexpr uint64_t kBytesPerIdxKVec = static_cast<uint64_t>(kDsaIndexerHeadDim); // 128 B
inline constexpr uint64_t kKPlaneBytesPerPage =
    static_cast<uint64_t>(kPageSizeTokens) * kBytesPerKVec;                          // 16,384 B
inline constexpr uint64_t kVPlaneBytesPerPage =
    static_cast<uint64_t>(kPageSizeTokens) * kBytesPerVVec;                          // 16,384 B
inline constexpr uint64_t kIdxKPlaneBytesPerPage =
    static_cast<uint64_t>(kPageSizeTokens) * kBytesPerIdxKVec;                       // 8,192 B
inline constexpr uint64_t kVPlaneOffsetInLayerPage = kKPlaneBytesPerPage;            // 16,384 B
inline constexpr uint64_t kIdxKPlaneOffsetInLayerPage =
    kKPlaneBytesPerPage + kVPlaneBytesPerPage;                                       // 32,768 B
inline constexpr uint64_t kBytesPerLayerPage =
    kKPlaneBytesPerPage + kVPlaneBytesPerPage + kIdxKPlaneBytesPerPage;              // 40,960 B
inline constexpr uint64_t kBytesPerPageAllLayers =
    static_cast<uint64_t>(kNumDsaLayers) * kBytesPerLayerPage;                       // 327,680 B

// ---------------------------------------------------------------------------
// Safe u64 Paged KV Byte Offset Arithmetic (valid up to 1M+ tokens / >5 GiB)
// ---------------------------------------------------------------------------

__host__ __device__ __forceinline__ uint64_t dsa_layer_page_base_bytes(
    uint32_t phys_page_id,
    uint32_t dsa_layer) {
  return static_cast<uint64_t>(phys_page_id) * kBytesPerPageAllLayers +
         static_cast<uint64_t>(dsa_layer) * kBytesPerLayerPage;
}

__host__ __device__ __forceinline__ uint64_t dsa_k_offset_bytes(
    uint32_t phys_page_id,
    uint32_t dsa_layer,
    uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) +
         static_cast<uint64_t>(slot_in_page) * kBytesPerKVec;
}

__host__ __device__ __forceinline__ uint64_t dsa_v_offset_bytes(
    uint32_t phys_page_id,
    uint32_t dsa_layer,
    uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) +
         kVPlaneOffsetInLayerPage +
         static_cast<uint64_t>(slot_in_page) * kBytesPerVVec;
}

__host__ __device__ __forceinline__ uint64_t dsa_idx_k_offset_bytes(
    uint32_t phys_page_id,
    uint32_t dsa_layer,
    uint32_t slot_in_page) {
  return dsa_layer_page_base_bytes(phys_page_id, dsa_layer) +
         kIdxKPlaneOffsetInLayerPage +
         static_cast<uint64_t>(slot_in_page) * kBytesPerIdxKVec;
}

// ---------------------------------------------------------------------------
// Phase 10 RDNA3 (gfx1101) Inline ISA Helpers
// ---------------------------------------------------------------------------

// MALL-bypassing 128-bit load (dlc=1, glc=0, slc=0) for streaming cold FP8
// indexer keys without polluting the 64 MiB Infinity Cache / MALL.
__device__ __forceinline__ uint4 dsa_rdna3_global_load_b128_dlc(const void* addr) noexcept {
  uint4 val;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  asm volatile("global_load_b128 %0, %1, off dlc"
               : "=v"(val)
               : "v"(addr)
               : "memory");
#else
  val = *reinterpret_cast<const uint4*>(addr);
#endif
  return val;
}

__device__ __forceinline__ void dsa_rdna3_waitcnt_vmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<0>();
}
__device__ __forceinline__ void dsa_rdna3_waitcnt_vmcnt1() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<1>();
}
__device__ __forceinline__ void dsa_rdna3_waitcnt_lgkmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_lgkmcnt<0>();
}

// Single-instruction RDNA3 v_exp_f32: exp(x) = exp2(x * log2(e)).
__device__ __forceinline__ float dsa_rdna3_exp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  constexpr float kLog2E = 1.4426950408889634f;
  const float scaled = x * kLog2E;
  float out;
  asm("v_exp_f32 %0, %1" : "=v"(out) : "v"(scaled));
  return out;
#else
  return expf(x);
#endif
}

// ---------------------------------------------------------------------------
// OCP FP8 E4M3FN (bias=7, max=448.0, NaN=0x7F/0xFF) Device Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t bits) {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80U) << 24;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 3) & 0x0FU;
  const uint32_t mant = static_cast<uint32_t>(bits) & 0x07U;

  if (exp == 0U) {
    if (mant == 0U) {
      return __uint_as_float(sign);
    }
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return __uint_as_float(sign | __float_as_uint(mag));
  }
  if (exp == 15U && mant == 7U) {
    return 0.0f;
  }
  const uint32_t f32_bits = sign | ((exp + 120U) << 23) | (mant << 20);
  return __uint_as_float(f32_bits);
}

// ---------------------------------------------------------------------------
// Strict Wave32 Butterfly Reductions & Ballot/Mbcnt Compaction
// ---------------------------------------------------------------------------

// Wave32 sum: permlanex16 (old=0) + update_dpp (old=0) on gfx11.
__device__ __forceinline__ float wave32_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  v += __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, false));
  return v;
#else
  v += __shfl_xor(v, 16, static_cast<int>(kWaveSize));
  v += __shfl_xor(v, 8, static_cast<int>(kWaveSize));
  v += __shfl_xor(v, 4, static_cast<int>(kWaveSize));
  v += __shfl_xor(v, 2, static_cast<int>(kWaveSize));
  v += __shfl_xor(v, 1, static_cast<int>(kWaveSize));
  return v;
#endif
}

// Wave32 max: permlanex16 + update_dpp preserving old=-FLT_MAX on inactive lanes.
__device__ __forceinline__ float wave32_max(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  const int neg_max = __float_as_int(-FLT_MAX);
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(
      neg_max, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(neg_max, __float_as_int(v), 0x168, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(neg_max, __float_as_int(v), 0x164, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(neg_max, __float_as_int(v), 0x162, 0xF, 0xF, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(neg_max, __float_as_int(v), 0x161, 0xF, 0xF, false)));
  return v;
#else
  v = fmaxf(v, __shfl_xor(v, 16, static_cast<int>(kWaveSize)));
  v = fmaxf(v, __shfl_xor(v, 8, static_cast<int>(kWaveSize)));
  v = fmaxf(v, __shfl_xor(v, 4, static_cast<int>(kWaveSize)));
  v = fmaxf(v, __shfl_xor(v, 2, static_cast<int>(kWaveSize)));
  v = fmaxf(v, __shfl_xor(v, 1, static_cast<int>(kWaveSize)));
  return v;
#endif
}

// Wave32 top-K threshold compaction rank via __ballot + __builtin_amdgcn_mbcnt_lo.
// Returns this lane's exclusive compaction offset within the wave [0..wave_count-1],
// and writes the total number of matching lanes in the wave to `wave_count`.
__device__ __forceinline__ uint32_t wave32_ballot_compact_rank(
    bool pred,
    uint32_t& wave_count) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  const uint32_t mask = static_cast<uint32_t>(__ballot(pred));
  wave_count = __popc(mask);
  return __builtin_amdgcn_mbcnt_lo(mask, 0u);
#else
  const uint32_t mask = static_cast<uint32_t>(__ballot(pred) & 0xFFFFFFFFULL);
  wave_count = __popc(mask);
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t lower_mask = (lane == 0U) ? 0U : ((1U << lane) - 1U);
  return __popc(mask & lower_mask);
#endif
}

// ---------------------------------------------------------------------------
// Stage 1: FP8 E4M3 Indexer Key Scoring over Paged Block-64 KV Cache
// ---------------------------------------------------------------------------
// Grid:  (num_pages, 1, 1) where num_pages = ceil(seq_len / 64)
// Block: (256, 1, 1) = 8 Wave32 waves, each wave scores 8 tokens in the page.
//
// LDS layout:
//   s_q_idx[4][4][33]: 16B-aligned, 33-float inner stride so lane `l` (0..31)
//   reading s_q_idx[h][c][l] hits 32 distinct LDS banks (zero bank conflicts).
//   s_idx_k_stage[8][32]: 16B-aligned uint4 staging buffer (4,096 B) for
//   coalesced 512-byte (4-token) global_load_b128 dlc bursts on gfx1101.
//   Total LDS = 2,128 + 4,096 = 6,224 B (well within 32 KiB sweetspot).
__global__ void __launch_bounds__(256, 2)
nemochonk_dsa_indexer_score_paged_gfx1101(
    const float* __restrict__ q_idx,            // [4, 128] FP32 indexer queries
    const float* __restrict__ idx_head_weights, // [4] FP32 per-head gating weights
    const uint8_t* __restrict__ kv_pool,        // Paged FP8 KV + Indexer pool (u64 offsets)
    const uint32_t* __restrict__ block_table,   // [num_pages] logical -> physical page ID
    float* __restrict__ scores_out,             // [seq_len] FP32 indexer scores
    uint32_t seq_len,
    uint32_t dsa_layer,
    float idx_k_scale,
    uint32_t use_relu) {
  constexpr uint32_t kWavesPerBlock = 8U;
  constexpr uint32_t kTokensPerWave = kPageSizeTokens / kWavesPerBlock; // 8

  __shared__ __align__(16) float s_q_idx[kDsaIndexerHeads][4][33];
  __shared__ __align__(16) float s_w[kDsaIndexerHeads];
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  __shared__ __align__(16) uint4 s_idx_k_stage[kWavesPerBlock][kWaveSize];
#endif

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_id = tid >> 5;
  const uint32_t lane = tid & 31U;

  // Cooperatively load q_idx[4][128] into conflict-free transposed LDS [h][c][lane].
  // 512 floats / 256 threads = 2 floats per thread.
  for (uint32_t idx = tid; idx < kDsaIndexerHeads * kDsaIndexerHeadDim; idx += 256U) {
    const uint32_t h = idx >> 7;          // 0..3
    const uint32_t d = idx & 127U;        // 0..127
    const uint32_t lane_idx = d >> 2;     // 0..31
    const uint32_t comp = d & 3U;         // 0..3
    s_q_idx[h][comp][lane_idx] = q_idx[idx];
  }
  if (tid < kDsaIndexerHeads) {
    s_w[tid] = (idx_head_weights != nullptr) ? idx_head_weights[tid] : 1.0f;
  }
  __syncthreads();

  const uint32_t logical_page = blockIdx.x;
  const uint64_t page_token_base = static_cast<uint64_t>(logical_page) << kPageShift;
  if (page_token_base >= static_cast<uint64_t>(seq_len)) {
    return;
  }
  const uint32_t phys_page = block_table[logical_page];
  const float w0 = s_w[0];
  const float w1 = s_w[1];
  const float w2 = s_w[2];
  const float w3 = s_w[3];

  // Preload this lane's 4 query components for all 4 indexer heads into VGPRs (16 VGPRs).
  // Zero LDS bank conflicts: lane `l` accesses bank `(base + l) % 32`.
  const float q0_0 = s_q_idx[0][0][lane];
  const float q0_1 = s_q_idx[0][1][lane];
  const float q0_2 = s_q_idx[0][2][lane];
  const float q0_3 = s_q_idx[0][3][lane];

  const float q1_0 = s_q_idx[1][0][lane];
  const float q1_1 = s_q_idx[1][1][lane];
  const float q1_2 = s_q_idx[1][2][lane];
  const float q1_3 = s_q_idx[1][3][lane];

  const float q2_0 = s_q_idx[2][0][lane];
  const float q2_1 = s_q_idx[2][1][lane];
  const float q2_2 = s_q_idx[2][2][lane];
  const float q2_3 = s_q_idx[2][3][lane];

  const float q3_0 = s_q_idx[3][0][lane];
  const float q3_1 = s_q_idx[3][1][lane];
  const float q3_2 = s_q_idx[3][2][lane];
  const float q3_3 = s_q_idx[3][3][lane];

  const uint32_t slot_begin = wave_id * kTokensPerWave;

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  // RDNA3 gfx1101 path: stream 8 consecutive cold FP8 indexer keys (1,024 B/wave)
  // in 2 double-buffered 512-byte global_load_b128 dlc bursts (16B/lane x 32 lanes),
  // avoiding 64 MiB MALL pollution and overlapping group 1 load with group 0 scoring.
  const bool pool_aligned16 = (reinterpret_cast<uintptr_t>(kv_pool) & 15U) == 0U;
  if (pool_aligned16) {
    constexpr uint32_t kTokensPerBurst = 4U;
    const uint32_t burst_tok_lane = lane >> 3; // 0..3 within 4-token burst
    const uint32_t burst_off_bytes = lane << 4; // lane * 16 bytes

    // Burst 0: slots [slot_begin .. slot_begin + 3]
    uint4 burst0 = make_uint4(0U, 0U, 0U, 0U);
    if (page_token_base + static_cast<uint64_t>(slot_begin + burst_tok_lane) <
        static_cast<uint64_t>(seq_len)) {
      const uint64_t off0 = dsa_idx_k_offset_bytes(phys_page, dsa_layer, slot_begin);
      burst0 = dsa_rdna3_global_load_b128_dlc(kv_pool + off0 + burst_off_bytes);
    }

    // Prefetch Burst 1: slots [slot_begin + 4 .. slot_begin + 7] while Burst 0 finishes.
    uint4 burst1 = make_uint4(0U, 0U, 0U, 0U);
    const uint32_t slot_g1 = slot_begin + kTokensPerBurst;
    const bool has_g1 = (page_token_base + static_cast<uint64_t>(slot_g1) <
                         static_cast<uint64_t>(seq_len));
    bool issued_b1 = false;
    if (has_g1 &&
        page_token_base + static_cast<uint64_t>(slot_g1 + burst_tok_lane) <
            static_cast<uint64_t>(seq_len)) {
      const uint64_t off1 = dsa_idx_k_offset_bytes(phys_page, dsa_layer, slot_g1);
      burst1 = dsa_rdna3_global_load_b128_dlc(kv_pool + off1 + burst_off_bytes);
      issued_b1 = true;
    }
    if (__ballot(issued_b1) != 0ULL) {
      dsa_rdna3_waitcnt_vmcnt1();
    } else {
      dsa_rdna3_waitcnt_vmcnt0();
    }

    // Score Burst 0 from per-wave conflict-free LDS staging.
    s_idx_k_stage[wave_id][lane] = burst0;
    dsa_rdna3_waitcnt_lgkmcnt0();
    const uint32_t* stage_u32 = reinterpret_cast<const uint32_t*>(s_idx_k_stage[wave_id]);

#pragma unroll
    for (uint32_t t = 0U; t < kTokensPerBurst; ++t) {
      const uint64_t token_pos = page_token_base + static_cast<uint64_t>(slot_begin + t);
      if (token_pos >= static_cast<uint64_t>(seq_len)) {
        break;
      }
      const uint32_t packed = stage_u32[t * kWaveSize + lane];
      const float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFU)) * idx_k_scale;
      const float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFU)) * idx_k_scale;
      const float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFU)) * idx_k_scale;
      const float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFU)) * idx_k_scale;

      float d0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
      float d1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
      float d2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
      float d3 = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3;

      d0 = wave32_sum(d0);
      d1 = wave32_sum(d1);
      d2 = wave32_sum(d2);
      d3 = wave32_sum(d3);

      if (lane == 0U) {
        if (use_relu != 0U) {
          d0 = fmaxf(0.0f, d0);
          d1 = fmaxf(0.0f, d1);
          d2 = fmaxf(0.0f, d2);
          d3 = fmaxf(0.0f, d3);
        }
        scores_out[token_pos] = w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3;
      }
    }

    // Score Burst 1 if any tokens in slots [slot_begin + 4 .. slot_begin + 7] are in bounds.
    if (has_g1) {
      dsa_rdna3_waitcnt_vmcnt0();
      s_idx_k_stage[wave_id][lane] = burst1;
      dsa_rdna3_waitcnt_lgkmcnt0();

#pragma unroll
      for (uint32_t t = 0U; t < kTokensPerBurst; ++t) {
        const uint64_t token_pos = page_token_base + static_cast<uint64_t>(slot_g1 + t);
        if (token_pos >= static_cast<uint64_t>(seq_len)) {
          break;
        }
        const uint32_t packed = stage_u32[t * kWaveSize + lane];
        const float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFU)) * idx_k_scale;
        const float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFU)) * idx_k_scale;
        const float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFU)) * idx_k_scale;
        const float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFU)) * idx_k_scale;

        float d0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
        float d1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
        float d2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
        float d3 = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3;

        d0 = wave32_sum(d0);
        d1 = wave32_sum(d1);
        d2 = wave32_sum(d2);
        d3 = wave32_sum(d3);

        if (lane == 0U) {
          if (use_relu != 0U) {
            d0 = fmaxf(0.0f, d0);
            d1 = fmaxf(0.0f, d1);
            d2 = fmaxf(0.0f, d2);
            d3 = fmaxf(0.0f, d3);
          }
          scores_out[token_pos] = w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3;
        }
      }
    }
    return;
  }
#endif

  for (uint32_t t = 0U; t < kTokensPerWave; ++t) {
    const uint32_t slot = slot_begin + t;
    const uint64_t token_pos = page_token_base + static_cast<uint64_t>(slot);
    if (token_pos >= static_cast<uint64_t>(seq_len)) {
      break;
    }

    // Coalesced 128-byte Wave32 load: 32 lanes x 4 bytes (uint32_t) = 128 FP8 bytes.
    const uint64_t byte_off = dsa_idx_k_offset_bytes(phys_page, dsa_layer, slot);
    const uint32_t* k_u32_ptr = reinterpret_cast<const uint32_t*>(kv_pool + byte_off);
    const uint32_t packed = k_u32_ptr[lane];

    const float k0 = fp8_e4m3_to_f32(static_cast<uint8_t>(packed & 0xFFU)) * idx_k_scale;
    const float k1 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 8) & 0xFFU)) * idx_k_scale;
    const float k2 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 16) & 0xFFU)) * idx_k_scale;
    const float k3 = fp8_e4m3_to_f32(static_cast<uint8_t>((packed >> 24) & 0xFFU)) * idx_k_scale;

    float d0 = q0_0 * k0 + q0_1 * k1 + q0_2 * k2 + q0_3 * k3;
    float d1 = q1_0 * k0 + q1_1 * k1 + q1_2 * k2 + q1_3 * k3;
    float d2 = q2_0 * k0 + q2_1 * k1 + q2_2 * k2 + q2_3 * k3;
    float d3 = q3_0 * k0 + q3_1 * k1 + q3_2 * k2 + q3_3 * k3;

    d0 = wave32_sum(d0);
    d1 = wave32_sum(d1);
    d2 = wave32_sum(d2);
    d3 = wave32_sum(d3);

    if (lane == 0U) {
      if (use_relu != 0U) {
        d0 = fmaxf(0.0f, d0);
        d1 = fmaxf(0.0f, d1);
        d2 = fmaxf(0.0f, d2);
        d3 = fmaxf(0.0f, d3);
      }
      scores_out[token_pos] = w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3;
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 1b: Wave32 __ballot + __builtin_amdgcn_mbcnt_lo Top-K Threshold Compaction
// ---------------------------------------------------------------------------
// Compacts token positions whose indexer score meets `threshold` into
// `selected_pos_out[0..max_selected-1]` (hard-capped at kDsaTopK = 2048).
// Uses 1 atomicAdd per Wave32 (via wave32_ballot_compact_rank) instead of
// per-lane atomics, eliminating contention at 1M context.
// Grid:  (ceil(seq_len / 256), 1, 1)
// Block: (256, 1, 1) = 8 Wave32 waves
__global__ void __launch_bounds__(256, 2)
nemochonk_dsa_indexer_topk_compact_gfx1101(
    const float* __restrict__ scores,           // [seq_len] FP32 indexer scores
    uint32_t* __restrict__ selected_pos_out,    // [max_selected] compacted positions
    uint32_t* __restrict__ selected_count_io,   // [1] atomic counter (zero-initialized)
    uint32_t seq_len,
    uint32_t max_selected,
    float threshold) {
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  const uint32_t capped_max = (max_selected < kDsaTopK) ? max_selected : kDsaTopK;
  const uint32_t pos = blockIdx.x * blockDim.x + tid;

  const bool in_bounds = (pos < seq_len);
  const float score = in_bounds ? scores[pos] : -FLT_MAX;
  const bool keep = in_bounds && (score >= threshold);

  // Quick wave-level max check: skip compaction entirely if no lane meets threshold.
  const float wmax = wave32_max(score);
  if (wmax < threshold) {
    return;
  }

  uint32_t wave_count = 0U;
  const uint32_t lane_rank = wave32_ballot_compact_rank(keep, wave_count);
  if (wave_count == 0U) {
    return;
  }

  uint32_t wave_base = capped_max;
  if (lane == 0U) {
    uint32_t cur = atomicAdd(selected_count_io, 0U);
    while (cur < capped_max) {
      const uint32_t space = capped_max - cur;
      const uint32_t take = (wave_count < space) ? wave_count : space;
      const uint32_t prev = atomicCAS(selected_count_io, cur, cur + take);
      if (prev == cur) {
        wave_base = cur;
        break;
      }
      cur = prev;
    }
  }
  wave_base = __shfl(static_cast<int>(wave_base), 0, static_cast<int>(kWaveSize));

  if (keep) {
    const uint32_t out_idx = wave_base + lane_rank;
    if (out_idx < capped_max) {
      selected_pos_out[out_idx] = pos;
    }
  }
}

// ---------------------------------------------------------------------------
// Stage 2: Sparse Gather MQA Decode Over ONLY Selected <= 2048 Positions
// ---------------------------------------------------------------------------
// Enforces hard Top-K <= 2048 sparse bound (never full-context dense attention).
// Grid:  (kDsaNumHeads = 16, 1, 1) -> 1 block per query head, shared MQA KV (n_kv_heads = 1)
// Block: (256, 1, 1) = 8 Wave32 waves, strided across selected positions [0, effective_k).
//
// Each lane `l` (0..31) owns 8 consecutive dimensions [l*8 .. l*8 + 7] of head_dim=256:
//   - Single coalesced 64-bit (uint2) load per lane = 256 FP8 bytes/wave per K or V vector.
//   - Numerically stable online softmax per wave (v_exp_f32 on gfx11), followed by
//     exact wave-merge in LDS.
//   - LDS s_acc[8][8][33] (8,448 B, 16B-aligned, 33-float stride -> zero bank conflicts).
__global__ void __launch_bounds__(256, 2)
nemochonk_dsa_sparse_mqa_decode_gfx1101(
    const float* __restrict__ q_heads,             // [16, 256] FP32 query heads
    const uint8_t* __restrict__ kv_pool,           // Paged FP8 KV + Indexer pool (u64 offsets)
    const uint32_t* __restrict__ block_table,      // [num_pages] logical -> physical page ID
    const uint32_t* __restrict__ selected_pos,     // [num_selected] selected token positions
    float* __restrict__ out_heads,                 // [16, 256] FP32 attention output
    uint32_t seq_len,
    uint32_t num_selected,
    uint32_t dsa_layer,
    float sm_scale,
    float k_scale,
    float v_scale) {
  constexpr uint32_t kWavesPerBlock = 8U;
  constexpr uint32_t kElemsPerLane = kDsaHeadDim / kWaveSize; // 8

  __shared__ __align__(16) float s_m[kWavesPerBlock];
  __shared__ __align__(16) float s_l[kWavesPerBlock];
  __shared__ __align__(16) float s_acc[kWavesPerBlock][kElemsPerLane][33];

  const uint32_t head = blockIdx.x;
  if (head >= kDsaNumHeads) {
    return;
  }

  const uint32_t tid = threadIdx.x;
  const uint32_t wave_id = tid >> 5;
  const uint32_t lane = tid & 31U;

  // Hard cap: NEVER attend to more than kDsaTopK (2048) positions.
  uint32_t effective_k = (num_selected < kDsaTopK) ? num_selected : kDsaTopK;
  if (effective_k > seq_len) {
    effective_k = seq_len;
  }

  const float* q_ptr = q_heads + static_cast<uint64_t>(head) * kDsaHeadDim +
                       static_cast<uint64_t>(lane) * kElemsPerLane;
  float q_reg[kElemsPerLane];
#pragma unroll
  for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
    q_reg[j] = q_ptr[j];
  }

  float acc[kElemsPerLane];
#pragma unroll
  for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
    acc[j] = 0.0f;
  }

  float m_running = -FLT_MAX;
  float l_running = 0.0f;

  for (uint32_t idx = wave_id; idx < effective_k; idx += kWavesPerBlock) {
    const uint32_t token_pos = selected_pos[idx];
    if (token_pos >= seq_len) {
      continue;
    }
    const uint32_t logical_page = token_pos >> kPageShift;
    const uint32_t slot = token_pos & kPageMask;
    const uint32_t phys_page = block_table[logical_page];

    // Coalesced 256-byte Wave32 load of K (32 lanes x 8 FP8 bytes = uint2 per lane).
    const uint64_t k_off = dsa_k_offset_bytes(phys_page, dsa_layer, slot);
    const uint2 k_pk = reinterpret_cast<const uint2*>(kv_pool + k_off)[lane];

    float dot_local = 0.0f;
    dot_local += q_reg[0] * (fp8_e4m3_to_f32(static_cast<uint8_t>(k_pk.x & 0xFFU)) * k_scale);
    dot_local += q_reg[1] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.x >> 8) & 0xFFU)) * k_scale);
    dot_local += q_reg[2] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.x >> 16) & 0xFFU)) * k_scale);
    dot_local += q_reg[3] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.x >> 24) & 0xFFU)) * k_scale);
    dot_local += q_reg[4] * (fp8_e4m3_to_f32(static_cast<uint8_t>(k_pk.y & 0xFFU)) * k_scale);
    dot_local += q_reg[5] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.y >> 8) & 0xFFU)) * k_scale);
    dot_local += q_reg[6] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.y >> 16) & 0xFFU)) * k_scale);
    dot_local += q_reg[7] * (fp8_e4m3_to_f32(static_cast<uint8_t>((k_pk.y >> 24) & 0xFFU)) * k_scale);

    const float score = wave32_sum(dot_local) * sm_scale;
    const float m_new = fmaxf(m_running, score);
    const float alpha = (l_running > 0.0f) ? dsa_rdna3_exp_f32(m_running - m_new) : 0.0f;
    const float beta = dsa_rdna3_exp_f32(score - m_new);

    // Coalesced 256-byte Wave32 load of V (32 lanes x 8 FP8 bytes = uint2 per lane).
    const uint64_t v_off = dsa_v_offset_bytes(phys_page, dsa_layer, slot);
    const uint2 v_pk = reinterpret_cast<const uint2*>(kv_pool + v_off)[lane];

    acc[0] = acc[0] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>(v_pk.x & 0xFFU)) * v_scale);
    acc[1] = acc[1] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.x >> 8) & 0xFFU)) * v_scale);
    acc[2] = acc[2] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.x >> 16) & 0xFFU)) * v_scale);
    acc[3] = acc[3] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.x >> 24) & 0xFFU)) * v_scale);
    acc[4] = acc[4] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>(v_pk.y & 0xFFU)) * v_scale);
    acc[5] = acc[5] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.y >> 8) & 0xFFU)) * v_scale);
    acc[6] = acc[6] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.y >> 16) & 0xFFU)) * v_scale);
    acc[7] = acc[7] * alpha + beta * (fp8_e4m3_to_f32(static_cast<uint8_t>((v_pk.y >> 24) & 0xFFU)) * v_scale);

    l_running = l_running * alpha + beta;
    m_running = m_new;
  }

  // Publish per-wave partial softmax state to conflict-free padded LDS.
  if (lane == 0U) {
    s_m[wave_id] = m_running;
    s_l[wave_id] = l_running;
  }
#pragma unroll
  for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
    s_acc[wave_id][j][lane] = acc[j];
  }
  __syncthreads();

  // Wave 0 merges all 8 waves with exact online-softmax rescaling.
  if (wave_id == 0U) {
    float m_global = -FLT_MAX;
#pragma unroll
    for (uint32_t w = 0U; w < kWavesPerBlock; ++w) {
      if (s_l[w] > 0.0f) {
        m_global = fmaxf(m_global, s_m[w]);
      }
    }

    float l_global = 0.0f;
    float merged[kElemsPerLane];
#pragma unroll
    for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
      merged[j] = 0.0f;
    }

#pragma unroll
    for (uint32_t w = 0U; w < kWavesPerBlock; ++w) {
      const float lw = s_l[w];
      if (lw > 0.0f) {
        const float scale_w = dsa_rdna3_exp_f32(s_m[w] - m_global);
        l_global += lw * scale_w;
#pragma unroll
        for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
          merged[j] += s_acc[w][j][lane] * scale_w;
        }
      }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    float* out_ptr = out_heads + static_cast<uint64_t>(head) * kDsaHeadDim +
                     static_cast<uint64_t>(lane) * kElemsPerLane;
#pragma unroll
    for (uint32_t j = 0U; j < kElemsPerLane; ++j) {
      out_ptr[j] = merged[j] * inv_l;
    }
  }
}

// ---------------------------------------------------------------------------
// Host Launch Wrappers
// ---------------------------------------------------------------------------

inline hipError_t launch_dsa_indexer_score_paged_gfx1101(
    const float* q_idx,
    const float* idx_head_weights,
    const uint8_t* kv_pool,
    const uint32_t* block_table,
    float* scores_out,
    uint32_t seq_len,
    uint32_t dsa_layer,
    float idx_k_scale,
    bool use_relu,
    hipStream_t stream) {
  if (seq_len == 0U || seq_len > kMaxContextTokens || dsa_layer >= kNumDsaLayers) {
    return hipErrorInvalidValue;
  }
  const uint32_t num_pages = (seq_len + kPageSizeTokens - 1U) / kPageSizeTokens;
  hipLaunchKernelGGL(
      nemochonk_dsa_indexer_score_paged_gfx1101,
      dim3(num_pages, 1U, 1U),
      dim3(256U, 1U, 1U),
      0U,
      stream,
      q_idx,
      idx_head_weights,
      kv_pool,
      block_table,
      scores_out,
      seq_len,
      dsa_layer,
      idx_k_scale,
      use_relu ? 1U : 0U);
  return hipGetLastError();
}

inline hipError_t launch_dsa_indexer_topk_compact_gfx1101(
    const float* scores,
    uint32_t* selected_pos_out,
    uint32_t* selected_count_io,
    uint32_t seq_len,
    uint32_t max_selected,
    float threshold,
    hipStream_t stream) {
  if (seq_len == 0U || seq_len > kMaxContextTokens || max_selected == 0U ||
      scores == nullptr || selected_pos_out == nullptr || selected_count_io == nullptr) {
    return hipErrorInvalidValue;
  }
  const uint32_t clamped_max = (max_selected < kDsaTopK) ? max_selected : kDsaTopK;
  const uint32_t num_blocks = (seq_len + 255U) / 256U;
  hipLaunchKernelGGL(
      nemochonk_dsa_indexer_topk_compact_gfx1101,
      dim3(num_blocks, 1U, 1U),
      dim3(256U, 1U, 1U),
      0U,
      stream,
      scores,
      selected_pos_out,
      selected_count_io,
      seq_len,
      clamped_max,
      threshold);
  return hipGetLastError();
}

inline hipError_t launch_dsa_sparse_mqa_decode_gfx1101(
    const float* q_heads,
    const uint8_t* kv_pool,
    const uint32_t* block_table,
    const uint32_t* selected_pos,
    float* out_heads,
    uint32_t seq_len,
    uint32_t num_selected,
    uint32_t dsa_layer,
    float sm_scale,
    float k_scale,
    float v_scale,
    hipStream_t stream) {
  if (seq_len == 0U || seq_len > kMaxContextTokens || dsa_layer >= kNumDsaLayers ||
      num_selected == 0U) {
    return hipErrorInvalidValue;
  }
  const uint32_t clamped_k = (num_selected < kDsaTopK) ? num_selected : kDsaTopK;
  hipLaunchKernelGGL(
      nemochonk_dsa_sparse_mqa_decode_gfx1101,
      dim3(kDsaNumHeads, 1U, 1U),
      dim3(256U, 1U, 1U),
      0U,
      stream,
      q_heads,
      kv_pool,
      block_table,
      selected_pos,
      out_heads,
      seq_len,
      clamped_k,
      dsa_layer,
      sm_scale,
      k_scale,
      v_scale);
  return hipGetLastError();
}

} // namespace strata::nemochonk::hip_gfx1101
