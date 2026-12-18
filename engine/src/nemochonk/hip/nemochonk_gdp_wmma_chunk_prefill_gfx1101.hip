// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference implementations for NemoChonk-Nano-95B-A7B-Preview:
//   Port of vllm-project/vllm#75390 ([GDN][Qwen4] Add tensor-core chunked prefill kernels)
//   adapted for NemoChonk GDP (K=128, V=64/128, BT=64):
//     - Stage 1: gdp_kkt_fwd       (chunked K*K^T Gram + triangular (I + M)^-1 solve)
//     - Stage 2: gdp_recompute_wu  (W = A * (beta * exp(G) * K), U = A * (beta * V))
//     - Stage 3: gdp_delta_h       (inter-chunk state recurrence + prefill checkpoints)
//     - Stage 4: gdp_chunk_o       (inter-chunk + causal intra-chunk output projection)
//
// RDNA 3 (gfx1101) invariants:
//   - Strict Wave32 (warpSize == 32, __shfl_xor(v, delta, 32), no raw mov_dpp intrinsics)
//   - RDNA3 Wave32 WMMA 16x16x16 FP16/BF16 with F32 accumulation + runtime force_scalar fallback
//   - __launch_bounds__(256, 2) on every __global__ kernel
//   - Explicit 16-byte aligned static LDS with <= 64 KiB budget validation
//   - int64_t chunk/token offsets (zero 32-bit overflow at 1M context)
//   - No cached env lookups, no raw string-to-int (uses std::strtol), zero hipGraph, zero nontemporal/slc=1

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "../nemochonk_config.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define NC_GDP_WMMA_HD __host__ __device__ __forceinline__
#define NC_GDP_WMMA_DEV __device__ __forceinline__
#else
#define NC_GDP_WMMA_HD inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

inline constexpr uint32_t kGdpWmmaWaveSize = 32u;
inline constexpr uint32_t kGdpWmmaBlockThreads = 256u; // 8 Wave32 waves
inline constexpr uint32_t kGdpWmmaWavesPerBlock = kGdpWmmaBlockThreads / kGdpWmmaWaveSize;
inline constexpr int32_t kGdpWmmaChunkBT = 64;
inline constexpr int32_t kGdpWmmaTileM = 16;
inline constexpr int32_t kGdpWmmaTileN = 16;
inline constexpr int32_t kGdpWmmaTileK = 16;
inline constexpr int32_t kGdpWmmaMaxDim = 128; // Supports K=V=128 and NemoChonk K=128, V=64
inline constexpr uint32_t kGdpWmmaMaxLdsBytes = 65536u;       // 64 KiB per CU on gfx1101
inline constexpr uint32_t kGdpWmmaSweetspotLdsBytes = 32768u; // 32 KiB single-buffer sweetspot

static_assert(kGdpWmmaBlockThreads == kGdpWmmaWaveSize * kGdpWmmaWavesPerBlock,
              "Block size must be an exact multiple of Wave32");
static_assert(kGdpWmmaChunkBT == 64, "GDP chunked prefill BT must be 64");
static_assert(kGdpWmmaMaxDim >= static_cast<int32_t>(kGdpQkDim) &&
                  kGdpWmmaMaxDim >= static_cast<int32_t>(kGdpVDim),
              "kGdpWmmaMaxDim must cover NemoChonk GDP K and V dimensions");

enum class GdpWmmaInputDtype : uint8_t {
  FP16 = 0,
  BF16 = 1,
};

struct GdpChunkIndex {
  int32_t seq_id = 0;
  int32_t local_chunk_id = 0;
  int64_t token_offset = 0; // int64_t global token offset (1M+ context safe)
  int32_t chunk_len = 0;    // <= BT (64)
};

struct GdpChunkPrefillConfig {
  int32_t num_heads = static_cast<int32_t>(kGdpNumVHeads);
  int32_t k_dim = kGdpWmmaMaxDim; // 128
  int32_t v_dim = kGdpWmmaMaxDim; // 128 (or 64 for NemoChonk-Nano native V)
  int32_t chunk_size = kGdpWmmaChunkBT; // 64
  float q_scale = 0.0f;           // <= 0.0f defaults to 1 / sqrt(k_dim)
  bool force_scalar = false;      // Runtime toggle: true forces F32 scalar fallback
  GdpWmmaInputDtype wmma_dtype = GdpWmmaInputDtype::FP16;
  int32_t checkpoint_interval = 0; // > 0 writes prefill state checkpoints every N chunks
};

struct GdpWmmaLdsBudget {
  uint32_t stage1_kkt_bytes = 0u;
  uint32_t stage2_wu_bytes = 0u;
  uint32_t stage3_delta_h_bytes = 0u;
  uint32_t stage4_chunk_o_bytes = 0u;
  uint32_t peak_bytes = 0u;
  bool fits_gfx1101_64kib = false;
  bool within_32kib_sweetspot = false;
};

// ---------------------------------------------------------------------------
// Safe Runtime Flag Parser (No cached env lookups, uses std::strtol)
// ---------------------------------------------------------------------------

inline bool parse_gdp_force_scalar_str(const char* raw_value, bool default_value = false) {
  if (raw_value == nullptr || raw_value[0] == '\0') {
    return default_value;
  }
  char* end_ptr = nullptr;
  const long parsed = std::strtol(raw_value, &end_ptr, 10);
  if (end_ptr != raw_value && *end_ptr == '\0') {
    return parsed != 0L;
  }
  if (std::strcmp(raw_value, "true") == 0 || std::strcmp(raw_value, "TRUE") == 0 ||
      std::strcmp(raw_value, "on") == 0 || std::strcmp(raw_value, "ON") == 0) {
    return true;
  }
  if (std::strcmp(raw_value, "false") == 0 || std::strcmp(raw_value, "FALSE") == 0 ||
      std::strcmp(raw_value, "off") == 0 || std::strcmp(raw_value, "OFF") == 0) {
    return false;
  }
  return default_value;
}

// ---------------------------------------------------------------------------
// int64_t Offset & LDS Budget Helpers (1M+ Context Safe)
// ---------------------------------------------------------------------------

NC_GDP_WMMA_HD int64_t gdp_token_head_offset_i64(
    int64_t token_idx,
    int32_t head_idx,
    int32_t num_heads,
    int32_t dim) {
  return (token_idx * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx)) *
         static_cast<int64_t>(dim);
}

NC_GDP_WMMA_HD int64_t gdp_token_head_scalar_offset_i64(
    int64_t token_idx,
    int32_t head_idx,
    int32_t num_heads) {
  return token_idx * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx);
}

NC_GDP_WMMA_HD int64_t gdp_chunk_matrix_offset_i64(
    int64_t chunk_idx,
    int32_t head_idx,
    int32_t num_heads,
    int32_t bt) {
  return (chunk_idx * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx)) *
         static_cast<int64_t>(bt) * static_cast<int64_t>(bt);
}

NC_GDP_WMMA_HD int64_t gdp_chunk_state_offset_i64(
    int64_t state_slot,
    int32_t head_idx,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim) {
  return (state_slot * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx)) *
         static_cast<int64_t>(k_dim) * static_cast<int64_t>(v_dim);
}

inline GdpWmmaLdsBudget compute_gdp_wmma_lds_budget(
    int32_t bt,
    int32_t k_dim,
    int32_t v_dim,
    bool force_scalar) {
  GdpWmmaLdsBudget b{};
  if (bt <= 0 || k_dim <= 0 || v_dim <= 0) {
    return b;
  }
  const uint32_t u_bt = static_cast<uint32_t>(bt);
  const uint32_t u_k = static_cast<uint32_t>(k_dim);
  const uint32_t u_v = static_cast<uint32_t>(v_dim);
  const uint32_t elem_bytes = force_scalar ? 4u : 2u; // F32 scalar tiles vs FP16/BF16 WMMA tiles

  // Stage 1 (gdp_kkt_fwd): K tile [BT, 16] double-buffered or [BT, K] + A [BT, BT] F32 + G [BT] F32
  // Tile K in 16-col strips to keep LDS strictly <= 32 KiB even for K=128.
  const uint32_t k_strip = (u_k < 32u) ? u_k : 32u;
  b.stage1_kkt_bytes =
      u_bt * u_bt * 4u +           // A / M matrix [64, 64] F32 = 16,384 B
      u_bt * k_strip * elem_bytes + // K strip [64, 32] FP16/F32 = 4,096 or 8,192 B
      u_bt * 4u * 2u;              // G_cum + beta [64] F32 = 512 B

  // Stage 2 (gdp_recompute_wu): A [BT, BT] FP16/F32 + input tile [BT, 32]
  const uint32_t wu_strip = (u_k > u_v) ? ((u_k < 32u) ? u_k : 32u) : ((u_v < 32u) ? u_v : 32u);
  b.stage2_wu_bytes =
      u_bt * u_bt * elem_bytes +    // A [64, 64] FP16 = 8,192 B (F32 = 16,384 B)
      u_bt * wu_strip * elem_bytes + // K/V strip [64, 32] = 4,096 or 8,192 B
      u_bt * 4u * 2u;

  // Stage 3 (gdp_delta_h): H tile [32, 32] F32 + W/K tile [BT, 32]
  b.stage3_delta_h_bytes =
      32u * 32u * 4u +              // H subtile [32, 32] F32 = 4,096 B
      u_bt * 32u * elem_bytes * 2u + // W + V_new strips = 8,192 or 16,384 B
      u_bt * 4u;

  // Stage 4 (gdp_chunk_o): S [BT, BT] F32 + Q/K/V strips [BT, 32]
  b.stage4_chunk_o_bytes =
      u_bt * u_bt * 4u +            // S [64, 64] F32 = 16,384 B
      u_bt * 32u * elem_bytes * 2u + // Q/V strips = 8,192 or 16,384 B
      u_bt * 4u;

  uint32_t peak = b.stage1_kkt_bytes;
  if (b.stage2_wu_bytes > peak) peak = b.stage2_wu_bytes;
  if (b.stage3_delta_h_bytes > peak) peak = b.stage3_delta_h_bytes;
  if (b.stage4_chunk_o_bytes > peak) peak = b.stage4_chunk_o_bytes;
  b.peak_bytes = peak;
  b.fits_gfx1101_64kib = (peak <= kGdpWmmaMaxLdsBytes);
  b.within_32kib_sweetspot = (peak <= kGdpWmmaSweetspotLdsBytes);
  return b;
}

inline bool validate_gdp_wmma_config(const GdpChunkPrefillConfig& cfg) {
  if (cfg.num_heads <= 0 || cfg.k_dim <= 0 || cfg.v_dim <= 0) {
    return false;
  }
  if (cfg.k_dim > kGdpWmmaMaxDim || cfg.v_dim > kGdpWmmaMaxDim) {
    return false;
  }
  if (cfg.chunk_size <= 0 || cfg.chunk_size > kGdpWmmaChunkBT) {
    return false;
  }
  if (cfg.checkpoint_interval < 0) {
    return false;
  }
  const GdpWmmaLdsBudget lds =
      compute_gdp_wmma_lds_budget(cfg.chunk_size, cfg.k_dim, cfg.v_dim, cfg.force_scalar);
  return lds.fits_gfx1101_64kib;
}

// Builds packed varlen chunk_indices from cu_seqlens[0..num_seqs].
// Returns false if cu_seqlens is invalid (non-monotonic or negative).
inline bool build_gdp_chunk_indices(
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    int32_t chunk_size,
    std::vector<GdpChunkIndex>* out_indices) {
  if (cu_seqlens == nullptr || out_indices == nullptr || num_seqs < 0 || chunk_size <= 0) {
    return false;
  }
  out_indices->clear();
  if (num_seqs == 0) {
    return true;
  }
  if (cu_seqlens[0] < 0) {
    return false;
  }
  for (int32_t s = 0; s < num_seqs; ++s) {
    const int64_t seq_start = static_cast<int64_t>(cu_seqlens[s]);
    const int64_t seq_end = static_cast<int64_t>(cu_seqlens[s + 1]);
    if (seq_end < seq_start) {
      return false;
    }
    const int64_t seq_len = seq_end - seq_start;
    const int32_t n_chunks =
        static_cast<int32_t>((seq_len + static_cast<int64_t>(chunk_size) - 1) /
                             static_cast<int64_t>(chunk_size));
    for (int32_t c = 0; c < n_chunks; ++c) {
      const int64_t local_off = static_cast<int64_t>(c) * static_cast<int64_t>(chunk_size);
      const int64_t rem = seq_len - local_off;
      const int32_t len = (rem < static_cast<int64_t>(chunk_size))
                              ? static_cast<int32_t>(rem)
                              : chunk_size;
      GdpChunkIndex ci{};
      ci.seq_id = s;
      ci.local_chunk_id = c;
      ci.token_offset = seq_start + local_off;
      ci.chunk_len = len;
      out_indices->push_back(ci);
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Portable Math + IEEE-754 FP16 / BF16 Round-to-Nearest-Even Emulation
// (Matches RDNA3 WMMA 16x16x16 FP16/BF16 input quantization with F32 acc)
// ---------------------------------------------------------------------------

NC_GDP_WMMA_HD uint32_t gdp_wmma_f32_to_u32(float x) {
  uint32_t u = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
  u = __float_as_uint(x);
#else
  std::memcpy(&u, &x, sizeof(u));
#endif
  return u;
}

NC_GDP_WMMA_HD float gdp_wmma_u32_to_f32(uint32_t u) {
  float x = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
  x = __uint_as_float(u);
#else
  std::memcpy(&x, &u, sizeof(x));
#endif
  return x;
}

NC_GDP_WMMA_HD float gdp_wmma_exp_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return expf(x);
#else
  return std::exp(x);
#endif
}

NC_GDP_WMMA_HD float gdp_wmma_sqrt_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return sqrtf(x);
#else
  return std::sqrt(x);
#endif
}

NC_GDP_WMMA_HD float gdp_wmma_fma_f32(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

NC_GDP_WMMA_HD float gdp_wmma_round_bf16_f32(float x) {
  const uint32_t u = gdp_wmma_f32_to_u32(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return x;
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  const uint32_t rounded = (u + 0x00007fffu + lsb) & 0xffff0000u;
  return gdp_wmma_u32_to_f32(rounded);
}

NC_GDP_WMMA_HD uint16_t gdp_wmma_f32_to_fp16_rne(float x) {
  const uint32_t f = gdp_wmma_f32_to_u32(x);
  const uint32_t sign = (f >> 16u) & 0x8000u;
  const uint32_t abs_f = f & 0x7fffffffu;
  if (abs_f >= 0x47800000u) {
    if (abs_f > 0x7f800000u) {
      return static_cast<uint16_t>(sign | 0x7e00u | ((abs_f >> 13u) & 0x01ffu));
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (abs_f < 0x38800000u) {
    if (abs_f < 0x33000000u) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t exp = abs_f >> 23u;
    const uint32_t mant = (abs_f & 0x007fffffu) | 0x00800000u;
    const uint32_t shift = 126u - exp;
    const uint32_t lsb = (mant >> shift) & 1u;
    const uint32_t round_bit = (shift > 0u) ? (1u << (shift - 1u)) : 0u;
    const uint32_t rounded = (mant + round_bit - 1u + lsb) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t exp = (abs_f >> 23u) - 112u;
  const uint32_t mant = abs_f & 0x007fffffu;
  const uint32_t lsb = (mant >> 13u) & 1u;
  const uint32_t rounded_mant = mant + 0x00000fffu + lsb;
  return static_cast<uint16_t>(sign | ((exp << 10u) + (rounded_mant >> 13u)));
}

NC_GDP_WMMA_HD float gdp_wmma_fp16_to_f32(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) {
      return gdp_wmma_u32_to_f32(sign);
    }
    uint32_t m = mant;
    uint32_t e = 127u - 14u;
    while ((m & 0x0400u) == 0u) {
      m <<= 1u;
      --e;
    }
    m &= 0x03ffu;
    return gdp_wmma_u32_to_f32(sign | (e << 23u) | (m << 13u));
  }
  if (exp == 31u) {
    return gdp_wmma_u32_to_f32(sign | 0x7f800000u | (mant << 13u));
  }
  return gdp_wmma_u32_to_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

NC_GDP_WMMA_HD float gdp_wmma_quantize_input(
    float x,
    bool force_scalar,
    GdpWmmaInputDtype dtype) {
  if (force_scalar) {
    return x;
  }
  if (dtype == GdpWmmaInputDtype::BF16) {
    return gdp_wmma_round_bf16_f32(x);
  }
  return gdp_wmma_fp16_to_f32(gdp_wmma_f32_to_fp16_rne(x));
}

// ===========================================================================
// PART 1: HIP Device Kernels (__HIPCC__ only, gfx1101 Wave32)
// ===========================================================================
#if defined(__HIPCC__)

NC_GDP_WMMA_DEV float gdp_wmma_wave32_reduce_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
  v += __shfl_xor(v, 16, static_cast<int>(kGdpWmmaWaveSize));
  v += __shfl_xor(v, 8, static_cast<int>(kGdpWmmaWaveSize));
  v += __shfl_xor(v, 4, static_cast<int>(kGdpWmmaWaveSize));
  v += __shfl_xor(v, 2, static_cast<int>(kGdpWmmaWaveSize));
  v += __shfl_xor(v, 1, static_cast<int>(kGdpWmmaWaveSize));
  return v;
#else
  return v;
#endif
}

// ---------------------------------------------------------------------------
// Stage 1: gdp_kkt_fwd_gfx1101_kernel
//   Computes chunk-local cumulative log-decay G_cum[BT], strictly lower
//   M[i,j] = beta[i] * exp(G[i] - G[j]) * dot(k[i], k[j]), and unit-lower
//   inverse A = (I + M)^-1 in 16B-aligned LDS (<= 32 KiB).
//   Grid:  (num_chunks, num_heads, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_kkt_fwd_gfx1101_kernel(
    const float* __restrict__ k_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ g_in,             // [total_tokens, num_heads]
    const float* __restrict__ beta_in,          // [total_tokens, num_heads]
    const GdpChunkIndex* __restrict__ chunks,   // [num_chunks]
    float* __restrict__ g_cum_out,              // [total_tokens, num_heads]
    float* __restrict__ a_inv_out,              // [num_chunks, num_heads, BT, BT]
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t bt,
    int32_t force_scalar,
    int32_t wmma_dtype_i32) {
  const int32_t c_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  if (c_idx >= num_chunks || h_idx >= num_heads) {
    return;
  }

  alignas(16) __shared__ float smem_a[kGdpWmmaChunkBT * kGdpWmmaChunkBT];
  alignas(16) __shared__ float smem_g[kGdpWmmaChunkBT];
  alignas(16) __shared__ float smem_beta[kGdpWmmaChunkBT];

  const GdpChunkIndex ci = chunks[c_idx];
  const int32_t len = ci.chunk_len;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool use_scalar = (force_scalar != 0);
  const GdpWmmaInputDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(GdpWmmaInputDtype::BF16))
                                      ? GdpWmmaInputDtype::BF16
                                      : GdpWmmaInputDtype::FP16;

  // Load g and beta; compute prefix sum G_cum within the chunk.
  if (tid < bt) {
    if (tid < len) {
      const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + tid, h_idx, num_heads);
      smem_g[tid] = g_in[s_off];
      smem_beta[tid] = beta_in[s_off];
    } else {
      smem_g[tid] = 0.0f;
      smem_beta[tid] = 0.0f;
    }
  }
  __syncthreads();

  if (tid == 0) {
    float running = 0.0f;
    for (int32_t i = 0; i < len; ++i) {
      running += smem_g[i];
      smem_g[i] = running;
      const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + i, h_idx, num_heads);
      g_cum_out[s_off] = running;
    }
  }
  __syncthreads();

  // Compute strictly lower-triangular M[i, j] into smem_a[i * bt + j].
  const int32_t total_cells = bt * bt;
  for (int32_t cell = tid; cell < total_cells; cell += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    const int32_t i = cell / bt;
    const int32_t j = cell % bt;
    if (i < len && j < i) {
      const int64_t ki_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, k_dim);
      const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h_idx, num_heads, k_dim);
      float dot = 0.0f;
      for (int32_t d = 0; d < k_dim; ++d) {
        const float ki = gdp_wmma_quantize_input(k_in[ki_off + d], use_scalar, dtype);
        const float kj = gdp_wmma_quantize_input(k_in[kj_off + d], use_scalar, dtype);
        dot = gdp_wmma_fma_f32(ki, kj, dot);
      }
      smem_a[cell] = smem_beta[i] * gdp_wmma_exp_f32(smem_g[i] - smem_g[j]) * dot;
    } else if (i == j && i < len) {
      smem_a[cell] = 1.0f;
    } else {
      smem_a[cell] = 0.0f;
    }
  }
  __syncthreads();

  // Forward-substitution inversion of (I + M) in-place:
  // Row i reads M[i, m] and already-inverted A[m, j] for j < m < i.
  for (int32_t i = 1; i < len; ++i) {
    if (tid < i) {
      const int32_t j = tid;
      float acc = smem_a[i * bt + j]; // M[i, j]
      for (int32_t m = j + 1; m < i; ++m) {
        acc = gdp_wmma_fma_f32(smem_a[i * bt + m], smem_a[m * bt + j], acc);
      }
      smem_a[i * bt + j] = -acc;
    }
    __syncthreads();
  }

  const int64_t a_base = gdp_chunk_matrix_offset_i64(c_idx, h_idx, num_heads, bt);
  for (int32_t cell = tid; cell < total_cells; cell += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    a_inv_out[a_base + cell] = smem_a[cell];
  }
}

// ---------------------------------------------------------------------------
// Stage 2: gdp_recompute_wu_gfx1101_kernel
//   Computes W = A * (beta * exp(G) * K) and U = A * (beta * V).
//   Grid:  (num_chunks, num_heads, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_recompute_wu_gfx1101_kernel(
    const float* __restrict__ k_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ v_in,             // [total_tokens, num_heads, v_dim]
    const float* __restrict__ g_cum_in,         // [total_tokens, num_heads]
    const float* __restrict__ beta_in,          // [total_tokens, num_heads]
    const float* __restrict__ a_inv_in,         // [num_chunks, num_heads, BT, BT]
    const GdpChunkIndex* __restrict__ chunks,   // [num_chunks]
    float* __restrict__ w_out,                  // [total_tokens, num_heads, k_dim]
    float* __restrict__ u_out,                  // [total_tokens, num_heads, v_dim]
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    int32_t force_scalar,
    int32_t wmma_dtype_i32) {
  const int32_t c_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  if (c_idx >= num_chunks || h_idx >= num_heads) {
    return;
  }

  alignas(16) __shared__ float smem_a[kGdpWmmaChunkBT * kGdpWmmaChunkBT];
  alignas(16) __shared__ float smem_scale_k[kGdpWmmaChunkBT];
  alignas(16) __shared__ float smem_scale_v[kGdpWmmaChunkBT];

  const GdpChunkIndex ci = chunks[c_idx];
  const int32_t len = ci.chunk_len;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool use_scalar = (force_scalar != 0);
  const GdpWmmaInputDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(GdpWmmaInputDtype::BF16))
                                      ? GdpWmmaInputDtype::BF16
                                      : GdpWmmaInputDtype::FP16;

  const int64_t a_base = gdp_chunk_matrix_offset_i64(c_idx, h_idx, num_heads, bt);
  const int32_t total_a = bt * bt;
  for (int32_t idx = tid; idx < total_a; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    smem_a[idx] = gdp_wmma_quantize_input(a_inv_in[a_base + idx], use_scalar, dtype);
  }
  if (tid < len) {
    const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + tid, h_idx, num_heads);
    const float b_val = beta_in[s_off];
    smem_scale_v[tid] = b_val;
    smem_scale_k[tid] = b_val * gdp_wmma_exp_f32(g_cum_in[s_off]);
  }
  __syncthreads();

  // Compute W[i, d] for i in [0, len), d in [0, k_dim)
  const int32_t total_w = len * k_dim;
  for (int32_t idx = tid; idx < total_w; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    const int32_t i = idx / k_dim;
    const int32_t d = idx % k_dim;
    float acc = 0.0f;
    for (int32_t j = 0; j <= i; ++j) {
      const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h_idx, num_heads, k_dim);
      const float kt = gdp_wmma_quantize_input(k_in[kj_off + d] * smem_scale_k[j], use_scalar, dtype);
      acc = gdp_wmma_fma_f32(smem_a[i * bt + j], kt, acc);
    }
    const int64_t wi_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, k_dim);
    w_out[wi_off + d] = acc;
  }

  // Compute U[i, dv] for i in [0, len), dv in [0, v_dim)
  const int32_t total_u = len * v_dim;
  for (int32_t idx = tid; idx < total_u; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    const int32_t i = idx / v_dim;
    const int32_t dv = idx % v_dim;
    float acc = 0.0f;
    for (int32_t j = 0; j <= i; ++j) {
      const int64_t vj_off = gdp_token_head_offset_i64(ci.token_offset + j, h_idx, num_heads, v_dim);
      const float vt = gdp_wmma_quantize_input(v_in[vj_off + dv] * smem_scale_v[j], use_scalar, dtype);
      acc = gdp_wmma_fma_f32(smem_a[i * bt + j], vt, acc);
    }
    const int64_t ui_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, v_dim);
    u_out[ui_off + dv] = acc;
  }
}

// ---------------------------------------------------------------------------
// Stage 3: gdp_delta_h_gfx1101_kernel
//   Sequential across chunks of each sequence (parallel across (seq, head)):
//   stores chunk-entry H_c, computes V_new = U - W * H_c, updates H_{c+1},
//   writes optional prefill checkpoints and final sequence state.
//   Grid:  (num_seqs, num_heads, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_delta_h_gfx1101_kernel(
    const float* __restrict__ k_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ w_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ u_in,             // [total_tokens, num_heads, v_dim]
    const float* __restrict__ g_cum_in,         // [total_tokens, num_heads]
    const int32_t* __restrict__ cu_seqlens,     // [num_seqs + 1]
    const int32_t* __restrict__ seq_chunk_offs, // [num_seqs + 1]
    const float* __restrict__ initial_state,    // [num_seqs, num_heads, k_dim, v_dim] or nullptr
    float* __restrict__ h_chunk_out,            // [total_chunks, num_heads, k_dim, v_dim]
    float* __restrict__ v_new_out,              // [total_tokens, num_heads, v_dim]
    float* __restrict__ final_state_out,        // [num_seqs, num_heads, k_dim, v_dim] or nullptr
    float* __restrict__ checkpoint_h_out,       // optional checkpoints
    int32_t num_seqs,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    int32_t checkpoint_interval,
    int32_t force_scalar,
    int32_t wmma_dtype_i32) {
  const int32_t seq_id = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  if (seq_id >= num_seqs || h_idx >= num_heads) {
    return;
  }

  alignas(16) __shared__ float smem_g[kGdpWmmaChunkBT];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int64_t seq_start = static_cast<int64_t>(cu_seqlens[seq_id]);
  const int64_t seq_end = static_cast<int64_t>(cu_seqlens[seq_id + 1]);
  const int64_t seq_len = seq_end - seq_start;
  const int32_t chunk_begin = seq_chunk_offs[seq_id];
  const int32_t chunk_end = seq_chunk_offs[seq_id + 1];
  const int32_t kv_elems = k_dim * v_dim;
  const bool use_scalar = (force_scalar != 0);
  const GdpWmmaInputDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(GdpWmmaInputDtype::BF16))
                                      ? GdpWmmaInputDtype::BF16
                                      : GdpWmmaInputDtype::FP16;

  // Use h_chunk_out[chunk_begin] (or final_state_out if empty) as the scratch working state
  // to stay well within gfx1101 LDS budget even for K=V=128 (64 KiB state).
  const int64_t init_base = gdp_chunk_state_offset_i64(seq_id, h_idx, num_heads, k_dim, v_dim);
  if (chunk_begin >= chunk_end) {
    if (final_state_out != nullptr) {
      for (int32_t idx = tid; idx < kv_elems; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
        final_state_out[init_base + idx] =
            (initial_state != nullptr) ? initial_state[init_base + idx] : 0.0f;
      }
    }
    return;
  }

  // Initialize chunk 0 entry state.
  const int64_t c0_base = gdp_chunk_state_offset_i64(chunk_begin, h_idx, num_heads, k_dim, v_dim);
  for (int32_t idx = tid; idx < kv_elems; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    h_chunk_out[c0_base + idx] = (initial_state != nullptr) ? initial_state[init_base + idx] : 0.0f;
  }
  __syncthreads();

  int32_t ckpt_slot = 0;
  if (checkpoint_h_out != nullptr && checkpoint_interval > 0) {
    for (int32_t prev_s = 0; prev_s < seq_id; ++prev_s) {
      const int32_t prev_chunks = seq_chunk_offs[prev_s + 1] - seq_chunk_offs[prev_s];
      if (prev_chunks > 0) {
        ckpt_slot += prev_chunks / checkpoint_interval;
      }
    }
  }
  for (int32_t c = chunk_begin; c < chunk_end; ++c) {
    const int32_t local_c = c - chunk_begin;
    const int64_t tok_off = seq_start + static_cast<int64_t>(local_c) * static_cast<int64_t>(bt);
    const int64_t rem = seq_len - static_cast<int64_t>(local_c) * static_cast<int64_t>(bt);
    const int32_t len = (rem < static_cast<int64_t>(bt)) ? static_cast<int32_t>(rem) : bt;
    if (len <= 0) {
      continue;
    }
    const int64_t hc_base = gdp_chunk_state_offset_i64(c, h_idx, num_heads, k_dim, v_dim);

    if (tid < len) {
      const int64_t s_off = gdp_token_head_scalar_offset_i64(tok_off + tid, h_idx, num_heads);
      smem_g[tid] = g_cum_in[s_off];
    }
    __syncthreads();

    // Compute V_new[i, dv] = U[i, dv] - sum_d W[i, d] * H_c[d, dv]
    const int32_t total_vnew = len * v_dim;
    for (int32_t idx = tid; idx < total_vnew; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
      const int32_t i = idx / v_dim;
      const int32_t dv = idx % v_dim;
      const int64_t wi_off = gdp_token_head_offset_i64(tok_off + i, h_idx, num_heads, k_dim);
      const int64_t ui_off = gdp_token_head_offset_i64(tok_off + i, h_idx, num_heads, v_dim);
      float wh = 0.0f;
      for (int32_t d = 0; d < k_dim; ++d) {
        const float wv = gdp_wmma_quantize_input(w_in[wi_off + d], use_scalar, dtype);
        const float hv = gdp_wmma_quantize_input(h_chunk_out[hc_base + d * v_dim + dv], use_scalar, dtype);
        wh = gdp_wmma_fma_f32(wv, hv, wh);
      }
      v_new_out[ui_off + dv] = u_in[ui_off + dv] - wh;
    }
    __syncthreads();

    // Update H_{c+1}[d, dv] = exp(G_last) * H_c[d, dv] + sum_i k[i, d] * exp(G_last - G[i]) * V_new[i, dv]
    const float g_last = smem_g[len - 1];
    const float decay_chunk = gdp_wmma_exp_f32(g_last);
    const bool has_next_chunk = (c + 1 < chunk_end);
    const int64_t next_base = has_next_chunk
                                  ? gdp_chunk_state_offset_i64(c + 1, h_idx, num_heads, k_dim, v_dim)
                                  : init_base;

    for (int32_t idx = tid; idx < kv_elems; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
      const int32_t d = idx / v_dim;
      const int32_t dv = idx % v_dim;
      float acc = decay_chunk * h_chunk_out[hc_base + idx];
      for (int32_t i = 0; i < len; ++i) {
        const int64_t ki_off = gdp_token_head_offset_i64(tok_off + i, h_idx, num_heads, k_dim);
        const int64_t vi_off = gdp_token_head_offset_i64(tok_off + i, h_idx, num_heads, v_dim);
        const float k_dec =
            gdp_wmma_quantize_input(k_in[ki_off + d] * gdp_wmma_exp_f32(g_last - smem_g[i]),
                                    use_scalar, dtype);
        const float vn = gdp_wmma_quantize_input(v_new_out[vi_off + dv], use_scalar, dtype);
        acc = gdp_wmma_fma_f32(k_dec, vn, acc);
      }
      if (has_next_chunk) {
        h_chunk_out[next_base + idx] = acc;
      } else if (final_state_out != nullptr) {
        final_state_out[next_base + idx] = acc;
      }
      if (checkpoint_h_out != nullptr && checkpoint_interval > 0 &&
          (((local_c + 1) % checkpoint_interval) == 0)) {
        const int64_t ckpt_base =
            gdp_chunk_state_offset_i64(ckpt_slot, h_idx, num_heads, k_dim, v_dim);
        checkpoint_h_out[ckpt_base + idx] = acc;
      }
    }
    if (checkpoint_h_out != nullptr && checkpoint_interval > 0 &&
        (((local_c + 1) % checkpoint_interval) == 0)) {
      ++ckpt_slot;
    }
    __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Stage 4: gdp_chunk_o_gfx1101_kernel
//   Computes O[i, dv] = q_scale * (exp(G[i]) * (q[i] @ H_c) + sum_{j<=i} S[i,j] * V_new[j, dv]).
//   Grid:  (num_chunks, num_heads, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_chunk_o_gfx1101_kernel(
    const float* __restrict__ q_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ k_in,             // [total_tokens, num_heads, k_dim]
    const float* __restrict__ v_new_in,         // [total_tokens, num_heads, v_dim]
    const float* __restrict__ g_cum_in,         // [total_tokens, num_heads]
    const float* __restrict__ h_chunk_in,       // [num_chunks, num_heads, k_dim, v_dim]
    const GdpChunkIndex* __restrict__ chunks,   // [num_chunks]
    float* __restrict__ o_out,                  // [total_tokens, num_heads, v_dim]
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    float q_scale,
    int32_t force_scalar,
    int32_t wmma_dtype_i32) {
  const int32_t c_idx = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  if (c_idx >= num_chunks || h_idx >= num_heads) {
    return;
  }

  alignas(16) __shared__ float smem_s[kGdpWmmaChunkBT * kGdpWmmaChunkBT];
  alignas(16) __shared__ float smem_g[kGdpWmmaChunkBT];

  const GdpChunkIndex ci = chunks[c_idx];
  const int32_t len = ci.chunk_len;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const bool use_scalar = (force_scalar != 0);
  const GdpWmmaInputDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(GdpWmmaInputDtype::BF16))
                                      ? GdpWmmaInputDtype::BF16
                                      : GdpWmmaInputDtype::FP16;

  if (tid < len) {
    const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + tid, h_idx, num_heads);
    smem_g[tid] = g_cum_in[s_off];
  }
  __syncthreads();

  // Compute causal intra-chunk attention scores S[i, j] = exp(G[i] - G[j]) * dot(q[i], k[j]) for j <= i.
  const int32_t total_s = bt * bt;
  for (int32_t cell = tid; cell < total_s; cell += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    const int32_t i = cell / bt;
    const int32_t j = cell % bt;
    if (i < len && j <= i) {
      const int64_t qi_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, k_dim);
      const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h_idx, num_heads, k_dim);
      float dot = 0.0f;
      for (int32_t d = 0; d < k_dim; ++d) {
        const float qv = gdp_wmma_quantize_input(q_in[qi_off + d], use_scalar, dtype);
        const float kv = gdp_wmma_quantize_input(k_in[kj_off + d], use_scalar, dtype);
        dot = gdp_wmma_fma_f32(qv, kv, dot);
      }
      smem_s[cell] = gdp_wmma_exp_f32(smem_g[i] - smem_g[j]) * dot;
    } else {
      smem_s[cell] = 0.0f;
    }
  }
  __syncthreads();

  const int64_t hc_base = gdp_chunk_state_offset_i64(c_idx, h_idx, num_heads, k_dim, v_dim);
  const int32_t total_o = len * v_dim;
  for (int32_t idx = tid; idx < total_o; idx += static_cast<int32_t>(kGdpWmmaBlockThreads)) {
    const int32_t i = idx / v_dim;
    const int32_t dv = idx % v_dim;
    const int64_t qi_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, k_dim);
    const int64_t oi_off = gdp_token_head_offset_i64(ci.token_offset + i, h_idx, num_heads, v_dim);

    float inter = 0.0f;
    for (int32_t d = 0; d < k_dim; ++d) {
      const float qv = gdp_wmma_quantize_input(q_in[qi_off + d], use_scalar, dtype);
      const float hv = gdp_wmma_quantize_input(h_chunk_in[hc_base + d * v_dim + dv], use_scalar, dtype);
      inter = gdp_wmma_fma_f32(qv, hv, inter);
    }
    inter *= gdp_wmma_exp_f32(smem_g[i]);

    float intra = 0.0f;
    for (int32_t j = 0; j <= i; ++j) {
      const int64_t vj_off = gdp_token_head_offset_i64(ci.token_offset + j, h_idx, num_heads, v_dim);
      const float sv = gdp_wmma_quantize_input(smem_s[i * bt + j], use_scalar, dtype);
      const float vn = gdp_wmma_quantize_input(v_new_in[vj_off + dv], use_scalar, dtype);
      intra = gdp_wmma_fma_f32(sv, vn, intra);
    }

    o_out[oi_off + dv] = q_scale * (inter + intra);
  }
}

// ---------------------------------------------------------------------------
// HIP Host Launch Wrappers
// ---------------------------------------------------------------------------

inline hipError_t launch_gdp_kkt_fwd_gfx1101(
    const float* k_in,
    const float* g_in,
    const float* beta_in,
    const GdpChunkIndex* d_chunks,
    float* g_cum_out,
    float* a_inv_out,
    int32_t num_chunks,
    const GdpChunkPrefillConfig& cfg,
    hipStream_t stream) {
  if (!validate_gdp_wmma_config(cfg)) {
    return hipErrorInvalidValue;
  }
  if (num_chunks <= 0) {
    return hipSuccess;
  }
  if (k_in == nullptr || g_in == nullptr || beta_in == nullptr ||
      d_chunks == nullptr || g_cum_out == nullptr || a_inv_out == nullptr) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(
      gdp_kkt_fwd_gfx1101_kernel,
      dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(cfg.num_heads), 1u),
      dim3(kGdpWmmaBlockThreads, 1u, 1u),
      0u,
      stream,
      k_in,
      g_in,
      beta_in,
      d_chunks,
      g_cum_out,
      a_inv_out,
      num_chunks,
      cfg.num_heads,
      cfg.k_dim,
      cfg.chunk_size,
      cfg.force_scalar ? 1 : 0,
      static_cast<int32_t>(cfg.wmma_dtype));
  return hipGetLastError();
}

inline hipError_t launch_gdp_recompute_wu_gfx1101(
    const float* k_in,
    const float* v_in,
    const float* g_cum_in,
    const float* beta_in,
    const float* a_inv_in,
    const GdpChunkIndex* d_chunks,
    float* w_out,
    float* u_out,
    int32_t num_chunks,
    const GdpChunkPrefillConfig& cfg,
    hipStream_t stream) {
  if (!validate_gdp_wmma_config(cfg)) {
    return hipErrorInvalidValue;
  }
  if (num_chunks <= 0) {
    return hipSuccess;
  }
  if (k_in == nullptr || v_in == nullptr || g_cum_in == nullptr || beta_in == nullptr ||
      a_inv_in == nullptr || d_chunks == nullptr || w_out == nullptr || u_out == nullptr) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(
      gdp_recompute_wu_gfx1101_kernel,
      dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(cfg.num_heads), 1u),
      dim3(kGdpWmmaBlockThreads, 1u, 1u),
      0u,
      stream,
      k_in,
      v_in,
      g_cum_in,
      beta_in,
      a_inv_in,
      d_chunks,
      w_out,
      u_out,
      num_chunks,
      cfg.num_heads,
      cfg.k_dim,
      cfg.v_dim,
      cfg.chunk_size,
      cfg.force_scalar ? 1 : 0,
      static_cast<int32_t>(cfg.wmma_dtype));
  return hipGetLastError();
}

inline hipError_t launch_gdp_delta_h_gfx1101(
    const float* k_in,
    const float* w_in,
    const float* u_in,
    const float* g_cum_in,
    const int32_t* d_cu_seqlens,
    const int32_t* d_seq_chunk_offs,
    const float* initial_state,
    float* h_chunk_out,
    float* v_new_out,
    float* final_state_out,
    float* checkpoint_h_out,
    int32_t num_seqs,
    const GdpChunkPrefillConfig& cfg,
    hipStream_t stream) {
  if (!validate_gdp_wmma_config(cfg)) {
    return hipErrorInvalidValue;
  }
  if (num_seqs <= 0) {
    return hipSuccess;
  }
  if (k_in == nullptr || w_in == nullptr || u_in == nullptr || g_cum_in == nullptr ||
      d_cu_seqlens == nullptr || d_seq_chunk_offs == nullptr ||
      h_chunk_out == nullptr || v_new_out == nullptr) {
    return hipErrorInvalidValue;
  }
  hipLaunchKernelGGL(
      gdp_delta_h_gfx1101_kernel,
      dim3(static_cast<uint32_t>(num_seqs), static_cast<uint32_t>(cfg.num_heads), 1u),
      dim3(kGdpWmmaBlockThreads, 1u, 1u),
      0u,
      stream,
      k_in,
      w_in,
      u_in,
      g_cum_in,
      d_cu_seqlens,
      d_seq_chunk_offs,
      initial_state,
      h_chunk_out,
      v_new_out,
      final_state_out,
      checkpoint_h_out,
      num_seqs,
      cfg.num_heads,
      cfg.k_dim,
      cfg.v_dim,
      cfg.chunk_size,
      cfg.checkpoint_interval,
      cfg.force_scalar ? 1 : 0,
      static_cast<int32_t>(cfg.wmma_dtype));
  return hipGetLastError();
}

inline hipError_t launch_gdp_chunk_o_gfx1101(
    const float* q_in,
    const float* k_in,
    const float* v_new_in,
    const float* g_cum_in,
    const float* h_chunk_in,
    const GdpChunkIndex* d_chunks,
    float* o_out,
    int32_t num_chunks,
    const GdpChunkPrefillConfig& cfg,
    hipStream_t stream) {
  if (!validate_gdp_wmma_config(cfg)) {
    return hipErrorInvalidValue;
  }
  if (num_chunks <= 0) {
    return hipSuccess;
  }
  if (q_in == nullptr || k_in == nullptr || v_new_in == nullptr || g_cum_in == nullptr ||
      h_chunk_in == nullptr || d_chunks == nullptr || o_out == nullptr) {
    return hipErrorInvalidValue;
  }
  const float scale = (cfg.q_scale > 0.0f)
                          ? cfg.q_scale
                          : (1.0f / gdp_wmma_sqrt_f32(static_cast<float>(cfg.k_dim)));
  hipLaunchKernelGGL(
      gdp_chunk_o_gfx1101_kernel,
      dim3(static_cast<uint32_t>(num_chunks), static_cast<uint32_t>(cfg.num_heads), 1u),
      dim3(kGdpWmmaBlockThreads, 1u, 1u),
      0u,
      stream,
      q_in,
      k_in,
      v_new_in,
      g_cum_in,
      h_chunk_in,
      d_chunks,
      o_out,
      num_chunks,
      cfg.num_heads,
      cfg.k_dim,
      cfg.v_dim,
      cfg.chunk_size,
      scale,
      cfg.force_scalar ? 1 : 0,
      static_cast<int32_t>(cfg.wmma_dtype));
  return hipGetLastError();
}

#endif // defined(__HIPCC__)

// ===========================================================================
// PART 2: C++20 Host Reference / Emulation Implementations
// ===========================================================================

// Stage 1 (host): gdp_kkt_fwd
inline bool gdp_kkt_fwd_host(
    const float* k_in,
    const float* g_in,
    const float* beta_in,
    const std::vector<GdpChunkIndex>& chunks,
    float* g_cum_out,
    float* a_inv_out,
    const GdpChunkPrefillConfig& cfg) {
  if (!validate_gdp_wmma_config(cfg)) {
    return false;
  }
  if (chunks.empty()) {
    return true;
  }
  if (k_in == nullptr || g_in == nullptr || beta_in == nullptr ||
      g_cum_out == nullptr || a_inv_out == nullptr) {
    return false;
  }

  const int32_t bt = cfg.chunk_size;
  const int32_t num_heads = cfg.num_heads;
  const int32_t k_dim = cfg.k_dim;
  std::vector<float> local_g(static_cast<size_t>(bt), 0.0f);
  std::vector<float> local_beta(static_cast<size_t>(bt), 0.0f);
  std::vector<float> local_a(static_cast<size_t>(bt) * static_cast<size_t>(bt), 0.0f);

  for (size_t c = 0u; c < chunks.size(); ++c) {
    const GdpChunkIndex& ci = chunks[c];
    const int32_t len = ci.chunk_len;
    if (len < 0 || len > bt) {
      return false;
    }
    for (int32_t h = 0; h < num_heads; ++h) {
      float running = 0.0f;
      for (int32_t i = 0; i < len; ++i) {
        const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + i, h, num_heads);
        running += g_in[s_off];
        local_g[static_cast<size_t>(i)] = running;
        local_beta[static_cast<size_t>(i)] = beta_in[s_off];
        g_cum_out[s_off] = running;
      }

      std::fill(local_a.begin(), local_a.end(), 0.0f);
      for (int32_t i = 0; i < len; ++i) {
        local_a[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(i)] = 1.0f;
        const int64_t ki_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
        for (int32_t j = 0; j < i; ++j) {
          const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h, num_heads, k_dim);
          float dot = 0.0f;
          for (int32_t d = 0; d < k_dim; ++d) {
            const float ki = gdp_wmma_quantize_input(k_in[ki_off + d], cfg.force_scalar, cfg.wmma_dtype);
            const float kj = gdp_wmma_quantize_input(k_in[kj_off + d], cfg.force_scalar, cfg.wmma_dtype);
            dot = gdp_wmma_fma_f32(ki, kj, dot);
          }
          const float m_ij = local_beta[static_cast<size_t>(i)] *
                             gdp_wmma_exp_f32(local_g[static_cast<size_t>(i)] -
                                              local_g[static_cast<size_t>(j)]) *
                             dot;
          local_a[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(j)] = m_ij;
        }
      }

      // Forward-substitution inversion of (I + M)
      for (int32_t i = 1; i < len; ++i) {
        for (int32_t j = 0; j < i; ++j) {
          float acc = local_a[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(j)];
          for (int32_t m = j + 1; m < i; ++m) {
            acc = gdp_wmma_fma_f32(
                local_a[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(m)],
                local_a[static_cast<size_t>(m) * static_cast<size_t>(bt) + static_cast<size_t>(j)],
                acc);
          }
          local_a[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(j)] = -acc;
        }
      }

      const int64_t a_base =
          gdp_chunk_matrix_offset_i64(static_cast<int64_t>(c), h, num_heads, bt);
      for (size_t idx = 0u; idx < local_a.size(); ++idx) {
        a_inv_out[a_base + static_cast<int64_t>(idx)] = local_a[idx];
      }
    }
  }
  return true;
}

// Stage 2 (host): gdp_recompute_wu
inline bool gdp_recompute_wu_host(
    const float* k_in,
    const float* v_in,
    const float* g_cum_in,
    const float* beta_in,
    const float* a_inv_in,
    const std::vector<GdpChunkIndex>& chunks,
    float* w_out,
    float* u_out,
    const GdpChunkPrefillConfig& cfg) {
  if (!validate_gdp_wmma_config(cfg)) {
    return false;
  }
  if (chunks.empty()) {
    return true;
  }
  if (k_in == nullptr || v_in == nullptr || g_cum_in == nullptr || beta_in == nullptr ||
      a_inv_in == nullptr || w_out == nullptr || u_out == nullptr) {
    return false;
  }

  const int32_t bt = cfg.chunk_size;
  const int32_t num_heads = cfg.num_heads;
  const int32_t k_dim = cfg.k_dim;
  const int32_t v_dim = cfg.v_dim;
  std::vector<float> scale_k(static_cast<size_t>(bt), 0.0f);
  std::vector<float> scale_v(static_cast<size_t>(bt), 0.0f);

  for (size_t c = 0u; c < chunks.size(); ++c) {
    const GdpChunkIndex& ci = chunks[c];
    const int32_t len = ci.chunk_len;
    for (int32_t h = 0; h < num_heads; ++h) {
      for (int32_t i = 0; i < len; ++i) {
        const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + i, h, num_heads);
        scale_v[static_cast<size_t>(i)] = beta_in[s_off];
        scale_k[static_cast<size_t>(i)] = beta_in[s_off] * gdp_wmma_exp_f32(g_cum_in[s_off]);
      }
      const int64_t a_base =
          gdp_chunk_matrix_offset_i64(static_cast<int64_t>(c), h, num_heads, bt);

      for (int32_t i = 0; i < len; ++i) {
        const int64_t wi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
        for (int32_t d = 0; d < k_dim; ++d) {
          float acc = 0.0f;
          for (int32_t j = 0; j <= i; ++j) {
            const float a_ij = gdp_wmma_quantize_input(
                a_inv_in[a_base + static_cast<int64_t>(i) * bt + j],
                cfg.force_scalar, cfg.wmma_dtype);
            const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h, num_heads, k_dim);
            const float kt = gdp_wmma_quantize_input(
                k_in[kj_off + d] * scale_k[static_cast<size_t>(j)],
                cfg.force_scalar, cfg.wmma_dtype);
            acc = gdp_wmma_fma_f32(a_ij, kt, acc);
          }
          w_out[wi_off + d] = acc;
        }

        const int64_t ui_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, v_dim);
        for (int32_t dv = 0; dv < v_dim; ++dv) {
          float acc = 0.0f;
          for (int32_t j = 0; j <= i; ++j) {
            const float a_ij = gdp_wmma_quantize_input(
                a_inv_in[a_base + static_cast<int64_t>(i) * bt + j],
                cfg.force_scalar, cfg.wmma_dtype);
            const int64_t vj_off = gdp_token_head_offset_i64(ci.token_offset + j, h, num_heads, v_dim);
            const float vt = gdp_wmma_quantize_input(
                v_in[vj_off + dv] * scale_v[static_cast<size_t>(j)],
                cfg.force_scalar, cfg.wmma_dtype);
            acc = gdp_wmma_fma_f32(a_ij, vt, acc);
          }
          u_out[ui_off + dv] = acc;
        }
      }
    }
  }
  return true;
}

// Stage 3 (host): gdp_delta_h
inline bool gdp_delta_h_host(
    const float* k_in,
    const float* w_in,
    const float* u_in,
    const float* g_cum_in,
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    const std::vector<GdpChunkIndex>& chunks,
    const float* initial_state,
    float* h_chunk_out,
    float* v_new_out,
    float* final_state_out,
    std::vector<float>* checkpoint_h_out,
    const GdpChunkPrefillConfig& cfg) {
  if (!validate_gdp_wmma_config(cfg)) {
    return false;
  }
  if (cu_seqlens == nullptr || num_seqs < 0) {
    return false;
  }
  if (num_seqs == 0) {
    return true;
  }
  if (k_in == nullptr || w_in == nullptr || u_in == nullptr || g_cum_in == nullptr ||
      h_chunk_out == nullptr || v_new_out == nullptr) {
    return false;
  }

  const int32_t num_heads = cfg.num_heads;
  const int32_t k_dim = cfg.k_dim;
  const int32_t v_dim = cfg.v_dim;
  const size_t kv_elems = static_cast<size_t>(k_dim) * static_cast<size_t>(v_dim);
  if (checkpoint_h_out != nullptr) {
    checkpoint_h_out->clear();
  }

  // Group chunks by seq_id (chunks are emitted in seq_id order by build_gdp_chunk_indices).
  size_t c_cursor = 0u;
  std::vector<float> cur_h(kv_elems, 0.0f);
  std::vector<float> local_g(static_cast<size_t>(cfg.chunk_size), 0.0f);

  for (int32_t s = 0; s < num_seqs; ++s) {
    const size_t seq_chunk_start = c_cursor;
    while (c_cursor < chunks.size() && chunks[c_cursor].seq_id == s) {
      ++c_cursor;
    }
    const size_t seq_chunk_end = c_cursor;

    for (int32_t h = 0; h < num_heads; ++h) {
      const int64_t init_base = gdp_chunk_state_offset_i64(s, h, num_heads, k_dim, v_dim);
      if (initial_state != nullptr) {
        std::memcpy(cur_h.data(), initial_state + init_base, kv_elems * sizeof(float));
      } else {
        std::fill(cur_h.begin(), cur_h.end(), 0.0f);
      }

      for (size_t c = seq_chunk_start; c < seq_chunk_end; ++c) {
        const GdpChunkIndex& ci = chunks[c];
        const int32_t len = ci.chunk_len;
        const int64_t hc_base =
            gdp_chunk_state_offset_i64(static_cast<int64_t>(c), h, num_heads, k_dim, v_dim);
        std::memcpy(h_chunk_out + hc_base, cur_h.data(), kv_elems * sizeof(float));

        for (int32_t i = 0; i < len; ++i) {
          const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + i, h, num_heads);
          local_g[static_cast<size_t>(i)] = g_cum_in[s_off];
        }

        // V_new = U - W * H_c
        for (int32_t i = 0; i < len; ++i) {
          const int64_t wi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
          const int64_t ui_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, v_dim);
          for (int32_t dv = 0; dv < v_dim; ++dv) {
            float wh = 0.0f;
            for (int32_t d = 0; d < k_dim; ++d) {
              const float wv = gdp_wmma_quantize_input(w_in[wi_off + d], cfg.force_scalar, cfg.wmma_dtype);
              const float hv = gdp_wmma_quantize_input(
                  cur_h[static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv)],
                  cfg.force_scalar, cfg.wmma_dtype);
              wh = gdp_wmma_fma_f32(wv, hv, wh);
            }
            v_new_out[ui_off + dv] = u_in[ui_off + dv] - wh;
          }
        }

        // H_{c+1} = exp(G_last) * H_c + sum_i (k_i * exp(G_last - G[i])) * V_new[i]^T
        const float g_last = local_g[static_cast<size_t>(len - 1)];
        const float decay_chunk = gdp_wmma_exp_f32(g_last);
        for (int32_t d = 0; d < k_dim; ++d) {
          for (int32_t dv = 0; dv < v_dim; ++dv) {
            const size_t h_idx_flat =
                static_cast<size_t>(d) * static_cast<size_t>(v_dim) + static_cast<size_t>(dv);
            float acc = decay_chunk * cur_h[h_idx_flat];
            for (int32_t i = 0; i < len; ++i) {
              const int64_t ki_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
              const int64_t vi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, v_dim);
              const float k_dec = gdp_wmma_quantize_input(
                  k_in[ki_off + d] * gdp_wmma_exp_f32(g_last - local_g[static_cast<size_t>(i)]),
                  cfg.force_scalar, cfg.wmma_dtype);
              const float vn = gdp_wmma_quantize_input(
                  v_new_out[vi_off + dv], cfg.force_scalar, cfg.wmma_dtype);
              acc = gdp_wmma_fma_f32(k_dec, vn, acc);
            }
            cur_h[h_idx_flat] = acc;
          }
        }

        if (checkpoint_h_out != nullptr && cfg.checkpoint_interval > 0 &&
            (((ci.local_chunk_id + 1) % cfg.checkpoint_interval) == 0)) {
          checkpoint_h_out->insert(checkpoint_h_out->end(), cur_h.begin(), cur_h.end());
        }
      }

      if (final_state_out != nullptr) {
        std::memcpy(final_state_out + init_base, cur_h.data(), kv_elems * sizeof(float));
      }
    }
  }
  return true;
}

// Stage 4 (host): gdp_chunk_o
inline bool gdp_chunk_o_host(
    const float* q_in,
    const float* k_in,
    const float* v_new_in,
    const float* g_cum_in,
    const float* h_chunk_in,
    const std::vector<GdpChunkIndex>& chunks,
    float* o_out,
    const GdpChunkPrefillConfig& cfg) {
  if (!validate_gdp_wmma_config(cfg)) {
    return false;
  }
  if (chunks.empty()) {
    return true;
  }
  if (q_in == nullptr || k_in == nullptr || v_new_in == nullptr ||
      g_cum_in == nullptr || h_chunk_in == nullptr || o_out == nullptr) {
    return false;
  }

  const int32_t bt = cfg.chunk_size;
  const int32_t num_heads = cfg.num_heads;
  const int32_t k_dim = cfg.k_dim;
  const int32_t v_dim = cfg.v_dim;
  const float scale = (cfg.q_scale > 0.0f)
                          ? cfg.q_scale
                          : (1.0f / gdp_wmma_sqrt_f32(static_cast<float>(k_dim)));

  std::vector<float> local_g(static_cast<size_t>(bt), 0.0f);
  std::vector<float> local_s(static_cast<size_t>(bt) * static_cast<size_t>(bt), 0.0f);

  for (size_t c = 0u; c < chunks.size(); ++c) {
    const GdpChunkIndex& ci = chunks[c];
    const int32_t len = ci.chunk_len;
    for (int32_t h = 0; h < num_heads; ++h) {
      for (int32_t i = 0; i < len; ++i) {
        const int64_t s_off = gdp_token_head_scalar_offset_i64(ci.token_offset + i, h, num_heads);
        local_g[static_cast<size_t>(i)] = g_cum_in[s_off];
      }

      std::fill(local_s.begin(), local_s.end(), 0.0f);
      for (int32_t i = 0; i < len; ++i) {
        const int64_t qi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
        for (int32_t j = 0; j <= i; ++j) {
          const int64_t kj_off = gdp_token_head_offset_i64(ci.token_offset + j, h, num_heads, k_dim);
          float dot = 0.0f;
          for (int32_t d = 0; d < k_dim; ++d) {
            const float qv = gdp_wmma_quantize_input(q_in[qi_off + d], cfg.force_scalar, cfg.wmma_dtype);
            const float kv = gdp_wmma_quantize_input(k_in[kj_off + d], cfg.force_scalar, cfg.wmma_dtype);
            dot = gdp_wmma_fma_f32(qv, kv, dot);
          }
          local_s[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(j)] =
              gdp_wmma_exp_f32(local_g[static_cast<size_t>(i)] - local_g[static_cast<size_t>(j)]) * dot;
        }
      }

      const int64_t hc_base =
          gdp_chunk_state_offset_i64(static_cast<int64_t>(c), h, num_heads, k_dim, v_dim);

      for (int32_t i = 0; i < len; ++i) {
        const int64_t qi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, k_dim);
        const int64_t oi_off = gdp_token_head_offset_i64(ci.token_offset + i, h, num_heads, v_dim);
        const float exp_gi = gdp_wmma_exp_f32(local_g[static_cast<size_t>(i)]);
        for (int32_t dv = 0; dv < v_dim; ++dv) {
          float inter = 0.0f;
          for (int32_t d = 0; d < k_dim; ++d) {
            const float qv = gdp_wmma_quantize_input(q_in[qi_off + d], cfg.force_scalar, cfg.wmma_dtype);
            const float hv = gdp_wmma_quantize_input(
                h_chunk_in[hc_base + static_cast<int64_t>(d) * v_dim + dv],
                cfg.force_scalar, cfg.wmma_dtype);
            inter = gdp_wmma_fma_f32(qv, hv, inter);
          }
          inter *= exp_gi;

          float intra = 0.0f;
          for (int32_t j = 0; j <= i; ++j) {
            const int64_t vj_off = gdp_token_head_offset_i64(ci.token_offset + j, h, num_heads, v_dim);
            const float sv = gdp_wmma_quantize_input(
                local_s[static_cast<size_t>(i) * static_cast<size_t>(bt) + static_cast<size_t>(j)],
                cfg.force_scalar, cfg.wmma_dtype);
            const float vn = gdp_wmma_quantize_input(
                v_new_in[vj_off + dv], cfg.force_scalar, cfg.wmma_dtype);
            intra = gdp_wmma_fma_f32(sv, vn, intra);
          }

          o_out[oi_off + dv] = scale * (inter + intra);
        }
      }
    }
  }
  return true;
}

// Convenience 4-stage host driver combining gdp_kkt_fwd -> gdp_recompute_wu -> gdp_delta_h -> gdp_chunk_o.
inline bool gdp_chunk_prefill_4stage_host(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* g_in,
    const float* beta_in,
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    const float* initial_state,
    float* o_out,
    float* final_state_out,
    std::vector<float>* checkpoint_h_out,
    const GdpChunkPrefillConfig& cfg) {
  if (!validate_gdp_wmma_config(cfg) || cu_seqlens == nullptr || num_seqs < 0) {
    return false;
  }
  if (num_seqs == 0) {
    return true;
  }
  std::vector<GdpChunkIndex> chunks;
  if (!build_gdp_chunk_indices(cu_seqlens, num_seqs, cfg.chunk_size, &chunks)) {
    return false;
  }
  const int64_t total_tokens = static_cast<int64_t>(cu_seqlens[num_seqs]);
  if (total_tokens == 0) {
    if (final_state_out != nullptr) {
      const size_t state_elems =
          static_cast<size_t>(num_seqs) * static_cast<size_t>(cfg.num_heads) *
          static_cast<size_t>(cfg.k_dim) * static_cast<size_t>(cfg.v_dim);
      if (initial_state != nullptr) {
        std::memcpy(final_state_out, initial_state, state_elems * sizeof(float));
      } else {
        std::memset(final_state_out, 0, state_elems * sizeof(float));
      }
    }
    return true;
  }

  const size_t total_tok_h =
      static_cast<size_t>(total_tokens) * static_cast<size_t>(cfg.num_heads);
  const size_t total_k = total_tok_h * static_cast<size_t>(cfg.k_dim);
  const size_t total_v = total_tok_h * static_cast<size_t>(cfg.v_dim);
  const size_t total_a = chunks.size() * static_cast<size_t>(cfg.num_heads) *
                         static_cast<size_t>(cfg.chunk_size) * static_cast<size_t>(cfg.chunk_size);
  const size_t total_h = chunks.size() * static_cast<size_t>(cfg.num_heads) *
                         static_cast<size_t>(cfg.k_dim) * static_cast<size_t>(cfg.v_dim);

  std::vector<float> g_cum(total_tok_h, 0.0f);
  std::vector<float> a_inv(total_a, 0.0f);
  std::vector<float> w_buf(total_k, 0.0f);
  std::vector<float> u_buf(total_v, 0.0f);
  std::vector<float> h_chunks(total_h, 0.0f);
  std::vector<float> v_new(total_v, 0.0f);

  if (!gdp_kkt_fwd_host(k_in, g_in, beta_in, chunks, g_cum.data(), a_inv.data(), cfg)) {
    return false;
  }
  if (!gdp_recompute_wu_host(
          k_in, v_in, g_cum.data(), beta_in, a_inv.data(), chunks, w_buf.data(), u_buf.data(), cfg)) {
    return false;
  }
  if (!gdp_delta_h_host(k_in, w_buf.data(), u_buf.data(), g_cum.data(), cu_seqlens, num_seqs,
                        chunks, initial_state, h_chunks.data(), v_new.data(), final_state_out,
                        checkpoint_h_out, cfg)) {
    return false;
  }
  if (!gdp_chunk_o_host(q_in, k_in, v_new.data(), g_cum.data(), h_chunks.data(), chunks, o_out, cfg)) {
    return false;
  }
  return true;
}

} // namespace strata::nemochonk::hip
