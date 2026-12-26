#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_verify_w2_gfx1101.hpp
//
// Track 6 (Session 11 Part 16): Glimmer DFlash-2 Verify Wave-2 Optimizations
// (RX 7800 XT gfx1101, Wave32, opt-in STRATA_GLIMMER_VERIFY_W2=0|1, default 0).
//
// Measured baseline (Session 11 Part 3, docs/RX7800XT_MEASURED_LEDGER.md):
//   Muse Glimmer 1.5-30B DFlash-2 Code (84.16 tok/s):
//   verify = 54.53 ms/r (86.4% of round), draft = 7.67 ms, ctx = 0.92 ms.
//   Across 52 layers:
//     - W_k and W_v (Q8_0, N=256, K=6656, Split-K=8) launch as 2 separate
//       kernels (+2 hipMemsetAsync) per layer (104 GEMM launches/round),
//       reading X[16, 6656] twice per layer.
//     - M<=16 GQA-16 SWA attention (39 SWA layers, W=2048) uses 64-bit uint2
//       (4x FP16) loads with 1 Wave32 per Q-head (32 waves/token) and per-step
//       integer modulo kp % kv_cap.
//
// Design guarantees:
//   - Opt-in runtime selector STRATA_GLIMMER_VERIFY_W2=0|1 (default: 0).
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture.
//   - STRATA_KV_FP8=0 (FP16 KV ring layout [kv_cap, 2, 128]).
//   - SCR = 0 B target on both kernels (0 B LDS, zero dynamic shared memory).
//
// Two kernels in this header:
//   1. gemm_wmma_q8_0_kv_pair_splitk_kernel:
//      Single fused launch for W_k + W_v (Q8_0, N=256 each, Split-K=8, M<=16),
//      reading X[M, K] ONCE into registers (a0, a1) and reusing across both
//      K and V WMMA accumulations (-52 GEMM kernel launches/round).
//   2. gqa16_swa_verify_vec4_kernel:
//      M<=16 Wave32 online-softmax GQA-16 SWA (W=2048) verify attention with
//      128-bit uint4 (8x FP16) coalesced KV ring loads, 2 Q-heads per Wave32
//      sharing the same KV head (halves KV ring traffic vs 32 waves/token),
//      and branchless exact ring wrap modulo kv_cap.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define VW2_HD __host__ __device__
#else
#define VW2_HD
#endif

namespace strata::glimmer::df2_hip::verify_w2 {

template<bool Five>
VW2_HD constexpr uint32_t affine_bytes(uint32_t q, uint32_t hi, unsigned plane) {
  const uint32_t lo = (q >> ((plane & 1) * 4)) & 0x0f0f0f0fu;
  if constexpr (Five) return lo | (((hi >> plane) & 0x01010101u) << 4);
  return lo;
}

// --- Opt-in Env Selector: STRATA_GLIMMER_VERIFY_W2=0|1 (default: 0) ---
inline bool verify_w2_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool verify_w2_enabled() noexcept {
  static const bool s_enabled = verify_w2_parse_env(std::getenv("STRATA_GLIMMER_VERIFY_W2"));
  return s_enabled;
}

// --- Architectural / Sizing Constants ---
inline constexpr int32_t kVerifyW2Q8BlockElems = 32;
inline constexpr std::size_t kVerifyW2Q8BlockBytes = 34ULL;  // 2 B fp16 scale + 32 B int8 qs
inline constexpr int32_t kVerifyW2DefaultSplitK = 8;
inline constexpr int32_t kVerifyW2KvPairLdsBytes = 0;        // 0 B LDS (X reused in VGPRs)
inline constexpr int32_t kVerifyW2AttnLdsBytes = 0;          // 0 B LDS
inline constexpr int32_t kVerifyW2NumQHeads = 32;
inline constexpr int32_t kVerifyW2NumKvHeads = 2;
inline constexpr int32_t kVerifyW2HeadDim = 128;
inline constexpr int32_t kVerifyW2GqaRatio = 16;             // 32 Q / 2 KV
inline constexpr int32_t kVerifyW2QHeadsPerWave = 2;         // 16 lanes * 8 fp16 = 128 dims
inline constexpr int32_t kVerifyW2AttnGridX = kVerifyW2NumQHeads / kVerifyW2QHeadsPerWave;  // 16
inline constexpr int32_t kVerifyW2SwaWindow = 2048;
inline constexpr float kVerifyW2AttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

// --- Pure Host+Device Indexing & Conversion Helpers (unit-testable without HIP) ---
VW2_HD inline constexpr std::size_t verify_w2_q8_0_row_bytes(int nb32) noexcept {
  return static_cast<std::size_t>(nb32) * kVerifyW2Q8BlockBytes;
}

VW2_HD inline constexpr std::size_t verify_w2_q8_0_block_offset(
    int n_row, int nb32, int ib) noexcept {
  return (static_cast<std::size_t>(n_row) * static_cast<std::size_t>(nb32) +
          static_cast<std::size_t>(ib)) *
         kVerifyW2Q8BlockBytes;
}

VW2_HD inline constexpr void verify_w2_splitk_range(
    int nb32, int sk, int split_k, int& b_beg, int& b_end) noexcept {
  b_beg = (nb32 * sk) / split_k;
  b_end = (nb32 * (sk + 1)) / split_k;
}

VW2_HD inline constexpr int verify_w2_swa_k_start(int pos, int is_swa, int swa_window) noexcept {
  return (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;
}

VW2_HD inline constexpr int verify_w2_ring_slot(int kp, int is_swa, int kv_cap) noexcept {
  if (!is_swa) return kp;
  const int r = kp % kv_cap;
  return (r < 0) ? (r + kv_cap) : r;
}

VW2_HD inline constexpr int verify_w2_ring_step(int slot, int kv_cap) noexcept {
  const int next = slot + 1;
  return (next >= kv_cap) ? 0 : next;
}

// Static KFD IBs choose a block width once per request. Keep short prompts
// on a single wave to avoid extra reductions and LDS synchronization.
inline constexpr int kAttentionWaves = 4;
inline constexpr int kSplitMinKeys = 512;
inline constexpr unsigned attention_threads(std::size_t prompt_size) noexcept {
  return prompt_size < kSplitMinKeys ? 32u : 32u * kAttentionWaves;
}

struct AttentionRange { int begin, count; };

VW2_HD inline constexpr AttentionRange attention_partition(int count, int wave, int waves) noexcept {
  const int begin = wave * count / waves;
  return {begin, (wave + 1) * count / waves - begin};
}

// Partition logical positions, independent of which round produced the KV.
// The final wave owns the entire tree suffix (<=16 keys). It processes those
// nodes immediately after its committed keys, before the cross-wave merge.
static_assert(kSplitMinKeys / kAttentionWaves >= 16);
VW2_HD inline constexpr AttentionRange attention_prefix_partition(
    int prefix, int suffix, int wave, int waves) noexcept {
  const auto full = attention_partition(prefix + suffix, wave, waves);
  return {full.begin, full.count - (wave == waves - 1 ? suffix : 0)};
}

// Split at the physical ring boundary, then compute independent scores
// and load values ahead of the serial softmax. No reassociation of keys.
// A zero capacity denotes a linear, contiguous global prefix.
template<int Tile, class Value, class Score, class Load, class Update>
VW2_HD inline __attribute__((always_inline)) void ordered_kv_prefix(
    int start, int count, int capacity, Score score, Load load, Update update) {
  static_assert(Tile > 0);
  int slot = capacity ? start % capacity : start;
  while (count > 0) {
    const int span = capacity && capacity - slot < count ? capacity - slot : count;
    const int end = slot + span;
    for (; slot + Tile <= end; slot += Tile) {
      decltype(score(0)) scores[Tile];
      Value values[Tile];
#if defined(__clang__)
#pragma unroll
#endif
      for (int j = 0; j < Tile; ++j) {
        values[j] = load(slot + j);
        scores[j] = score(slot + j);
      }
#if defined(__clang__)
#pragma unroll
#endif
      for (int j = 0; j < Tile; ++j) update(scores[j], values[j]);
    }
    for (; slot < end; ++slot) update(score(slot), load(slot));
    count -= span;
    slot = 0;
  }
}

VW2_HD inline constexpr int verify_w2_q_head_from_wave(int block_x, int lane) noexcept {
  return block_x * kVerifyW2QHeadsPerWave + (lane >> 4);
}

VW2_HD inline constexpr int verify_w2_kvh_from_qh(int qh) noexcept {
  return qh >> 4;
}

// Element offset (in uint16_t units) for a 128-bit uint4 (8x FP16) KV ring load.
// Every offset is a multiple of 8 uint16_t = 16 bytes (naturally uint4-aligned
// when k_cache/v_cache are 16-byte aligned).
VW2_HD inline constexpr std::size_t verify_w2_kv_vec4_offset(
    int slot, int kvh, int sub_lane) noexcept {
  return (static_cast<std::size_t>(slot) * static_cast<std::size_t>(kVerifyW2NumKvHeads) +
          static_cast<std::size_t>(kvh)) *
             static_cast<std::size_t>(kVerifyW2HeadDim) +
         static_cast<std::size_t>(sub_lane & 15) * 8ULL;
}

// Exact IEEE-754 binary16 -> binary32 conversion for host unit tests.
inline float verify_w2_f16_to_f32_host(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
  const uint32_t exp = (h >> 10) & 0x1FU;
  const uint32_t mant = h & 0x03FFU;
  uint32_t f_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      f_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      f_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31U) {
    f_bits = sign | 0x7F800000U | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

// Round-to-nearest-even binary32 -> binary16 conversion for host unit tests.
inline uint16_t verify_w2_f32_to_f16_host(float f) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
  uint32_t mant = bits & 0x007FFFFFU;
  if (exp > 15) {
    if (exp == 128 && mant != 0U) {
      return static_cast<uint16_t>(sign | 0x7E00U);  // NaN
    }
    return static_cast<uint16_t>(sign | 0x7C00U);  // Inf
  }
  if (exp >= -14) {
    const uint32_t round_bit = 0x00001000U;
    const uint32_t sticky = mant & 0x00000FFFU;
    const uint32_t h_mant = mant >> 13;
    const bool round_up = ((mant & round_bit) != 0U) && (sticky != 0U || (h_mant & 1U) != 0U);
    uint32_t out_exp = static_cast<uint32_t>(exp + 15);
    uint32_t out_mant = h_mant + (round_up ? 1U : 0U);
    if (out_mant == 0x0400U) {
      out_mant = 0U;
      ++out_exp;
      if (out_exp >= 31U) return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (out_exp << 10) | out_mant);
  }
  if (exp < -24) return sign;  // Underflow to signed zero
  mant |= 0x00800000U;
  const int shift = -14 - exp;
  const uint32_t h_mant = mant >> (shift + 13);
  const uint32_t rem = mant & ((1U << (shift + 13)) - 1U);
  const uint32_t half = 1U << (shift + 12);
  const bool round_up = rem > half || (rem == half && (h_mant & 1U) != 0U);
  return static_cast<uint16_t>(sign | (h_mant + (round_up ? 1U : 0U)));
}

#ifdef STRATA_ENABLE_HIP

namespace detail {

using vw2_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using vw2_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float vw2_warp_sum16(float v) {
#pragma unroll
  for (int o = 8; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 16);
  }
  return v;
}

__device__ __forceinline__ vw2_half16_t vw2_shfl_xor16_half16(vw2_half16_t v) {
  union {
    vw2_half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

__device__ __forceinline__ vw2_half16_t vw2_load_a_frag_global(
    const uint16_t* X, int gm, int M, int K, int k_off) {
  union {
    vw2_half16_t h;
    uint4 u[2];
  } tmp;
  if (gm < M) {
    const uint4* p = reinterpret_cast<const uint4*>(
        X + static_cast<size_t>(gm) * static_cast<size_t>(K) + k_off);
    tmp.u[0] = p[0];
    tmp.u[1] = p[1];
  } else {
    tmp.u[0] = {0u, 0u, 0u, 0u};
    tmp.u[1] = {0u, 0u, 0u, 0u};
  }
  return tmp.h;
}

__device__ __forceinline__ vw2_half16_t vw2_dequant_q8_0_half16(
    const uint8_t* blk, int is_hi) {
  uint16_t d_bits;
  memcpy(&d_bits, blk, 2);
  const float d_raw = __half2float(__ushort_as_half(d_bits)); const float d = isfinite(d_raw) ? d_raw : 0.0f;
  const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + is_hi * 16);
  vw2_half16_t b_own;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    b_own[j] = static_cast<_Float16>(d * static_cast<float>(qs[j]));
  }
  return b_own;
}

__device__ __forceinline__ float vw2_dot_f32_h2x4(
    const float* q, const uint4& kv) {
  const __half2 h0 = *reinterpret_cast<const __half2*>(&kv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&kv.y);
  const __half2 h2 = *reinterpret_cast<const __half2*>(&kv.z);
  const __half2 h3 = *reinterpret_cast<const __half2*>(&kv.w);
  float dot = q[0] * __half2float(__low2half(h0)) + q[1] * __half2float(__high2half(h0));
  dot = fmaf(q[2], __half2float(__low2half(h1)), dot);
  dot = fmaf(q[3], __half2float(__high2half(h1)), dot);
  dot = fmaf(q[4], __half2float(__low2half(h2)), dot);
  dot = fmaf(q[5], __half2float(__high2half(h2)), dot);
  dot = fmaf(q[6], __half2float(__low2half(h3)), dot);
  dot = fmaf(q[7], __half2float(__high2half(h3)), dot);
  return dot;
}

__device__ __forceinline__ void vw2_axpy_p_h2x4(
    float p, const uint4& kv, float* o) {
  const __half2 h0 = *reinterpret_cast<const __half2*>(&kv.x);
  const __half2 h1 = *reinterpret_cast<const __half2*>(&kv.y);
  const __half2 h2 = *reinterpret_cast<const __half2*>(&kv.z);
  const __half2 h3 = *reinterpret_cast<const __half2*>(&kv.w);
  o[0] = fmaf(p, __half2float(__low2half(h0)), o[0]);
  o[1] = fmaf(p, __half2float(__high2half(h0)), o[1]);
  o[2] = fmaf(p, __half2float(__low2half(h1)), o[2]);
  o[3] = fmaf(p, __half2float(__high2half(h1)), o[3]);
  o[4] = fmaf(p, __half2float(__low2half(h2)), o[4]);
  o[5] = fmaf(p, __half2float(__high2half(h2)), o[5]);
  o[6] = fmaf(p, __half2float(__low2half(h3)), o[6]);
  o[7] = fmaf(p, __half2float(__high2half(h3)), o[7]);
}

}  // namespace detail

// ============================================================================
// 1. Fused W_k + W_v Q8_0 WMMA Split-K GEMM (M<=16, N=256 each, K=6656)
//    Reads X[M, K] ONCE per K-block into VGPRs (a0, a1) and computes both
//    Y_k = X @ W_k^T and Y_v = X @ W_v^T in a single kernel launch.
//    Grid: (ceil(N / 16), split_k), Block: 32 (1 Wave32), LDS: 0 B, SCR: 0 B.
// ============================================================================
__global__ void __launch_bounds__(32) gemm_wmma_q8_0_kv_pair_splitk_kernel(
    const uint8_t* __restrict__ W_k,
    const uint8_t* __restrict__ W_v,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y_k,
    float* __restrict__ Y_v,
    int M, int N, int K, int split_k) {
  const int lane = threadIdx.x;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int n_row = blockIdx.x * 16 + lane16;
  if (n_row >= N) return;

  const int nb32 = K >> 5;
  const int sk = blockIdx.y;
  int b_beg = 0;
  int b_end = 0;
  verify_w2_splitk_range(nb32, sk, split_k, b_beg, b_end);

  const std::size_t row_off = static_cast<std::size_t>(n_row) * verify_w2_q8_0_row_bytes(nb32);
  const uint8_t* wk_row = W_k + row_off;
  const uint8_t* wv_row = W_v + row_off;

  detail::vw2_float8_t acc_k = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  detail::vw2_float8_t acc_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int ib = b_beg; ib < b_end; ++ib) {
    // Load X tile ONCE for both W_k and W_v (256-bit direct L1/L2/MALL loads).
    const detail::vw2_half16_t a0 = detail::vw2_load_a_frag_global(X, lane16, M, K, ib * 32);
    const detail::vw2_half16_t a1 = detail::vw2_load_a_frag_global(X, lane16, M, K, ib * 32 + 16);

    // K projection
    const uint8_t* blk_k = wk_row + static_cast<std::size_t>(ib) * kVerifyW2Q8BlockBytes;
    const detail::vw2_half16_t bk_own = detail::vw2_dequant_q8_0_half16(blk_k, is_hi);
    const detail::vw2_half16_t bk_oth = detail::vw2_shfl_xor16_half16(bk_own);
    acc_k = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bk_oth : bk_own, acc_k);
    acc_k = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bk_own : bk_oth, acc_k);

    // V projection (reuses a0, a1 from VGPRs)
    const uint8_t* blk_v = wv_row + static_cast<std::size_t>(ib) * kVerifyW2Q8BlockBytes;
    const detail::vw2_half16_t bv_own = detail::vw2_dequant_q8_0_half16(blk_v, is_hi);
    const detail::vw2_half16_t bv_oth = detail::vw2_shfl_xor16_half16(bv_own);
    acc_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bv_oth : bv_own, acc_v);
    acc_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bv_own : bv_oth, acc_v);
  }

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    if (gm < M) {
      const std::size_t out_idx =
          static_cast<std::size_t>(gm) * static_cast<std::size_t>(N) +
          static_cast<std::size_t>(n_row);
      if (split_k == 1) {
        Y_k[out_idx] = acc_k[vg];
        Y_v[out_idx] = acc_v[vg];
      } else {
        atomicAdd(&Y_k[out_idx], acc_k[vg]);
        atomicAdd(&Y_v[out_idx], acc_v[vg]);
      }
    }
  }
}

inline void launch_gemm_wmma_q8_0_kv_pair(
    const uint8_t* d_wk_q8_0,
    const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16,
    float* d_yk_f32,
    float* d_yv_f32,
    int M, int N, int K,
    int split_k,
    hipStream_t stream,
    bool zero_outputs = true) {
  if (!d_wk_q8_0 || !d_wv_q8_0 || !d_x_f16 || !d_yk_f32 || !d_yv_f32 ||
      M <= 0 || M > 16 || N <= 0 || K < 32 || (K & 31) != 0) {
    return;
  }
  if (split_k < 1) split_k = 1;
  if (split_k > 1 && zero_outputs) {
    const std::size_t bytes =
        static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
    (void)hipMemsetAsync(d_yk_f32, 0, bytes, stream);
    (void)hipMemsetAsync(d_yv_f32, 0, bytes, stream);
  }
  dim3 grid((N + 15) / 16, split_k);
  gemm_wmma_q8_0_kv_pair_splitk_kernel<<<grid, 32, 0, stream>>>(
      d_wk_q8_0, d_wv_q8_0, d_x_f16, d_yk_f32, d_yv_f32, M, N, K, split_k);
}

// ============================================================================
// 2. Vectorized M<=16 GQA-16 SWA Verify Attention + Sigmoid Gate
//    Grid (16, M). Two adjacent Q-heads share one KV head per Wave32.
//    One wave handles short prefixes without LDS. Long tree requests use
//    four waves with LDS for the merge. Both use 128-bit vector loads.
// ============================================================================
// Merge after the last wave has consumed its tree suffix.
// The packed path uses base-2 scores and the two-head path uses natural scores.
// All waves enter the barrier. Only wave zero consumes LDS and writes outputs.
template<int Channels>
__device__ __forceinline__ bool merge_attention(float& m, float& sum, float (&out)[Channels]) {
  static_assert(Channels == 4 || Channels == 8);
  __shared__ float partial[kAttentionWaves - 1][Channels + 2][32];
  const int w = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (w != 0) {
    partial[w - 1][0][lane] = m;
    partial[w - 1][1][lane] = sum;
#pragma unroll
    for (int j = 0; j < Channels; ++j) partial[w - 1][j + 2][lane] = out[j];
  }
  __syncthreads();
  if (w != 0) return false;
  constexpr float scale = Channels == 4 ? 1.0f : 1.4426950408889634f;
#pragma unroll
  for (int i = 0; i < kAttentionWaves - 1; ++i) {
    const float other = partial[i][0][lane];
    const float weight = exp2f(-fabsf(m - other) * scale);
    const float a = other > m ? weight : 1.0f;
    const float b = other > m ? 1.0f : weight;
    m = fmaxf(m, other);
    sum = sum * a + partial[i][1][lane] * b;
#pragma unroll
    for (int j = 0; j < Channels; ++j)
      out[j] = out[j] * a + partial[i][j + 2][lane] * b;
  }
  return true;
}

template<bool Tree, bool CanSplit = false>
__device__ __forceinline__ void verify_vec4_attention(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    const uint16_t* tree_k, const uint16_t* tree_v,
    const int32_t* depth, const uint16_t* masks) {
  const int lane = threadIdx.x & 31;             // 0..31
  const int sub_lane = lane & 15;                // 0..15 (8 fp16/lane -> 128 dims)
  const int qh = verify_w2_q_head_from_wave(blockIdx.x, lane);  // 0..31
  const int kvh = verify_w2_kvh_from_qh(qh);     // 0..1 (paired Q-heads share kvh!)
  const int m = blockIdx.y;                      // 0..M-1

  if (kv_cap <= 0 || (is_swa && (swa_window <= 0 || kv_cap < swa_window))) return;
  int base = d_pos_ptr ? *d_pos_ptr : start_pos;
  if (base < 0) base = 0;
  if (!is_swa && base >= kv_cap) base = kv_cap - 1;
  int pos = base + (Tree ? depth[m] : m);
  if (!is_swa && pos >= kv_cap) pos = kv_cap - 1;
  const int k_start = verify_w2_swa_k_start(pos, is_swa, swa_window);

  const std::size_t q_off =
      (static_cast<std::size_t>(m) * static_cast<std::size_t>(kVerifyW2NumQHeads) +
       static_cast<std::size_t>(qh)) *
          static_cast<std::size_t>(kVerifyW2HeadDim) +
      static_cast<std::size_t>(sub_lane) * 8ULL;

  float q[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    q[j] = Q[q_off + j] * kVerifyW2AttnScale;
  }

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  auto read = [&](const uint16_t* cache, int slot) {
    return *reinterpret_cast<const uint4*>(cache + verify_w2_kv_vec4_offset(slot, kvh, sub_lane));
  };
  auto score = [&](uint4 k8) {
    return detail::vw2_warp_sum16(detail::vw2_dot_f32_h2x4(q, k8));
  };
  auto update = [&](float dot, uint4 v8) {
    if (isfinite(dot)) {
      const float new_max = fmaxf(m_max, dot);
      constexpr float kW2Log2E = 1.4426950408889634f;
      const float gap = -fabsf(dot - m_max) * kW2Log2E;
      const float weight = gap < -126.9f ? 0.0f : exp2f(gap);
      const float alpha = l_sum == 0.0f ? 0.0f : (dot > m_max ? weight : 1.0f);
      const float p = dot > m_max ? 1.0f : weight;
      l_sum = l_sum * alpha + p;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[j] *= alpha;
      }
      m_max = new_max;

      detail::vw2_axpy_p_h2x4(p, v8, o);
    }
  };
  const int count = (Tree ? base : pos + 1) - k_start;
  const int suffix = Tree ? pos + 1 - base : 0;
  const bool split = CanSplit && count + suffix >= kSplitMinKeys;
  const int wave = CanSplit ? threadIdx.x >> 5 : 0;
  if (!split && wave) return;
  const int waves = split ? kAttentionWaves : 1;
  const auto part = attention_prefix_partition(count, suffix, wave, waves);
  ordered_kv_prefix<8, uint4>(k_start + part.begin, part.count, is_swa ? kv_cap : 0,
      [&](int slot) { return score(read(k_cache, slot)); },
      [&](int slot) { return read(v_cache, slot); }, update);
  if constexpr (Tree) {
    const unsigned node_mask = gridDim.y >= 32 ? ~0u : (1u << gridDim.y) - 1u;
    unsigned active = wave == waves - 1 ? masks[m] & node_mask : 0;
    for (int kp = base; active && kp <= pos; ++kp) {
      const int node = __ffs(active) - 1;
      active &= active - 1;
      update(score(read(tree_k, node)), read(tree_v, node));
    }
    if (split && !merge_attention(m_max, l_sum, o)) return;
  }

  constexpr float kW2Log2E = 1.4426950408889634f;
  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float g = Gate[q_off + j];
    const float sig = !isfinite(g) ? 0.0f : ((g < -88.0f) ? 0.0f : ((g > 88.0f) ? 1.0f : (1.0f / (1.0f + exp2f(-g * kW2Log2E)))));
    const float y_raw = (o[j] * inv_l) * sig;
    const float y = isfinite(y_raw) ? y_raw : 0.0f;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

__global__ void __launch_bounds__(32) gqa16_swa_verify_vec4_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  verify_vec4_attention<false>(Q, Gate, k_cache, v_cache, out_f32, out_f16,
      start_pos, is_swa, swa_window, kv_cap, d_pos_ptr, nullptr, nullptr, nullptr, nullptr);
}

inline void launch_gqa16_swa_verify_vec4(
    const float* d_q,
    const float* d_gate,
    const uint16_t* d_k_cache,
    const uint16_t* d_v_cache,
    float* d_out_f32,
    uint16_t* d_out_f16,
    int M,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    hipStream_t stream,
    const int32_t* d_pos_ptr = nullptr) {
  if (M <= 0 || kv_cap <= 0 || (is_swa && swa_window <= 0) ||
      !d_q || !d_gate || !d_k_cache || !d_v_cache || (!d_out_f32 && !d_out_f16)) {
    return;
  }
  dim3 grid(kVerifyW2AttnGridX, M);
  gqa16_swa_verify_vec4_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
      start_pos, is_swa, swa_window, kv_cap, d_pos_ptr);
}

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::verify_w2

#undef VW2_HD
