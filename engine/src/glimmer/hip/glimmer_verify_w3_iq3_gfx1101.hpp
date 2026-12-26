#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_verify_w3_iq3_gfx1101.hpp
//
// Track 6 (Session 11 Part 17): Glimmer DFlash-2 Verify Wave-3 IQ3_XXS Split-K=2
// Zero-Memset + Fused Reduce/PostNorm/Residual/PreNorm Epilogue
// (RX 7800 XT gfx1101, Wave32, opt-in STRATA_GLIMMER_VERIFY_W3_IQ3=0|1, default 0).
//
// Measured baseline (docs/RX7800XT_MEASURED_LEDGER.md, Session 11 Part 3, lines 1347, 1355):
//   Muse Glimmer 1.5-30B DFlash-2 Code (84.16 tok/s):
//   verify = 54.53 ms/r (86.4% of round), dominated by IQ3_XXS REPACK16 GEMMs.
//   FFN_down (K=I>=16384, N=H=6656, M<=16) Split-K=2 issues:
//     - 52 hipMemsetAsync launches on d_bproj_[16, 6656] FP32 (22.15 MiB/round zero-fill)
//     - 52 atomicAdd-accumulated Split-K=2 GEMM passes
//     - 52 separate post_norm_res_next_norm_batched_f16 passes reading d_bproj_
//
// CONFIRMED TRAP (ledger line 1355 — DO NOT REPEAT):
//   NEVER add s_sign_mask[16] LDS LUT or `#pragma unroll 2` on ib32 inside
//   REPACK16 WMMA (regressed verify 54.53 -> 59.47 ms due to LDS bank conflicts
//   and reduced ILP). This header keeps branchless SWAR FP16x2 sign extraction
//   and full `#pragma unroll` on ib32.
//
// Design guarantees:
//   - Opt-in runtime selector STRATA_GLIMMER_VERIFY_W3_IQ3=0|1 (default: 0).
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture (caller supplies
//     pre-allocated d_part0 and d_part1 buffers sized [M_max, H] FP32 each).
//   - STRATA_KV_FP8=0 untouched.
//   - SCR = 0 B extra dynamic shared memory / scratch.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define VW3_HD __host__ __device__
#else
#define VW3_HD
#endif

namespace strata::glimmer::df2_hip::verify_w3_iq3 {

// --- Opt-in Env Selector: STRATA_GLIMMER_VERIFY_W3_IQ3=0|1 (default: 0) ---
inline bool verify_w3_iq3_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool verify_w3_iq3_enabled() noexcept {
  static const bool s_enabled = verify_w3_iq3_parse_env(std::getenv("STRATA_GLIMMER_VERIFY_W3_IQ3"));
  return s_enabled;
}

// --- Architectural & Sizing Constants ---
inline constexpr int32_t kSplitK = 2;
inline constexpr int32_t kDefaultH = 6656;
inline constexpr int32_t kDefaultMaxVerifyM = 16;
inline constexpr int32_t kNumLayers = 52;
inline constexpr int32_t kIq3BlockElems = 256;
inline constexpr std::size_t kIq3RawBlockBytes = 98ULL;
inline constexpr std::size_t kIq3Repack16TileBytes = 1568ULL;
inline constexpr std::size_t kExtraScratchBytes = 0ULL;  // SCR = 0 B

// Exact byte size per Split-K=2 partition buffer [M, H] FP32.
VW3_HD inline constexpr std::size_t verify_w3_part_bytes(int M, int H) noexcept {
  return static_cast<std::size_t>(M) * static_cast<std::size_t>(H) * sizeof(float);
}

// Exact Split-K=2 block range over nb = K / 256 IQ3_XXS super-blocks.
VW3_HD inline constexpr void verify_w3_splitk2_range(
    int nb, int sk, int& kb_beg, int& kb_end) noexcept {
  kb_beg = (nb * sk) / kSplitK;
  kb_end = (nb * (sk + 1)) / kSplitK;
}

// Select whether FFN_down Split-K=2 zero-memset path applies.
VW3_HD inline constexpr bool verify_w3_eligible(
    int M, int N, int K, bool has_loras) noexcept {
  return (!has_loras) && (M >= 1) && (M <= kDefaultMaxVerifyM) &&
         (K >= 16384) && (N <= 8192) && ((K & 255) == 0);
}

// IEEE-754 float32 -> float16 (round-to-nearest-even) for host/device parity checks.
VW3_HD inline uint16_t vw3_f32_to_f16_bits(float f) noexcept {
#ifdef STRATA_ENABLE_HIP
  return __half_as_ushort(__float2half(f));
#else
  uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(x));
  const uint32_t sign = (x >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - exp);
    uint32_t half_m = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);
    if (rem > halfway || (rem == halfway && (half_m & 1u) != 0u)) {
      ++half_m;
    }
    return static_cast<uint16_t>(sign | half_m);
  }
  if (exp >= 31) {
    if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
      return static_cast<uint16_t>(sign | 0x7E00u);  // quiet NaN
    }
    return static_cast<uint16_t>(sign | 0x7C00u);    // +/- inf
  }
  uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u)) {
    ++h;
  }
  return static_cast<uint16_t>(h);
#endif
}

// Host-side reference helper for Split-K=2 zero-memset accumulation parity checks.
inline void iq3xxs_splitk2_partition_host_ref(
    const float* partial_sk0,
    const float* partial_sk1,
    float* out_part0,
    float* out_part1,
    int M, int N) noexcept {
  const std::size_t elems = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
  std::memcpy(out_part0, partial_sk0, elems * sizeof(float));
  std::memcpy(out_part1, partial_sk1, elems * sizeof(float));
}

// Host-side reference for fused reduce(d_part0 + d_part1) + post_norm + residual + next_norm.
inline void ffndown_reduce_postnorm_res_prenorm_host_ref(
    float* res,
    const float* part0,
    const float* part1,
    const float* w_post,
    const float* w_next,
    float* norm_f32,
    uint16_t* norm_f16,
    int M, int H, float eps_post, float eps_next) noexcept {
  for (int m = 0; m < M; ++m) {
    float* r_row = res + static_cast<std::size_t>(m) * H;
    const float* p0_row = part0 + static_cast<std::size_t>(m) * H;
    const float* p1_row = part1 + static_cast<std::size_t>(m) * H;
    float* n32 = norm_f32 ? (norm_f32 + static_cast<std::size_t>(m) * H) : nullptr;
    uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<std::size_t>(m) * H) : nullptr;

    float ss1 = 0.0f;
    for (int i = 0; i < H; ++i) {
      const float v = p0_row[i] + p1_row[i];
      ss1 += v * v;
    }
    const float inv1 = 1.0f / std::sqrt(ss1 / static_cast<float>(H) + eps_post);

    float ss2 = 0.0f;
    for (int i = 0; i < H; ++i) {
      const float v = p0_row[i] + p1_row[i];
      const float nr = r_row[i] + v * inv1 * w_post[i];
      r_row[i] = nr;
      ss2 += nr * nr;
    }
    if (w_next != nullptr && (n32 != nullptr || n16 != nullptr)) {
      const float inv2 = 1.0f / std::sqrt(ss2 / static_cast<float>(H) + eps_next);
      for (int i = 0; i < H; ++i) {
        const float y = r_row[i] * inv2 * w_next[i];
        if (n32 != nullptr) n32[i] = y;
        if (n16 != nullptr) n16[i] = vw3_f32_to_f16_bits(y);
      }
    }
  }
}

#ifdef STRATA_ENABLE_HIP

using vw3_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using vw3_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float vw3_warp_sum32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor(v, offset, 32);
  }
  return v;
}

__device__ __forceinline__ uint2 vw3_pack_grid_u32_to_h2(uint32_t g) {
  const float f0 = static_cast<float>(g & 0xFFU);
  const float f1 = static_cast<float>((g >> 8) & 0xFFU);
  const float f2 = static_cast<float>((g >> 16) & 0xFFU);
  const float f3 = static_cast<float>((g >> 24) & 0xFFU);
  const __half2 h01 = __floats2half2_rn(f0, f1);
  const __half2 h23 = __floats2half2_rn(f2, f3);
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&h01);
  res.y = *reinterpret_cast<const uint32_t*>(&h23);
  return res;
}

// Branchless SWAR FP16x2 sign-mask extraction (NO s_sign_mask[16] LDS LUT!).
__device__ __forceinline__ void vw3_dequant_iq3xxs_8_h2_apply(
    uint2 g1, uint2 g2, uint32_t sg, __half2 db2, __half2* __restrict__ out_h2) {
  const uint32_t m0 = ((sg & 0x01U) << 15) | ((sg & 0x02U) << 30);
  const uint32_t m1 = ((sg & 0x04U) << 13) | ((sg & 0x08U) << 28);
  const uint32_t m2 = ((sg & 0x10U) << 11) | ((sg & 0x20U) << 26);
  const uint32_t m3 = ((sg & 0x40U) <<  9) | ((sg & 0x80U) << 24);

  const uint32_t x0 = g1.x ^ m0;
  const uint32_t x1 = g1.y ^ m1;
  const uint32_t x2 = g2.x ^ m2;
  const uint32_t x3 = g2.y ^ m3;

  out_h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&x0), db2);
  out_h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&x1), db2);
  out_h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&x2), db2);
  out_h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&x3), db2);
}

__device__ __forceinline__ vw3_half16_t vw3_dequant_iq3xxs_16_h2_u32(
    uint32_t q3_half, uint32_t aux32, float db, int is_hi, const uint2* s_grid_h2) {
  const __half2 db2 = __half2half2(__float2half(db));
  union {
    vw3_half16_t h;
    __half2 h2[8];
  } out;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    vw3_dequant_iq3xxs_8_h2_apply(
        s_grid_h2[(q3_half >> (sub * 16 + 0)) & 0xFFU],
        s_grid_h2[(q3_half >> (sub * 16 + 8)) & 0xFFU],
        sg, db2, &out.h2[sub * 4]);
  }
  return out.h;
}

__device__ __forceinline__ vw3_half16_t vw3_dequant_iq3xxs_16_h2(
    const uint8_t* q3_ib, uint32_t aux32, float db, int is_hi, const uint2* s_grid_h2) {
  const __half2 db2 = __half2half2(__float2half(db));
  union {
    vw3_half16_t h;
    __half2 h2[8];
  } out;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    vw3_dequant_iq3xxs_8_h2_apply(
        s_grid_h2[q3_ib[2 * l]], s_grid_h2[q3_ib[2 * l + 1]], sg, db2, &out.h2[sub * 4]);
  }
  return out.h;
}

__device__ __forceinline__ vw3_half16_t vw3_shfl_xor16_half16(vw3_half16_t v) {
  union {
    vw3_half16_t h;
    uint32_t u[8];
  } in, out;
  in.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    out.u[i] = __shfl_xor(in.u[i], 16, 32);
  }
  return out.h;
}

__device__ __forceinline__ vw3_half16_t vw3_load_a_frag_lds(const _Float16* ptr) {
  vw3_half16_t a;
  *reinterpret_cast<uint4*>(&a) = *reinterpret_cast<const uint4*>(ptr);
  *reinterpret_cast<uint4*>(reinterpret_cast<uint32_t*>(&a) + 4) =
      *reinterpret_cast<const uint4*>(ptr + 8);
  return a;
}

__device__ __forceinline__ vw3_half16_t vw3_load_a_frag_global(
    const uint16_t* X, int gm, int M, int K, int k_off) {
  vw3_half16_t a = {};
  if (gm < M) {
    const uint16_t* ptr = X + static_cast<size_t>(gm) * K + k_off;
    *reinterpret_cast<uint4*>(&a) = *reinterpret_cast<const uint4*>(ptr);
    *reinterpret_cast<uint4*>(reinterpret_cast<uint32_t*>(&a) + 4) =
        *reinterpret_cast<const uint4*>(ptr + 8);
  }
  return a;
}

template <bool WAVE_COPY>
__device__ __forceinline__ int vw3_iq3_grid_copy_idx(int lane, int wave) {
  return WAVE_COPY ? (wave & 3) : (lane & 3);
}

// ============================================================================
// Kernel 1: iq3xxs_ffndown_splitk2_nomemset_kernel
//   2-way Split-K (blockIdx.z in {0, 1}) where:
//     sk == 0 writes directly to d_part0[gm * N + n_row]
//     sk == 1 writes directly to d_part1[gm * N + n_row]
//   ZERO hipMemsetAsync, ZERO atomicAdd, ZERO s_sign_mask[16] LDS LUT.
//   Grid: dim3((N + 63) / 64, 1, 2), Block: 128 threads (4 waves).
// ============================================================================
template <int M_TILES, bool REPACK16 = true, bool NOBANK = false, bool SKEW = true,
          bool WAVE_COPY = false, bool DIRECT_A = false>
__global__ void __launch_bounds__(128) iq3xxs_ffndown_splitk2_nomemset_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ iq3xxs_grid_ptr,
    float* __restrict__ d_part0,
    float* __restrict__ d_part1,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[DIRECT_A ? 1 : BM][DIRECT_A ? 1 : X_STRIDE];
  constexpr int GRID_COPIES = NOBANK ? 4 : 1;
  constexpr int GRID_STRIDE = (NOBANK && SKEW) ? 258 : 256;
  __shared__ uint2 s_grid_h2_4x[GRID_COPIES][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int copy_idx = vw3_iq3_grid_copy_idx<WAVE_COPY>(lane, wave);
  const uint2 g0 = vw3_pack_grid_u32_to_h2(iq3xxs_grid_ptr[tid]);
  const uint2 g1 = vw3_pack_grid_u32_to_h2(iq3xxs_grid_ptr[tid + 128]);
#pragma unroll
  for (int c = 0; c < GRID_COPIES; ++c) {
    s_grid_h2_4x[c][tid] = g0;
    s_grid_h2_4x[c][tid + 128] = g1;
  }
  if constexpr (DIRECT_A) {
    __syncthreads();
  }

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  int kb_beg = 0;
  int kb_end = 0;
  verify_w3_splitk2_range(nb, sk, kb_beg, kb_end);

  const bool tile_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && tile_valid) ? (W + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && tile_valid) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  vw3_float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int k_base = kb * 256;
    if constexpr (!DIRECT_A) {
      for (int idx = tid; idx < BM * 32; idx += 128) {
        const int mr = idx >> 5;
        const int kc = (idx & 31) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) {
          v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
        }
        *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
      }
      __syncthreads();
    }

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1568ULL;
        const float d_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = sc_arr[ib32 * 16 + lane16];
          const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          const vw3_half16_t b_own = vw3_dequant_iq3xxs_16_h2_u32(
              q3_half, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? (copy_idx & 3) : 0]);
          const vw3_half16_t b_oth = vw3_shfl_xor16_half16(b_own);
          const vw3_half16_t b0 = is_hi ? b_oth : b_own;
          const vw3_half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const vw3_half16_t a0 = DIRECT_A
                ? vw3_load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32)
                : vw3_load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const vw3_half16_t a1 = DIRECT_A
                ? vw3_load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + 16)
                : vw3_load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      const float d_raw = __half2float(__ushort_as_half(d_bits));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const uint8_t* q3 = blk + 2;
      const uint8_t* sc_ptr = blk + 66;
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, sc_ptr + ib32 * 4, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const vw3_half16_t b_own = vw3_dequant_iq3xxs_16_h2(
            q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? copy_idx : 0]);
        const vw3_half16_t b_oth = vw3_shfl_xor16_half16(b_own);
        const vw3_half16_t b0 = is_hi ? b_oth : b_own;
        const vw3_half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const vw3_half16_t a0 = DIRECT_A
              ? vw3_load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32)
              : vw3_load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
          const vw3_half16_t a1 = DIRECT_A
              ? vw3_load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + 16)
              : vw3_load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
        }
      }
    }
    if constexpr (!DIRECT_A) {
      __syncthreads();
    }
  }

  // Direct non-atomic partition store (zero hipMemsetAsync, zero atomicAdd).
  if (n_row < N) {
    float* __restrict__ out_part = (sk == 0) ? d_part0 : d_part1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          out_part[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
        }
      }
    }
  }
}

// ============================================================================
// Kernel 2: ffndown_reduce_postnorm_res_prenorm_w3_kernel
//   Single fused epilogue:
//     sub[i] = d_part0[i] + d_part1[i]   (summed in registers, NO d_bproj_!)
//     post_ffn_norm(sub) -> add residual into d_bx_ -> next_attn_norm -> d_bnorm_f16_
//   Grid: M, Block: 256 threads.
// ============================================================================
__global__ void __launch_bounds__(256) ffndown_reduce_postnorm_res_prenorm_w3_kernel(
    float* __restrict__ res,
    const float* __restrict__ d_part0,
    const float* __restrict__ d_part1,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int H, float eps_post, float eps_next) {
  if (H <= 0 || res == nullptr || d_part0 == nullptr || d_part1 == nullptr || w_post == nullptr) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* p0_row = d_part0 + static_cast<size_t>(m) * H;
  const float* p1_row = d_part1 + static_cast<size_t>(m) * H;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;

  __shared__ float s_red[32];
  float ss1 = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = p0_row[i] + p1_row[i];
    ss1 += v * v;
  }
  ss1 = vw3_warp_sum32(ss1);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss1;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float tot1 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = vw3_warp_sum32(tot1);
  if (tid == 0) {
    const float raw1 = tot1 / static_cast<float>(H) + eps_post;
    s_red[0] = isfinite(raw1) ? rsqrtf(fmaxf(raw1, 1.0e-12f)) : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];

  float ss2 = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = p0_row[i] + p1_row[i];
    const float nr = r_row[i] + v * inv1 * w_post[i];
    r_row[i] = nr;
    ss2 += nr * nr;
  }
  if (w_next == nullptr || (n32 == nullptr && n16 == nullptr)) {
    return;
  }
  ss2 = vw3_warp_sum32(ss2);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss2;
  __syncthreads();
  float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = vw3_warp_sum32(tot2);
  if (tid == 0) {
    const float raw2 = tot2 / static_cast<float>(H) + eps_next;
    s_red[0] = isfinite(raw2) ? rsqrtf(fmaxf(raw2, 1.0e-12f)) : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  for (int i = tid; i < H; i += blockDim.x) {
    const float y = r_row[i] * inv2 * w_next[i];
    if (n32) n32[i] = y;
    if (n16) n16[i] = __half_as_ushort(__float2half(y));
  }
}

// Launch wrappers (zero hipMemsetAsync, zero hipMalloc).
inline void launch_iq3xxs_ffndown_splitk2_nomemset(
    const uint8_t* d_w_iq3xxs,
    const uint16_t* d_x_f16,
    const uint32_t* d_iq3xxs_grid,
    float* d_part0,
    float* d_part1,
    int M, int N, int K,
    hipStream_t stream,
    bool repacked16,
    bool nobank,
    bool skew,
    bool wave_copy,
    bool direct_a) {
  if (!d_w_iq3xxs || !d_x_f16 || !d_iq3xxs_grid || !d_part0 || !d_part1 || M <= 0 || M > kDefaultMaxVerifyM || N <= 0 || K < kIq3BlockElems || (K & 255) != 0) return;
  dim3 grid((N + 63) / 64, 1, kSplitK);
  if (repacked16) {
    if (nobank) {
      if (skew) {
        if (wave_copy) {
          if (direct_a) {
            iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, true, true, true, true>
                <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
          } else {
            iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, true, true, true, false>
                <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
          }
        } else {
          if (direct_a) {
            iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, true, true, false, true>
                <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
          } else {
            iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, true, true, false, false>
                <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
          }
        }
      } else {
        iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, true, false, false, false>
            <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
      }
    } else {
      iq3xxs_ffndown_splitk2_nomemset_kernel<1, true, false, false, false, false>
          <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
    }
  } else {
    iq3xxs_ffndown_splitk2_nomemset_kernel<1, false, false, false, false, false>
        <<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_iq3xxs_grid, d_part0, d_part1, M, N, K);
  }
}

inline void launch_ffndown_reduce_postnorm_res_prenorm_w3(
    float* d_res_f32,
    const float* d_part0,
    const float* d_part1,
    const float* d_w_post,
    const float* d_w_next,
    float* d_norm_f32,
    uint16_t* d_norm_f16,
    int M, int H, float eps_post, float eps_next,
    hipStream_t stream) {
  if (M <= 0 || H <= 0 || !d_res_f32 || !d_part0 || !d_part1 || !d_w_post) return;
  ffndown_reduce_postnorm_res_prenorm_w3_kernel<<<M, 256, 0, stream>>>(
      d_res_f32, d_part0, d_part1, d_w_post, d_w_next, d_norm_f32, d_norm_f16,
      H, eps_post, eps_next);
}

#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::verify_w3_iq3
