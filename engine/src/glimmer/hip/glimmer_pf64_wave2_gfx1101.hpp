#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 6 Wave-2 PF64 WMMA IQ3_XXS Prefill (gfx1101)
//
// Opt-in switch: STRATA_GLIMMER_PF64_W2=0|1 (default 0 for safe silicon A/B)
// Optional BN  : STRATA_GLIMMER_PF64_W2_BN=16|32|64 (default 64; 32 doubles WG
//                count across 60 CUs when N=4096 at chunk_sz=64!)
//
// Architectural fixes over legacy gemm_wmma_iq3xxs_pf64_kernel:
//   1. Skewed 4-copy [4][258] uint2 IQ3_XXS LUT (8,256 B LDS) matching Part 6
//      instead of single-copy unskewed [256] (eliminates random bank stalls).
//   2. Double-buffered s_X[2][64][40] at BK=32 (10,240 B LDS, 1 ib32 per stage)
//      with software-pipelined global uint4 X + aux32/q3_half register prefetch.
//      Total LDS = 18,496 B (18.06 KiB <= 24 KiB budget, 3 WGs/CU headroom).
//   3. Single __syncthreads() per ib32 stage (zero trailing barrier on BN>=32;
//      zero WG barriers at all on BN=16 single-wave!).
//   4. Fused pair (Q+Gate / LoRA Gate+Up) kernel for M>=48 (1 launch instead
//      of 2 sequential PF64 launches -> 2x CU occupancy at chunk_sz=64, N=4096).
//   5. Flexible BN={16,32,64} while preserving BM=64 (zero extra VRAM scratch).
//
// Constraints honored:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - Target: SCR = 0 B, VGPR <= 192, LDS <= 24 KiB, STRATA_KV_FP8=0
// ============================================================================

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip::pf64_w2 {

// --- Tile & Shared Memory Layout Constants (host + device) ------------------
inline constexpr int kBM = 64;
inline constexpr int kBK = 32;            // Matches 1 IQ3_XXS ib32 sub-block
inline constexpr int kXPad = 8;           // +8 halfs (16 B) avoids uint4 bank conflicts
inline constexpr int kXStride = kBK + kXPad;  // 40 halfs = 80 B/row

inline constexpr int kGridEntries = 256;
inline constexpr int kGridCopies = 4;
inline constexpr int kGridStride = 258;   // +2 uint2 skew -> bank phase +4/copy

inline constexpr int kIq3BlockBytes = 98;
inline constexpr int kIq3BlocksPerTile = 16;
inline constexpr int kIq3Tile16Bytes = kIq3BlockBytes * kIq3BlocksPerTile;  // 1568 B
inline constexpr int kIq3Tile16DOff = 0;     // uint16_t d_bits[16]     -> [0..31]
inline constexpr int kIq3Tile16AuxOff = 32;  // uint32_t aux32[8][16]   -> [32..543]
inline constexpr int kIq3Tile16Q3Off = 544;  // uint32_t q3_half[8][32] -> [544..1567]

inline constexpr int kNumBanks = 32;
inline constexpr int kMaxLdsBudgetBytes = 24 * 1024;  // 24,576 B hard cap

inline constexpr std::size_t kLdsBytesX =
    static_cast<std::size_t>(2) * kBM * kXStride * sizeof(uint16_t);  // 10,240 B
inline constexpr std::size_t kLdsBytesGrid =
    static_cast<std::size_t>(kGridCopies) * kGridStride * 8ULL;       //  8,256 B
inline constexpr std::size_t kTotalLdsBytes = kLdsBytesX + kLdsBytesGrid;  // 18,496 B

static_assert(kXStride % 8 == 0, "kXStride must be 16B (8 halfs) aligned for uint4");
static_assert(kLdsBytesX == 10240ULL, "Unexpected double-buffered s_X LDS size");
static_assert(kLdsBytesGrid == 8256ULL, "Unexpected skewed [4][258] uint2 LUT LDS size");
static_assert(kTotalLdsBytes == 18496ULL, "Unexpected total PF64 Wave-2 LDS size");
static_assert(kTotalLdsBytes <= kMaxLdsBudgetBytes, "PF64 Wave-2 exceeds 24 KiB LDS budget");

// --- Pure constexpr geometry / bank / layout helpers ------------------------
constexpr bool is_valid_bn(int bn) { return bn == 16 || bn == 32 || bn == 64; }

constexpr int threads_for_bn(int bn) {
  return (bn == 16) ? 32 : ((bn == 32) ? 64 : 128);
}

constexpr int waves_for_bn(int bn) {
  return bn / 16;
}

constexpr std::size_t raw_iq3xxs_offset(int row, int nb, int kb) {
  return (static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) +
          static_cast<std::size_t>(kb)) *
         static_cast<std::size_t>(kIq3BlockBytes);
}

constexpr std::size_t tile16_iq3xxs_offset(int grp, int nb, int kb) {
  return (static_cast<std::size_t>(grp) * static_cast<std::size_t>(nb) +
          static_cast<std::size_t>(kb)) *
         static_cast<std::size_t>(kIq3Tile16Bytes);
}

// Byte offset inside a 1,568 B REPACK16 tile for (row_in_tile, ib32, field)
constexpr std::size_t tile16_d_byte_off(int lane16) {
  return static_cast<std::size_t>(kIq3Tile16DOff) +
         static_cast<std::size_t>(lane16) * 2ULL;
}

constexpr std::size_t tile16_aux_byte_off(int ib32, int lane16) {
  return static_cast<std::size_t>(kIq3Tile16AuxOff) +
         static_cast<std::size_t>(ib32 * 16 + lane16) * 4ULL;
}

constexpr std::size_t tile16_q3_byte_off(int ib32, int is_hi, int lane16) {
  return static_cast<std::size_t>(kIq3Tile16Q3Off) +
         static_cast<std::size_t>(ib32 * 32 + is_hi * 16 + lane16) * 4ULL;
}

// RDNA3 32-bank (4 B/bank) index for s_grid_h2_4x[copy_idx][entry_idx].{x,y}
constexpr int lut_bank(int copy_idx, int entry_idx, int word_in_u2 = 0, int stride = kGridStride) {
  const int dword_idx = (copy_idx * stride + entry_idx) * 2 + word_in_u2;
  return dword_idx & (kNumBanks - 1);
}

// Expected bank phase shift between consecutive copies of the same entry
constexpr int lut_copy_bank_phase(int copy_idx, int stride = kGridStride) {
  return (copy_idx * stride * 2) & (kNumBanks - 1);
}

// Total X uint4 loads per k_tile (BM=64, BK=32 -> 64 * (32/8) = 256 uint4)
constexpr int x_uint4_per_tile() { return kBM * (kBK / 8); }

// --- Runtime environment switches (default OFF for safe silicon A/B) --------
inline bool pf64_w2_enabled() {
  static const bool s_enabled = []() {
    const char* env = std::getenv("STRATA_GLIMMER_PF64_W2");
    return (env != nullptr && env[0] == '1');
  }();
  return s_enabled;
}

inline int pf64_w2_bn() {
  static const int s_bn = []() {
    const char* env = std::getenv("STRATA_GLIMMER_PF64_W2_BN");
    if (env == nullptr || env[0] == '\0') return 64;
    const int v = std::atoi(env);
    return is_valid_bn(v) ? v : 64;
  }();
  return s_bn;
}

// --- HIP Device Kernels (gfx1101 FP16 WMMA, SCR = 0 B target) ---------------
#if defined(__HIPCC__)

namespace detail {

template <bool NT>
__device__ __forceinline__ uint16_t iq3_ld_u16(const uint16_t* p) {
  if constexpr (NT) return __builtin_nontemporal_load(p);
  else return *p;
}

template <bool NT>
__device__ __forceinline__ uint32_t iq3_ld_u32(const uint32_t* p) {
  if constexpr (NT) return __builtin_nontemporal_load(p);
  else return *p;
}

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint2 pack_grid_u32_to_h2(uint32_t g) {
  const __half2 h0 = __halves2half2(
      __float2half(static_cast<float>(g & 0xFFU)),
      __float2half(static_cast<float>((g >> 8) & 0xFFU)));
  const __half2 h1 = __halves2half2(
      __float2half(static_cast<float>((g >> 16) & 0xFFU)),
      __float2half(static_cast<float>((g >> 24) & 0xFFU)));
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&h0);
  res.y = *reinterpret_cast<const uint32_t*>(&h1);
  return res;
}

__device__ __forceinline__ void dequant_iq3xxs_8_h2_apply(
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

__device__ __forceinline__ half16_t dequant_iq3xxs_16_h2_u32(
    uint32_t q3_half, uint32_t aux32, float db, int is_hi, const uint2* s_grid_h2) {
  const __half2 db2 = __half2half2(__float2half(db));
  union {
    half16_t h;
    __half2 h2[8];
  } out;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    dequant_iq3xxs_8_h2_apply(
        s_grid_h2[(q3_half >> (sub * 16 + 0)) & 0xFFU],
        s_grid_h2[(q3_half >> (sub * 16 + 8)) & 0xFFU],
        sg, db2, &out.h2[sub * 4]);
  }
  return out.h;
}

__device__ __forceinline__ half16_t shfl_xor16_half16(half16_t v) {
  union {
    half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

__device__ __forceinline__ half16_t load_a_frag_lds(const _Float16* s_row) {
  const uint4* p = reinterpret_cast<const uint4*>(s_row);
  union {
    half16_t h;
    uint4 u[2];
  } tmp;
  tmp.u[0] = p[0];
  tmp.u[1] = p[1];
  return tmp.h;
}

template <int THREADS>
__device__ __forceinline__ void stage_x_bk32_to_lds(
    _Float16 s_buf[kBM][kXStride],
    const uint16_t* __restrict__ X,
    int m_base, int M, int K, int k_base, int tid) {
  // 64 rows x 4 uint4/row = 256 uint4 total (2/thr @128, 4/thr @64, 8/thr @32)
  constexpr int kTotalU4 = x_uint4_per_tile();
#pragma unroll
  for (int idx = tid; idx < kTotalU4; idx += THREADS) {
    const int mr = idx >> 2;
    const int kc = (idx & 3) << 3;
    const int gm = m_base + mr;
    uint4 v = {0u, 0u, 0u, 0u};
    if (gm < M) {
      v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
    }
    *reinterpret_cast<uint4*>(&s_buf[mr][kc]) = v;
  }
}

template <int THREADS, int U4_PER_THR>
__device__ __forceinline__ void prefetch_x_bk32_regs(
    uint4 regs[U4_PER_THR],
    const uint16_t* __restrict__ X,
    int m_base, int M, int K, int k_base, int tid) {
#pragma unroll
  for (int i = 0; i < U4_PER_THR; ++i) {
    const int idx = tid + i * THREADS;
    const int mr = idx >> 2;
    const int kc = (idx & 3) << 3;
    const int gm = m_base + mr;
    uint4 v = {0u, 0u, 0u, 0u};
    if (gm < M) {
      v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
    }
    regs[i] = v;
  }
}

template <int THREADS, int U4_PER_THR>
__device__ __forceinline__ void store_x_bk32_regs(
    _Float16 s_buf[kBM][kXStride],
    const uint4 regs[U4_PER_THR],
    int tid) {
#pragma unroll
  for (int i = 0; i < U4_PER_THR; ++i) {
    const int idx = tid + i * THREADS;
    const int mr = idx >> 2;
    const int kc = (idx & 3) << 3;
    *reinterpret_cast<uint4*>(&s_buf[mr][kc]) = regs[i];
  }
}

template <int THREADS, bool SKEW>
__device__ __forceinline__ void init_skewed_grid_lut(
    uint2 s_grid_h2_4x[kGridCopies][SKEW ? kGridStride : kGridEntries],
    int tid) {
  for (int idx = tid; idx < kGridEntries; idx += THREADS) {
    const uint2 g = pack_grid_u32_to_h2(::iq3xxs_grid[idx]);
#pragma unroll
    for (int c = 0; c < kGridCopies; ++c) {
      s_grid_h2_4x[c][idx] = g;
    }
  }
}

template <int BN>
__device__ __forceinline__ void maybe_sync() {
  if constexpr (BN > 16) {
    __syncthreads();
  }
}

}  // namespace detail

// ----------------------------------------------------------------------------
// 1. Single REPACK16 PF64 Wave-2 WMMA IQ3_XXS GEMM (BM=64, BN={16,32,64}, BK=32)
// ----------------------------------------------------------------------------
template <int BN, bool SKEW = true, bool WAVE_COPY = false, bool NT_STAGGER = false>
__global__ void __launch_bounds__(threads_for_bn(BN), (BN == 64 ? 2 : (BN == 32 ? 3 : 4)))
gemm_wmma_iq3xxs_pf64_w2_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  static_assert(is_valid_bn(BN), "BN must be 16, 32, or 64");
  constexpr int THREADS = threads_for_bn(BN);
  constexpr int WAVES = waves_for_bn(BN);
  constexpr int GRID_STRIDE = SKEW ? kGridStride : kGridEntries;
  constexpr int U4_PER_THR = x_uint4_per_tile() / THREADS;

  __shared__ _Float16 s_X[2][kBM][kXStride];
  __shared__ uint2 s_grid_h2_4x[kGridCopies][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int copy_idx = WAVE_COPY ? (wave & 3) : (lane & 3);

  detail::init_skewed_grid_lut<THREADS, SKEW>(s_grid_h2_4x, tid);

  const int grp = blockIdx.x * WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * kBM;
  const int nb = K >> 8;
  const int n_ib = nb << 3;
  const uint8_t* w_grp = (grp * 16 < N) ? (W + static_cast<size_t>(grp) * nb * kIq3Tile16Bytes) : nullptr;

  detail::float8_t acc[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };

  if (n_ib <= 0) return;

  // Prologue: load first BK=32 tile into s_X[0] and first block's d/aux32/q3
  const int kb_phase = (NT_STAGGER && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  const int kb0 = NT_STAGGER ? kb_phase : 0;

  detail::stage_x_bk32_to_lds<THREADS>(s_X[0], X, m_base, M, K, kb0 << 8, tid);

  float d_cur = 0.0f;
  uint32_t aux_cur = 0u;
  uint32_t q3_cur = 0u;
  if (w_grp != nullptr) {
    const uint8_t* tile0 = w_grp + static_cast<size_t>(kb0) * kIq3Tile16Bytes;
    const float d0_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile0) + lane16)));
    d_cur = isfinite(d0_raw) ? d0_raw : 0.0f;
    aux_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile0 + kIq3Tile16AuxOff) + lane16);
    q3_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile0 + kIq3Tile16Q3Off) + lane);
  }
  detail::maybe_sync<BN>();

  int buf = 0;
  for (int t = 0; t < n_ib; ++t) {
    const int has_next = (t + 1 < n_ib);
    uint4 x_pref[U4_PER_THR];
    float d_next = d_cur;
    uint32_t aux_next = 0u;
    uint32_t q3_next = 0u;

    if (has_next) {
      const int tn = t + 1;
      const int kb_n_step = tn >> 3;
      const int kb_n = NT_STAGGER
          ? ((kb_n_step + kb_phase < nb) ? (kb_n_step + kb_phase) : (kb_n_step + kb_phase - nb))
          : kb_n_step;
      const int ib_n = tn & 7;
      detail::prefetch_x_bk32_regs<THREADS, U4_PER_THR>(x_pref, X, m_base, M, K, ((kb_n << 3) | ib_n) * kBK, tid);
      if (w_grp != nullptr) {
        const uint8_t* tile_n = w_grp + static_cast<size_t>(kb_n) * kIq3Tile16Bytes;
        if (ib_n == 0) {
          const float dn_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile_n) + lane16)));
          d_next = isfinite(dn_raw) ? dn_raw : 0.0f;
        }
        aux_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile_n + kIq3Tile16AuxOff) + ib_n * 16 + lane16);
        q3_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile_n + kIq3Tile16Q3Off) + ib_n * 32 + lane);
      }
    }

    if (w_grp != nullptr) {
      const float db = d_cur * (0.5f + static_cast<float>(aux_cur >> 28)) * 0.5f;
      const int k0_off = is_hi ? 16 : 0;
      const int k1_off = is_hi ? 0 : 16;
      const detail::half16_t b_own = detail::dequant_iq3xxs_16_h2_u32(
          q3_cur, aux_cur, db, is_hi, s_grid_h2_4x[copy_idx]);
      const detail::half16_t b_oth = detail::shfl_xor16_half16(b_own);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const detail::half16_t a0 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k0_off]);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
        const detail::half16_t a1 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k1_off]);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
      }
    }

    if (has_next) {
      const int next_buf = buf ^ 1;
      detail::store_x_bk32_regs<THREADS, U4_PER_THR>(s_X[next_buf], x_pref, tid);
      d_cur = d_next;
      aux_cur = aux_next;
      q3_cur = q3_next;
      buf = next_buf;
      detail::maybe_sync<BN>();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 2. Fused Pair (W0 + W1, e.g. Q+Gate or LoRA Gate+Up) REPACK16 PF64 Wave-2
//    Single launch with grid.x = 2 * ceil(N / BN) -> 2x CU occupancy!
// ----------------------------------------------------------------------------
template <int BN, bool SKEW = true, bool WAVE_COPY = false, bool NT_STAGGER = false>
__global__ void __launch_bounds__(threads_for_bn(BN), (BN == 64 ? 2 : (BN == 32 ? 3 : 4)))
gemm_wmma_iq3xxs_pair_pf64_w2_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  static_assert(is_valid_bn(BN), "BN must be 16, 32, or 64");
  constexpr int THREADS = threads_for_bn(BN);
  constexpr int WAVES = waves_for_bn(BN);
  constexpr int GRID_STRIDE = SKEW ? kGridStride : kGridEntries;
  constexpr int U4_PER_THR = x_uint4_per_tile() / THREADS;

  __shared__ _Float16 s_X[2][kBM][kXStride];
  __shared__ uint2 s_grid_h2_4x[kGridCopies][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int copy_idx = WAVE_COPY ? (wave & 3) : (lane & 3);

  detail::init_skewed_grid_lut<THREADS, SKEW>(s_grid_h2_4x, tid);

  const int n_blocks = (N + BN - 1) / BN;
  const int is_second = (static_cast<int>(blockIdx.x) >= n_blocks) ? 1 : 0;
  const int bx = is_second ? (static_cast<int>(blockIdx.x) - n_blocks) : static_cast<int>(blockIdx.x);
  const uint8_t* W = is_second ? W1 : W0;
  float* Y = is_second ? Y1 : Y0;

  const int grp = bx * WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * kBM;
  const int nb = K >> 8;
  const int n_ib = nb << 3;
  const uint8_t* w_grp = (grp * 16 < N) ? (W + static_cast<size_t>(grp) * nb * kIq3Tile16Bytes) : nullptr;

  detail::float8_t acc[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };

  if (n_ib <= 0) return;

  const int kb_phase = (NT_STAGGER && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  const int kb0 = NT_STAGGER ? kb_phase : 0;

  detail::stage_x_bk32_to_lds<THREADS>(s_X[0], X, m_base, M, K, kb0 << 8, tid);

  float d_cur = 0.0f;
  uint32_t aux_cur = 0u;
  uint32_t q3_cur = 0u;
  if (w_grp != nullptr) {
    const uint8_t* tile0 = w_grp + static_cast<size_t>(kb0) * kIq3Tile16Bytes;
    const float d0_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile0) + lane16)));
    d_cur = isfinite(d0_raw) ? d0_raw : 0.0f;
    aux_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile0 + kIq3Tile16AuxOff) + lane16);
    q3_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile0 + kIq3Tile16Q3Off) + lane);
  }
  detail::maybe_sync<BN>();

  int buf = 0;
  for (int t = 0; t < n_ib; ++t) {
    const int has_next = (t + 1 < n_ib);
    uint4 x_pref[U4_PER_THR];
    float d_next = d_cur;
    uint32_t aux_next = 0u;
    uint32_t q3_next = 0u;

    if (has_next) {
      const int tn = t + 1;
      const int kb_n_step = tn >> 3;
      const int kb_n = NT_STAGGER
          ? ((kb_n_step + kb_phase < nb) ? (kb_n_step + kb_phase) : (kb_n_step + kb_phase - nb))
          : kb_n_step;
      const int ib_n = tn & 7;
      detail::prefetch_x_bk32_regs<THREADS, U4_PER_THR>(x_pref, X, m_base, M, K, ((kb_n << 3) | ib_n) * kBK, tid);
      if (w_grp != nullptr) {
        const uint8_t* tile_n = w_grp + static_cast<size_t>(kb_n) * kIq3Tile16Bytes;
        if (ib_n == 0) {
          const float dn_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile_n) + lane16)));
          d_next = isfinite(dn_raw) ? dn_raw : 0.0f;
        }
        aux_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile_n + kIq3Tile16AuxOff) + ib_n * 16 + lane16);
        q3_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile_n + kIq3Tile16Q3Off) + ib_n * 32 + lane);
      }
    }

    if (w_grp != nullptr) {
      const float db = d_cur * (0.5f + static_cast<float>(aux_cur >> 28)) * 0.5f;
      const int k0_off = is_hi ? 16 : 0;
      const int k1_off = is_hi ? 0 : 16;
      const detail::half16_t b_own = detail::dequant_iq3xxs_16_h2_u32(
          q3_cur, aux_cur, db, is_hi, s_grid_h2_4x[copy_idx]);
      const detail::half16_t b_oth = detail::shfl_xor16_half16(b_own);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const detail::half16_t a0 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k0_off]);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
        const detail::half16_t a1 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k1_off]);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
      }
    }

    if (has_next) {
      const int next_buf = buf ^ 1;
      detail::store_x_bk32_regs<THREADS, U4_PER_THR>(s_X[next_buf], x_pref, tid);
      d_cur = d_next;
      aux_cur = aux_next;
      q3_cur = q3_next;
      buf = next_buf;
      detail::maybe_sync<BN>();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 3. Fused Gate+Up+SiLU REPACK16 PF64 Wave-2 WMMA IQ3_XXS Kernel
// ----------------------------------------------------------------------------
template <int BN, bool SKEW = true, bool WAVE_COPY = false, bool NT_STAGGER = false>
__global__ void __launch_bounds__(threads_for_bn(BN), (BN == 64 ? 2 : 2))
gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  static_assert(is_valid_bn(BN), "BN must be 16, 32, or 64");
  constexpr int THREADS = threads_for_bn(BN);
  constexpr int WAVES = waves_for_bn(BN);
  constexpr int GRID_STRIDE = SKEW ? kGridStride : kGridEntries;
  constexpr int U4_PER_THR = x_uint4_per_tile() / THREADS;

  __shared__ _Float16 s_X[2][kBM][kXStride];
  __shared__ uint2 s_grid_h2_4x[kGridCopies][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int copy_idx = WAVE_COPY ? (wave & 3) : (lane & 3);

  detail::init_skewed_grid_lut<THREADS, SKEW>(s_grid_h2_4x, tid);

  const int grp = blockIdx.x * WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * kBM;
  const int nb = K >> 8;
  const int n_ib = nb << 3;
  const uint8_t* wg_grp = (grp * 16 < N) ? (Wg + static_cast<size_t>(grp) * nb * kIq3Tile16Bytes) : nullptr;
  const uint8_t* wu_grp = (grp * 16 < N) ? (Wu + static_cast<size_t>(grp) * nb * kIq3Tile16Bytes) : nullptr;

  detail::float8_t acc_g[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
  detail::float8_t acc_u[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

  if (n_ib <= 0) return;

  const int kb_phase = (NT_STAGGER && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  const int kb0 = NT_STAGGER ? kb_phase : 0;

  detail::stage_x_bk32_to_lds<THREADS>(s_X[0], X, m_base, M, K, kb0 << 8, tid);

  float dg_cur = 0.0f, du_cur = 0.0f;
  uint32_t auxg_cur = 0u, auxu_cur = 0u;
  uint32_t qg_cur = 0u, qu_cur = 0u;
  if (wg_grp != nullptr) {
    const uint8_t* tg0 = wg_grp + static_cast<size_t>(kb0) * kIq3Tile16Bytes;
    const uint8_t* tu0 = wu_grp + static_cast<size_t>(kb0) * kIq3Tile16Bytes;
    const float dg0_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tg0) + lane16)));
    const float du0_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tu0) + lane16)));
    dg_cur = isfinite(dg0_raw) ? dg0_raw : 0.0f;
    du_cur = isfinite(du0_raw) ? du0_raw : 0.0f;
    auxg_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tg0 + kIq3Tile16AuxOff) + lane16);
    auxu_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tu0 + kIq3Tile16AuxOff) + lane16);
    qg_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tg0 + kIq3Tile16Q3Off) + lane);
    qu_cur = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tu0 + kIq3Tile16Q3Off) + lane);
  }
  detail::maybe_sync<BN>();

  int buf = 0;
  for (int t = 0; t < n_ib; ++t) {
    const int has_next = (t + 1 < n_ib);
    uint4 x_pref[U4_PER_THR];
    float dg_next = dg_cur, du_next = du_cur;
    uint32_t auxg_next = 0u, auxu_next = 0u;
    uint32_t qg_next = 0u, qu_next = 0u;

    if (has_next) {
      const int tn = t + 1;
      const int kb_n_step = tn >> 3;
      const int kb_n = NT_STAGGER
          ? ((kb_n_step + kb_phase < nb) ? (kb_n_step + kb_phase) : (kb_n_step + kb_phase - nb))
          : kb_n_step;
      const int ib_n = tn & 7;
      detail::prefetch_x_bk32_regs<THREADS, U4_PER_THR>(x_pref, X, m_base, M, K, ((kb_n << 3) | ib_n) * kBK, tid);
      if (wg_grp != nullptr) {
        const uint8_t* tg = wg_grp + static_cast<size_t>(kb_n) * kIq3Tile16Bytes;
        const uint8_t* tu = wu_grp + static_cast<size_t>(kb_n) * kIq3Tile16Bytes;
        if (ib_n == 0) {
          const float dgn_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tg) + lane16)));
          const float dun_raw = __half2float(__ushort_as_half(detail::iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tu) + lane16)));
          dg_next = isfinite(dgn_raw) ? dgn_raw : 0.0f;
          du_next = isfinite(dun_raw) ? dun_raw : 0.0f;
        }
        auxg_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tg + kIq3Tile16AuxOff) + ib_n * 16 + lane16);
        auxu_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tu + kIq3Tile16AuxOff) + ib_n * 16 + lane16);
        qg_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tg + kIq3Tile16Q3Off) + ib_n * 32 + lane);
        qu_next = detail::iq3_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tu + kIq3Tile16Q3Off) + ib_n * 32 + lane);
      }
    }

    if (wg_grp != nullptr) {
      const float dbg = dg_cur * (0.5f + static_cast<float>(auxg_cur >> 28)) * 0.5f;
      const float dbu = du_cur * (0.5f + static_cast<float>(auxu_cur >> 28)) * 0.5f;

      const int k0_off = is_hi ? 16 : 0;
      const int k1_off = is_hi ? 0 : 16;
      const detail::half16_t bg_own = detail::dequant_iq3xxs_16_h2_u32(
          qg_cur, auxg_cur, dbg, is_hi, s_grid_h2_4x[copy_idx]);
      const detail::half16_t bg_oth = detail::shfl_xor16_half16(bg_own);

      const detail::half16_t bu_own = detail::dequant_iq3xxs_16_h2_u32(
          qu_cur, auxu_cur, dbu, is_hi, s_grid_h2_4x[copy_idx]);
      const detail::half16_t bu_oth = detail::shfl_xor16_half16(bu_own);
#pragma unroll
      for (int mt = 0; mt < 4; ++mt) {
        const detail::half16_t a0 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k0_off]);
        acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
        acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
        const detail::half16_t a1 = detail::load_a_frag_lds(&s_X[buf][mt * 16 + lane16][k1_off]);
        acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
        acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
      }
    }

    if (has_next) {
      const int next_buf = buf ^ 1;
      detail::store_x_bk32_regs<THREADS, U4_PER_THR>(s_X[next_buf], x_pref, tid);
      dg_cur = dg_next;
      du_cur = du_next;
      auxg_cur = auxg_next;
      auxu_cur = auxu_next;
      qg_cur = qg_next;
      qu_cur = qu_next;
      buf = next_buf;
      detail::maybe_sync<BN>();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          constexpr float kNegLog2E = -1.44269504088896340736f;
          const float silu_g = (g < -88.0f) ? 0.0f
                             : ((g > 88.0f) ? g : (g / (1.0f + exp2f(g * kNegLog2E))));
          const float v_raw = silu_g * u;
          const float v = isfinite(v_raw) ? v_raw : 0.0f;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(fminf(fmaxf(v, -65504.0f), 65504.0f)));
        }
      }
    }
  }
}

// --- Dispatch Helpers -------------------------------------------------------
inline void launch_gemm_wmma_iq3xxs_pf64_w2(
    const uint8_t* w, const uint16_t* x, float* y,
    int M, int N, int K, hipStream_t stream, bool skew = true, bool wave_copy = false, int bn = 0, bool nt_stagger = false) {
  if (w == nullptr || x == nullptr || y == nullptr || M <= 0 || N <= 0 || K < 256 || (K & 255) != 0) return;
  const int use_bn = is_valid_bn(bn) ? bn : pf64_w2_bn();
  dim3 grid((N + use_bn - 1) / use_bn, (M + kBM - 1) / kBM);
  auto go = [&](auto bn_c, auto nt_c) {
    constexpr int B = bn_c.value;
    constexpr int T = threads_for_bn(B);
    constexpr bool NT = nt_c.value;
    if (skew && !wave_copy) {
      gemm_wmma_iq3xxs_pf64_w2_kernel<B, true, false, NT><<<grid, T, 0, stream>>>(w, x, y, M, N, K);
    } else if (skew && wave_copy) {
      gemm_wmma_iq3xxs_pf64_w2_kernel<B, true, true, NT><<<grid, T, 0, stream>>>(w, x, y, M, N, K);
    } else if (!skew && wave_copy) {
      gemm_wmma_iq3xxs_pf64_w2_kernel<B, false, true, NT><<<grid, T, 0, stream>>>(w, x, y, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pf64_w2_kernel<B, false, false, NT><<<grid, T, 0, stream>>>(w, x, y, M, N, K);
    }
  };
  auto go_bn = [&](auto bn_c) {
    if (nt_stagger) go(bn_c, std::integral_constant<bool, true>{});
    else go(bn_c, std::integral_constant<bool, false>{});
  };
  if (use_bn == 16) go_bn(std::integral_constant<int, 16>{});
  else if (use_bn == 32) go_bn(std::integral_constant<int, 32>{});
  else go_bn(std::integral_constant<int, 64>{});
}

inline void launch_gemm_wmma_iq3xxs_pair_pf64_w2(
    const uint8_t* w0, const uint8_t* w1, const uint16_t* x, float* y0, float* y1,
    int M, int N, int K, hipStream_t stream, bool skew = true, bool wave_copy = false, int bn = 0, bool nt_stagger = false) {
  if (w0 == nullptr || w1 == nullptr || x == nullptr || y0 == nullptr || y1 == nullptr || M <= 0 || N <= 0 || K < 256 || (K & 255) != 0) return;
  const int use_bn = is_valid_bn(bn) ? bn : pf64_w2_bn();
  dim3 grid(((N + use_bn - 1) / use_bn) * 2, (M + kBM - 1) / kBM);
  auto go = [&](auto bn_c, auto nt_c) {
    constexpr int B = bn_c.value;
    constexpr int T = threads_for_bn(B);
    constexpr bool NT = nt_c.value;
    if (skew && !wave_copy) {
      gemm_wmma_iq3xxs_pair_pf64_w2_kernel<B, true, false, NT><<<grid, T, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
    } else if (skew && wave_copy) {
      gemm_wmma_iq3xxs_pair_pf64_w2_kernel<B, true, true, NT><<<grid, T, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
    } else if (!skew && wave_copy) {
      gemm_wmma_iq3xxs_pair_pf64_w2_kernel<B, false, true, NT><<<grid, T, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pair_pf64_w2_kernel<B, false, false, NT><<<grid, T, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
    }
  };
  auto go_bn = [&](auto bn_c) {
    if (nt_stagger) go(bn_c, std::integral_constant<bool, true>{});
    else go(bn_c, std::integral_constant<bool, false>{});
  };
  if (use_bn == 16) go_bn(std::integral_constant<int, 16>{});
  else if (use_bn == 32) go_bn(std::integral_constant<int, 32>{});
  else go_bn(std::integral_constant<int, 64>{});
}

inline void launch_gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2(
    const uint8_t* wg, const uint8_t* wu, const uint16_t* x, float* out_f32, uint16_t* out_f16,
    int M, int N, int K, hipStream_t stream, bool skew = true, bool wave_copy = false, int bn = 0, bool nt_stagger = false) {
  if (wg == nullptr || wu == nullptr || x == nullptr || (out_f32 == nullptr && out_f16 == nullptr) || M <= 0 || N <= 0 || K < 256 || (K & 255) != 0) return;
  const int use_bn = is_valid_bn(bn) ? bn : pf64_w2_bn();
  dim3 grid((N + use_bn - 1) / use_bn, (M + kBM - 1) / kBM);
  auto go = [&](auto bn_c, auto nt_c) {
    constexpr int B = bn_c.value;
    constexpr int T = threads_for_bn(B);
    constexpr bool NT = nt_c.value;
    if (skew && !wave_copy) {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernel<B, true, false, NT><<<grid, T, 0, stream>>>(wg, wu, x, out_f32, out_f16, M, N, K);
    } else if (skew && wave_copy) {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernel<B, true, true, NT><<<grid, T, 0, stream>>>(wg, wu, x, out_f32, out_f16, M, N, K);
    } else if (!skew && wave_copy) {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernel<B, false, true, NT><<<grid, T, 0, stream>>>(wg, wu, x, out_f32, out_f16, M, N, K);
    } else {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2_kernel<B, false, false, NT><<<grid, T, 0, stream>>>(wg, wu, x, out_f32, out_f16, M, N, K);
    }
  };
  auto go_bn = [&](auto bn_c) {
    if (nt_stagger) go(bn_c, std::integral_constant<bool, true>{});
    else go(bn_c, std::integral_constant<bool, false>{});
  };
  if (use_bn == 16) go_bn(std::integral_constant<int, 16>{});
  else if (use_bn == 32) go_bn(std::integral_constant<int, 32>{});
  else go_bn(std::integral_constant<int, 64>{});
}

#endif  // defined(__HIPCC__)

}  // namespace strata::glimmer::df2_hip::pf64_w2
