// glimmer_qad_int4_gemm_gfx1101.hip
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 16x16x16 FP16 WMMA, 64 MiB MALL)
// Build: hipcc -std=c++20 -O3 --offload-arch=gfx1101 -mno-wavefrontsize64
//
// Phase 3 upgrades:
//   - Reuses strata/gfx1101/{arch_and_mem,wave32_dpp,fast_math_asm,wmma_tile}.cuh
//   - Track 10 fixes: aligned/scalar fallback for A loads (no unaligned uint4 UB),
//     M <= 0 || N <= 0 guards before safe_col=0, NaN/Inf sanitization (prevents 0*Inf=NaN),
//     blockIdx.x != 0 guard in single-WG LoRA GEMV.
//   - Adds glimmer_cvec_indirect_w32_kernel (THREADS=512, MAXK=13, 512*13=6656 exact)
//     supporting both kAdd and kProject steering via DeviceControlState (zero-recapture HIP Graph).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/wmma_tile.cuh"
#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"
#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"

namespace strata::glimmer::hip_kernels {

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#define GLIMMER_GFX11_WMMA 1
#else
#define GLIMMER_GFX11_WMMA 0
#endif

using v16half = _Float16 __attribute__((ext_vector_type(16)));
using v8float = float __attribute__((ext_vector_type(8)));

struct __attribute__((packed)) block_qad_int4_g256 {
  _Float16 scale;
  _Float16 offset; // w = (q + offset) * scale, q in [0..15]
  uint8_t qs[128]; // 256 packed 4-bit nibbles
};
static_assert(sizeof(block_qad_int4_g256) == 132);

struct __attribute__((packed)) block_q4_0_w {
  _Float16 d;
  uint8_t qs[16]; // 32 packed 4-bit nibbles (val = (q - 8) * d)
};
static_assert(sizeof(block_q4_0_w) == 18);

// Unified 64-byte DeviceControlState matching strata::glimmer::cvec::DeviceControlState
struct alignas(64) DeviceControlState {
  uint32_t enabled;
  float global_scale;         // 0.0 => bypass
  uint32_t layer_start;
  uint32_t layer_end;
  uint64_t layer_mask;
  uint32_t is_fp16;
  uint32_t mode;              // 0 = kAdd (h += s * v), 1 = kProject (h -= s * (h.v) * v)
  uint64_t table_dev_addr;    // Contiguous [52, 6656] FP32/FP16 device table address
  uint32_t reserved[6];
};
static_assert(sizeof(DeviceControlState) == 64);

struct alignas(64) DeviceHookRingStateHip {
  uint64_t ring_base_addr;    // [ring_capacity, 5, 6656] FP16
  uint32_t ring_capacity;
  uint32_t write_slot;
  uint32_t enabled;
  uint32_t hidden_size;
  uint32_t hook_layers[5];
  uint32_t reserved[5];
};
static_assert(sizeof(DeviceHookRingStateHip) == 64);

__device__ __forceinline__ float silu_f32(float x) {
  return strata::gfx1101::math::safe_silu_f32(x);
}

__device__ __forceinline__ float wave32_sum(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32(v);
}

__device__ __forceinline__ uint64_t load_u64_unaligned(const uint8_t* p) {
  uint64_t out = 0ULL;
#pragma unroll
  for (int b = 0; b < 8; ++b) {
    out |= static_cast<uint64_t>(p[b]) << (b * 8);
  }
  return out;
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) |
         (static_cast<uint32_t>(p[3]) << 24U);
}

// Align-safe 8-half copy from global A into LDS sA (avoids unaligned uint4 UB)
__device__ __forceinline__ void load_f16x8_safe(_Float16* dst_lds, const _Float16* src_gmem) {
  if ((reinterpret_cast<uintptr_t>(src_gmem) & 15ULL) == 0ULL) {
    *reinterpret_cast<uint4*>(dst_lds) = *reinterpret_cast<const uint4*>(src_gmem);
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst_lds[i] = src_gmem[i];
    }
  }
}

// ----------------------------------------------------------------------------
// 1. Wave32 Dequant+GEMV (M=1 decode) for native Meta QAD INT4 group-256
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1) -> 4 Wave32 warps = 4 rows/WG
// ----------------------------------------------------------------------------
template <int K>
__global__ __launch_bounds__(128)
void glimmer_gemv_qad_int4_w32(
    const block_qad_int4_g256* __restrict__ W,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int N) {
  if (W == nullptr || X == nullptr || Y == nullptr || N <= 0) return;
  constexpr int NUM_GROUPS = K / 256;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const block_qad_int4_g256* w_row = W + static_cast<size_t>(row) * NUM_GROUPS;
  float acc = 0.0f;

#pragma unroll 2
  for (int g = 0; g < NUM_GROUPS; ++g) {
    const block_qad_int4_g256& blk = w_row[g];
    const float sc = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(blk.scale));
    const float off = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(blk.offset));
    const float bias = strata::gfx1101::math::sanitize_finite_f32(off * sc);
    const uint32_t q4x8 = load_u32_unaligned(&blk.qs[lane * 4]);
    const _Float16* xg = X + g * 256 + lane * 8;

    float g_dot = 0.0f;
    float g_xsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float x = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(xg[i]));
      const float q = static_cast<float>((q4x8 >> (i * 4)) & 0xFu);
      g_dot += q * x;
      g_xsum += x;
    }
    acc += sc * g_dot + bias * g_xsum;
  }

  acc = wave32_sum(acc);
  if (lane == 0) {
    Y[row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

// ----------------------------------------------------------------------------
// 2. Fused SwiGLU Dequant+WMMA 16x16x16 (M=16 DFlash-2 verify / prefill)
// Grid: ((N + 63) / 64, (M + 15) / 16), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
template <int K>
__global__ __launch_bounds__(128)
void glimmer_fused_swiglu_wmma_qad_int4_gfx1101(
    const _Float16* __restrict__ A,
    const block_qad_int4_g256* __restrict__ W_gate,
    const block_qad_int4_g256* __restrict__ W_up,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  if (A == nullptr || W_gate == nullptr || W_up == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

#if GLIMMER_GFX11_WMMA
  constexpr int NUM_GROUPS = K / 256;
  __shared__ _Float16 sA[2][16][256]; // 16 KiB double-buffered LDS (<= 64 KiB)

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;

  const int m_base = blockIdx.y * 16;
  const int n_base = blockIdx.x * 64 + warp_id * 16;
  const int col = n_base + lane16;
  const bool col_valid = (col < N);

  v8float acc_gate = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  v8float acc_up = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int idx = tid; idx < (16 * 256) / 8; idx += 128) {
    const int r = idx / 32;
    const int c = (idx % 32) * 8;
    const int gm = m_base + r;
    if (gm < M) {
      load_f16x8_safe(&sA[0][r][c], &A[static_cast<size_t>(gm) * K + c]);
    } else {
      *reinterpret_cast<uint4*>(&sA[0][r][c]) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  strata::gfx1101::isa::lds_barrier();

  for (int g = 0; g < NUM_GROUPS; ++g) {
    const int cur = g & 1;
    const int nxt = cur ^ 1;

    if (g + 1 < NUM_GROUPS) {
      const int k_next = (g + 1) * 256;
      for (int idx = tid; idx < (16 * 256) / 8; idx += 128) {
        const int r = idx / 32;
        const int c = (idx % 32) * 8;
        const int gm = m_base + r;
        if (gm < M) {
          load_f16x8_safe(&sA[nxt][r][c], &A[static_cast<size_t>(gm) * K + k_next + c]);
        } else {
          *reinterpret_cast<uint4*>(&sA[nxt][r][c]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }

    const int safe_col = col_valid ? col : 0;
    const block_qad_int4_g256& bg = W_gate[static_cast<size_t>(safe_col) * NUM_GROUPS + g];
    const block_qad_int4_g256& bu = W_up[static_cast<size_t>(safe_col) * NUM_GROUPS + g];
    const float sc_g = col_valid
                           ? strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(bg.scale))
                           : 0.0f;
    const float off_g = col_valid
                            ? strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(bg.offset))
                            : 0.0f;
    const float bias_g = strata::gfx1101::math::sanitize_finite_f32(off_g * sc_g);
    const float sc_u = col_valid
                           ? strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(bu.scale))
                           : 0.0f;
    const float off_u = col_valid
                            ? strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(bu.offset))
                            : 0.0f;
    const float bias_u = strata::gfx1101::math::sanitize_finite_f32(off_u * sc_u);

#pragma unroll 4
    for (int ks = 0; ks < 16; ++ks) {
      const int k_off = ks * 16;
      v16half a_frag;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        a_frag[e] = sA[cur][lane16][k_off + e];
      }

      const uint64_t wg8 = load_u64_unaligned(&bg.qs[ks * 8]);
      const uint64_t wu8 = load_u64_unaligned(&bu.qs[ks * 8]);
      v16half bg_frag, bu_frag;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        bg_frag[e] = static_cast<_Float16>(static_cast<float>((wg8 >> (e * 4)) & 0xFu) * sc_g + bias_g);
        bu_frag[e] = static_cast<_Float16>(static_cast<float>((wu8 >> (e * 4)) & 0xFu) * sc_u + bias_u);
      }

      acc_gate = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bg_frag, acc_gate);
      acc_up = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, bu_frag, acc_up);
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (col_valid) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + strata::gfx1101::wmma::wmma_d_row(vg, lane);
      if (gm < M) {
        const float out = strata::gfx1101::math::sanitize_finite_f32(
            silu_f32(acc_gate[vg]) * strata::gfx1101::math::sanitize_finite_f32(acc_up[vg]));
        Y[static_cast<size_t>(gm) * N + col] = static_cast<_Float16>(out);
      }
    }
  }
#else
  (void)A;
  (void)W_gate;
  (void)W_up;
  (void)Y;
  (void)M;
  (void)N;
#endif
}

// ----------------------------------------------------------------------------
// 3. DFlash-2 Q4_0 Wave32 GEMV (M=1..4) for bartowski dflash-Q4_0 (1.48 GiB)
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
template <int K>
__global__ __launch_bounds__(128)
void glimmer_gemv_q4_0_w32(
    const block_q4_0_w* __restrict__ W,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int N) {
  if (W == nullptr || X == nullptr || Y == nullptr || N <= 0) return;
  constexpr int NUM_BLOCKS = K / 32;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  if (row >= N) return;

  const block_q4_0_w* w_row = W + static_cast<size_t>(row) * NUM_BLOCKS;
  float acc = 0.0f;

  for (int b = lane; b < NUM_BLOCKS; b += 32) {
    const block_q4_0_w& blk = w_row[b];
    const float d = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(blk.d));
    const _Float16* xb = X + b * 32;
    float local_dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const uint8_t q = blk.qs[i];
      const float w0 = static_cast<float>(static_cast<int>(q & 0x0FU) - 8);
      const float w1 = static_cast<float>(static_cast<int>(q >> 4U) - 8);
      local_dot += w0 * strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(xb[i])) +
                   w1 * strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(xb[i + 16]));
    }
    acc += d * local_dot;
  }

  acc = wave32_sum(acc);
  if (lane == 0) {
    Y[row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

// ----------------------------------------------------------------------------
// 4. LoRA Rank-16 Fused Down-Project (y += scale * (x @ A^T) @ B^T)
// Single-WG decode GEMV: Grid: (1, 1, 1), Block: (128, 1, 1)
// ----------------------------------------------------------------------------
template <int K, int RANK = 16>
__global__ __launch_bounds__(128)
void glimmer_lora_gemv_add_w32(
    const _Float16* __restrict__ X,
    const _Float16* __restrict__ A_lora,
    const _Float16* __restrict__ B_lora,
    _Float16* __restrict__ Y,
    int N,
    float eff_scale) {
  if (X == nullptr || A_lora == nullptr || B_lora == nullptr || Y == nullptr ||
      blockIdx.x != 0 || N <= 0 || !isfinite(eff_scale) || eff_scale == 0.0f) return;

  __shared__ float sZ[RANK];
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int r = warp_id; r < RANK; r += 4) {
    const _Float16* ar = A_lora + static_cast<size_t>(r) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
      acc += strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(ar[k])) *
             strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(X[k]));
    }
    acc = wave32_sum(acc);
    if (lane == 0) sZ[r] = acc;
  }
  strata::gfx1101::isa::lds_barrier();

  for (int o = threadIdx.x; o < N; o += blockDim.x) {
    const _Float16* bo = B_lora + static_cast<size_t>(o) * RANK;
    float acc = 0.0f;
#pragma unroll
    for (int r = 0; r < RANK; ++r) {
      acc += strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(bo[r])) * sZ[r];
    }
    const float yv = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(Y[o])) +
                     eff_scale * acc;
    Y[o] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(yv));
  }
}

// ----------------------------------------------------------------------------
// 5. Indirect Control Vector Kernel (Add + Orthogonal Projection Modes)
// Exact Muse Glimmer tiling: THREADS=512, MAXK=13 -> 512 * 13 = 6656 (0 remainder!)
// Zero-recapture HIP Graph hot-toggle via DeviceControlState.
// Grid: (batch_tokens, 1, 1), Block: (512, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(512)
void glimmer_cvec_indirect_w32_kernel(
    _Float16* __restrict__ hidden,
    const DeviceControlState* __restrict__ state,
    uint32_t layer_idx) {
  if (hidden == nullptr || state == nullptr || state->enabled == 0U || layer_idx >= 52U) return;
  const float scale = state->global_scale;
  if (!isfinite(scale) || scale == 0.0f) return;
  if (layer_idx < state->layer_start || layer_idx > state->layer_end) return;
  if (((state->layer_mask >> layer_idx) & 1ULL) == 0ULL || state->table_dev_addr == 0ULL) return;
  const float* dir = reinterpret_cast<const float*>(state->table_dev_addr) +
                     static_cast<size_t>(layer_idx) * 6656ULL;

  constexpr int HIDDEN = 6656;
  constexpr int THREADS = 512;
  constexpr int MAXK = 13;  // 512 * 13 == 6656 exact
  static_assert(THREADS * MAXK == HIDDEN);

  _Float16* ht = hidden + static_cast<size_t>(blockIdx.x) * HIDDEN;
  float h_reg[MAXK];
  float v_reg[MAXK];

  if (state->mode == 0U) {
    // kAdd mode: h += scale * v
#pragma unroll
    for (int k = 0; k < MAXK; ++k) {
      const int idx = threadIdx.x + k * THREADS;
      const float h = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(ht[idx]));
      const float v = strata::gfx1101::math::sanitize_finite_f32(dir[idx]);
      ht[idx] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(h + scale * v));
    }
    return;
  }

  // kProject mode (orthogonal directional ablation): h -= scale * ((h . v) / ||v||^2) * v
  __shared__ float smem_dot[16];
  __shared__ float smem_norm[16];
  float local_dot = 0.0f;
  float local_norm = 0.0f;
#pragma unroll
  for (int k = 0; k < MAXK; ++k) {
    const int idx = threadIdx.x + k * THREADS;
    h_reg[k] = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(ht[idx]));
    v_reg[k] = strata::gfx1101::math::sanitize_finite_f32(dir[idx]);
    local_dot += h_reg[k] * v_reg[k];
    local_norm += v_reg[k] * v_reg[k];
  }
  local_dot = wave32_sum(local_dot);
  local_norm = wave32_sum(local_norm);
  if ((threadIdx.x & 31) == 0) {
    smem_dot[threadIdx.x >> 5] = local_dot;
    smem_norm[threadIdx.x >> 5] = local_norm;
  }
  strata::gfx1101::isa::lds_barrier();

  float total_dot = (threadIdx.x < 16) ? smem_dot[threadIdx.x] : 0.0f;
  float total_norm = (threadIdx.x < 16) ? smem_norm[threadIdx.x] : 0.0f;
  total_dot = wave32_sum(total_dot);
  total_norm = wave32_sum(total_norm);
  if (threadIdx.x == 0) {
    smem_dot[0] = (total_norm > 1e-12f && isfinite(total_dot) && isfinite(total_norm))
                      ? (scale * (total_dot / total_norm))
                      : 0.0f;
  }
  strata::gfx1101::isa::lds_barrier();

  const float coeff = smem_dot[0];
  if (coeff == 0.0f) return;
#pragma unroll
  for (int k = 0; k < MAXK; ++k) {
    const int idx = threadIdx.x + k * THREADS;
    ht[idx] = static_cast<_Float16>(
        strata::gfx1101::math::sanitize_finite_f32(h_reg[k] - coeff * v_reg[k]));
  }
}

// Explicit template instantiations for Muse Glimmer 1.5 30B
template __global__ void glimmer_gemv_qad_int4_w32<6656>(
    const block_qad_int4_g256*, const _Float16*, _Float16*, int);
template __global__ void glimmer_gemv_qad_int4_w32<19968>(
    const block_qad_int4_g256*, const _Float16*, _Float16*, int);
template __global__ void glimmer_fused_swiglu_wmma_qad_int4_gfx1101<6656>(
    const _Float16*, const block_qad_int4_g256*, const block_qad_int4_g256*, _Float16*, int, int);
template __global__ void glimmer_gemv_q4_0_w32<6656>(
    const block_q4_0_w*, const _Float16*, _Float16*, int);
template __global__ void glimmer_gemv_q4_0_w32<19968>(
    const block_q4_0_w*, const _Float16*, _Float16*, int);
template __global__ void glimmer_lora_gemv_add_w32<6656, 16>(
    const _Float16*, const _Float16*, const _Float16*, _Float16*, int, float);
template __global__ void glimmer_lora_gemv_add_w32<19968, 16>(
    const _Float16*, const _Float16*, const _Float16*, _Float16*, int, float);

// ============================================================================
// 5. Phase 4 Q8_0 Transposed-B LoRA Wave32 Kernel (Coalesced B^T [rank, N])
// Zero-recapture indirect read of *d_scale; supports M=1 decode & M=16 verify.
// ============================================================================
template <int K, int N, int RANK>
__global__ __launch_bounds__(128)
void glimmer_lora_q8_0_indirect_w32_kernel(
    const uint8_t* __restrict__ A_q8_0,
    const uint8_t* __restrict__ Bt_q8_0,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    const float* __restrict__ d_eff_scale,
    int M) {
  static_assert(K % 32 == 0 && N % 32 == 0, "K and N must be multiples of 32");
  if (X == nullptr || A_q8_0 == nullptr || Bt_q8_0 == nullptr || Y == nullptr) return;
  const float eff_scale = (d_eff_scale != nullptr) ? *d_eff_scale : 0.0f;
  if (!isfinite(eff_scale) || eff_scale == 0.0f || M <= 0) return;

  const int tok = blockIdx.y;
  if (tok >= M) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid >> 5;

  __shared__ float s_mid[RANK];
  for (int r = warp_id; r < RANK; r += 4) {
    constexpr int KB = K / 32;
    const uint8_t* a_row = A_q8_0 + static_cast<size_t>(r) * static_cast<size_t>(KB) * 34ULL;
    float acc = 0.0f;
    for (int b = lane; b < KB; b += 32) {
      const uint8_t* blk = a_row + static_cast<size_t>(b) * 34ULL;
      const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8U);
      const float d_a = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(d_bits));
      const _Float16* x_ptr = X + static_cast<size_t>(tok) * K + b * 32;
      float bsum = 0.0f;
#pragma unroll
      for (int j = 0; j < 32; ++j) {
        bsum += static_cast<float>(static_cast<int8_t>(blk[2 + j])) *
              strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(x_ptr[j]));
      }
      acc += d_a * bsum;
    }
    const float sum = wave32_sum(acc);
    if (lane == 0) s_mid[r] = strata::gfx1101::math::sanitize_finite_f32(sum * eff_scale);
  }
  __syncthreads();

  const int n_blk = blockIdx.x * 4 + warp_id;
  constexpr int NB = N / 32;
  if (n_blk >= NB) return;
  float y_acc = 0.0f;
  for (int r = 0; r < RANK; ++r) {
    const uint8_t* blk =
        Bt_q8_0 + (static_cast<size_t>(r) * static_cast<size_t>(NB) + static_cast<size_t>(n_blk)) * 34ULL;
    const uint16_t d_bits = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8U);
    const float d_b = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(d_bits));
    const float w_val = static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d_b;
    y_acc += s_mid[r] * w_val;
  }
  const int col = n_blk * 32 + lane;
  const float y_old = strata::gfx1101::math::sanitize_finite_f32(
      static_cast<float>(Y[static_cast<size_t>(tok) * N + col]));
  const float y_delta = strata::gfx1101::math::sanitize_finite_f32(y_acc);
  Y[static_cast<size_t>(tok) * N + col] = static_cast<_Float16>(
      strata::gfx1101::math::sanitize_finite_f32(y_old + y_delta));
}

// ============================================================================
// 6. Phase 4 Fused Post-FFN Residual + Control Vector + Inline DFlash-2 Hook
// Zero extra kernel launch for DFlash-2 hook capture on layers {1, 13, 26, 39, 51}.
// ============================================================================
__global__ __launch_bounds__(256)
void glimmer_cvec_indirect_hook_w32_kernel(
    _Float16* __restrict__ h_residual,
    const DeviceControlState* __restrict__ d_cvec,
    const DeviceHookRingStateHip* __restrict__ d_hook,
    uint32_t layer_idx,
    int32_t hook_slot,
    int M) {
  constexpr int H = 6656;
  if (h_residual == nullptr || M <= 0) return;
  const int tok = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (tok >= M || idx >= H) return;

  float hv = strata::gfx1101::math::sanitize_finite_f32(
      static_cast<float>(h_residual[static_cast<size_t>(tok) * H + idx]));
  if (d_cvec != nullptr && d_cvec->enabled != 0U && layer_idx < 52U &&
      isfinite(d_cvec->global_scale) && d_cvec->global_scale != 0.0f &&
      layer_idx >= d_cvec->layer_start && layer_idx <= d_cvec->layer_end &&
      ((d_cvec->layer_mask >> layer_idx) & 1ULL) != 0ULL && d_cvec->table_dev_addr != 0ULL &&
      d_cvec->mode == 0U) {
    const float* dir = reinterpret_cast<const float*>(d_cvec->table_dev_addr) +
                       static_cast<size_t>(layer_idx) * H;
    const float dv = strata::gfx1101::math::sanitize_finite_f32(dir[idx]);
    hv = strata::gfx1101::math::sanitize_finite_f32(fmaf(d_cvec->global_scale, dv, hv));
  }
  const _Float16 out_h = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(hv));
  h_residual[static_cast<size_t>(tok) * H + idx] = out_h;

  if (hook_slot >= 0 && hook_slot < 5 && d_hook != nullptr && d_hook->enabled != 0U &&
      d_hook->ring_base_addr != 0U && d_hook->ring_capacity > 0U) {
    const uint32_t slot = (d_hook->write_slot + static_cast<uint32_t>(tok)) % d_hook->ring_capacity;
    _Float16* dst = reinterpret_cast<_Float16*>(d_hook->ring_base_addr) +
                    (static_cast<size_t>(slot) * 5ULL + static_cast<size_t>(hook_slot)) * H;
    dst[idx] = out_h;
  }
}


// ============================================================================
// 7. Phase 5 Tiled WMMA 16x16x16 Prefill GEMM for Magnitude IQ3_XXS (M=16..512)
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: (256, 1, 1) = 8 Wave32 warps
// LDS: 21,632 B/WG (sA/sB double-buffered +8 half pad + 1.125 KiB IQ3_XXS LUT)
// ============================================================================
__device__ __forceinline__ uint16_t ld_b2_u16_qad(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
}

__device__ __forceinline__ uint32_t ld_b2_u32_qad(const uint8_t* p) {
  return static_cast<uint32_t>(ld_b2_u16_qad(p)) |
         (static_cast<uint32_t>(ld_b2_u16_qad(p + 2)) << 16U);
}

template <int K>
__global__ __launch_bounds__(256, 2)
void glimmer_prefill_wmma_iq3_xxs_f16_gfx1101(
    const _Float16* __restrict__ A,
    const uint8_t* __restrict__ W_iq3xxs,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256 for IQ3_XXS");
  if (A == nullptr || W_iq3xxs == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

#if GLIMMER_GFX11_WMMA
  constexpr int BM = 64;
  constexpr int BN = 64;
  constexpr int BK = 32;
  constexpr int PAD = 8;
  constexpr int LDS_STRIDE = BK + PAD;
  constexpr int NB = K / 256;
  constexpr int NUM_STAGES = K / BK;

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ _Float16 sA[2][BM][LDS_STRIDE];
  __shared__ _Float16 sB[2][BN][LDS_STRIDE];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;

  s_grid[tid] = iq3xxs_grid[tid];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];

  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;
  const int m_block = static_cast<int>(blockIdx.y) * BM;
  const int n_block = static_cast<int>(blockIdx.x) * BN;
  const int wm_base = warp_m * 16;
  const int wn_base = warp_n * 32;

  auto load_stage = [&](int buf, int stage) {
    const int k_base = stage * BK;
    const int b_blk = stage >> 3;
    const int ib32 = stage & 7;
    {
      const int ar = tid >> 2;
      const int ac = (tid & 3) * 8;
      const int gm = m_block + ar;
      if (gm < M) {
        load_f16x8_safe(&sA[buf][ar][ac], &A[static_cast<size_t>(gm) * K + k_base + ac]);
      } else {
        *reinterpret_cast<uint4*>(&sA[buf][ar][ac]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    {
      const int br = tid >> 2;
      const int l = tid & 3;
      const int gn = n_block + br;
      if (gn < N) {
        const uint8_t* blk =
            W_iq3xxs +
            (static_cast<size_t>(gn) * static_cast<size_t>(NB) + static_cast<size_t>(b_blk)) *
                sizeof(block_iq3_xxs);
        const float d = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_b2_u16_qad(blk)));
        const uint8_t* q3 = blk + 2;
        const uint8_t* ss = blk + 66;
        const uint32_t aux32 = ld_b2_u32_qad(ss + ib32 * 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
        const uint8_t sg = s_signs[(aux32 >> (7 * l)) & 0x7FU];
        const uint32_t g1 = s_grid[q3[ib32 * 8 + 2 * l]];
        const uint32_t g2 = s_grid[q3[ib32 * 8 + 2 * l + 1]];
        _Float16* dst = &sB[buf][br][l * 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
          const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
          const float w1 = db * v1 * (((sg & (1U << j)) != 0U) ? -1.0f : 1.0f);
          const float w2 = db * v2 * (((sg & (1U << (j + 4))) != 0U) ? -1.0f : 1.0f);
          dst[j] = static_cast<_Float16>(isfinite(w1) ? fminf(fmaxf(w1, -65504.0f), 65504.0f) : 0.0f);
          dst[j + 4] = static_cast<_Float16>(isfinite(w2) ? fminf(fmaxf(w2, -65504.0f), 65504.0f) : 0.0f);
        }
      } else {
        *reinterpret_cast<uint4*>(&sB[buf][br][l * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  v8float acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  v8float acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  strata::gfx1101::isa::lds_barrier();
  load_stage(0, 0);
  strata::gfx1101::isa::lds_barrier();

  for (int stage = 0; stage < NUM_STAGES; ++stage) {
    const int cur = stage & 1;
    const int nxt = cur ^ 1;
    if (stage + 1 < NUM_STAGES) {
      load_stage(nxt, stage + 1);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int k_off = ks * 16;
      v16half a_frag = {};
      v16half b0_frag = {};
      v16half b1_frag = {};
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        a_frag[e] = sA[cur][wm_base + lane16][k_off + e];
        b0_frag[e] = sB[cur][wn_base + lane16][k_off + e];
        b1_frag[e] = sB[cur][wn_base + 16 + lane16][k_off + e];
      }
      acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b0_frag, acc0);
      acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b1_frag, acc1);
    }
    strata::gfx1101::isa::lds_barrier();
  }

  const int col0 = n_block + wn_base + strata::gfx1101::wmma::wmma_d_col(lane);
  const int col1 = col0 + 16;
#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = m_block + wm_base + strata::gfx1101::wmma::wmma_d_row(vg, lane);
    if (gm < M) {
      if (col0 < N) {
        Y[static_cast<size_t>(gm) * N + col0] =
            static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc0[vg]));
      }
      if (col1 < N) {
        Y[static_cast<size_t>(gm) * N + col1] =
            static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc1[vg]));
      }
    }
  }
#else
  (void)A; (void)W_iq3xxs; (void)Y; (void)M; (void)N;
#endif
}

template __global__ void glimmer_prefill_wmma_iq3_xxs_f16_gfx1101<4096>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_prefill_wmma_iq3_xxs_f16_gfx1101<6656>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_prefill_wmma_iq3_xxs_f16_gfx1101<19968>(
    const _Float16*, const uint8_t*, _Float16*, int, int);

// Active W7-W11 MALL swizzle & head-tile selection helpers (gfx1101, Wave32, SCR = 0 B)
[[nodiscard]] inline uint32_t qad_w7_mall_group_m(
    uint32_t tiles_m, uint32_t tiles_n, uint64_t tile_bytes_b) noexcept {
  return strata::glimmer::w7_hotpath::mall_recommend_group_m_w7(
      tiles_m, tiles_n, tile_bytes_b);
}

[[nodiscard]] inline uint32_t qad_w7_persistent_grid(
    uint64_t total_tiles, uint32_t wgs_per_wgp = 1U) noexcept {
  return strata::glimmer::w7_hotpath::mall_persistent_grid_size_w7(
      total_tiles, wgs_per_wgp);
}

[[nodiscard]] inline int qad_w9_head_tile_rows(int n_rows) noexcept {
  return strata::glimmer::w7_hotpath::select_head_tile_rows_w9_via_w7(n_rows);
}

}  // namespace strata::glimmer::hip_kernels
