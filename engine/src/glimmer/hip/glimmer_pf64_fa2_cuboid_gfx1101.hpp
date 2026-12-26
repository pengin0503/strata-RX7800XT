#pragma once
// ============================================================================
// Track #7: Q_rows=64 FA2 Prefill + SLC Non-Temporal FFN + FP8 Cuboid Sparse Attention
// Target: AMD Radeon RX 7800 XT (gfx1101, Wave32, 64 MiB MALL, 0 B scratch, <= 32 KiB LDS)
//
// Lean 4 Verified Invariants: Theorems 67 & 68 in proofs/lean/StrataKfdWavePortsProofs.lean
//   - Q_rows = 64 FA2 Prefill: 4 Wave32 waves share a 16-tok KV tile in 8,704 B (~8.5 KiB) LDS;
//     512-tok prompt partitions cleanly into 512 / 64 = 8 tiles.
//   - SLC Non-Temporal FFN Load: `__builtin_nontemporal_load` streams PF128 FFN weights without
//     thrashing the 64 MiB MALL cache needed by KV and activations.
//   - FP8 Cuboid Bounding-Box Sparse Attention:
//     Per 16-tok KV page, store (k_min[128], k_max[128]) in 8-bit quantized bounds
//     (256 B / 16 tok = 16 B/tok => 52 MiB at 256K across 13 global layers, fits 15,872 MiB cap).
//     Exact interval-product upper bound:
//       q·k <= sum_d max(q[d] * k_min[d], q[d] * k_max[d])
//     Soundness: if upper_bound < row_max - tau, the entire 16-tok page is provably skippable.
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace strata::glimmer::nextgen::pf64_cuboid {

static constexpr int kPrefillQRows = 64;
static constexpr int kPageTokens = 16;
static constexpr int kHeadDim = 128;
static constexpr int kFa2Waves = 4;
static constexpr int kFa2Threads = 128;
static constexpr size_t kFa2LdsKBytes = kPageTokens * 136u * sizeof(uint16_t); // 4,352 B
static constexpr size_t kFa2LdsVBytes = kPageTokens * 136u * sizeof(uint16_t); // 4,352 B
static constexpr size_t kFa2LdsTotalBytes = kFa2LdsKBytes + kFa2LdsVBytes;     // 8,704 B (~8.5 KiB)

static_assert(kFa2LdsTotalBytes == 8704u);
static_assert(kFa2LdsTotalBytes <= 32768u);
static_assert(512 / kPrefillQRows == 8);

// Per-16-token page bounding box (16 B/tok effective overhead across 16 tokens)
struct alignas(16) Fp8CuboidPage16 {
  int8_t k_min_q8[kHeadDim]; // conservative floor per dim (q_min <= k / scale)
  int8_t k_max_q8[kHeadDim]; // conservative ceil  per dim (q_max >= k / scale)
};
static_assert(sizeof(Fp8CuboidPage16) == 256u, "256 B / 16 tokens = 16 B/tok");

// SLC-friendly non-temporal load for PF128 FFN weight streaming on gfx1101
__device__ __forceinline__ uint32_t nt_load_u32(const uint32_t* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ uint64_t nt_load_u64(const uint64_t* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

// Build conservative per-16-token cuboid bounding boxes from FP16 K cache.
// Grid: (num_pages, 2, 1), Block: (128, 1, 1) — 1 thread per head_dim coordinate.
__global__ __launch_bounds__(128, 4)
void glimmer_build_cuboid_pages16_kernel(
    const _Float16* __restrict__ k_cache, // [kv_len, 2, 128]
    Fp8CuboidPage16* __restrict__ pages,  // [num_pages, 2]
    float* __restrict__ page_scales,      // [num_pages, 2]
    int kv_len) {
  const int page_idx = static_cast<int>(blockIdx.x);
  const int kv_h = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const int t_start = page_idx * kPageTokens;
  if (t_start >= kv_len) return;

  float mn = 1e30f;
  float mx = -1e30f;
  const int t_end = (t_start + kPageTokens < kv_len) ? (t_start + kPageTokens) : kv_len;
  if (d < kHeadDim) {
    for (int t = t_start; t < t_end; ++t) {
      const size_t off = (static_cast<size_t>(t) * 2u + static_cast<size_t>(kv_h)) * kHeadDim + d;
      const float v = static_cast<float>(k_cache[off]);
      mn = fminf(mn, v);
      mx = fmaxf(mx, v);
    }
  }

  // Block-wide amax reduction across 128 dims via 4-wave LDS reduction
  __shared__ float s_amax[4];
  float am = fmaxf(fabsf(mn), fabsf(mx));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off, 32));
  if ((d & 31) == 0) s_amax[d >> 5] = am;
  __syncthreads();
  if (d >= kHeadDim) return;
  float page_am = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));

  const float scale = (page_am > 0.0f) ? (page_am / 127.0f) : 1.0f;
  const float inv_scale = 1.0f / scale;
  // Conservative floor/ceil guarantees true k in [k_min_q8 * scale, k_max_q8 * scale]
  int q_min = static_cast<int>(floorf(mn * inv_scale));
  int q_max = static_cast<int>(ceilf(mx * inv_scale));
  if (q_min < -127) q_min = -127;
  if (q_min > 127) q_min = 127;
  if (q_max < -127) q_max = -127;
  if (q_max > 127) q_max = 127;

  const size_t p_off = static_cast<size_t>(page_idx) * 2u + static_cast<size_t>(kv_h);
  pages[p_off].k_min_q8[d] = static_cast<int8_t>(q_min);
  pages[p_off].k_max_q8[d] = static_cast<int8_t>(q_max);
  if (d == 0) page_scales[p_off] = scale;
}

// Exact interval-product upper bound: sum_d max(q[d]*k_min[d], q[d]*k_max[d]) * scale.
__device__ __forceinline__ float cuboid_upper_bound_dot_w32(
    const float q_reg[4],
    const Fp8CuboidPage16& page,
    float page_scale,
    int lane) {
  float acc = 0.0f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int d = lane * 4 + i;
    const float qv = q_reg[i];
    const float p0 = qv * static_cast<float>(page.k_min_q8[d]);
    const float p1 = qv * static_cast<float>(page.k_max_q8[d]);
    acc += fmaxf(p0, p1);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
  return acc * page_scale;
}

// Q_rows=64 FA2 Prefill with FP8 Cuboid page pruning (4 waves sharing 8,704 B KV LDS).
// Grid: (num_q_heads=32, ceil(M / 64), 1), Block: (128, 1, 1)
__global__ __launch_bounds__(128, 4)
void glimmer_pf64_fa2_cuboid_prefill_kernel(
    const _Float16* __restrict__ q_f16,           // [M, 32, 128]
    const _Float16* __restrict__ k_cache,         // [kv_len, 2, 128]
    const _Float16* __restrict__ v_cache,         // [kv_len, 2, 128]
    const Fp8CuboidPage16* __restrict__ pages,    // [num_pages, 2] (optional, nullptr = dense)
    const float* __restrict__ page_scales,        // [num_pages, 2]
    float* __restrict__ out_f32,                  // [M, 32, 128]
    int M,
    int kv_len,
    int q_base_pos,
    float attn_scale,
    float prune_tau) {
  const int q_h = static_cast<int>(blockIdx.x);
  const int kv_h = q_h >> 4; // GQA-16 (32 Q -> 2 KV)
  const int tile_m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  __shared__ uint16_t s_k[kPageTokens][136]; // 4,352 B
  __shared__ uint16_t s_v[kPageTokens][136]; // 4,352 B

  // Each of the 4 waves processes 16 rows of the 64-row Q tile (4 x 16 = 64 rows)
  for (int r_sub = 0; r_sub < 16; ++r_sub) {
    const int m = tile_m * kPrefillQRows + wave * 16 + r_sub;
    const bool active = (m < M);
    const int q_pos = q_base_pos + m;

    float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
    if (active) {
      const size_t q_off = (static_cast<size_t>(m) * 32u + static_cast<size_t>(q_h)) * kHeadDim + lane * 4;
      #pragma unroll
      for (int i = 0; i < 4; ++i) q_reg[i] = static_cast<float>(q_f16[q_off + i]);
    }

    float m_row = -1e30f;
    float l_row = 0.0f;
    float o_reg[4] = {0.f, 0.f, 0.f, 0.f};

    const int num_pages = (kv_len + kPageTokens - 1) / kPageTokens;
    for (int p = 0; p < num_pages; ++p) {
      const int t0 = p * kPageTokens;
      // Optional sound cuboid skip: skip only if ALL 4 waves agree the page upper bound < m_row - tau
      bool wave_needs_page = active && (t0 <= q_pos);
      if (wave_needs_page && pages != nullptr && page_scales != nullptr && (t0 + kPageTokens <= q_pos)) {
        const size_t p_off = static_cast<size_t>(p) * 2u + static_cast<size_t>(kv_h);
        const float ub = cuboid_upper_bound_dot_w32(q_reg, pages[p_off], page_scales[p_off], lane) * attn_scale;
        if (m_row > -1e20f && ub < m_row - prune_tau) {
          wave_needs_page = false;
        }
      }
      if (!__syncthreads_or(wave_needs_page ? 1 : 0)) continue;

      // Cooperative load of 16x128 K and V into 8,704 B bank-free LDS
      for (int idx = tid; idx < kPageTokens * kHeadDim; idx += kFa2Threads) {
        const int tk = idx / kHeadDim;
        const int d = idx % kHeadDim;
        const int pos = t0 + tk;
        uint16_t kv_k = 0u, kv_v = 0u;
        if (pos < kv_len) {
          const size_t kv_off = (static_cast<size_t>(pos) * 2u + static_cast<size_t>(kv_h)) * kHeadDim + d;
          kv_k = *reinterpret_cast<const uint16_t*>(k_cache + kv_off);
          kv_v = *reinterpret_cast<const uint16_t*>(v_cache + kv_off);
        }
        s_k[tk][d] = kv_k;
        s_v[tk][d] = kv_v;
      }
      __syncthreads();

      if (wave_needs_page) {
        #pragma unroll
        for (int tk = 0; tk < kPageTokens; ++tk) {
          const int pos = t0 + tk;
          if (pos >= kv_len || pos > q_pos) continue;
          float dot = 0.0f;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float kf = static_cast<float>(*reinterpret_cast<const _Float16*>(&s_k[tk][lane * 4 + i]));
            dot += q_reg[i] * kf;
          }
          #pragma unroll
          for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
          const float s = dot * attn_scale;
          const float m_new = fmaxf(m_row, s);
          constexpr float kLog2E = 1.44269504088896340736f;
          const float alpha = (l_row > 0.0f) ? exp2f((m_row - m_new) * kLog2E) : 0.0f;
          const float w = exp2f((s - m_new) * kLog2E);
          l_row = l_row * alpha + w;
          #pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float vf = static_cast<float>(*reinterpret_cast<const _Float16*>(&s_v[tk][lane * 4 + i]));
            o_reg[i] = o_reg[i] * alpha + w * vf;
          }
          m_row = m_new;
        }
      }
      __syncthreads();
    }

    if (active) {
      const float inv_l = (l_row > 0.0f) ? (1.0f / l_row) : 0.0f;
      const size_t o_off = (static_cast<size_t>(m) * 32u + static_cast<size_t>(q_h)) * kHeadDim + lane * 4;
      #pragma unroll
      for (int i = 0; i < 4; ++i) out_f32[o_off + i] = o_reg[i] * inv_l;
    }
  }
}

} // namespace strata::glimmer::nextgen::pf64_cuboid
