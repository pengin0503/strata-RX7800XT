#pragma once
// ============================================================================
// Wave B (gfx1101, Wave32, 0-scratch) DFlash-2 Kernels for Native KFD Path
// Matches ABI structs in engine/src/kfd_native/kfd_df2_wave_bc.hpp
// ============================================================================

#include <cmath>
#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Must be included inside `namespace strata::glimmer::df2_hip` in
// engine/src/glimmer/hip/glimmer_dflash2_gfx1101.hip under STRATA_NATIVE_KFD_ONLY.

// Helper: merge (v, idx) into a per-lane Top-2 pair (v0 >= v1).
__device__ __forceinline__ void df2_waveb_top2_insert(
    float v, int32_t idx, float& v0, int32_t& i0, float& v1, int32_t& i1) {
  if (v > v0 || (v == v0 && idx < i0)) {
    v1 = v0;
    i1 = i0;
    v0 = v;
    i0 = idx;
  } else if (v > v1 || (v == v1 && idx < i1)) {
    v1 = v;
    i1 = idx;
  }
}

// Helper: Wave32 Top-2 reduction using canonical wave32_max (no raw DPP/shfl loops).
__device__ __forceinline__ void df2_wave32_top2_reduce(
    float& v0, int32_t& i0, float& v1, int32_t& i1) {
  const float gmax0 = strata::glimmer::hip_common::wave32_max(v0);
  const uint32_t m0 = __ballot(v0 == gmax0);
  const int win0 = (m0 != 0u) ? (__ffs(m0) - 1) : 0;
  const int32_t best_i0 = __shfl(i0, win0, 32);

  const int lane = static_cast<int>(threadIdx.x) & 31;
  const float cand1 = (lane == win0) ? v1 : v0;
  const int32_t cidx1 = (lane == win0) ? i1 : i0;
  const float gmax1 = strata::glimmer::hip_common::wave32_max(cand1);
  const uint32_t m1 = __ballot(cand1 == gmax1);
  const int win1 = (m1 != 0u) ? (__ffs(m1) - 1) : 0;
  const int32_t best_i1 = __shfl(cidx1, win1, 32);

  v0 = gmax0;
  i0 = best_i0;
  v1 = gmax1;
  i1 = best_i1;
}

// ----------------------------------------------------------------------------
// 1. Q6_K LM-Head -> Top-2 Shortlist per CU Block (4 rows/pass, 0 B d_logits)
//    ABI: strata::kfd::Df2Q6kTop2ShortlistArgs (64 B)
//    Grid: (num_tiles, 1, 1), Block: (128, 1, 1)  [4 waves x 32 lanes]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128, 1) gemm_wmma_q6k_df2_top2_shortlist_kernel(
    const uint8_t* __restrict__ d_w_q6k_rep16,
    const uint16_t* __restrict__ d_x_f16,
    const int32_t* __restrict__ d_slot_to_tok,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    int32_t M_slots,
    int32_t V_shortlist,
    int32_t K,
    int32_t num_tiles,
    float output_mult,
    int32_t use_remap) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int tile_id = static_cast<int>(blockIdx.x);
  if (tile_id >= num_tiles || M_slots <= 0 || V_shortlist <= 0) return;

  __shared__ float s_wave_v[4][2];
  __shared__ int32_t s_wave_i[4][2];

  const int nb = K >> 8;
  const int total_grps = (V_shortlist + 15) >> 4;
  const int grp_beg = static_cast<int>((static_cast<int64_t>(tile_id) * total_grps) / num_tiles);
  const int grp_end = static_cast<int>((static_cast<int64_t>(tile_id + 1) * total_grps) / num_tiles);

  for (int m_base = 0; m_base < M_slots; m_base += 4) {
    float bv0_0 = -INFINITY, bv0_1 = -INFINITY, bv0_2 = -INFINITY, bv0_3 = -INFINITY;
    float bv1_0 = -INFINITY, bv1_1 = -INFINITY, bv1_2 = -INFINITY, bv1_3 = -INFINITY;
    int32_t bi0_0 = -1, bi0_1 = -1, bi0_2 = -1, bi0_3 = -1;
    int32_t bi1_0 = -1, bi1_1 = -1, bi1_2 = -1, bi1_3 = -1;

    for (int grp = grp_beg + wave; grp < grp_end; grp += 4) {
      const int n_row = grp * 16 + lane16;
      const uint8_t* w_grp = d_w_q6k_rep16 + static_cast<size_t>(grp) * nb * 3360ULL;
      float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

      for (int kb = 0; kb < nb; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 3360ULL;
        const float d_raw = __half2float(__ushort_as_half(
            reinterpret_cast<const uint16_t*>(tile)[lane16]));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint4 scu = reinterpret_cast<const uint4*>(tile + 32)[lane16];
        const uint4* qh_arr = reinterpret_cast<const uint4*>(tile + 288);
        const uint4* ql_arr = reinterpret_cast<const uint4*>(tile + 1312);

#pragma unroll 1
        for (int n128 = 0; n128 < 2; ++n128) {
          const uint4 qh_u4 = qh_arr[n128 * 32 + lane];
          const uint4 ql0_u4 = ql_arr[(n128 * 2 + 0) * 32 + lane];
          const uint4 ql1_u4 = ql_arr[(n128 * 2 + 1) * 32 + lane];
#pragma unroll 1
          for (int q_grp = 0; q_grp < 4; ++q_grp) {
            const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
            const int ql_shift = (q_grp >= 2) ? 4 : 0;
            const int qh_shift = 2 * q_grp;
            const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                              : ((q_grp < 2) ? scu.z : scu.w);
            const int8_t sc_b = static_cast<int8_t>(
                (sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
            const float ds = d * static_cast<float>(sc_b);
            const half16_t b_own = dequant_q6k_16_u4(ql_u4, qh_u4, ds, ql_shift, qh_shift);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k_sub = k_base + n128 * 128 + q_grp * 32;
            const half16_t a0 = load_a_frag_global(d_x_f16, m_base + lane16, M_slots, K, k_sub);
            const half16_t a1 = load_a_frag_global(d_x_f16, m_base + lane16, M_slots, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
        }
      }

      if (n_row < V_shortlist) {
        const int32_t tok_id = (use_remap && d_slot_to_tok != nullptr)
                                   ? d_slot_to_tok[n_row]
                                   : n_row;
        const float v_even = acc[0] * output_mult;
        const float v_odd  = acc[1] * output_mult;
        if (!is_hi) {
          if (m_base + 0 < M_slots) df2_waveb_top2_insert(v_even, tok_id, bv0_0, bi0_0, bv1_0, bi1_0);
          if (m_base + 2 < M_slots) df2_waveb_top2_insert(v_odd,  tok_id, bv0_2, bi0_2, bv1_2, bi1_2);
        } else {
          if (m_base + 1 < M_slots) df2_waveb_top2_insert(v_even, tok_id, bv0_1, bi0_1, bv1_1, bi1_1);
          if (m_base + 3 < M_slots) df2_waveb_top2_insert(v_odd,  tok_id, bv0_3, bi0_3, bv1_3, bi1_3);
        }
      }
    }

    const auto emit_row = [&](int r, float wv0, int32_t wi0, float wv1, int32_t wi1) {
      const int row = m_base + r;
      if (row >= M_slots) return;
      df2_wave32_top2_reduce(wv0, wi0, wv1, wi1);
      if (lane == 0) {
        s_wave_v[wave][0] = wv0;
        s_wave_i[wave][0] = wi0;
        s_wave_v[wave][1] = wv1;
        s_wave_i[wave][1] = wi1;
      }
      __syncthreads();

      if (tid == 0) {
        float fv0 = -INFINITY, fv1 = -INFINITY;
        int32_t fi0 = -1, fi1 = -1;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          df2_waveb_top2_insert(s_wave_v[w][0], s_wave_i[w][0], fv0, fi0, fv1, fi1);
          df2_waveb_top2_insert(s_wave_v[w][1], s_wave_i[w][1], fv0, fi0, fv1, fi1);
        }
        const size_t out_off = (static_cast<size_t>(row) * num_tiles + tile_id) * 2ULL;
        d_part_val[out_off + 0] = fv0;
        d_part_idx[out_off + 0] = fi0;
        d_part_val[out_off + 1] = fv1;
        d_part_idx[out_off + 1] = fi1;
      }
      __syncthreads();
    };
    emit_row(0, bv0_0, bi0_0, bv1_0, bi1_0);
    emit_row(1, bv0_1, bi0_1, bv1_1, bi1_1);
    emit_row(2, bv0_2, bi0_2, bv1_2, bi1_2);
    emit_row(3, bv0_3, bi0_3, bv1_3, bi1_3);
  }
}

// ----------------------------------------------------------------------------
// 2. Top-2 Merge Kernel: reduces `num_tiles` (e.g. 30 CU blocks) -> final
//    argmax + runner-up (margin = top_val[0] - top_val[1]) per row.
//    ABI: strata::kfd::Df2Top2MergeArgs (48 B)
//    Grid: (M_slots, 1, 1), Block: (32, 1, 1)  [1 Wave32 per row]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) df2_top2_merge_kernel(
    const float* __restrict__ d_part_val,
    const int32_t* __restrict__ d_part_idx,
    float* __restrict__ d_top_val,
    int32_t* __restrict__ d_top_idx,
    int32_t M_slots,
    int32_t num_tiles,
    int32_t out_k_stride,
    int32_t /*pad0*/) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M_slots) return;
  const int lane = static_cast<int>(threadIdx.x);

  float v0 = -INFINITY, v1 = -INFINITY;
  int32_t i0 = -1, i1 = -1;
  const size_t row_off = static_cast<size_t>(row) * num_tiles * 2ULL;

  for (int t = lane; t < num_tiles; t += 32) {
    const size_t p = row_off + static_cast<size_t>(t) * 2ULL;
    df2_waveb_top2_insert(d_part_val[p + 0], d_part_idx[p + 0], v0, i0, v1, i1);
    df2_waveb_top2_insert(d_part_val[p + 1], d_part_idx[p + 1], v0, i0, v1, i1);
  }

  df2_wave32_top2_reduce(v0, i0, v1, i1);

  if (lane == 0) {
    const int stride = (out_k_stride >= 2) ? out_k_stride : 2;
    const size_t out_base = static_cast<size_t>(row) * static_cast<size_t>(stride);
    d_top_val[out_base + 0] = v0;
    d_top_idx[out_base + 0] = i0;
    d_top_val[out_base + 1] = v1;
    d_top_idx[out_base + 1] = i1;
    for (int k = 2; k < stride; ++k) {
      d_top_val[out_base + k] = -INFINITY;
      d_top_idx[out_base + k] = 0;
    }
  }
}

// ----------------------------------------------------------------------------
// 3. Fused Conv s0 + FP16 + Per-32-Elem INT8 Activation Quantization (0-scratch)
//    ABI: strata::kfd::Df2ConvS0Vec4I8Args (56 B)
//    Grid: (ceil(H / 128), M, 1), Block: (32, 1, 1)  [1 Wave32 = 4 q8 blocks]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) df2_conv_s0_vec4_i8_kernel(
    const float* __restrict__ d_x_f32,
    const float* __restrict__ d_dyn_f32,
    const float* __restrict__ d_base_f32,
    uint16_t* __restrict__ d_out_f16,
    int8_t* __restrict__ d_out_q8,
    float* __restrict__ d_out_scale,
    int32_t M,
    int32_t H) {
  const int b = static_cast<int>(blockIdx.y);
  if (b >= M) return;
  const int n_groups = H >> 4;
  if (n_groups <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int c4_base = static_cast<int>(blockIdx.x) * 128;
  const size_t row_off = static_cast<size_t>(b) * static_cast<size_t>(H);
  const float* d_row = d_dyn_f32 + static_cast<size_t>(b) * (4 * n_groups);
  const int nb32 = H >> 5;

#pragma unroll
  for (int blk = 0; blk < 4; ++blk) {
    const int blk_c0 = c4_base + blk * 32;
    if (blk_c0 >= H) break;
    const int c = blk_c0 + lane;
    float y = 0.0f;
    if (c < H) {
      const int g = (c >> 4) < n_groups ? (c >> 4) : (n_groups - 1);
      const float d0 = d_row[g];
      y = (d_base_f32[c] + d0) * d_x_f32[row_off + c];
      if (b > 0) {
        const float d1 = d_row[n_groups + g];
        const float xp = d_x_f32[static_cast<size_t>(b - 1) * static_cast<size_t>(H) + c];
        y = fmaf(d_base_f32[H + c] + d1, xp, y);
      }
      if (d_out_f16 != nullptr) {
        d_out_f16[row_off + c] = __half_as_ushort(__float2half(y));
      }
    }

    const float amax = strata::glimmer::hip_common::wave32_max(fabsf(y));
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
      d_out_scale[static_cast<size_t>(b) * nb32 + (blk_c0 >> 5)] = sc;
    }
    if (c < H) {
      const int qi = __float2int_rn(y * inv_sc);
      const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
      d_out_q8[row_off + c] = static_cast<int8_t>(qc);
    }
  }
}

// ----------------------------------------------------------------------------
// 4. Q4_K (Tile16-SOA) x INT8 Dot-Product Projection (0-scratch Wave32)
//    ABI: strata::kfd::Df2GemmWmmaQ4kI8Args (48 B)
//    Grid: (ceil(N / 64), M, 1), Block: (128, 1, 1)  [4 waves x 32 lanes]
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(128) gemm_wmma_q4k_i8_kernel(
    const uint8_t* __restrict__ d_w_q4k_rep16,
    const int8_t* __restrict__ d_xq8,
    const float* __restrict__ d_xscale,
    float* __restrict__ d_y_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    float output_mult) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m = static_cast<int>(blockIdx.y);
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int n_row = grp * 16 + lane16;
  if (m >= M || grp * 16 >= N) return;

  const int nb = K >> 8;
  const int nb32 = K >> 5;
  const uint8_t* w_grp = d_w_q4k_rep16 + static_cast<size_t>(grp) * nb * 2304ULL;
  const int8_t* x_row = d_xq8 + static_cast<size_t>(m) * static_cast<size_t>(K);
  const float* xs_row = d_xscale + static_cast<size_t>(m) * static_cast<size_t>(nb32);

  float acc = 0.0f;
  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
    const uint32_t dm = reinterpret_cast<const uint32_t*>(tile)[lane16];
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(dm & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(dm >> 16)));

    uint8_t sc_bytes[12];
    const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
#pragma unroll
    for (int s = 0; s < 3; ++s) {
      const uint32_t sv = sc_arr[s * 16 + lane16];
      sc_bytes[s * 4 + 0] = static_cast<uint8_t>(sv & 0xFFu);
      sc_bytes[s * 4 + 1] = static_cast<uint8_t>((sv >> 8) & 0xFFu);
      sc_bytes[s * 4 + 2] = static_cast<uint8_t>((sv >> 16) & 0xFFu);
      sc_bytes[s * 4 + 3] = static_cast<uint8_t>((sv >> 24) & 0xFFu);
    }

    const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
    const int x_kb = kb * 256;
    const int xs_kb = kb * 8;

#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
      const uint4 q16 = qs_arr[j64 * 32 + lane];
      const uint32_t qwords[4] = {q16.x, q16.y, q16.z, q16.w};
      uint8_t sc_u = 0, m_u = 0;
      if (is_hi == 0) {
        strata::glimmer::hip_common::get_scale_min_k4_dev(j64 * 2, sc_bytes, sc_u, m_u);
      } else {
        strata::glimmer::hip_common::get_scale_min_k4_dev(j64 * 2 + 1, sc_bytes, sc_u, m_u);
      }
      const int k0 = x_kb + j64 * 64 + is_hi * 32;
      const float xs = xs_row[xs_kb + j64 * 2 + is_hi];

      int32_t sum_qx = 0;
      int32_t sum_x = 0;
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        const uint32_t qw = qwords[w];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int32_t xv0 = static_cast<int32_t>(x_row[k0 + w * 4 + b]);
          const int32_t xv1 = static_cast<int32_t>(x_row[k0 + 16 + w * 4 + b]);
          const int32_t qlo = static_cast<int32_t>((qw >> (8 * b)) & 0x0Fu);
          const int32_t qhi = static_cast<int32_t>((qw >> (8 * b + 4)) & 0x0Fu);
          sum_qx += qlo * xv0 + qhi * xv1;
          sum_x += xv0 + xv1;
        }
      }
      const float d_sc = d * static_cast<float>(sc_u);
      const float dm_m = dmin * static_cast<float>(m_u);
      acc = fmaf(xs, fmaf(d_sc, static_cast<float>(sum_qx), -dm_m * static_cast<float>(sum_x)), acc);
    }
  }

  acc += __shfl_xor(acc, 16, 32);
  if (is_hi == 0 && n_row < N) {
    d_y_f32[static_cast<size_t>(m) * static_cast<size_t>(N) + n_row] = acc * output_mult;
  }
}
