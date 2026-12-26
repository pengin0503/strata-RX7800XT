#pragma once

// ============================================================================
// Shelf Port #3: 2-Stage 3-Bit Signed Head Screen for Verify M=16/32 Q6_K LM-Head
// Target: AMD Radeon RX 7800 XT (gfx1101, Wave32, INT8 WMMA, 0 B flat-scratch)
//
// Stage 0 (startup, once): lm_head_q6k_to_3bit_screen_kernel
//   Repacks Tile16-SOA Q6_K (3,360 B/tile, 1,053 MiB) -> Tile16-SOA 3-bit signed
//   (1,600 B/tile, 501.15 MiB; per-128-K FP16 scale, q in {-3..+3}).
// Stage 1a (per verify):   lm_head_quant_f16_to_i8_per128_kernel
//   Quantizes layer-51 d_xf16 [M, K] -> per-128-K (d_xi8, d_xscale) (~6 us),
//   matching the 3-bit weight 128-K scale granularity so Stage 1b accumulates
//   8 INT8 WMMAs per 128-K half in pure INT32 before rescaling once!
// Stage 1b (per verify):   lm_head_3bit_screen_m16_kernel
//   XOR-swizzled s_X[16][256] + double-buffered tile prefetch + 5-op SWAR
//   3-bit signed decode `((sb << 8) - (sb << 2)) | lo` + pure INT32 8-WMMA
//   accumulation per 128-K half (4x fewer FP32/CVT ops).
// Stage 2a (per verify):   lm_head_3bit_pick_hot_kernel
//   1-WG 256-thread cooperative VGPR binary search (1 sync/iter, 0 atomics).
// Stage 2b (per verify):   gemm_wmma_q6k_lmhead_refine_argmax_kernel
//   Exact Q6_K FP16 WMMA ONLY on the unique hot blocks, writing `part_val/idx`
//   directly for existing `reduce_lmhead_argmax_tiles_kernel` (KL = 0.000000).
// ============================================================================

namespace strata::glimmer::df2_hip {

namespace head_screen {

constexpr uint32_t kTileBytes3Bit = 1600u; // 64 (scales) + 512 (hi1) + 512 (lo2_0) + 512 (lo2_1)
constexpr uint32_t kBlockVocab    = 128u;  // 8 Tile16 groups per 256-thread WG
constexpr uint32_t kMaxBlocks     = 2048u; // Up to 262,144 vocab rows

__device__ __forceinline__ uint32_t u4_get(uint4 v, int idx) noexcept {
  return (idx == 0) ? v.x : ((idx == 1) ? v.y : ((idx == 2) ? v.z : v.w));
}

__device__ __forceinline__ iq3_i8x16_t decode_3bit_16_swar(
    uint32_t lo2_w, uint32_t hi_pair, int shift0) noexcept {
  union { iq3_i8x16_t f; uint32_t u[4]; } out;
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t lo = (lo2_w >> (2 * p)) & 0x03030303u;
    const uint32_t sb = (hi_pair >> (shift0 + p)) & 0x01010101u;
    out.u[p] = ((sb << 8) - (sb << 2)) | lo;
  }
  return out.f;
}

__device__ __forceinline__ float hs_wave32_max(float v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 32));
  }
  return v;
}

__device__ __forceinline__ uint32_t hs_wave32_sum_u32(uint32_t v) noexcept {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

}  // namespace head_screen

extern "C" __global__ void __launch_bounds__(128)
lm_head_quant_f16_to_i8_per128_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ S,
    int M,
    int K) {
  __shared__ float s_wmax[4];
  const int blk  = static_cast<int>(blockIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int tid  = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  if (blk >= nb128 || m >= M) return;

  const size_t idx = static_cast<size_t>(m) * K + static_cast<size_t>(blk) * 128u + tid;
  const float v = __half2float(__ushort_as_half(X[idx]));
  float amax = head_screen::hs_wave32_max(fabsf(v));
  if (lane == 0) s_wmax[wave] = amax;
  __syncthreads();
  amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));

  const float d  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q = __float2int_rn(v * id);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  Q[idx] = static_cast<int8_t>(q);
  if (tid == 0) S[static_cast<size_t>(blk) * M + m] = d;
}

extern "C" __global__ void __launch_bounds__(32)
lm_head_q6k_to_3bit_screen_kernel(
    const uint8_t* __restrict__ W_q6k,
    uint8_t* __restrict__ W_3bit,
    int V,
    int K) {
  const int grp = static_cast<int>(blockIdx.x);
  const int kb  = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int nb = K >> 8;
  const int n_row = grp * 16 + lane16;

  uint8_t* dst_tile = W_3bit + (static_cast<size_t>(grp) * nb + kb) * head_screen::kTileBytes3Bit;
  uint32_t* dst_sc   = reinterpret_cast<uint32_t*>(dst_tile);
  uint4*    dst_hi1  = reinterpret_cast<uint4*>(dst_tile + 64);
  uint4*    dst_lo20 = reinterpret_cast<uint4*>(dst_tile + 576);
  uint4*    dst_lo21 = reinterpret_cast<uint4*>(dst_tile + 1088);

  if (n_row >= V) {
    if (is_hi == 0) dst_sc[lane16] = 0u;
    dst_hi1[lane]  = make_uint4(0u, 0u, 0u, 0u);
    dst_lo20[lane] = make_uint4(0u, 0u, 0u, 0u);
    dst_lo21[lane] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const uint8_t* src_tile = W_q6k + (static_cast<size_t>(grp) * nb + kb) * 3360ULL;
  const float d_raw = __half2float(__ushort_as_half(
      reinterpret_cast<const uint16_t*>(src_tile)[lane16]));
  const float d = isfinite(d_raw) ? d_raw : 0.0f;
  const uint4 scu = reinterpret_cast<const uint4*>(src_tile + 32)[lane16];
  const uint4* qh_arr = reinterpret_cast<const uint4*>(src_tile + 288);
  const uint4* ql_arr = reinterpret_cast<const uint4*>(src_tile + 1312);

  uint16_t sc_h[2] = {0u, 0u};
  uint32_t hi_words[4] = {0u, 0u, 0u, 0u};
  uint32_t lo_words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

#pragma unroll
  for (int n128 = 0; n128 < 2; ++n128) {
    const uint4 qh_u4  = qh_arr[n128 * 32 + lane];
    const uint4 ql0_u4 = ql_arr[(n128 * 2 + 0) * 32 + lane];
    const uint4 ql1_u4 = ql_arr[(n128 * 2 + 1) * 32 + lane];

    float amax = 0.0f;
#pragma unroll
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
      const int ql_shift = (q_grp >= 2) ? 4 : 0;
      const int qh_shift = 2 * q_grp;
      const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                        : ((q_grp < 2) ? scu.z : scu.w);
      const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
      const float ds = d * static_cast<float>(sc_b);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t ql_w = head_screen::u4_get(ql_u4, p);
        const uint32_t qh_w = head_screen::u4_get(qh_u4, p);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint32_t lb = (ql_w >> (8 * b)) & 0xFFu;
          const uint32_t hb = (qh_w >> (8 * b)) & 0xFFu;
          const int q6 = static_cast<int>(((lb >> ql_shift) & 0x0Fu) |
                                          (((hb >> qh_shift) & 0x03u) << 4)) - 32;
          amax = fmaxf(amax, fabsf(ds * static_cast<float>(q6)));
        }
      }
    }
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    const uint16_t h_sc = __half_as_ushort(__float2half(amax * (1.0f / 3.0f)));
    sc_h[n128] = h_sc;
    const float sc_f = __half2float(__ushort_as_half(h_sc));
    const float inv_sc = (sc_f > 1e-12f) ? (1.0f / sc_f) : 0.0f;

#pragma unroll
    for (int q_grp = 0; q_grp < 4; ++q_grp) {
      const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
      const int ql_shift = (q_grp >= 2) ? 4 : 0;
      const int qh_shift = 2 * q_grp;
      const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                        : ((q_grp < 2) ? scu.z : scu.w);
      const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
      const float ds_inv = (d * static_cast<float>(sc_b)) * inv_sc;
      uint32_t lo2_w = 0u;
      uint32_t hi1_half = 0u;
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        const uint32_t ql_w = head_screen::u4_get(ql_u4, p);
        const uint32_t qh_w = head_screen::u4_get(qh_u4, p);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const uint32_t lb = (ql_w >> (8 * b)) & 0xFFu;
          const uint32_t hb = (qh_w >> (8 * b)) & 0xFFu;
          const int q6 = static_cast<int>(((lb >> ql_shift) & 0x0Fu) |
                                          (((hb >> qh_shift) & 0x03u) << 4)) - 32;
          int q3 = __float2int_rn(static_cast<float>(q6) * ds_inv);
          q3 = (q3 < -3) ? -3 : ((q3 > 3) ? 3 : q3);
          lo2_w    |= (static_cast<uint32_t>(q3) & 3u) << (8 * b + 2 * p);
          hi1_half |= ((q3 < 0) ? 1u : 0u) << (8 * b + p);
        }
      }
      const int ib32 = n128 * 4 + q_grp;
      lo_words[ib32] = lo2_w;
      hi_words[ib32 >> 1] |= (hi1_half << ((ib32 & 1) ? 4 : 0));
    }
  }

  if (is_hi == 0) {
    dst_sc[lane16] = static_cast<uint32_t>(sc_h[0]) | (static_cast<uint32_t>(sc_h[1]) << 16);
  }
  dst_hi1[lane]  = make_uint4(hi_words[0], hi_words[1], hi_words[2], hi_words[3]);
  dst_lo20[lane] = make_uint4(lo_words[0], lo_words[1], lo_words[2], lo_words[3]);
  dst_lo21[lane] = make_uint4(lo_words[4], lo_words[5], lo_words[6], lo_words[7]);
}

extern "C" __global__ void __launch_bounds__(256, 4)
lm_head_3bit_screen_m16_kernel(
    const uint8_t* __restrict__ W_3bit,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs_per128,
    float* __restrict__ hs_bmax,
    int M,
    int V,
    int K,
    int nb_v,
    float output_mult) {
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) float  s_dx[2][2][8];
  __shared__ float s_wmax[16][8];

  const int tid    = static_cast<int>(threadIdx.x);
  const int wave   = tid >> 5;
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi  = lane >> 4;

  const int blk    = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem  = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int grp    = blk * 8 + wave;
  const int u_grp  = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < V);
  const int n_row  = u_grp * 16 + lane16;
  const int nb     = K >> 8;

  const uint8_t* w_grp = grp_valid
      ? (W_3bit + static_cast<size_t>(u_grp) * nb * head_screen::kTileBytes3Bit)
      : nullptr;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  uint32_t sc_next = 0u;
  uint4 hi1_next   = make_uint4(0u, 0u, 0u, 0u);
  uint4 lo20_next  = make_uint4(0u, 0u, 0u, 0u);
  uint4 lo21_next  = make_uint4(0u, 0u, 0u, 0u);
  if (grp_valid && nb > 0) {
    sc_next   = reinterpret_cast<const uint32_t*>(w_grp)[lane16];
    hi1_next  = reinterpret_cast<const uint4*>(w_grp + 64)[lane];
    lo20_next = reinterpret_cast<const uint4*>(w_grp + 576)[lane];
    lo21_next = reinterpret_cast<const uint4*>(w_grp + 1088)[lane];
  }

  const int8_t* Xq_tile = Xq + static_cast<size_t>(m_base) * K;
  const int st_mr  = tid >> 4;
  const int st_c16 = tid & 15;
  const int st_sw  = (st_c16 ^ st_mr) << 4;

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    {
      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
      if (st_mr < m_rem) {
        xv = *reinterpret_cast<const uint4*>(Xq_tile + static_cast<size_t>(st_mr) * K + k_base + st_c16 * 16);
      }
      *reinterpret_cast<uint4*>(&s_X[st_mr][st_sw]) = xv;
    }
    if (tid < 32) {
      const int h = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs_per128[static_cast<size_t>(kb * 2 + h) * M + (m_base + m)];
      s_dx[h][m & 1][m >> 1] = sc;
    }
    __syncthreads();

    if (grp_valid) {
      const uint32_t sc_cur  = sc_next;
      const uint4    hi1_cur = hi1_next;
      const uint4    lo0_cur = lo20_next;
      const uint4    lo1_cur = lo21_next;
      if (kb + 1 < nb) {
        const uint8_t* ntile = w_grp + static_cast<size_t>(kb + 1) * head_screen::kTileBytes3Bit;
        sc_next   = reinterpret_cast<const uint32_t*>(ntile)[lane16];
        hi1_next  = reinterpret_cast<const uint4*>(ntile + 64)[lane];
        lo20_next = reinterpret_cast<const uint4*>(ntile + 576)[lane];
        lo21_next = reinterpret_cast<const uint4*>(ntile + 1088)[lane];
      }

      const float sw0 = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_cur & 0xFFFFu)));
      const float sw1 = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_cur >> 16)));

#pragma unroll
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint4 lo_u4 = (n128 == 0) ? lo0_cur : lo1_cur;
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int ib32 = n128 * 4 + q;
          const uint32_t lo2_w   = head_screen::u4_get(lo_u4, q);
          const uint32_t hi_pair = head_screen::u4_get(hi1_cur, ib32 >> 1);
          const int shift0 = (q & 1) ? 4 : 0;

          const iq3_i8x16_t b_own = head_screen::decode_3bit_16_swar(lo2_w, hi_pair, shift0);
          const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + is_hi) ^ lane16) << 4]);
          const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + (is_hi ^ 1)) ^ lane16) << 4]);
          iv = iq3_i8_wmma(a0, b_own, iv);
          const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
          iv = iq3_i8_wmma(a1, b_oth, iv);
        }
        const float sw = (n128 == 0) ? sw0 : sw1;
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[n128][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[n128][is_hi][4]);
        acc[0] = fmaf(static_cast<float>(iv[0]), sw * dx0.x, acc[0]);
        acc[1] = fmaf(static_cast<float>(iv[1]), sw * dx0.y, acc[1]);
        acc[2] = fmaf(static_cast<float>(iv[2]), sw * dx0.z, acc[2]);
        acc[3] = fmaf(static_cast<float>(iv[3]), sw * dx0.w, acc[3]);
        acc[4] = fmaf(static_cast<float>(iv[4]), sw * dx1.x, acc[4]);
        acc[5] = fmaf(static_cast<float>(iv[5]), sw * dx1.y, acc[5]);
        acc[6] = fmaf(static_cast<float>(iv[6]), sw * dx1.z, acc[6]);
        acc[7] = fmaf(static_cast<float>(iv[7]), sw * dx1.w, acc[7]);
      }
    }
    if (kb + 1 < nb) __syncthreads();
  }

  const float sign_mul = (output_mult < 0.0f) ? -1.0f : (output_mult > 0.0f ? 1.0f : 0.0f);
#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int lm = vg * 2 + is_hi;
    const int gm = m_base + lm;
    float mv = (n_row < V && gm < M && isfinite(acc[vg])) ? (acc[vg] * sign_mul) : -INFINITY;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      mv = fmaxf(mv, __shfl_xor(mv, off, 32));
    }
    if (lane16 == 0 && lm < m_rem) {
      s_wmax[lm][wave] = mv;
    }
  }
  __syncthreads();

  if (tid < m_rem) {
    const float m0 = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
    const float m1 = fmaxf(fmaxf(s_wmax[tid][4], s_wmax[tid][5]), fmaxf(s_wmax[tid][6], s_wmax[tid][7]));
    hs_bmax[static_cast<size_t>(m_base + tid) * nb_v + blk] = fmaxf(m0, m1);
  }
}

extern "C" __global__ void __launch_bounds__(32)
lm_head_3bit_pick_rows_w32_kernel(
    const float* __restrict__ hs_bmax,
    uint32_t* __restrict__ row_picks,
    int M,
    int nb_v,
    int hs_hot) {
  // 1 Wave32 per row m across M CUs in parallel: 0 s_barrier, 0 atomics!
  __shared__ float s_bm[head_screen::kMaxBlocks];
  const uint32_t m    = static_cast<uint32_t>(blockIdx.x);
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
  const uint32_t nb   = static_cast<uint32_t>(nb_v);
  const uint32_t hot  = (static_cast<uint32_t>(hs_hot) < nb) ? static_cast<uint32_t>(hs_hot) : nb;
  if (m >= static_cast<uint32_t>(M) || nb == 0u || nb > head_screen::kMaxBlocks) return;

  const float* bm = hs_bmax + static_cast<size_t>(m) * nb;
  float lo = 3.402823466e+38f;
  float hi = -3.402823466e+38f;
  for (uint32_t g = lane; g < nb; g += 32u) {
    const float v = bm[g];
    s_bm[g] = v;
    lo = fminf(lo, v);
    hi = fmaxf(hi, v);
  }
  float lo_t = -head_screen::hs_wave32_max(-lo);
  float hi_t =  head_screen::hs_wave32_max(hi);
  if (!isfinite(lo_t) || !isfinite(hi_t)) {
    lo_t = 0.0f;
    hi_t = 0.0f;
  }

#pragma unroll
  for (int it = 0; it < 16; ++it) {
    const float mid = 0.5f * (lo_t + hi_t);
    uint32_t cnt = 0u;
    for (uint32_t g = lane; g < nb; g += 32u) {
      if (s_bm[g] >= mid) ++cnt;
    }
    const uint32_t tot = head_screen::hs_wave32_sum_u32(cnt);
    if (tot > hot) lo_t = mid;
    else           hi_t = mid;
  }

  uint32_t* out = row_picks + static_cast<size_t>(m) * static_cast<size_t>(hs_hot);
  uint32_t out_pos = 0u;
  const uint32_t lane_lt_mask = (1u << lane) - 1u;

  for (uint32_t g = lane; g < nb; g += 32u) {
    const bool hit = (s_bm[g] >= hi_t);
    const uint32_t mask = static_cast<uint32_t>(__ballot(hit));
    if (mask != 0u) {
      const uint32_t rank = __popc(mask & lane_lt_mask);
      if (hit && out_pos + rank < hot) {
        out[out_pos + rank] = g;
      }
      out_pos += __popc(mask);
      if (out_pos >= hot) {
        out_pos = hot;
        break;
      }
    }
  }

  if (out_pos < hot) {
    for (uint32_t g = lane; g < nb; g += 32u) {
      const float v = s_bm[g];
      const bool tie = (v < hi_t && v >= lo_t);
      const uint32_t mask = static_cast<uint32_t>(__ballot(tie));
      if (mask != 0u) {
        const uint32_t rank = __popc(mask & lane_lt_mask);
        if (tie && out_pos + rank < hot) {
          out[out_pos + rank] = g;
        }
        out_pos += __popc(mask);
        if (out_pos >= hot) {
          out_pos = hot;
          break;
        }
      }
    }
  }

  for (uint32_t k = out_pos + lane; k < static_cast<uint32_t>(hs_hot); k += 32u) {
    out[k] = 0xFFFFFFFFu;
  }
}

extern "C" __global__ void __launch_bounds__(256)
lm_head_3bit_dedup_hot_kernel(
    const uint32_t* __restrict__ row_picks,
    uint32_t* __restrict__ unique_blocks,
    uint32_t* __restrict__ unique_count,
    int total_picks,
    int nb_v,
    int max_unique) {
  __shared__ uint32_t s_seen[head_screen::kMaxBlocks];
  __shared__ uint32_t s_cnt;
  const uint32_t t  = static_cast<uint32_t>(threadIdx.x);
  const uint32_t nb = static_cast<uint32_t>(nb_v);
  if (nb == 0u || nb > head_screen::kMaxBlocks) {
    if (t == 0u && unique_count != nullptr) *unique_count = 0u;
    return;
  }
  for (uint32_t g = t; g < nb; g += 256u) s_seen[g] = 0u;
  if (t == 0u) s_cnt = 0u;
  __syncthreads();

  for (uint32_t i = t; i < static_cast<uint32_t>(total_picks); i += 256u) {
    const uint32_t g = row_picks[i];
    if (g < nb) s_seen[g] = 1u;
  }
  __syncthreads();

  const uint32_t cap_u = static_cast<uint32_t>(max_unique);
  for (uint32_t g = t; g < nb; g += 256u) {
    if (s_seen[g] != 0u) {
      const uint32_t idx = atomicAdd(&s_cnt, 1u);
      if (idx < cap_u) unique_blocks[idx] = g;
    }
  }
  __syncthreads();
  if (t == 0u) {
    *unique_count = (s_cnt < cap_u) ? s_cnt : cap_u;
  }
}

extern "C" __global__ void __launch_bounds__(256)
gemm_wmma_q6k_lmhead_refine_argmax_kernel(
    const uint8_t* __restrict__ W_q6k,
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ unique_blocks,
    const uint32_t* __restrict__ unique_count,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M,
    int V,
    int K,
    int max_unique,
    float output_mult) {
  const int tid    = static_cast<int>(threadIdx.x);
  const int wave   = tid >> 5;
  const int lane   = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi  = lane >> 4;

  const int u      = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem  = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int ucnt   = static_cast<int>(*unique_count);

  if (u >= ucnt) {
    if (tid < m_rem) {
      const size_t out_off = static_cast<size_t>(m_base + tid) * max_unique + u;
      part_val[out_off] = -INFINITY;
      part_idx[out_off] = -1;
    }
    return;
  }

  const int blk = static_cast<int>(unique_blocks[u]);
  const uint16_t* X_tile = X + static_cast<size_t>(m_base) * K;
  const int grp   = blk * 8 + wave;
  const int n_row = grp * 16 + lane16;
  const int nb    = K >> 8;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < V) {
    const uint8_t* w_base = W_q6k + static_cast<size_t>(grp) * nb * 3360ULL;
    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      const uint8_t* tile = w_base + static_cast<size_t>(kb) * 3360ULL;
      const float d_raw = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const uint4 scu = reinterpret_cast<const uint4*>(tile + 32)[lane16];
      const uint4* qh_arr = reinterpret_cast<const uint4*>(tile + 288);
      const uint4* ql_arr = reinterpret_cast<const uint4*>(tile + 1312);

#pragma unroll
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint4 qh_u4  = qh_arr[n128 * 32 + lane];
        const uint4 ql0_u4 = ql_arr[(n128 * 2 + 0) * 32 + lane];
        const uint4 ql1_u4 = ql_arr[(n128 * 2 + 1) * 32 + lane];
#pragma unroll
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
          const int ql_shift = (q_grp >= 2) ? 4 : 0;
          const int qh_shift = 2 * q_grp;
          const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                            : ((q_grp < 2) ? scu.z : scu.w);
          const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
          const float ds = d * static_cast<float>(sc_b);
          const int k_sub = k_base + n128 * 128 + q_grp * 32;
          const half16_t a0 = load_a_frag_global(X_tile, lane16, m_rem, K, k_sub);
          const half16_t a1 = load_a_frag_global(X_tile, lane16, m_rem, K, k_sub + 16);
          const half16_t b_own = dequant_q6k_16_u4(ql_u4, qh_u4, ds, ql_shift, qh_shift);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
        }
      }
    }
  }

  __shared__ float   s_wave_v[16][8];
  __shared__ int32_t s_wave_i[16][8];
  const float sign_mul = (output_mult < 0.0f) ? -1.0f : (output_mult > 0.0f ? 1.0f : 0.0f);

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int lm = vg * 2 + is_hi;
    const int gm = m_base + lm;
    float bv   = (n_row < V && gm < M) ? (acc[vg] * sign_mul) : -INFINITY;
    int32_t bi = (n_row < V && gm < M) ? n_row : -1;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (df2_top2_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane16 == 0 && lm < m_rem) {
      s_wave_v[lm][wave] = bv;
      s_wave_i[lm][wave] = bi;
    }
  }
  __syncthreads();

  if (tid < m_rem) {
    float bv   = s_wave_v[tid][0];
    int32_t bi = s_wave_i[tid][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float cv   = s_wave_v[tid][w];
      const int32_t ci = s_wave_i[tid][w];
      if (df2_top2_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
    const size_t out_off = static_cast<size_t>(m_base + tid) * max_unique + u;
    part_val[out_off] = bv;
    part_idx[out_off] = bi;
  }
}

}  // namespace strata::glimmer::df2_hip
