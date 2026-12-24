// glimmer_tree32_gfx1101.hpp
// Wave C: 32-node Adaptive Tree Verification Kernels for RX 7800 XT (gfx1101, Wave32).
// 0 B LDS, 0 B VGPR scratch, extern "C" symbols matching TreeNorm32Args / TreeAttention32Args / TreeCompact32Args.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"

namespace strata::glimmer::hip_kernels::tree32 {

static constexpr int   kHeadDim       = 128;
static constexpr int   kNumQHeads     = 32;
static constexpr int   kNumKvHeads    = 2;
static constexpr int   kMaxTreeNodes  = 32;
static constexpr float kInvSqrt128    = 0.08838834764831845f;
static constexpr float kLog2E         = 1.44269504088896340736f;

__device__ __forceinline__ float reduce4_det_f32(
    const float* __restrict__ part, size_t elem_off, size_t part_stride) {
  return part[elem_off] +
         part[elem_off + part_stride] +
         part[elem_off + 2ULL * part_stride] +
         part[elem_off + 3ULL * part_stride];
}

__device__ __forceinline__ float wave32_sub8_max_f32(float v) {
  v = fmaxf(v, __shfl_xor(v, 4, 32));
  v = fmaxf(v, __shfl_xor(v, 2, 32));
  v = fmaxf(v, __shfl_xor(v, 1, 32));
  return v;
}

}  // namespace strata::glimmer::hip_kernels::tree32

// ----------------------------------------------------------------------------
// 1. qknorm_rope_tree32_kernel
//    ABI: strata::kfd::TreeNorm32Args (128 B)
//    Grid: (n_q_heads + n_kv_heads, num_nodes, 1), Block: (32, 1, 1)
//    1 Wave32 per (head, tree_node), 2 RoPE pairs per lane = 128 dims, 0 B LDS.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) qknorm_rope_tree32_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_tree_cache,
    uint16_t* __restrict__ v_tree_cache,
    const int32_t* __restrict__ d_tree_depth,
    int32_t base_pos_arg,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t tree_kv_base,
    int32_t apply_rope,
    int32_t is_neox,
    float   neg_log2_theta_div64,
    float   eps,
    const int32_t* __restrict__ d_pos_ptr,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int32_t part_stride,
    int32_t num_nodes) {
  const int h_idx = static_cast<int>(blockIdx.x);
  const int m     = static_cast<int>(blockIdx.y);
  const int lane  = static_cast<int>(threadIdx.x);  // 0..31
  if (m >= num_nodes || m >= 32 || h_idx >= (n_q_heads + n_kv_heads)) return;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int pos      = base_pos + (d_tree_depth ? d_tree_depth[m] : m);
  const bool is_q    = (h_idx < n_q_heads);
  const int hd       = is_q ? h_idx : (h_idx - n_q_heads);

  float* vec = is_q
                   ? (Q + (static_cast<size_t>(m) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(hd)) * 128ULL)
                   : (K + (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;

  const int p0  = lane;
  const int p1  = lane + 32;
  const int i00 = is_neox ? p0 : (p0 * 2);
  const int i01 = is_neox ? (p0 + 64) : (p0 * 2 + 1);
  const int i10 = is_neox ? p1 : (p1 * 2);
  const int i11 = is_neox ? (p1 + 64) : (p1 * 2 + 1);

  const size_t kv_elem_base =
      (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);

  using strata::glimmer::hip_kernels::tree32::reduce4_det_f32;
  float x00 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i00), ps) : vec[i00];
  float x01 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i01), ps) : vec[i01];
  float x10 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i10), ps) : vec[i10];
  float x11 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i11), ps) : vec[i11];

  const float ss = strata::gfx1101::wave32::reduce_sum_f32(
      x00 * x00 + x01 * x01 + x10 * x10 + x11 * x11);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  x00 *= inv * (nw ? nw[i00] : 1.0f);
  x01 *= inv * (nw ? nw[i01] : 1.0f);
  x10 *= inv * (nw ? nw[i10] : 1.0f);
  x11 *= inv * (nw ? nw[i11] : 1.0f);

  if (apply_rope != 0) {
    const float f0 = exp2f(neg_log2_theta_div64 * static_cast<float>(p0));
    float sn0, cs0;
    sincosf(static_cast<float>(pos) * f0, &sn0, &cs0);
    const float r00 = x00 * cs0 - x01 * sn0;
    const float r01 = x00 * sn0 + x01 * cs0;
    x00 = r00;
    x01 = r01;

    const float f1 = exp2f(neg_log2_theta_div64 * static_cast<float>(p1));
    float sn1, cs1;
    sincosf(static_cast<float>(pos) * f1, &sn1, &cs1);
    const float r10 = x10 * cs1 - x11 * sn1;
    const float r11 = x10 * sn1 + x11 * cs1;
    x10 = r10;
    x11 = r11;
  }

  if (is_q || k_tree_cache == nullptr) {
    vec[i00] = x00;
    vec[i01] = x01;
    vec[i10] = x10;
    vec[i11] = x11;
  }

  if (!is_q && k_tree_cache != nullptr && v_tree_cache != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t base =
        (static_cast<size_t>(slot) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
    k_tree_cache[base + i00] = __half_as_ushort(__float2half(x00));
    k_tree_cache[base + i01] = __half_as_ushort(__float2half(x01));
    k_tree_cache[base + i10] = __half_as_ushort(__float2half(x10));
    k_tree_cache[base + i11] = __half_as_ushort(__float2half(x11));

    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    const float v00 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i00), ps)
                                 : V[kv_elem_base + static_cast<size_t>(i00)];
    const float v01 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i01), ps)
                                 : V[kv_elem_base + static_cast<size_t>(i01)];
    const float v10 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i10), ps)
                                 : V[kv_elem_base + static_cast<size_t>(i10)];
    const float v11 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i11), ps)
                                 : V[kv_elem_base + static_cast<size_t>(i11)];
    v_tree_cache[base + i00] = __half_as_ushort(__float2half(v00));
    v_tree_cache[base + i01] = __half_as_ushort(__float2half(v01));
    v_tree_cache[base + i10] = __half_as_ushort(__float2half(v10));
    v_tree_cache[base + i11] = __half_as_ushort(__float2half(v11));
  }
}

// ----------------------------------------------------------------------------
// 2. gqa_attn_tree32_gated_kernel
//    ABI: strata::kfd::TreeAttention32Args (136 B)
//    Grid: (32, M, 1), Block: (32, 1, 1)
//    1 Wave32 per (Q-head, tree_node), uint32_t 32-bit ancestor mask, 0 B LDS.
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) gqa_attn_tree32_gated_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_tree_cache,
    const uint16_t* __restrict__ v_tree_cache,
    const int32_t* __restrict__ d_tree_depth,
    const uint32_t* __restrict__ d_tree_masks,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int32_t M,
    int32_t base_pos_arg,
    int32_t is_swa,
    int32_t swa_window,
    int32_t kv_cap,
    int32_t tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_q8_scale,
    int32_t /*use_vec4*/,
    int32_t /*mask_bits*/) {
  const int qh   = static_cast<int>(blockIdx.x);   // 0..31
  const int m    = static_cast<int>(blockIdx.y);   // 0..M-1
  const int lane = static_cast<int>(threadIdx.x);  // 0..31
  const int clamped_m = (M < 0) ? 0 : (M > 32 ? 32 : M);
  if (qh >= 32 || m >= clamped_m) return;

  const int kvh = qh >> 4;  // 32Q / 2KV = 16:1
  int base = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  if (base < 0 || kv_cap <= 0) base = 0;
  else if (!is_swa && base > kv_cap) base = kv_cap;

  const int pos = base + (d_tree_depth ? d_tree_depth[m] : m);
  const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;

  using namespace strata::glimmer::hip_kernels::tree32;
  const size_t q_off = (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
                       static_cast<size_t>(lane) * 4ULL;
  const float scale = kInvSqrt128 * kLog2E;
  const float q0 = Q[q_off + 0] * scale;
  const float q1 = Q[q_off + 1] * scale;
  const float q2 = Q[q_off + 2] * scale;
  const float q3 = Q[q_off + 3] * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  int slot = is_swa ? ((kv_cap > 0) ? (k_start % kv_cap) : 0) : k_start;

  const uint32_t node_mask = (clamped_m >= 32) ? 0xFFFFFFFFu : ((1u << clamped_m) - 1u);
  uint32_t active = (d_tree_masks ? d_tree_masks[m] : (1u << m)) & node_mask;
  const int end = base + __popc(active);

  for (int kp = k_start; kp < end; ++kp) {
    int cur_slot = slot;
    const uint16_t* keys = k_cache;
    const uint16_t* values = v_cache;
    if (kp >= base) {
      cur_slot = tree_kv_base + (__ffs(active) - 1);
      active &= active - 1u;
      keys = k_tree_cache;
      values = v_tree_cache;
    }
    if (is_swa) {
      if (++slot == kv_cap) slot = 0;
    } else {
      ++slot;
    }

    const size_t kv_off = (static_cast<size_t>(cur_slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL +
                          static_cast<size_t>(lane) * 4ULL;
    const uint2 k4 = *reinterpret_cast<const uint2*>(keys + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = strata::gfx1101::wave32::reduce_sum_f32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p     = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint2 v4 = *reinterpret_cast<const uint2*>(values + kv_off);
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = strata::gfx1101::math::safe_sigmoid_f32(g);
    const float y = strata::gfx1101::math::sanitize_finite_f32(vals[j] * sig);
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }

  if (out_q8 != nullptr && out_q8_scale != nullptr) {
    float local_max = fmaxf(fmaxf(fabsf(y_vec[0]), fabsf(y_vec[1])),
                            fmaxf(fabsf(y_vec[2]), fabsf(y_vec[3])));
    const float amax = wave32_sub8_max_f32(local_max);
    const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if ((lane & 7) == 0) {
      const size_t sc_idx = (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 4ULL +
                            static_cast<size_t>(lane >> 3);
      out_q8_scale[sc_idx] = sc;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int qi = __float2int_rn(y_vec[j] * inv_sc);
      const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
      out_q8[q_off + j] = static_cast<int8_t>(qc);
    }
  }
}

// ----------------------------------------------------------------------------
// 3. tree_kv_compact32_kernel
//    ABI: strata::kfd::TreeCompact32Args (88 B)
//    Grid: (n_kv_heads, max_nodes, 1), Block: (32, 1, 1)
//    Copies accepted tree32 nodes [d_accepted_nodes[0..L-1]] -> [base_pos..base_pos+L-1].
// ----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32) tree_kv_compact32_kernel(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_tree_cache,
    const uint16_t* __restrict__ v_tree_cache,
    const uint8_t* __restrict__ d_accepted_nodes,
    int32_t accepted_len_arg,
    int32_t base_pos_arg,
    int32_t n_kv_heads,
    int32_t is_swa,
    int32_t kv_cap,
    int32_t tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_accepted_len,
    int32_t max_nodes,
    int32_t /*pad0*/) {
  const int i = static_cast<int>(blockIdx.y);
  int L = d_accepted_len ? *d_accepted_len : accepted_len_arg;
  if (L > max_nodes) L = max_nodes;
  if (L > 32) L = 32;
  if (i >= L) return;

  const int hd   = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);  // 0..31 (4 FP16 / lane = uint2)
  if (hd >= n_kv_heads || kv_cap <= 0) return;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int node_idx = static_cast<int>(d_accepted_nodes[i]);
  if (node_idx < 0 || node_idx >= max_nodes) return;

  const int src_slot = tree_kv_base + node_idx;
  const int dst_pos  = base_pos + i;
  const int dst_slot = is_swa ? (dst_pos % kv_cap) : dst_pos;
  if (!is_swa && (dst_slot < 0 || dst_slot >= kv_cap)) return;

  const size_t src_off = (static_cast<size_t>(src_slot) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL +
                         static_cast<size_t>(lane) * 4ULL;
  const size_t dst_off = (static_cast<size_t>(dst_slot) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL +
                         static_cast<size_t>(lane) * 4ULL;
  *reinterpret_cast<uint2*>(k_cache + dst_off) = *reinterpret_cast<const uint2*>(k_tree_cache + src_off);
  *reinterpret_cast<uint2*>(v_cache + dst_off) = *reinterpret_cast<const uint2*>(v_tree_cache + src_off);
}
