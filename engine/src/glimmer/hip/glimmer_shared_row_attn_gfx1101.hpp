#pragma once
// RDNA3 (gfx1101) Shared-Row Attention + Masked-V Zeroing (0 B scratch, 10,688 B LDS)
// Absolute 64-key split geometry shared identically by M=1 decode and M<=16 verify/tree,
// 4-Q-head shared KV tile reuse per CTA (128 threads = 4 Wave32), and exact per-row
// Masked-V zeroing on partially visible boundary tiles so future/evicted V values can
// never shift PV accumulation by even 1 ulp.

#include <cstdint>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "glimmer_shared_row_split.hpp"

namespace strata::glimmer::df2_hip::shared_row {

inline constexpr int32_t kSplitKeys    = 64;
inline constexpr int32_t kTileKeys     = 16;
inline constexpr int32_t kQHeadsPerCta = 4;
inline constexpr int32_t kQHeadGroups  = 8;    // 32 / 4
inline constexpr int32_t kHeadDim      = 128;
inline constexpr int32_t kNumQHeads    = 32;
inline constexpr int32_t kNumKvHeads   = 2;
inline constexpr int32_t kSwaWindow    = 2048;
inline constexpr int32_t kQStride      = 136;  // 128 + 8 bank-conflict padding
inline constexpr int32_t kKStride      = 136;
inline constexpr int32_t kVStride      = 24;   // 16 + 8 bank-conflict padding
inline constexpr float   kAttnScale    = 0.08838834764831845f; // 1 / sqrt(128)
inline constexpr float   kLog2E        = 1.44269504088896340736f;

__device__ __forceinline__ int sr_ring_slot(int kp, int is_swa, int kv_cap) {
  if (!is_swa) return kp;
  const int r = kp % kv_cap;
  return (r < 0) ? (r + kv_cap) : r;
}

__device__ __forceinline__ float sr_f16_to_f32(uint16_t bits) {
  __half h = *reinterpret_cast<const __half*>(&bits);
  return __half2float(h);
}

__device__ __forceinline__ uint16_t sr_f32_to_f16(float x) {
  __half h = __float2half(x);
  return *reinterpret_cast<const uint16_t*>(&h);
}

// Pass 1: Absolute 64-key split attention with 4-Q-head shared KV tile reuse.
// Grid  = (8, ceil(M / 16), num_splits)
// Block = (128, 1, 1) -> 4 Wave32 (1 Q-head per wave, all 4 share s_K & s_VT in LDS)
extern "C" __global__ void __launch_bounds__(128, 1)
glimmer_shared_row_attn_split64_f16_kernel(
    const float*    __restrict__ Q,            // [M, 32, 128]
    const uint16_t* __restrict__ k_cache_f16,  // [kv_cap, 2, 128]
    const uint16_t* __restrict__ v_cache_f16,  // [kv_cap, 2, 128]
    const uint16_t* __restrict__ tree_k_f16,   // nullptr if linear; [16, 2, 128] if tree
    const uint16_t* __restrict__ tree_v_f16,   // nullptr if linear; [16, 2, 128] if tree
    const int32_t*  __restrict__ depth,        // nullptr if linear; [M]
    const uint16_t* __restrict__ masks,        // nullptr if linear; [M]
    float*          __restrict__ part_o,       // [M, 32, num_splits, 128]
    float*          __restrict__ part_m,       // [M, 32, num_splits]
    float*          __restrict__ part_l,       // [M, 32, num_splits]
    int32_t M,
    int32_t start_pos,
    int32_t is_swa,
    int32_t swa_window,
    int32_t kv_cap,
    int32_t num_splits,
    int32_t is_tree,
    int32_t /*pad0*/,
    const int32_t*  __restrict__ d_pos_ptr) {
  if (kv_cap <= 0 || num_splits <= 0 || (is_swa && (swa_window <= 0 || kv_cap < swa_window))) {
    return;
  }

  const int tid       = threadIdx.x;        // 0..127
  const int wave_id   = tid >> 5;           // 0..3 (4 Q-heads per CTA)
  const int lane      = tid & 31;           // 0..31
  const int qh_group  = blockIdx.x;         // 0..7
  const int qh        = qh_group * kQHeadsPerCta + wave_id; // 0..31
  const int kvh       = qh >> 4;            // 0..1 (GQA 16:1)
  const int m_base    = blockIdx.y * kTileKeys;
  const int split_id  = blockIdx.z;         // 0..num_splits-1
  const int cur_m     = min(kTileKeys, M - m_base);
  if (cur_m <= 0) return;

  int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  if (base_pos < 0) base_pos = 0;
  if (!is_swa && base_pos >= kv_cap) base_pos = kv_cap - 1;

  // Shared KV tile staging (4,352 B + 6,144 B + 192 B = 10,688 B; well under 32 KiB)
  __shared__ uint16_t s_K[kTileKeys][kKStride];
  __shared__ uint16_t s_VT[kHeadDim][kVStride];
  __shared__ int      s_q_lo[kTileKeys];
  __shared__ int      s_q_hi[kTileKeys];
  __shared__ unsigned s_q_mask[kTileKeys];

  // Determine CTA-wide visible absolute key range [k_min, k_limit]
  int q_min_pos = base_pos + m_base;
  int q_max_pos = q_min_pos + cur_m - 1;
  if (is_tree) {
    q_min_pos = q_max_pos = base_pos + depth[m_base];
    for (int r = 1; r < cur_m; ++r) {
      const int rp = base_pos + depth[m_base + r];
      if (rp < q_min_pos) q_min_pos = rp;
      if (rp > q_max_pos) q_max_pos = rp;
    }
  }
  const int k_min = (is_swa && q_min_pos >= swa_window) ? (q_min_pos - swa_window + 1) : 0;
  const int k_limit = (!is_swa && q_max_pos >= kv_cap) ? (kv_cap - 1) : q_max_pos;
  const int s_begin = k_min / kSplitKeys;
  const int s_end   = (k_limit >= 0) ? (k_limit / kSplitKeys) : -1;

  static_assert(kNumQHeads == 32 && kTileKeys <= 32);
  if (publish_empty_split(s_end, part_l, m_base, cur_m, qh, lane, num_splits, split_id))
    return;

  // Each wave owns 1 Q-head across cur_m rows; lanes 0..31 cover 4 dims each (32 * 4 = 128)
  const int d_base = lane * 4;
  float o_acc[kTileKeys][4];
  float m_acc[kTileKeys];
  float l_acc[kTileKeys];
#pragma unroll
  for (int r = 0; r < kTileKeys; ++r) {
    m_acc[r] = -1e30f;
    l_acc[r] = 0.0f;
    o_acc[r][0] = 0.0f;
    o_acc[r][1] = 0.0f;
    o_acc[r][2] = 0.0f;
    o_acc[r][3] = 0.0f;
  }

  const unsigned node_mask = (M >= 32) ? ~0u : ((1u << M) - 1u);
  if (tid < kTileKeys) {
    if (tid < cur_m) {
      const int row = m_base + tid;
      int rp = base_pos + (is_tree ? depth[row] : row);
      if (!is_swa && rp >= kv_cap) rp = kv_cap - 1;
      s_q_hi[tid] = rp;
      s_q_lo[tid] = (is_swa && rp >= swa_window) ? (rp - swa_window + 1) : 0;
      s_q_mask[tid] = is_tree ? (static_cast<unsigned>(masks[row]) & node_mask) : 0u;
    } else {
      s_q_hi[tid] = -1;
      s_q_lo[tid] = 0;
      s_q_mask[tid] = 0u;
    }
  }
  __syncthreads();

  const int s_first = first_owned_split(s_begin, split_id, num_splits);
  for (int s = s_first; s <= s_end; s += num_splits) {
    const int split_k0 = s * kSplitKeys;
    for (int t = 0; t < 4; ++t) {
      const int k_start = split_k0 + t * kTileKeys;
      const int k_end   = k_start + kTileKeys - 1;
      if (k_end < k_min || k_start > k_limit) continue;

      // Cooperative load of 16 keys x 128 dims into s_K and transposed s_VT (all 4 waves share!)
      // Out-of-CTA-range keys are zeroed at stage time.
      const int k_clamped_start = (k_start < k_min) ? k_min : k_start;
      const int k_slot_base = sr_ring_slot(k_clamped_start, is_swa, kv_cap);
      for (int idx = tid; idx < kTileKeys * kHeadDim; idx += 128) {
        const int kr = idx >> 7;     // 0..15
        const int d  = idx & 127;    // 0..127
        const int kp = k_start + kr;
        uint16_t kv_k = 0u;
        uint16_t kv_v = 0u;
        if (kp >= k_min && kp <= k_limit) {
          const bool use_tree_kv = (is_tree != 0) && (kp >= base_pos);
          if (!use_tree_kv) {
            int slot = k_slot_base + (kp - k_clamped_start);
            if (is_swa && slot >= kv_cap) {
              slot = (kv_cap >= kTileKeys) ? (slot - kv_cap) : (slot % kv_cap);
            }
            const size_t off = (static_cast<size_t>(slot) * kNumKvHeads + static_cast<size_t>(kvh)) * kHeadDim + d;
            kv_k = k_cache_f16[off];
            kv_v = v_cache_f16[off];
          }
        }
        s_K[kr][d]  = kv_k;
        s_VT[d][kr] = kv_v;
      }
      __syncthreads();

      // Per-query-row accumulation with exact Masked-V zeroing for partially visible tiles.
#pragma unroll
      for (int r = 0; r < kTileKeys; ++r) {
        if (r < cur_m) {
          const int qlo = s_q_lo[r];
          const int qhi = s_q_hi[r];
          if (!(k_end < qlo || k_start > qhi)) {
            const size_t q_off = (static_cast<size_t>(m_base + r) * kNumQHeads + static_cast<size_t>(qh)) * kHeadDim + d_base;
            const float qr0 = Q[q_off + 0] * kAttnScale;
            const float qr1 = Q[q_off + 1] * kAttnScale;
            const float qr2 = Q[q_off + 2] * kAttnScale;
            const float qr3 = Q[q_off + 3] * kAttnScale;
            const unsigned qm = s_q_mask[r];
            for (int kr = 0; kr < kTileKeys; ++kr) {
              const int kp = k_start + kr;
              if (kp < qlo || kp > qhi) continue;

              float k0, k1, k2, k3;
              float v0, v1, v2, v3;
              if (is_tree && kp >= base_pos) {
                const int target_depth = kp - base_pos;
                int tree_slot = -1;
                unsigned act = qm;
                while (act) {
                  const int cand = __ffs(act) - 1;
                  act &= act - 1;
                  if (depth[cand] == target_depth) {
                    tree_slot = cand;
                    break;
                  }
                }
                if (tree_slot < 0) continue;
                const size_t toff = (static_cast<size_t>(tree_slot) * kNumKvHeads + static_cast<size_t>(kvh)) * kHeadDim + d_base;
                k0 = sr_f16_to_f32(tree_k_f16[toff + 0]);
                k1 = sr_f16_to_f32(tree_k_f16[toff + 1]);
                k2 = sr_f16_to_f32(tree_k_f16[toff + 2]);
                k3 = sr_f16_to_f32(tree_k_f16[toff + 3]);
                v0 = sr_f16_to_f32(tree_v_f16[toff + 0]);
                v1 = sr_f16_to_f32(tree_v_f16[toff + 1]);
                v2 = sr_f16_to_f32(tree_v_f16[toff + 2]);
                v3 = sr_f16_to_f32(tree_v_f16[toff + 3]);
              } else {
                k0 = sr_f16_to_f32(s_K[kr][d_base + 0]);
                k1 = sr_f16_to_f32(s_K[kr][d_base + 1]);
                k2 = sr_f16_to_f32(s_K[kr][d_base + 2]);
                k3 = sr_f16_to_f32(s_K[kr][d_base + 3]);
                v0 = sr_f16_to_f32(s_VT[d_base + 0][kr]);
                v1 = sr_f16_to_f32(s_VT[d_base + 1][kr]);
                v2 = sr_f16_to_f32(s_VT[d_base + 2][kr]);
                v3 = sr_f16_to_f32(s_VT[d_base + 3][kr]);
              }

              float dot = qr0 * k0 + qr1 * k1 + qr2 * k2 + qr3 * k3;
              dot += __shfl_xor(dot, 16, 32);
              dot += __shfl_xor(dot, 8, 32);
              dot += __shfl_xor(dot, 4, 32);
              dot += __shfl_xor(dot, 2, 32);
              dot += __shfl_xor(dot, 1, 32);

              if (isfinite(dot)) {
                const float new_max = fmaxf(m_acc[r], dot);
                const float a_exp = (m_acc[r] - new_max) * kLog2E;
                const float p_exp = (dot - new_max) * kLog2E;
                const float alpha = (l_acc[r] == 0.0f || a_exp < -126.9f) ? 0.0f : exp2f(a_exp);
                const float p = (p_exp < -126.9f) ? 0.0f : exp2f(p_exp);
                l_acc[r] = l_acc[r] * alpha + p;
                o_acc[r][0] = o_acc[r][0] * alpha + p * v0;
                o_acc[r][1] = o_acc[r][1] * alpha + p * v1;
                o_acc[r][2] = o_acc[r][2] * alpha + p * v2;
                o_acc[r][3] = o_acc[r][3] * alpha + p * v3;
                m_acc[r] = new_max;
              }
            }
          }
        }
      }
      __syncthreads();
    }
  }

  // Write partial outputs for (row, qh, split_id)
#pragma unroll
  for (int r = 0; r < kTileKeys; ++r) {
    if (r < cur_m) {
      const int row = m_base + r;
      const size_t ml_idx = (static_cast<size_t>(row) * kNumQHeads + static_cast<size_t>(qh)) * static_cast<size_t>(num_splits) + static_cast<size_t>(split_id);
      if (lane == 0) {
        part_m[ml_idx] = m_acc[r];
        part_l[ml_idx] = l_acc[r];
      }
      const size_t o_base = ml_idx * kHeadDim + d_base;
      part_o[o_base + 0] = o_acc[r][0];
      part_o[o_base + 1] = o_acc[r][1];
      part_o[o_base + 2] = o_acc[r][2];
      part_o[o_base + 3] = o_acc[r][3];
    }
  }
}

// Linear M=1 specialization: all four waves reuse the same KV tile, but
// each lane needs only one query vector, four value accumulators and two
// statistics. Keep absolute split ownership and all arithmetic in the
// original ascending order; no tree or other attention geometry admitted.
extern "C" __global__ void __launch_bounds__(128, 1)
glimmer_shared_row_attn_split64_m1_kernel(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ k_cache_f16,
    const uint16_t* __restrict__ v_cache_f16,
    const uint16_t* /*tree_k_f16*/, const uint16_t* /*tree_v_f16*/,
    const int32_t* /*depth*/, const uint16_t* /*masks*/,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l,
    int32_t M, int32_t start_pos, int32_t is_swa, int32_t swa_window,
    int32_t kv_cap, int32_t num_splits, int32_t is_tree, int32_t /*pad0*/,
    const int32_t* __restrict__ d_pos_ptr) {
    if(M!=1 || is_tree || blockIdx.y!=0)return;
    const int tid=threadIdx.x, lane=tid&31;
    const int qh=blockIdx.x*kQHeadsPerCta+(tid>>5), kvh=qh>>4;
    const int sid=blockIdx.z;
    const auto span=single_row_span(d_pos_ptr?*d_pos_ptr:start_pos,is_swa,swa_window,kv_cap,num_splits,sid);
    const size_t ml=static_cast<size_t>(qh)*num_splits+sid;
    if(!span.valid)return;
    if(!span.active()){
        if(lane==0)part_l[ml]=0.0f;
        return;
    }
    __shared__ uint16_t sk[kTileKeys][kKStride];
    __shared__ uint16_t sv[kHeadDim][kVStride];
    const int d0=lane*4;
    const size_t qoff=static_cast<size_t>(qh)*kHeadDim+d0;
    const float qr0=Q[qoff+0]*kAttnScale,qr1=Q[qoff+1]*kAttnScale;
    const float qr2=Q[qoff+2]*kAttnScale,qr3=Q[qoff+3]*kAttnScale;
    float m=-1e30f,l=0.0f,o0=0.0f,o1=0.0f,o2=0.0f,o3=0.0f;
    for(int s=span.first;s<=span.last;s+=num_splits){
        for(int tile=0;tile<4;tile++){
            const int start=s*kSplitKeys+tile*kTileKeys;
            const auto range=single_row_tile(span,start);
            if(range.begin>=range.end)continue;
            const int slot_base=sr_ring_slot(range.begin,is_swa,kv_cap);
            for(int idx=tid;idx<kTileKeys*kHeadDim;idx+=128){
                const int kr=idx>>7,d=idx&127,kp=start+kr;
                uint16_t k=0,v=0;
                if(kp>=range.begin && kp<range.end){
                    int slot=slot_base+(kp-range.begin);
                    if(is_swa && slot>=kv_cap)slot=kv_cap>=kTileKeys?slot-kv_cap:slot%kv_cap;
                    const size_t off=(static_cast<size_t>(slot)*kNumKvHeads+kvh)*kHeadDim+d;
                    k=k_cache_f16[off];v=v_cache_f16[off];
                }
                sk[kr][d]=k;sv[d][kr]=v;
            }
            __syncthreads();
            for(int kr=range.begin-start;kr<range.end-start;kr++){
                const float k0=sr_f16_to_f32(sk[kr][d0+0]),k1=sr_f16_to_f32(sk[kr][d0+1]);
                const float k2=sr_f16_to_f32(sk[kr][d0+2]),k3=sr_f16_to_f32(sk[kr][d0+3]);
                const float v0=sr_f16_to_f32(sv[d0+0][kr]),v1=sr_f16_to_f32(sv[d0+1][kr]);
                const float v2=sr_f16_to_f32(sv[d0+2][kr]),v3=sr_f16_to_f32(sv[d0+3][kr]);
                float dot=qr0*k0+qr1*k1+qr2*k2+qr3*k3;
                dot+=__shfl_xor(dot,16,32);dot+=__shfl_xor(dot,8,32);
                dot+=__shfl_xor(dot,4,32);dot+=__shfl_xor(dot,2,32);dot+=__shfl_xor(dot,1,32);
                if(isfinite(dot)){
                    const float new_max=fmaxf(m,dot);
                    const float a_exp=(m-new_max)*kLog2E,p_exp=(dot-new_max)*kLog2E;
                    const float alpha=(l==0.0f || a_exp< -126.9f)?0.0f:exp2f(a_exp);
                    const float p=(p_exp< -126.9f)?0.0f:exp2f(p_exp);
                    l=l*alpha+p;
                    o0=o0*alpha+p*v0;o1=o1*alpha+p*v1;
                    o2=o2*alpha+p*v2;o3=o3*alpha+p*v3;m=new_max;
                }
            }
            __syncthreads();
        }
    }
    if(lane==0){part_m[ml]=m;part_l[ml]=l;}
    const size_t out=ml*kHeadDim+d0;
    part_o[out+0]=o0;part_o[out+1]=o1;part_o[out+2]=o2;part_o[out+3]=o3;
}

// Pass 2: Deterministic ascending split merge + fused sigmoid gate.
// Grid  = (32, M, 1)
// Block = (128, 1, 1) -> 1 thread per head dim d in 0..127
extern "C" __global__ void __launch_bounds__(128)
glimmer_shared_row_attn_combine_gate_kernel(
    const float*    __restrict__ Gate,         // [M, 32, 128]
    const float*    __restrict__ part_o,       // [M, 32, num_splits, 128]
    const float*    __restrict__ part_m,       // [M, 32, num_splits]
    const float*    __restrict__ part_l,       // [M, 32, num_splits]
    float*          __restrict__ out_f32,      // [M, 32, 128] (nullable)
    uint16_t*       __restrict__ out_f16,      // [M, 32, 128] (nullable)
    int32_t M,
    int32_t num_splits) {
  const int qh  = blockIdx.x;
  const int row = blockIdx.y;
  const int d   = threadIdx.x;
  if (row >= M || qh >= kNumQHeads || d >= kHeadDim || num_splits <= 0) return;

  const size_t head_base = (static_cast<size_t>(row) * kNumQHeads + static_cast<size_t>(qh)) * static_cast<size_t>(num_splits);
  float m_tot = -1e30f;
  float l_tot = 0.0f;
  float o_tot = 0.0f;

  for (int s = 0; s < num_splits; ++s) {
    const float pl = part_l[head_base + static_cast<size_t>(s)];
    if (pl == 0.0f) continue;
    const float pm = part_m[head_base + static_cast<size_t>(s)];
    const float m_new = fmaxf(m_tot, pm);
    const float a0_exp = (m_tot - m_new) * kLog2E;
    const float a1_exp = (pm - m_new) * kLog2E;
    const float a0 = (l_tot == 0.0f || a0_exp < -126.9f) ? 0.0f : exp2f(a0_exp);
    const float a1 = (a1_exp < -126.9f) ? 0.0f : exp2f(a1_exp);
    const float po = part_o[(head_base + static_cast<size_t>(s)) * kHeadDim + d];
    o_tot = o_tot * a0 + po * a1;
    l_tot = l_tot * a0 + pl * a1;
    m_tot = m_new;
  }

  const size_t out_off = (static_cast<size_t>(row) * kNumQHeads + static_cast<size_t>(qh)) * kHeadDim + d;
  const float inv_l = (l_tot > 0.0f && isfinite(l_tot)) ? (1.0f / l_tot) : 0.0f;
  const float g = Gate[out_off];
  const float sig = !isfinite(g) ? 0.0f : ((g < -88.0f) ? 0.0f : ((g > 88.0f) ? 1.0f : (1.0f / (1.0f + exp2f(-g * kLog2E)))));
  const float y_raw = (o_tot * inv_l) * sig;
  const float y = isfinite(y_raw) ? y_raw : 0.0f;

  if (out_f32) out_f32[out_off] = y;
  if (out_f16) out_f16[out_off] = sr_f32_to_f16(y);
}

// Same split order/epilogue; one Wave32, each lane owns four components.
// Neither the partial layout nor the producer path is changed.
extern "C" __global__ void __launch_bounds__(32)
glimmer_shared_row_attn_combine_gate_wave4_kernel(
    const float* __restrict__ Gate,const float* __restrict__ part_o,
    const float* __restrict__ part_m,const float* __restrict__ part_l,
    float* __restrict__ out_f32,uint16_t* __restrict__ out_f16,
    int32_t M,int32_t num_splits) {
    const int qh=blockIdx.x,row=blockIdx.y,d0=threadIdx.x*4;
    if(row>=M||qh>=kNumQHeads||d0>=kHeadDim||num_splits<=0)return;
    const size_t h=(static_cast<size_t>(row)*kNumQHeads+qh);
    const size_t base=h*static_cast<size_t>(num_splits);
    float o[4];
    const float l=merge_ordered_partial4(part_o+base*kHeadDim+d0,part_m+base,part_l+base,
                                          num_splits,kHeadDim,o);
    const float inv_l=(l>0.0f&&isfinite(l))?1.0f/l:0.0f;
#pragma unroll
    for(int d=0;d<4;d++){
        const size_t off=h*kHeadDim+d0+d;
        const float g=Gate[off];
        const float sig=!isfinite(g)?0.0f:((g< -88.0f)?0.0f:((g>88.0f)?1.0f:1.0f/(1.0f+exp2f(-g*kLog2E))));
        const float raw=(o[d]*inv_l)*sig;
        const float y=isfinite(raw)?raw:0.0f;
        if(out_f32)out_f32[off]=y;
        if(out_f16)out_f16[off]=sr_f32_to_f16(y);
    }
}

// Same ordered merge and sigmoid, with exact F16 rounding retained in
// registers. Four singleton groups of eight lanes yield the four Q8
// blocks per head. Scale layout is block-major (blk*M + row).
extern "C" __global__ void __launch_bounds__(32)
glimmer_shared_row_attn_combine_gate_i8_kernel(
    const float* __restrict__ Gate,const float* __restrict__ part_o,
    const float* __restrict__ part_m,const float* __restrict__ part_l,
    int8_t* __restrict__ out_i8,float* __restrict__ scales,
    int32_t M,int32_t num_splits) {
    const int qh=blockIdx.x,row=blockIdx.y,lane=threadIdx.x,d0=lane*4;
    if(row>=M||qh>=kNumQHeads||d0>=kHeadDim||num_splits<=0||!out_i8||!scales)return;
    const size_t h=static_cast<size_t>(row)*kNumQHeads+qh;
    const size_t base=h*static_cast<size_t>(num_splits);
    float o[4];
    const float l=merge_ordered_partial4(part_o+base*kHeadDim+d0,part_m+base,part_l+base,
                                          num_splits,kHeadDim,o);
    const float inv_l=(l>0.0f&&isfinite(l))?1.0f/l:0.0f;
#pragma unroll
    for(int d=0;d<4;d++){
        const float g=Gate[h*kHeadDim+d0+d];
        const float sig=!isfinite(g)?0.0f:((g< -88.0f)?0.0f:((g>88.0f)?1.0f:1.0f/(1.0f+exp2f(-g*kLog2E))));
        const float raw=(o[d]*inv_l)*sig;
        const float y=isfinite(raw)?raw:0.0f;
        o[d]=sr_f16_to_f32(sr_f32_to_f16(y));
    }
    float amax=packed_absmax4(o);
    amax=fmaxf(amax,__shfl_xor(amax,4,32));
    amax=fmaxf(amax,__shfl_xor(amax,2,32));
    amax=fmaxf(amax,__shfl_xor(amax,1,32));
    const float id=(amax>0.0f)?127.0f/amax:0.0f;
#pragma unroll
    for(int d=0;d<4;d++){
        int q=__float2int_rn(o[d]*id);
        q=q< -127?-127:(q>127?127:q);
        out_i8[h*kHeadDim+d0+d]=static_cast<int8_t>(q);
    }
    if((lane&7)==0)scales[packed_scale_index(qh,lane,row,M)]=(amax>0.0f)?amax/127.0f:0.0f;
}

} // namespace strata::glimmer::df2_hip::shared_row
