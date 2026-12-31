// New KFD-native norm operators. Compile separately from measured
// DFlash2/E2E objects so an experiment cannot perturb their machine code.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include "glimmer_device_common.cuh"
#include "glimmer_post_norm_contract.hpp"

namespace strata::glimmer::df2_hip {
using strata::glimmer::hip_common::wave32_sum;
using strata::glimmer::hip_common::wave32_max;

// Derive the exact SplitK=1 reduction order from the existing native/hetero
// post_norm_res_next_norm_batched_f16_i8_* row kernels. The F16 destination
// is proven dead by the caller; its numeric rounding remains mandatory.
template<bool Hetero>
__device__ __forceinline__ void postnorm_half_i8_body(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ ext_sub_f32,
    const uint16_t* __restrict__ ext_sub_f16,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int8_t* __restrict__ mirror_q8,
    float* __restrict__ mirror_scale,
    int M, int H, float eps_post, float eps_next) {
  if (H <= 0 || H > (Hetero?7904:8160) || (H & 31) != 0) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = static_cast<size_t>(m) * H;
  float* r_row = res + row_off;
  const float* s_row = sub + row_off;
  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* ext32_4 = ext_sub_f32 ? reinterpret_cast<const float4*>(ext_sub_f32 + row_off) : nullptr;
  const uint2*  ext16_2 = ext_sub_f16 ? reinterpret_cast<const uint2*>(ext_sub_f16 + row_off) : nullptr;
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float* n32 = norm_f32 ? (norm_f32 + row_off) : nullptr;

  int8_t* nq8 = norm_q8 + row_off;
  int8_t* mq8 = mirror_q8 ? (mirror_q8 + row_off) : nullptr;

  const int H4 = H >> 2;
  __shared__ float s_red[32];
  alignas(16) __shared__ float s_nr[8160];
  float4* s_nr4 = reinterpret_cast<float4*>(s_nr);

  auto add_ext = [&](float4& sv, int i4) {
    if (ext32_4) {
      const float4 e = ext32_4[i4];
      sv.x += e.x; sv.y += e.y; sv.z += e.z; sv.w += e.w;
    } else if (ext16_2) {
      const uint2 u = ext16_2[i4];
      const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
      sv.x += __half2float(__low2half(h0));
      sv.y += __half2float(__high2half(h0));
      sv.z += __half2float(__low2half(h1));
      sv.w += __half2float(__high2half(h1));
    }
  };

  float4 sv0 = {0.f, 0.f, 0.f, 0.f};
  float4 sv1 = {0.f, 0.f, 0.f, 0.f};
  float ss1 = 0.0f;
  if (tid < H4) {
    sv0 = s4[tid];
    if constexpr (Hetero) add_ext(sv0, tid);
    ss1 += sv0.x * sv0.x + sv0.y * sv0.y + sv0.z * sv0.z + sv0.w * sv0.w;
  }
  const int i1 = tid + 1024;
  if (i1 < H4) {
    sv1 = s4[i1];
    if constexpr (Hetero) add_ext(sv1, i1);
    ss1 += sv1.x * sv1.x + sv1.y * sv1.y + sv1.z * sv1.z + sv1.w * sv1.w;
  }
  ss1 = wave32_sum(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
  float tot1 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = wave32_sum(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  float ss2 = 0.0f;
  if (tid < H4) {
    const float4 rv = r4[tid];
    const float4 wv = wp4 ? wp4[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv0.x * inv1 * wv.x, rv.y + sv0.y * inv1 * wv.y,
        rv.z + sv0.z * inv1 * wv.z, rv.w + sv0.w * inv1 * wv.w);
    r4[tid] = nr;
    s_nr4[tid] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  if (i1 < H4) {
    const float4 rv = r4[i1];
    const float4 wv = wp4 ? wp4[i1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv1.x * inv1 * wv.x, rv.y + sv1.y * inv1 * wv.y,
        rv.z + sv1.z * inv1 * wv.z, rv.w + sv1.w * inv1 * wv.w);
    r4[i1] = nr;
    s_nr4[i1] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  ss2 = wave32_sum(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = wave32_sum(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  uint8_t my_q[8];
  int it_q = 0;
  for (int blk = warp; blk < nb32; blk += 32, ++it_q) {
    const int idx = blk * 32 + lane;
    const float y = s_nr[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
    if (n32) n32[idx] = y;
    const float yf = postnorm_i8_input<true>(y,nullptr,
          [](float v) { return __half_as_ushort(__float2half(v)); },
          [](uint16_t h) { return __half2float(__ushort_as_half(h)); });

    const float amax = wave32_max(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    const int8_t q8 = static_cast<int8_t>(q);
    nq8[idx] = q8;
    if (Hetero && mq8) my_q[it_q] = static_cast<uint8_t>(q8);
    if (lane == 0) {
      norm_scale[static_cast<size_t>(blk) * M + m] = d;
      if (Hetero && mirror_scale) s_nr[H + blk] = d;
    }
  }
  // Zero-extra-LDS (32,768 B exact) coalesced 128 B/wave GTT PCIe write-combining bursts:
  //   - Reuse dead s_nr bytes [0..H) for s_q8 (strictly disjoint from scales at bytes [4H..4(H+nb32))).
  //   - Burst-write mirror_q8[m, 0..H-1] as uint32_t and mirror_scale[m, 0..nb32-1] row-major.
  if (Hetero && (mq8 || mirror_scale)) {
    __syncthreads();
    if (mq8) {
      uint8_t* s_q8 = reinterpret_cast<uint8_t*>(s_nr);
      int it_w = 0;
      for (int blk = warp; blk < nb32; blk += 32, ++it_w) {
        s_q8[blk * 32 + lane] = my_q[it_w];
      }
      __syncthreads();
      const uint32_t* sq4 = reinterpret_cast<const uint32_t*>(s_q8);
      uint32_t* mq4 = reinterpret_cast<uint32_t*>(mq8);
      if (tid < H4) mq4[tid] = sq4[tid];
      if (i1 < H4)  mq4[i1]  = sq4[i1];
    }
    if (mirror_scale && tid < nb32) {
      mirror_scale[static_cast<size_t>(m) * nb32 + tid] = s_nr[H + tid];
    }
  }

}
extern "C" __global__ void __launch_bounds__(1024,1)
glimmer_postnorm_half_i8_only_kernel(
    float* __restrict__ res,const float* __restrict__ sub,
    const float* __restrict__ w_post,const float* __restrict__ w_next,
    float* __restrict__ norm_f32,uint16_t* /*reserved_f16*/,
    int8_t* __restrict__ norm_q8,float* __restrict__ norm_scale,
    int M,int H,float eps_post,float eps_next) {
  postnorm_half_i8_body<false>(res,sub,nullptr,nullptr,w_post,w_next,norm_f32,
      norm_q8,norm_scale,nullptr,nullptr,M,H,eps_post,eps_next);
}
extern "C" __global__ void __launch_bounds__(1024,1)
glimmer_postnorm_half_i8_only_hetero_kernel(
    float* __restrict__ res,const float* __restrict__ sub,
    const float* __restrict__ ext_sub_f32,const uint16_t* __restrict__ ext_sub_f16,
    const float* __restrict__ w_post,const float* __restrict__ w_next,
    float* __restrict__ norm_f32,uint16_t* /*reserved_f16*/,
    int8_t* __restrict__ norm_q8,float* __restrict__ norm_scale,
    int8_t* __restrict__ mirror_q8,float* __restrict__ mirror_scale,
    int M,int H,float eps_post,float eps_next) {
  postnorm_half_i8_body<true>(res,sub,ext_sub_f32,ext_sub_f16,w_post,w_next,norm_f32,
      norm_q8,norm_scale,mirror_q8,mirror_scale,M,H,eps_post,eps_next);
}
// Exact 256-thread reduction order of both rmsnorm_kernel and
// glimmer_pf64_batched_rmsnorm_kernel. F16 rounding is retained before
// packing; each wave owns 32 contiguous cells even in the final tail.
template<bool Pack>
__device__ __forceinline__ void entry_norm_body(
    const float* __restrict__ in,const float* __restrict__ w,
    uint16_t* __restrict__ out_f16,int8_t* __restrict__ out_i8,
    float* __restrict__ scales,int M,int H,float eps) {
  const int row=static_cast<int>(blockIdx.x);
  if(M<=0||row>=M||H<=0||H%32||!in||
     (Pack?(!out_i8||!scales):!out_f16))return;
  const int tid=static_cast<int>(threadIdx.x),lane=tid&31,warp=tid>>5;
  const size_t off=static_cast<size_t>(row)*H;
  const float* x=in+off;
  __shared__ float s_sum[8];
  float ss=0.0f;
  for(int i=tid;i<H;i+=256){
    const float v=x[i];ss+=v*v;
  }
  ss=wave32_sum(ss);
  if(lane==0)s_sum[warp]=ss;
  __syncthreads();
  float total=lane<8?s_sum[lane]:0.0f;
  total=wave32_sum(total);
  const float rms_raw=total/static_cast<float>(H)+eps;
  const float inv_rms=isfinite(rms_raw)?rsqrtf(fmaxf(rms_raw,1.0e-12f)):0.0f;
  for(int i=tid;i<H;i+=256){
    const float sc=w?w[i]:1.0f;
    const float y=x[i]*inv_rms*sc;
    if constexpr(Pack){
      const float yf=postnorm_i8_input<true>(y,out_f16?out_f16+off+i:nullptr,
          [](float v){return hip_common::f32_to_f16_bits(v);},
          [](uint16_t h){return hip_common::f16_bits_to_f32(h);});
      const float amax=wave32_max(fabsf(yf));
      const float d=amax>0.0f?amax/127.0f:0.0f;
      const float id=amax>0.0f?127.0f/amax:0.0f;
      int q=__float2int_rn(yf*id);
      q=q< -127?-127:(q>127?127:q);
      out_i8[off+i]=static_cast<int8_t>(q);
      if(lane==0)scales[packed_activation_scale_index(i/32,M,row)]=d;
    }else out_f16[off+i]=hip_common::f32_to_f16_bits(y);
  }
}
extern "C" __global__ void __launch_bounds__(256)
glimmer_entry_norm_f16_kernel(
    const float* __restrict__ in,const float* __restrict__ w,
    uint16_t* __restrict__ out_f16,int8_t* /*out_i8*/,float* /*scales*/,
    int M,int H,float eps,uint32_t /*reserved*/) {
  entry_norm_body<false>(in,w,out_f16,nullptr,nullptr,M,H,eps);
}
extern "C" __global__ void __launch_bounds__(256)
glimmer_entry_norm_i8_kernel(
    const float* __restrict__ in,const float* __restrict__ w,
    uint16_t* __restrict__ out_f16,int8_t* __restrict__ out_i8,
    float* __restrict__ scales,int M,int H,float eps,uint32_t /*reserved*/) {
  entry_norm_body<true>(in,w,out_f16,out_i8,scales,M,H,eps);
}

// F32 producer followed by the original binary16 round and block-I8
// packing, without materializing the otherwise dead F16 tensor.
template<bool Silu>
__device__ __forceinline__ void pointwise_half_i8_body(
    const float* __restrict__ in,const float* __restrict__ up,
    int8_t* __restrict__ out,float* __restrict__ scales,int M,int K) {
  const int blk=static_cast<int>(blockIdx.x)*4+static_cast<int>(threadIdx.y);
  const int row=static_cast<int>(blockIdx.y),lane=static_cast<int>(threadIdx.x);
  if(M<=0||K<=0||K%32||row>=M||blk>=K/32||!in||!out||!scales||(Silu&&!up))return;
  const size_t off=static_cast<size_t>(row)*K+blk*32+lane;
  float y=in[off];
  if constexpr(Silu)y=packed_silu_value(y,up[off]);
  const float yf=postnorm_i8_input<true>(y,nullptr,
      [](float v){return hip_common::f32_to_f16_bits(v);},
      [](uint16_t h){return hip_common::f16_bits_to_f32(h);});
  const float amax=wave32_max(fabsf(yf));
  const float d=amax>0.0f?amax/127.0f:0.0f;
  const float id=amax>0.0f?127.0f/amax:0.0f;
  int q=__float2int_rn(yf*id);
  q=q< -127?-127:(q>127?127:q);
  out[off]=static_cast<int8_t>(q);
  if(lane==0)scales[packed_activation_scale_index(blk,M,row)]=d;
}
extern "C" __global__ void __launch_bounds__(128)
glimmer_f32_half_round_i8_kernel(
    const float* __restrict__ in,int8_t* __restrict__ out,float* __restrict__ scales,
    int M,int K) {
  pointwise_half_i8_body<false>(in,nullptr,out,scales,M,K);
}
extern "C" __global__ void __launch_bounds__(128)
glimmer_silu_half_round_i8_kernel(
    const float* __restrict__ gate,const float* __restrict__ up,
    int8_t* __restrict__ out,float* __restrict__ scales,int M,int K) {
  pointwise_half_i8_body<true>(gate,up,out,scales,M,K);
}

} // namespace strata::glimmer::df2_hip
