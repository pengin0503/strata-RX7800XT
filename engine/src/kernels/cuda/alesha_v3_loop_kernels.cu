#include "strata/kernels/alesha_v3_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::kernels {

namespace {

using namespace strata::loop::alesha_v3;

constexpr int kBlockThreads = 256;
constexpr int kNumWarps = kBlockThreads / 32;
static_assert(kBlockThreads == 256 && kNumWarps == 8, "alesha_v3_loop_kernels assumes 256 threads (8 Wave32 warps)");

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "alesha_v3_loop_kernels requires gfx1101 Wave32");
#endif

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ bool alesha_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
#endif

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

__device__ __forceinline__ float alesha_warp_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
#if defined(__GFX11__) || defined(__GFX12__) ||     defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) ||     defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
#else
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x8000 | (8 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x8000 | (4 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x8000 | (2 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x8000 | (1 << 10) | 0x1F));
#endif
    return v;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kWarpFullMask, v, o);
    return v;
#endif
}

// smem needs kNumWarps + 1 floats: [0..kNumWarps-1] hold warp partials and [kNumWarps] holds the broadcast
// result so back-to-back calls never race on the broadcast slot across barrier 1.
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = alesha_warp_sum_f32(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = lane < kNumWarps ? smem[lane] : 0.0f;
        w = alesha_warp_sum_f32(w);
        if (lane == 0) smem[kNumWarps] = w;
    }
    __syncthreads();
    return smem[kNumWarps];
}

#if defined(__HIP_PLATFORM_AMD__)
// Fused 2-channel WGP-safe block reduction (2 __syncthreads() instead of 4).
__device__ __forceinline__ void block_reduce_sum2(float v0, float v1,
                                                  float (&smem)[2][kNumWarps + 1],
                                                  float& out0, float& out1) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v0 = alesha_warp_sum_f32(v0);
    v1 = alesha_warp_sum_f32(v1);
    if (lane == 0) {
        smem[0][warp] = v0;
        smem[1][warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        float w0 = lane < kNumWarps ? smem[0][lane] : 0.0f;
        float w1 = lane < kNumWarps ? smem[1][lane] : 0.0f;
        w0 = alesha_warp_sum_f32(w0);
        w1 = alesha_warp_sum_f32(w1);
        if (lane == 0) {
            smem[0][kNumWarps] = w0;
            smem[1][kNumWarps] = w1;
        }
    }
    __syncthreads();
    out0 = smem[0][kNumWarps];
    out1 = smem[1][kNumWarps];
}

// Fused 3-channel WGP-safe block reduction (2 __syncthreads() instead of 6).
__device__ __forceinline__ void block_reduce_sum3(float v0, float v1, float v2,
                                                  float (&smem)[3][kNumWarps + 1],
                                                  float& out0, float& out1, float& out2) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v0 = alesha_warp_sum_f32(v0);
    v1 = alesha_warp_sum_f32(v1);
    v2 = alesha_warp_sum_f32(v2);
    if (lane == 0) {
        smem[0][warp] = v0;
        smem[1][warp] = v1;
        smem[2][warp] = v2;
    }
    __syncthreads();
    if (warp == 0) {
        float w0 = lane < kNumWarps ? smem[0][lane] : 0.0f;
        float w1 = lane < kNumWarps ? smem[1][lane] : 0.0f;
        float w2 = lane < kNumWarps ? smem[2][lane] : 0.0f;
        w0 = alesha_warp_sum_f32(w0);
        w1 = alesha_warp_sum_f32(w1);
        w2 = alesha_warp_sum_f32(w2);
        if (lane == 0) {
            smem[0][kNumWarps] = w0;
            smem[1][kNumWarps] = w1;
            smem[2][kNumWarps] = w2;
        }
    }
    __syncthreads();
    out0 = smem[0][kNumWarps];
    out1 = smem[1][kNumWarps];
    out2 = smem[2][kNumWarps];
}
#endif

// 1. Per-stream GroupedRMSNorm: grid=(4), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_gnorm(const float* __restrict__ x,
                               const float* __restrict__ weight,
                               float* __restrict__ out,
                               float eps) {
    __shared__ float smem[kNumWarps + 1];
    const int h    = blockIdx.x;  // 0..3
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

    float ss = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((kHiddenDim & 3) == 0 && alesha_aligned16(x + base) && alesha_aligned16(weight + base) && alesha_aligned16(out + base)) {
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        constexpr int kVecDim = kHiddenDim / 4;
#pragma unroll
        for (int d = tid; d < kVecDim; d += kBlockThreads) {
            const float4 v = x4[d];
            ss = __fmaf_rn(v.x, v.x, ss);
            ss = __fmaf_rn(v.y, v.y, ss);
            ss = __fmaf_rn(v.z, v.z, ss);
            ss = __fmaf_rn(v.w, v.w, ss);
        }
        const float sum_sq = block_reduce_sum(ss, smem);
        const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHiddenDim)) + eps);
        const float4* w4 = reinterpret_cast<const float4*>(weight + base);
        float4* o4 = reinterpret_cast<float4*>(out + base);
#pragma unroll
        for (int d = tid; d < kVecDim; d += kBlockThreads) {
            const float4 v = x4[d];
            const float4 w = w4[d];
            o4[d] = make_float4((v.x * inv_rms) * w.x, (v.y * inv_rms) * w.y,
                                (v.z * inv_rms) * w.z, (v.w * inv_rms) * w.w);
        }
        return;
    }
#endif
    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const float v = x[base + d];
        ss = __fmaf_rn(v, v, ss);
    }
    const float sum_sq = block_reduce_sum(ss, smem);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHiddenDim)) + eps);

    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        out[base + d] = (x[base + d] * inv_rms) * weight[base + d];
    }
}

// 2. Low-rank down-projection: h_mid[r] = dot(in[0..in_dim-1], W_a[r, :])
//    grid=(128), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_proj_a(const float* __restrict__ in,
                                const float* __restrict__ w_a,
                                float* __restrict__ h_mid,
                                int in_dim) {
    __shared__ float smem[kNumWarps + 1];
    const int r   = blockIdx.x;  // 0..127
    const int tid = threadIdx.x;
    const float* row = w_a + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

    float acc = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((in_dim & 3) == 0 && alesha_aligned16(in) && alesha_aligned16(row)) {
        const float4* in4 = reinterpret_cast<const float4*>(in);
        const float4* row4 = reinterpret_cast<const float4*>(row);
        const int n4 = in_dim >> 2;
        for (int i = tid; i < n4; i += kBlockThreads) {
            const float4 a = in4[i];
            const float4 b = row4[i];
            acc = __fmaf_rn(a.x, b.x, acc);
            acc = __fmaf_rn(a.y, b.y, acc);
            acc = __fmaf_rn(a.z, b.z, acc);
            acc = __fmaf_rn(a.w, b.w, acc);
        }
    } else
#endif
    {
        for (int i = tid; i < in_dim; i += kBlockThreads) {
            acc = __fmaf_rn(in[i], row[i], acc);
        }
    }
    const float sum = block_reduce_sum(acc, smem);
    if (tid == 0) h_mid[r] = sum;
}

// 3. Low-rank up-projection: delta[i] = dot(h_mid[0..127], W_b[i, :])
//    grid=(8192 / 256 = 32), block=(256), h_mid cached in 512 B LDS
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_proj_b(const float* __restrict__ h_mid,
                                const float* __restrict__ w_b,
                                float* __restrict__ delta) {
    __shared__ alignas(16) float s_mid[kRank];
    const int tid = threadIdx.x;
    for (int r = tid; r < kRank; r += kBlockThreads) s_mid[r] = h_mid[r];
    __syncthreads();

    const int i = blockIdx.x * kBlockThreads + tid;
    if (i >= kStateDim) return;
    const float* row = w_b + static_cast<size_t>(i) * static_cast<size_t>(kRank);
    float acc = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((kRank & 3) == 0 && alesha_aligned16(row)) {
        const float4* m4 = reinterpret_cast<const float4*>(s_mid);
        const float4* r4 = reinterpret_cast<const float4*>(row);
#pragma unroll 4
        for (int r = 0; r < kRank / 4; ++r) {
            const float4 m = m4[r];
            const float4 w = r4[r];
            acc = __fmaf_rn(m.x, w.x, acc);
            acc = __fmaf_rn(m.y, w.y, acc);
            acc = __fmaf_rn(m.z, w.z, acc);
            acc = __fmaf_rn(m.w, w.w, acc);
        }
    } else
#endif
    {
#pragma unroll 4
        for (int r = 0; r < kRank; ++r) {
            acc = __fmaf_rn(s_mid[r], row[r], acc);
        }
    }
    delta[i] = acc;
}

// 4a. Fused per-stream HCWorkspaceEntry combine: grid=(4), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_entry_combine(const float* a,
                                       const float* __restrict__ n_s,
                                       const float* __restrict__ delta,
                                       const float* __restrict__ g_state_base,
                                       const float* __restrict__ g_state_pass_row,
                                       const float* __restrict__ g_state_rem_row,
                                       const float* __restrict__ g_mix_base,
                                       const float* __restrict__ g_mix_pass_row,
                                       const float* __restrict__ g_mix_rem_row,
                                       float* out,
                                       int s_hat_rms_match,
                                       int delta_rms_match,
                                       float eps) {
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ float smem3[3][kNumWarps + 1];
#else
    __shared__ float smem[kNumWarps + 1];
#endif
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

    float sa = 0.0f, sns = 0.0f, sd = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    const bool vec4 = (kHiddenDim & 3) == 0 && alesha_aligned16(a + base) && alesha_aligned16(n_s + base) &&
                      alesha_aligned16(delta + base) && alesha_aligned16(g_state_base + base) &&
                      alesha_aligned16(g_state_pass_row + base) && alesha_aligned16(g_state_rem_row + base) &&
                      alesha_aligned16(g_mix_base + base) && alesha_aligned16(g_mix_pass_row + base) &&
                      alesha_aligned16(g_mix_rem_row + base) && alesha_aligned16(out + base);
    if (vec4) {
        const float4* a4  = reinterpret_cast<const float4*>(a + base);
        const float4* ns4 = reinterpret_cast<const float4*>(n_s + base);
        const float4* d4  = reinterpret_cast<const float4*>(delta + base);
        constexpr int kVecDim = kHiddenDim / 4;
#pragma unroll
        for (int d = tid; d < kVecDim; d += kBlockThreads) {
            const float4 va = a4[d];
            const float4 vs = ns4[d];
            sa  = __fmaf_rn(va.x, va.x, __fmaf_rn(va.y, va.y, __fmaf_rn(va.z, va.z, __fmaf_rn(va.w, va.w, sa))));
            sns = __fmaf_rn(vs.x, vs.x, __fmaf_rn(vs.y, vs.y, __fmaf_rn(vs.z, vs.z, __fmaf_rn(vs.w, vs.w, sns))));
            if (delta_rms_match) {
                const float4 vd = d4[d];
                sd = __fmaf_rn(vd.x, vd.x, __fmaf_rn(vd.y, vd.y, __fmaf_rn(vd.z, vd.z, __fmaf_rn(vd.w, vd.w, sd))));
            }
        }
    } else
#endif
    {
        for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
            const int i = base + d;
            const float va = a[i];
            const float vs = n_s[i];
            sa  = __fmaf_rn(va, va, sa);
            sns = __fmaf_rn(vs, vs, sns);
            if (delta_rms_match) {
                const float vd = delta[i];
                sd = __fmaf_rn(vd, vd, sd);
            }
        }
    }
    const float inv_d = 1.0f / static_cast<float>(kHiddenDim);
#if defined(__HIP_PLATFORM_AMD__)
    float sum_a = 0.0f, sum_ns = 0.0f, sum_d = 0.0f;
    block_reduce_sum3(sa, sns, sd, smem3, sum_a, sum_ns, sum_d);
    const float rms_a     = sqrtf(sum_a  * inv_d + eps);
    const float rms_ns    = sqrtf(sum_ns * inv_d + eps);
    const float rms_delta = delta_rms_match ? sqrtf(sum_d * inv_d + eps) : 1.0f;
#else
    const float rms_a     = sqrtf(block_reduce_sum(sa,  smem) * inv_d + eps);
    const float rms_ns    = sqrtf(block_reduce_sum(sns, smem) * inv_d + eps);
    const float rms_delta = delta_rms_match ? sqrtf(block_reduce_sum(sd, smem) * inv_d + eps) : 1.0f;
#endif

    const float s_scale = s_hat_rms_match ? (rms_a / rms_ns) : rms_a;
    const float d_scale = delta_rms_match ? (rms_a / rms_delta) : 1.0f;

#if defined(__HIP_PLATFORM_AMD__)
    if (vec4) {
        const float4* a4   = reinterpret_cast<const float4*>(a + base);
        const float4* ns4  = reinterpret_cast<const float4*>(n_s + base);
        const float4* d4   = reinterpret_cast<const float4*>(delta + base);
        const float4* gsb4 = reinterpret_cast<const float4*>(g_state_base + base);
        const float4* gsp4 = reinterpret_cast<const float4*>(g_state_pass_row + base);
        const float4* gsr4 = reinterpret_cast<const float4*>(g_state_rem_row + base);
        const float4* gmb4 = reinterpret_cast<const float4*>(g_mix_base + base);
        const float4* gmp4 = reinterpret_cast<const float4*>(g_mix_pass_row + base);
        const float4* gmr4 = reinterpret_cast<const float4*>(g_mix_rem_row + base);
        float4* o4         = reinterpret_cast<float4*>(out + base);
        constexpr int kVecDim = kHiddenDim / 4;
        auto combine_elem = [&](float av, float nsv, float dv, float gs, float gm) -> float {
            const float s_hat = nsv * s_scale;
            const float mixed = av + tanhf(gs) * (s_hat - av);
            return delta_rms_match ? (mixed + tanhf(gm) * (dv * d_scale)) : (mixed + gm * dv);
        };
#pragma unroll
        for (int d = tid; d < kVecDim; d += kBlockThreads) {
            const float4 av  = a4[d], nsv = ns4[d], dv = d4[d];
            const float4 gsb = gsb4[d], gsp = gsp4[d], gsr = gsr4[d];
            const float4 gmb = gmb4[d], gmp = gmp4[d], gmr = gmr4[d];
            o4[d] = make_float4(
                combine_elem(av.x, nsv.x, dv.x, gsb.x + gsp.x + gsr.x, gmb.x + gmp.x + gmr.x),
                combine_elem(av.y, nsv.y, dv.y, gsb.y + gsp.y + gsr.y, gmb.y + gmp.y + gmr.y),
                combine_elem(av.z, nsv.z, dv.z, gsb.z + gsp.z + gsr.z, gmb.z + gmp.z + gmr.z),
                combine_elem(av.w, nsv.w, dv.w, gsb.w + gsp.w + gsr.w, gmb.w + gmp.w + gmr.w));
        }
        return;
    }
#endif
    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const int i = base + d;
        const float s_hat = n_s[i] * s_scale;
        const float gs    = g_state_base[i] + g_state_pass_row[i] + g_state_rem_row[i];
        const float gm    = g_mix_base[i]   + g_mix_pass_row[i]   + g_mix_rem_row[i];
        const float mixed = a[i] + tanhf(gs) * (s_hat - a[i]);
        if (delta_rms_match) {
            out[i] = mixed + tanhf(gm) * (delta[i] * d_scale);
        } else {
            out[i] = mixed + gm * delta[i];
        }
    }
}

// 4b. Fused per-stream HCCrossPassMixer combine: grid=(4), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_mixer_combine(const float* x,
                                       const float* __restrict__ delta,
                                       const float* __restrict__ dk_base,
                                       const float* __restrict__ dk_pass_row,
                                       const float* __restrict__ dk_rem_row,
                                       const float* __restrict__ gm_base,
                                       const float* __restrict__ gm_pass_row,
                                       const float* __restrict__ gm_rem_row,
                                       float* out,
                                       int delta_rms_match,
                                       float eps) {
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ float smem2[2][kNumWarps + 1];
#else
    __shared__ float smem[kNumWarps + 1];
#endif
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

#if defined(__HIP_PLATFORM_AMD__)
    const bool vec4 = (kHiddenDim & 3) == 0 && alesha_aligned16(x + base) && alesha_aligned16(delta + base) &&
                      alesha_aligned16(dk_base + base) && alesha_aligned16(dk_pass_row + base) &&
                      alesha_aligned16(dk_rem_row + base) && alesha_aligned16(gm_base + base) &&
                      alesha_aligned16(gm_pass_row + base) && alesha_aligned16(gm_rem_row + base) &&
                      alesha_aligned16(out + base);
#endif
    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sx = 0.0f, sd = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
        if (vec4) {
            const float4* x4 = reinterpret_cast<const float4*>(x + base);
            const float4* d4 = reinterpret_cast<const float4*>(delta + base);
            constexpr int kVecDim = kHiddenDim / 4;
#pragma unroll
            for (int d = tid; d < kVecDim; d += kBlockThreads) {
                const float4 vx = x4[d];
                const float4 vd = d4[d];
                sx = __fmaf_rn(vx.x, vx.x, __fmaf_rn(vx.y, vx.y, __fmaf_rn(vx.z, vx.z, __fmaf_rn(vx.w, vx.w, sx))));
                sd = __fmaf_rn(vd.x, vd.x, __fmaf_rn(vd.y, vd.y, __fmaf_rn(vd.z, vd.z, __fmaf_rn(vd.w, vd.w, sd))));
            }
        } else
#endif
        {
            for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
                const int i = base + d;
                const float vx = x[i];
                const float vd = delta[i];
                sx = __fmaf_rn(vx, vx, sx);
                sd = __fmaf_rn(vd, vd, sd);
            }
        }
        const float inv_d = 1.0f / static_cast<float>(kHiddenDim);
#if defined(__HIP_PLATFORM_AMD__)
        float sum_x = 0.0f, sum_d = 0.0f;
        block_reduce_sum2(sx, sd, smem2, sum_x, sum_d);
        const float rms_x     = sqrtf(sum_x * inv_d + eps);
        const float rms_delta = sqrtf(sum_d * inv_d + eps);
#else
        const float rms_x     = sqrtf(block_reduce_sum(sx, smem) * inv_d + eps);
        const float rms_delta = sqrtf(block_reduce_sum(sd, smem) * inv_d + eps);
#endif
        d_scale = rms_x / rms_delta;
    }

#if defined(__HIP_PLATFORM_AMD__)
    if (vec4) {
        const float4* x4   = reinterpret_cast<const float4*>(x + base);
        const float4* d4   = reinterpret_cast<const float4*>(delta + base);
        const float4* dkb4 = reinterpret_cast<const float4*>(dk_base + base);
        const float4* dkp4 = reinterpret_cast<const float4*>(dk_pass_row + base);
        const float4* dkr4 = reinterpret_cast<const float4*>(dk_rem_row + base);
        const float4* gmb4 = reinterpret_cast<const float4*>(gm_base + base);
        const float4* gmp4 = reinterpret_cast<const float4*>(gm_pass_row + base);
        const float4* gmr4 = reinterpret_cast<const float4*>(gm_rem_row + base);
        float4* o4         = reinterpret_cast<float4*>(out + base);
        constexpr int kVecDim = kHiddenDim / 4;
        auto mix_elem = [&](float xv, float dv, float dk, float gm) -> float {
            return delta_rms_match ? ((1.0f + tanhf(dk)) * xv + tanhf(gm) * (dv * d_scale))
                                   : ((1.0f + dk) * xv + gm * dv);
        };
#pragma unroll
        for (int d = tid; d < kVecDim; d += kBlockThreads) {
            const float4 xv  = x4[d], dv = d4[d];
            const float4 dkb = dkb4[d], dkp = dkp4[d], dkr = dkr4[d];
            const float4 gmb = gmb4[d], gmp = gmp4[d], gmr = gmr4[d];
            o4[d] = make_float4(
                mix_elem(xv.x, dv.x, dkb.x + dkp.x + dkr.x, gmb.x + gmp.x + gmr.x),
                mix_elem(xv.y, dv.y, dkb.y + dkp.y + dkr.y, gmb.y + gmp.y + gmr.y),
                mix_elem(xv.z, dv.z, dkb.z + dkp.z + dkr.z, gmb.z + gmp.z + gmr.z),
                mix_elem(xv.w, dv.w, dkb.w + dkp.w + dkr.w, gmb.w + gmp.w + gmr.w));
        }
        return;
    }
#endif
    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const int i = base + d;
        const float dk = dk_base[i] + dk_pass_row[i] + dk_rem_row[i];
        const float gm = gm_base[i] + gm_pass_row[i] + gm_rem_row[i];
        if (delta_rms_match) {
            out[i] = (1.0f + tanhf(dk)) * x[i] + tanhf(gm) * (delta[i] * d_scale);
        } else {
            out[i] = (1.0f + dk) * x[i] + gm * delta[i];
        }
    }
}

struct ArenaCursor {
    uint8_t* ptr = nullptr;
    size_t used  = 0;
    size_t cap   = 0;
    bool overflow = false;

    float* take_f32(size_t count) {
        if (overflow || count > (SIZE_MAX - 255u) / sizeof(float)) {
            overflow = true;
            return nullptr;
        }
        const size_t bytes = alesha_v3_align256(count * sizeof(float));
        if (bytes > cap - used) {
            overflow = true;
            return nullptr;
        }
        float* out = reinterpret_cast<float*>(ptr + used);
        used += bytes;
        return out;
    }
};

bool copy_vec(const std::vector<float>& src, float* dst, cudaStream_t cs, std::string& err) {
    if (dst == nullptr) {
        err = "alesha_v3_gpu_upload: device arena overflow";
        return false;
    }
    if (src.empty()) return true;
    const cudaError_t e = cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_upload: cudaMemcpyAsync failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

bool alesha_v3_gpu_upload(const AleshaV3Adapter& adapter,
                          void* device_base,
                          size_t device_bytes,
                          AleshaV3DeviceArena& arena,
                          void* stream,
                          std::string& err) {
    if (!adapter.is_loaded()) {
        err = "alesha_v3_gpu_upload: adapter is not loaded";
        return false;
    }
    const size_t need = alesha_v3_gpu_total_bytes();
    if (device_base == nullptr || device_bytes < need) {
        err = "alesha_v3_gpu_upload: insufficient device arena bytes";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    arena = AleshaV3DeviceArena{};
    arena.base = device_base;
    arena.total_bytes = need;

    auto fail_upload = [&]() -> bool {
        arena = AleshaV3DeviceArena{};
        return false;
    };
    ArenaCursor c{static_cast<uint8_t*>(device_base), 0, device_bytes, false};
    const auto& ew = adapter.entry();

    arena.entry_a       = c.take_f32(ew.entry_a.size());
    arena.entry_b       = c.take_f32(ew.entry_b.size());
    arena.g_mix_base    = c.take_f32(ew.g_mix_base.size());
    arena.g_mix_pass    = c.take_f32(ew.g_mix_pass.size());
    arena.g_mix_rem     = c.take_f32(ew.g_mix_rem.size());
    arena.g_state_base  = c.take_f32(ew.g_state_base.size());
    arena.g_state_pass  = c.take_f32(ew.g_state_pass.size());
    arena.g_state_rem   = c.take_f32(ew.g_state_rem.size());
    arena.norm_a_weight = c.take_f32(ew.norm_a_weight.size());
    arena.norm_s_weight = c.take_f32(ew.norm_s_weight.size());

    if (!copy_vec(ew.entry_a,       arena.entry_a,       cs, err)) return fail_upload();
    if (!copy_vec(ew.entry_b,       arena.entry_b,       cs, err)) return fail_upload();
    if (!copy_vec(ew.g_mix_base,    arena.g_mix_base,    cs, err)) return fail_upload();
    if (!copy_vec(ew.g_mix_pass,    arena.g_mix_pass,    cs, err)) return fail_upload();
    if (!copy_vec(ew.g_mix_rem,     arena.g_mix_rem,     cs, err)) return fail_upload();
    if (!copy_vec(ew.g_state_base,  arena.g_state_base,  cs, err)) return fail_upload();
    if (!copy_vec(ew.g_state_pass,  arena.g_state_pass,  cs, err)) return fail_upload();
    if (!copy_vec(ew.g_state_rem,   arena.g_state_rem,   cs, err)) return fail_upload();
    if (!copy_vec(ew.norm_a_weight, arena.norm_a_weight, cs, err)) return fail_upload();
    if (!copy_vec(ew.norm_s_weight, arena.norm_s_weight, cs, err)) return fail_upload();

    for (int m = 0; m < kNumMixers; ++m) {
        const auto& mw = adapter.mixer(m);
        auto& dm = arena.mixers[m];
        dm.delta_kappa = c.take_f32(mw.delta_kappa.size());
        dm.dkappa_pass = c.take_f32(mw.dkappa_pass.size());
        dm.dkappa_rem  = c.take_f32(mw.dkappa_rem.size());
        dm.gamma       = c.take_f32(mw.gamma.size());
        dm.gamma_pass  = c.take_f32(mw.gamma_pass.size());
        dm.gamma_rem   = c.take_f32(mw.gamma_rem.size());
        dm.mix_a       = c.take_f32(mw.mix_a.size());
        dm.mix_b       = c.take_f32(mw.mix_b.size());
        dm.norm_weight = c.take_f32(mw.norm_weight.size());

        if (!copy_vec(mw.delta_kappa, dm.delta_kappa, cs, err)) return fail_upload();
        if (!copy_vec(mw.dkappa_pass, dm.dkappa_pass, cs, err)) return fail_upload();
        if (!copy_vec(mw.dkappa_rem,  dm.dkappa_rem,  cs, err)) return fail_upload();
        if (!copy_vec(mw.gamma,       dm.gamma,       cs, err)) return fail_upload();
        if (!copy_vec(mw.gamma_pass,  dm.gamma_pass,  cs, err)) return fail_upload();
        if (!copy_vec(mw.gamma_rem,   dm.gamma_rem,   cs, err)) return fail_upload();
        if (!copy_vec(mw.mix_a,       dm.mix_a,       cs, err)) return fail_upload();
        if (!copy_vec(mw.mix_b,       dm.mix_b,       cs, err)) return fail_upload();
        if (!copy_vec(mw.norm_weight, dm.norm_weight, cs, err)) return fail_upload();
    }

    arena.a_prelude = c.take_f32(kStateDim);
    arena.s_prev    = c.take_f32(kStateDim);
    arena.ns_na     = c.take_f32(kEntryInDim);
    arena.h_mid     = c.take_f32(kRank);
    arena.delta     = c.take_f32(kStateDim);
    if (c.overflow) {
        err = "alesha_v3_gpu_upload: device arena scratch overflow";
        return fail_upload();
    }
    return true;
}

bool alesha_v3_gpu_workspace_entry(const AleshaV3DeviceArena& arena,
                                   const AdapterSidecarConfig& cfg,
                                   const float* d_s_prev,
                                   const float* d_a_prelude,
                                   int pass_idx,
                                   int total_passes,
                                   float* d_out_R,
                                   void* stream,
                                   std::string& err) {
    if (arena.base == nullptr || d_s_prev == nullptr || d_a_prelude == nullptr || d_out_R == nullptr) {
        err = "alesha_v3_gpu_workspace_entry: null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());
    if (sl.p_eff < 0 || sl.p_eff >= kMaxExtraPasses || sl.r_eff < 0 || sl.r_eff >= kMaxExtraPasses) {
        err = "alesha_v3_gpu_workspace_entry: pass slot out of range";
        return false;
    }

    float* d_ns = arena.ns_na;
    float* d_na = arena.ns_na + kStateDim;

    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_s_prev,    arena.norm_s_weight, d_ns, kRmsEps);
    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_a_prelude, arena.norm_a_weight, d_na, kRmsEps);
    k_alesha_proj_a<<<kRank, kBlockThreads, 0, cs>>>(arena.ns_na, arena.entry_a, arena.h_mid, kEntryInDim);
    k_alesha_proj_b<<<(kStateDim + kBlockThreads - 1) / kBlockThreads, kBlockThreads, 0, cs>>>(arena.h_mid, arena.entry_b, arena.delta);
    k_alesha_entry_combine<<<kNumStreams, kBlockThreads, 0, cs>>>(
        d_a_prelude, d_ns, arena.delta,
        arena.g_state_base,
        arena.g_state_pass + static_cast<size_t>(sl.p_eff) * kStateDim,
        arena.g_state_rem  + static_cast<size_t>(sl.r_eff) * kStateDim,
        arena.g_mix_base,
        arena.g_mix_pass   + static_cast<size_t>(sl.p_eff) * kStateDim,
        arena.g_mix_rem    + static_cast<size_t>(sl.r_eff) * kStateDim,
        d_out_R,
        cfg.s_hat_mode == SHatMode::RmsMatch ? 1 : 0,
        cfg.delta_rms_match ? 1 : 0,
        kRmsEps);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_workspace_entry launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool alesha_v3_gpu_cross_pass_mixer(const AleshaV3DeviceArena& arena,
                                    const AdapterSidecarConfig& cfg,
                                    int mixer_idx,
                                    const float* d_x_R,
                                    const float* d_m_prev,
                                    int pass_idx,
                                    int total_passes,
                                    float* d_out_R,
                                    void* stream,
                                    std::string& err) {
    if (arena.base == nullptr || mixer_idx < 0 || mixer_idx >= kNumMixers ||
        d_x_R == nullptr || d_m_prev == nullptr || d_out_R == nullptr) {
        err = "alesha_v3_gpu_cross_pass_mixer: invalid argument or null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& dm = arena.mixers[mixer_idx];
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());
    if (sl.p_eff < 0 || sl.p_eff >= kMaxExtraPasses || sl.r_eff < 0 || sl.r_eff >= kMaxExtraPasses) {
        err = "alesha_v3_gpu_cross_pass_mixer: pass slot out of range";
        return false;
    }

    float* d_u = arena.ns_na;
    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_m_prev, dm.norm_weight, d_u, kRmsEps);
    k_alesha_proj_a<<<kRank, kBlockThreads, 0, cs>>>(d_u, dm.mix_a, arena.h_mid, kStateDim);
    k_alesha_proj_b<<<(kStateDim + kBlockThreads - 1) / kBlockThreads, kBlockThreads, 0, cs>>>(arena.h_mid, dm.mix_b, arena.delta);
    k_alesha_mixer_combine<<<kNumStreams, kBlockThreads, 0, cs>>>(
        d_x_R, arena.delta,
        dm.delta_kappa,
        dm.dkappa_pass + static_cast<size_t>(sl.p_eff) * kStateDim,
        dm.dkappa_rem  + static_cast<size_t>(sl.r_eff) * kStateDim,
        dm.gamma,
        dm.gamma_pass  + static_cast<size_t>(sl.p_eff) * kStateDim,
        dm.gamma_rem   + static_cast<size_t>(sl.r_eff) * kStateDim,
        d_out_R,
        cfg.delta_rms_match ? 1 : 0,
        kRmsEps);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_cross_pass_mixer launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace strata::kernels
