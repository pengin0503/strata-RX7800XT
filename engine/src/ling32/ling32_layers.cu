// src/ling32/ling32_layers.cu - the layer kernels of Ling-3.2-Air: KDA (conv + L2 + the delta-rule recurrence with a per-channel decay vector),
// absorbed MLA (latent KV cache, pair-interleaved RoPE, absorbed attention), the ALF-LB router (also the lookahead ranking), SwiGLU with the
// per-layer clamp, and the routed-expert GEMVs.  The maths is the upstream modeling file's (BailingMoeV3*) and fla's KDA kernels.
#include "ling32_dev.cuh"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/device_math.cuh"
#include "strata/kernels/mla_latent_attn.hpp"
#include "strata/platform/host_helpers.hpp"
#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || \
    (defined(__has_include) && __has_include(<cuda_runtime.h>))
#include "ling32_engine.hpp"
#include "ling32_spec.hpp"
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

// AMD only (kda_chunk_seq2_kernel): prevents VGPR-spilling load hoisting across unrolled steps.
#if defined(STRATA_USE_HIP)
#define L32_DEP_BARRIER(a, b, c, d, e) asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e))
#else
#define L32_DEP_BARRIER(a, b, c, d, e) ((void)0)
#endif

namespace strata::ling32::gpu {
namespace {

#if defined(__CUDACC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || \
    (defined(__has_include) && __has_include(<cuda_runtime.h>))
static_assert(::strata::ling32::kGfx1101CUs == 60, "ling32_engine.hpp wired");
static_assert(::strata::ling32::kGfx1101WaveSize == 32, "ling32_engine.hpp wired");
static_assert((sizeof(::strata::ling32::SpecDevState) % 64) == 0, "ling32_spec.hpp wired");
static_assert(alignof(::strata::ling32::SpecCfgDev) == 32, "ling32_spec.hpp wired");
#endif

#include "ling32_layers_part1.cuh"
#include "ling32_layers_part2.cuh"

// ============================================================================================ routed experts
template <int CODE, bool Q8>
__device__ __forceinline__ void rowdot1(const uint8_t* rowp, int K, const void* act, int lane, float& acc) {
    float a[1] = {0.0f};
    row_dot<CODE, 1, Q8>(rowp, K >> 8, act, K, 1, 0, lane, a);
    acc = a[0];
}

template <bool Q8>
__device__ __forceinline__ float rowdot1_dispatch(int code, const uint8_t* rowp, int K, const void* act, int lane) {
    float acc = 0.0f;
    switch (code) {
    case 2: rowdot1<2, Q8>(rowp, K, act, lane, acc); break;
    case 3: rowdot1<3, Q8>(rowp, K, act, lane, acc); break;
    case 4: rowdot1<4, Q8>(rowp, K, act, lane, acc); break;
    case 5: rowdot1<5, Q8>(rowp, K, act, lane, acc); break;
    case 6: rowdot1<6, Q8>(rowp, K, act, lane, acc); break;
    default: rowdot1<8, Q8>(rowp, K, act, lane, acc); break;
    }
    return acc;
}

// pair p = token * top_k + slot; DN = false: gu[p][r] = W_gu(row r) . act[token] (rows 2I, K = D);  DN = true: ye[p][r] = W_dn(row r) . act2[p] (rows D, K = I)
// ------------------------------------------------------------------------------------------------ the routed experts of a single token in ONE kernel
// gate/up GEMV -> swiglu / S_xd / FWHT-128 -> down GEMV of the 8 experts, bit-identical to moe_gemv_kernel (gu), moe_act_kernel and moe_gemv_kernel (down): a persistent grid takes work units from a queue
// (6 weight rows per unit, one per warp): the gate/up rows of all experts first, then the down rows.  A down unit of expert p waits until all gate/up units of p are done (a counter per expert; the queue order
// guarantees that every unit it waits for is already running, so there is no deadlock for any grid size), builds the expert's activation vector in shared memory (the arithmetic of moe_act_kernel, once per
// block and expert) and streams its rows.  One launch instead of three: no ramp/tail of the weight streams between the stages.  The last block to leave resets the queue and the counters.
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

#ifndef L32_FUSED_R
#define L32_FUSED_R 4
#endif
__global__ void __launch_bounds__(192) moe_experts_fused_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                                                const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr,
                                                                const uint8_t* const* __restrict__ slab_ptrs) {
    __shared__ __align__(16) float act_s[768];
    __shared__ int s_unit;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int R = L32_FUSED_R;   // rows per warp per unit: fewer queue grabs / barriers
    const int rows1 = 2 * I, u1 = (rows1 + 6 * R - 1) / (6 * R), u2 = (D + 6 * R - 1) / (6 * R);
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1;
    for (;;) {
        if (tid == 0) s_unit = atomicAdd(&ctr[0], 1);
        l32_lds_barrier();
        const int u = s_unit;
        l32_lds_barrier();
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of expert slot p
            const int p = u / u1, rbase = ((u % u1) * 6 + warp) * R;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            for (int r = 0; r < R; ++r) {
                const int row = rbase + r;
                if (!slab || row >= rows1) break;
                const int code = d.gu_code;
                const int sbb = dev::sk_sb_bytes(code);
                const uint8_t* rowp = slab + 2 * I + static_cast<size_t>(row) * (D >> 8) * sbb;
                const float acc = warp_sum(rowdot1_dispatch<false>(code, rowp, D, act_in, lane));
                if (lane == 0) gu[static_cast<size_t>(p) * rows1 + row] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of expert slot p
            const int v = u - n1, p = v / u2, rbase2 = ((v % u2) * 6 + warp) * R;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {   // the activation vector of this expert: wait for its gate/up rows, then the arithmetic of moe_act_kernel
                if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __builtin_amdgcn_s_sleep(1);
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                l32_lds_barrier();
                const __half* sxd = reinterpret_cast<const __half*>(slab);
                const float* g = gu + static_cast<size_t>(p) * rows1;
                float vv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = warp * 128 + lane * 4 + i;
                    vv[i] = swiglu1(L32_LDCG(g + e), L32_LDCG(g + I + e), lim, post_silu) / __half2float(sxd[e]);
                }
                fwht128_warp(vv, lane);
                *reinterpret_cast<float4*>(act_s + warp * 128 + lane * 4) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                l32_lds_barrier();
                cur = p;
            }
            for (int r = 0; r < R; ++r) {
                const int row = rbase2 + r;
                if (row >= D) break;
                const int code = d.dn_code;
                const int sbb = dev::sk_sb_bytes(code);
                const uint8_t* rowp = slab + d.dn_off + static_cast<size_t>(row) * (I >> 8) * sbb;
                const float acc = warp_sum(rowdot1_dispatch<false>(code, rowp, I, act_s, lane));
                if (lane == 0) ye[static_cast<size_t>(p) * D + row] = acc;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

template <bool DN, bool Q8>
__global__ void __launch_bounds__(128, 4) moe_gemv_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx,
                                                       int top_k, int E, int rows, int K, const void* __restrict__ act, float* __restrict__ out,
                                                       const uint8_t* const* __restrict__ slab_ptrs) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int p = blockIdx.y, lane = threadIdx.x & 31;
    const int token = p / top_k;
    const ExpertDesc d = desc[layer_base + idx[p]];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
    if (!slab) return;   // a null entry of the table: this expert belongs to another pass of the layer (tiering)
    const int code = DN ? d.dn_code : d.gu_code;
    const int sbb = dev::sk_sb_bytes(code);
    const uint8_t* rowp = slab + (DN ? d.dn_off : 0) + (DN ? 0 : (rows & ~1)) /* S_xd: I fp16 = 2I bytes = rows bytes (rows = 2I) */ + static_cast<size_t>(row) * (K >> 8) * sbb;
    const size_t a_off = static_cast<size_t>(DN ? p : token);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const float acc = warp_sum(rowdot1_dispatch<Q8>(code, rowp, K, a, lane));
    if (lane == 0) out[static_cast<size_t>(p) * rows + row] = acc;
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  grid P, block (I / 128) * 32
template <bool Q8>
__global__ void __launch_bounds__(512) moe_act_kernel(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu,
                               int I, float lim, int post_silu, void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;   // another pass of the layer (tiering)
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = b * 128 + lane * 4 + i;
        v[i] = swiglu1(g[e], g[I + e], lim, post_silu) / __half2float(sxd[e]);
    }
    fwht128_warp(v, lane);
    if (Q8) q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I >> 6) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}


// out[t][r] = swiglu(W_gate[r] . x[t], W_up[r] . x[t]): one pass over both S8_K matrices (shared experts, dense MLP), float activations, up to 16 tokens
template <int NT>
__global__ void __launch_bounds__(128, 4) gemv2_swiglu_kernel(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu, int rows, int K, const float* __restrict__ act, int N, float lim, int post_silu,
                                                           float* __restrict__ out, int out_stride) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    float ag[NT], au[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
    row_dot<8, NT, false>(Wg + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, ag);
    row_dot<8, NT, false>(Wu + static_cast<size_t>(row) * nsb * 262, nsb, act, K, N, t0, lane, au);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        ag[t] = warp_sum(ag[t]);
        au[t] = warp_sum(au[t]);
    }
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) out[static_cast<size_t>(t0 + t) * out_stride + row] = swiglu1(ag[t], au[t], lim, post_silu);
    }
}

// moe_combine + the NEXT layer's input rmsnorm in one kernel: the combine writes x, and the block that owns the token row keeps its 10 values per thread in registers and normalises them with the
// code of rmsnorm_kernel (256 threads, same reduction order), so x and h are bit-identical to moe_combine_kernel -> rmsnorm_kernel.
__global__ void __launch_bounds__(256, 2) moe_combine_norm_kernel(float* __restrict__ x, const float* __restrict__ ye, const float* __restrict__ w, int top_k, int D, const float* __restrict__ ysh,
                                                               const float* __restrict__ gamma, float eps, float* __restrict__ hout) {
    const int t = blockIdx.x;
    float xv[16];
    float ss = 0.0f;
    int n = 0;
    for (int d = threadIdx.x; d < D; d += 256, ++n) {
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += w[static_cast<size_t>(t) * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        const float v = (ysh ? x[at] + ysh[at] : x[at]) + s;
        x[at] = v;
        xv[n] = v;
        ss += v * v;
    }
    __shared__ alignas(16) float part[32];
    ss = warp_sum(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    l32_lds_barrier();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        v = warp_sum(v);
        if (threadIdx.x == 0) part[0] = v;
    }
    l32_lds_barrier();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(D) + eps);
    n = 0;
    for (int d = threadIdx.x; d < D; d += 256, ++n) hout[static_cast<size_t>(t) * D + d] = xv[n] * r * gamma[d];
}

__global__ void __launch_bounds__(256, 4) moe_combine_kernel(float* __restrict__ x, const float* __restrict__ ye, const float* __restrict__ w, int top_k, int D, const float* __restrict__ ysh) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int k = 0; k < top_k; ++k) s += w[static_cast<size_t>(t) * top_k + k] * ye[(static_cast<size_t>(t) * top_k + k) * D + d];
        const size_t at = static_cast<size_t>(t) * D + d;
        x[at] = (ysh ? x[at] + ysh[at] : x[at]) + s;   // (x + shared) + routed, the order of the two accumulating GEMVs
    }
}

__global__ void __launch_bounds__(256, 4) argmax_kernel(const float* __restrict__ logits, int V, int* __restrict__ out) {
    const float* r = logits + static_cast<size_t>(blockIdx.x) * V;
    float bv = -FLT_MAX;
    int bi = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x)
        if (r[i] > bv) { bv = r[i]; bi = i; }
    __shared__ alignas(16) float sv[32];
    __shared__ alignas(16) int si[32];
    warp_argmax(bv, bi);
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = bv; si[threadIdx.x >> 5] = bi; }
    l32_lds_barrier();
    if (threadIdx.x == 0) {
        float b = sv[0];
        int i = si[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w)
            if (sv[w] > b || (sv[w] == b && si[w] < i)) { b = sv[w]; i = si[w]; }
        out[blockIdx.x] = i;
    }
}

}  // namespace

// ============================================================================================ host launchers
void kda_prep(const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, float* qn, float* kn, float* vc, int N, int H, int hd, cudaStream_t s, float* hist_ext,
              int ext_len) {
    kda_prep_kernel<<<dim3(N, H), hd, 0, s>>>(proj, ps, qw, kw, vw, hist, qn, kn, vc, H, hd);
    const int C = H * hd;
    kda_hist_kernel<<<dim3((C + 127) >> 7, 3), 128, 0, s>>>(proj, ps, hist, N, C, hist_ext, ext_len);
}


void kda_step_fused(float* S, const float* proj, int ps, const float* qw, const float* kw, const float* vw, float* hist, const float* beta_raw, const float* A_log, const float* dt_bias,
                    const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, cudaStream_t s, float* snap, float* hist_ext, int ext_len, const float* b_proj, const float* hvec, int Dm) {
    if (hd == 128) kda_step_fused_kernel<128><<<H, 128, 0, s>>>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm);
    else if (hd == 64) kda_step_fused_kernel<64><<<H, 64, 0, s>>>(S, proj, ps, qw, kw, vw, hist, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap, hist_ext, ext_len, b_proj, hvec, Dm);
    else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
}

static int l32_parse_env_int(const char* name, int fallback) {
    return ::strata::platform::parse_env_int(name, fallback);
}

int g_kda_chunk_force = 0;
// the two-threads-per-column chunk walk (kda_chunk_seq2_kernel): on by default on AMD, where the one-thread form spills; STRATA_L32_KDA_SEQ2=0 / 1 forces it off / on
static bool kda_seq2_on() {
#if defined(STRATA_USE_HIP)
    constexpr int kDefault = 1;
#else
    constexpr int kDefault = 0;
#endif
    return l32_parse_env_int("STRATA_L32_KDA_SEQ2", kDefault) != 0;
}

void kda_step(float* S, const float* qn, const float* kn, const float* vc, const float* f_raw, int fs, const float* g_raw, int gs, const float* beta_raw, const float* A_log,
              const float* dt_bias, const float* o_norm, float lower_bound, float eps, float* out, int N, int H, int hd, bool chunked, cudaStream_t s, float* snap, float* scratch, size_t scratch_floats) {
    if (chunked && N > 1 && !snap && scratch) {   // the two-kernel form: the state-independent part of every chunk in parallel, then the sequential walk
        const int ch = g_kda_chunk_force ? g_kda_chunk_force : 8;   // 8-token chunks: fastest measured (shorter dependent chains, no register spills) and ~22 KiB of shared memory on every device
        auto go = [&](auto pre, auto seq, int HDv, int CHv, size_t fl) {
            const int nch = (N + CHv - 1) / CHv;
            const size_t smem1 = (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float), smem2 = (4ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float);
            const size_t static2 = (static_cast<size_t>(CHv) * (HDv >> 5) + CHv) * sizeof(float);
            if (static_cast<size_t>(nch) * H * fl > scratch_floats) { std::fprintf(stderr, "ling32: KDA chunk scratch too small\n"); std::abort(); }
            set_dyn_smem(pre, smem1, 0, "kda_chunk_pre_kernel");
            set_dyn_smem(seq, smem2, static2, "kda_chunk_seq_kernel");
            pre<<<dim3(H, nch), HDv, smem1, s>>>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch);
            seq<<<H, HDv, smem2, s>>>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch);
            check_cuda(cudaGetLastError(), "kda_chunk_pre / kda_chunk_seq launch");
        };
        if (hd == 128 && ch == 8 && kda_seq2_on()) {   // two threads per state column (no register spills on AMD), same arithmetic
            const int CHv = 8, HDv = 128;
            const int nch = (N + CHv - 1) >> 3;
            const size_t fl = kda_chunk_scr_floats<128, 8>();
            const size_t smem1 = (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float), smem2 = (4ull * CHv * (HDv + 4) + 2ull * CHv * CHv + CHv + HDv + 3ull * CHv * HDv) * sizeof(float);   // seq2: tiles with a row stride of HD + 4
            const size_t static2 = (static_cast<size_t>(CHv) * (HDv >> 5) + CHv) * sizeof(float);
            if (static_cast<size_t>(nch) * H * fl > scratch_floats) { std::fprintf(stderr, "ling32: KDA chunk scratch too small\n"); std::abort(); }
            set_dyn_smem(kda_chunk_pre_kernel<128, 8>, smem1, 0, "kda_chunk_pre_kernel");
            set_dyn_smem(kda_chunk_seq2_kernel<128, 8>, smem2, static2, "kda_chunk_seq2_kernel");
            kda_chunk_pre_kernel<128, 8><<<dim3(H, nch), HDv, smem1, s>>>(qn, kn, f_raw, fs, beta_raw, A_log, dt_bias, lower_bound, N, H, scratch);
            kda_chunk_seq2_kernel<128, 8><<<H, 2 * HDv, smem2, s>>>(S, vc, g_raw, gs, o_norm, eps, out, N, H, scratch);
            check_cuda(cudaGetLastError(), "kda_chunk_pre / kda_chunk_seq2 launch");
            return;
        }
        if (hd == 128) {
            if (ch == 32) go(kda_chunk_pre_kernel<128, 32>, kda_chunk_seq_kernel<128, 32>, 128, 32, kda_chunk_scr_floats<128, 32>());
            else if (ch == 8) go(kda_chunk_pre_kernel<128, 8>, kda_chunk_seq_kernel<128, 8>, 128, 8, kda_chunk_scr_floats<128, 8>());
            else go(kda_chunk_pre_kernel<128, 16>, kda_chunk_seq_kernel<128, 16>, 128, 16, kda_chunk_scr_floats<128, 16>());
        } else if (hd == 64) {
            if (ch == 32) go(kda_chunk_pre_kernel<64, 32>, kda_chunk_seq_kernel<64, 32>, 64, 32, kda_chunk_scr_floats<64, 32>());
            else if (ch == 8) go(kda_chunk_pre_kernel<64, 8>, kda_chunk_seq_kernel<64, 8>, 64, 8, kda_chunk_scr_floats<64, 8>());
            else go(kda_chunk_pre_kernel<64, 16>, kda_chunk_seq_kernel<64, 16>, 64, 16, kda_chunk_scr_floats<64, 16>());
        } else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
        return;
    }
    if (chunked && N > 1 && !snap) {
        // chunk length by the device: the 32-token tiles of head dim 128 need ~91 KiB of dynamic shared memory, the 16-token ones ~44 KiB
        auto smem_for = [&](int CHv, int HDv) { return (5ull * CHv * (HDv + 1) + 2ull * CHv * CHv + CHv + HDv) * sizeof(float); };
        const int ch = g_kda_chunk_force ? g_kda_chunk_force : (smem_for(32, hd) + 256 <= static_cast<size_t>(device_smem_optin()) ? 32 : 16);
        auto run = [&](auto kern, int HDv, size_t smem) {
            set_dyn_smem(kern, smem, 160, "kda_chunk_kernel (chunk-parallel KDA)");
            kern<<<H, HDv, smem, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H);
            check_cuda(cudaGetLastError(), "kda_chunk_kernel launch");
        };
        if (hd == 128) { if (ch == 32) run(kda_chunk_kernel<128, 32>, 128, smem_for(32, 128)); else run(kda_chunk_kernel<128, 16>, 128, smem_for(16, 128)); }
        else if (hd == 64) { if (ch == 32) run(kda_chunk_kernel<64, 32>, 64, smem_for(32, 64)); else run(kda_chunk_kernel<64, 16>, 64, smem_for(16, 64)); }
        else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
        return;
    }
    if (hd == 128) kda_step_kernel<128><<<H, 128, 0, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap);
    else if (hd == 64) kda_step_kernel<64><<<H, 64, 0, s>>>(S, qn, kn, vc, f_raw, fs, g_raw, gs, beta_raw, A_log, dt_bias, o_norm, lower_bound, eps, out, N, H, snap);
    else { std::fprintf(stderr, "ling32: KDA head dim %d is not built (64, 128)\n", hd); std::abort(); }
}

size_t kda_chunk_scratch_floats(int N, int H, int hd) {
    const auto fl = [&](int CHv) { const size_t nch = (static_cast<size_t>(N) + CHv - 1) / CHv; return nch * H * (hd == 64 ? (CHv == 32 ? kda_chunk_scr_floats<64, 32>() : CHv == 16 ? kda_chunk_scr_floats<64, 16>() : kda_chunk_scr_floats<64, 8>()) : (CHv == 32 ? kda_chunk_scr_floats<128, 32>() : CHv == 16 ? kda_chunk_scr_floats<128, 16>() : kda_chunk_scr_floats<128, 8>())); };
    return std::max(std::max(fl(32), fl(16)), fl(8));
}

void mla_prep(float* q, const float* ckv, int cs, const float* ln, void* cache, const int* d_pos0, int N, int H, int nope, int rope, int kv_lora, double theta, float eps, LatentFmt fmt,
              int max_ctx, int emul_lat, int emul_pe, bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) {
    mla_prep_kernel<<<dim3(N, 1 + H), 256, 0, s>>>(q, ckv, cs, ln, cache, d_pos0, H, nope, rope, kv_lora, theta, eps, static_cast<int>(fmt), max_ctx, fmt == LatentFmt::F32 ? emul_lat : 0,
                                                    fmt == LatentFmt::F32 ? emul_pe : 0, rope_f32 ? 1 : 0, d_mpos, d_rdelta);
}

__global__ void __launch_bounds__(256, 4) embed_override_kernel(float* __restrict__ x, const float* __restrict__ emb, const uint8_t* __restrict__ flag, int D) {
    const int t = blockIdx.x;
    if (!flag[t]) return;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[static_cast<size_t>(t) * D + i] = emb[static_cast<size_t>(t) * D + i];
}
void embed_override(float* x, const float* emb, const uint8_t* flag, int N, int D, cudaStream_t s) { embed_override_kernel<<<N, 256, 0, s>>>(x, emb, flag, D); }

void mla_qabs(const float* q, const uint16_t* wk_b, float* qabs, int N, int H, int nope, int rope, int kv_lora, cudaStream_t s) {
    mla_qabs_kernel<<<dim3(N * H, (kv_lora + 127) >> 7), 128, nope * sizeof(float), s>>>(q, wk_b, qabs, H, nope, rope, kv_lora);
}

void mla_attn(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, bool cache_f32, cudaStream_t s) {
    mla_attn_kernel<<<dim3(N, H), kAttBlk, (kv_lora + rope + kAttBlk) * sizeof(float), s>>>(qabs, q, cache, d_pos0, ctx, H, nope, rope, kv_lora, scale, cache_f32 ? 1 : 0);
}

// study (age-mixed cache): the same rows as mla_prep writes, rounded by emul_lat / emul_pe, into a second fp32 cache; no query work
void mla_prep_old(const float* ckv, int cs, const float* ln, void* cache_old, const int* d_pos0, int N, int nope, int rope, int kv_lora, double theta, float eps, int max_ctx, int emul_lat, int emul_pe,
                  bool rope_f32, cudaStream_t s, const int* d_mpos, const int* d_rdelta) {
    mla_prep_kernel<<<dim3(N, 1), 256, 0, s>>>(nullptr, ckv, cs, ln, cache_old, d_pos0, 0, nope, rope, kv_lora, theta, eps, 0, max_ctx, emul_lat, emul_pe, rope_f32 ? 1 : 0, d_mpos, d_rdelta);
}

static strata::kernels::MlaLatentArgs mla_fast_args(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope,
                                                    int kv_lora, float scale, LatentFmt fmt, int max_ctx, int mode) {
    namespace sk = strata::kernels;
    sk::MlaLatentArgs a;
    a.n_head = H; a.n_tok = N; a.R = kv_lora; a.P = rope; a.scale = scale;
    a.q_abs = qabs; a.qa_tok = static_cast<int64_t>(H) * kv_lora; a.qa_head = kv_lora;
    a.q_rope = q + nope; a.qr_tok = static_cast<int64_t>(H) * (nope + rope); a.qr_head = nope + rope;
    if (fmt == LatentFmt::F16X2) {   // pre-split fp16 planes, AMD WMMA kernel
        a.lat = cache; a.type = sk::MlaCacheType::kF16x2; a.lat_stride = 2 * (kv_lora + rope);
    } else if (fmt == LatentFmt::Q8) {   // three planes in one allocation (ling32_latent.hpp): int8 c_lat, fp16 block scales, fp16 k_pe
        const LatentQ8Planes pl = latent_q8_planes(const_cast<void*>(cache), max_ctx, kv_lora, rope);
        a.lat = pl.lat; a.type = sk::MlaCacheType::kQ8_0; a.lat_stride = kv_lora;
        a.lat_scales = pl.scales; a.scale_stride = kv_lora >> 5;
        a.pe = pl.pe; a.pe_stride = rope;
    } else {
        a.lat = cache; a.type = fmt == LatentFmt::F32 ? sk::MlaCacheType::kF32 : sk::MlaCacheType::kF16; a.lat_stride = kv_lora + rope;
    }
    a.kv_base_dev = d_pos0; a.max_kv = max_ctx;
    // Batch invariance: for the batches a verify step uses (up to 16 tokens) the split-K partition is that of a one-token call, so row j of an N-token call is bit-identical
    // to the one-token call at its position.  Prompt chunks (more tokens) size the partition from the batch instead (the scratch for 16+ tokens x 48 splits would be large).
    a.bit_exact_per_query = N <= 16;
    a.out = ctx; a.out_tok = static_cast<int64_t>(H) * kv_lora; a.out_head = kv_lora;
    a.precision = mode == 2 ? sk::MlaPrecision::kTcSplit : mode == 3 ? sk::MlaPrecision::kTcFast : sk::MlaPrecision::kSimt;
    return a;
}

size_t mla_attn_fast_workspace(int n_max, int H, int nope, int rope, int kv_lora, int max_ctx, LatentFmt fmt, int mode) {
    // only the plan is evaluated here: any aligned non-null pointers will do
    const float* dummy = reinterpret_cast<const float*>(static_cast<uintptr_t>(4096));
    size_t mx = 0;
    for (int n = 1; n <= n_max; ++n) {
        strata::kernels::MlaLatentArgs a = mla_fast_args(dummy, dummy, dummy, reinterpret_cast<const int*>(dummy), const_cast<float*>(dummy), n, H, nope, rope, kv_lora, 1.0f, fmt, max_ctx, mode);
        strata::kernels::MlaLatentPlan p;
        if (strata::kernels::mla_latent_plan(a, &p) == cudaSuccess && p.workspace_bytes > mx) mx = p.workspace_bytes;
    }
    return mx;
}

void mla_attn_fast(const float* qabs, const float* q, const void* cache, const int* d_pos0, float* ctx, int N, int H, int nope, int rope, int kv_lora, float scale, LatentFmt fmt,
                   int max_ctx, int mode, void* ws, size_t ws_bytes, cudaStream_t s, const void* cache_old, int recent) {
    strata::kernels::MlaLatentArgs a = mla_fast_args(qabs, q, cache, d_pos0, ctx, N, H, nope, rope, kv_lora, scale, fmt, max_ctx, mode);
    if (cache_old) { a.lat_old = cache_old; a.recent = recent; }
    a.workspace = ws; a.workspace_bytes = ws_bytes;
    const cudaError_t e = strata::kernels::mla_latent_attn(a, s);
    if (e != cudaSuccess) { std::fprintf(stderr, "ling32: mla_latent_attn failed: %s\n", cudaGetErrorString(e)); std::abort(); }
}

void mla_out(const float* ctx, const uint16_t* wv_b, const float* gate_logit, float* out, int N, int H, int vhead, int kv_lora, cudaStream_t s) {
    mla_out_kernel<<<dim3(N, H, 8), 128, kv_lora * sizeof(float), s>>>(ctx, wv_b, gate_logit, out, H, vhead, kv_lora);
}

bool router_fused_ok(int D, int E, int n_group, int top_n, int topk_group) { return D == RF_D && E == RF_E && n_group == 8 && top_n == 8 && topk_group >= 1 && topk_group <= 4; }

void router_fused(const float* x, const float* gamma, float eps, float* cur, const float* gate_w, const float* sel_bias, float* rlog, unsigned int* counter, int topk_group, float scale, int* out_idx,
                  float* out_w, int N, cudaStream_t s) {
    router_fused_kernel<<<dim3(RF_E >> 3, N), 256, 0, s>>>(x, gamma, eps, cur, gate_w, sel_bias, rlog, counter, topk_group, scale, out_idx, out_w);
}

int g_alflb_ref = 0;   // 1: always the one-warp reference kernel (tests)
// the lookahead lists (top_n > 8) on the parallel kernel: +5% decode on an R9700 (HIP), -1.3..-2% on an RTX 5090 (CUDA, same ids; the one-block kernel competes with the main stream there), so it defaults
// on for HIP only; STRATA_L32_ALFLB_LOOKAHEAD=0/1 overrides
static int alflb_look_default() {
#if defined(STRATA_USE_HIP)
    constexpr int kDefault = 1;
#else
    constexpr int kDefault = 0;
#endif
    return l32_parse_env_int("STRATA_L32_ALFLB_LOOKAHEAD", kDefault) != 0 ? 1 : 0;
}
int g_alflb_look = alflb_look_default();

void alflb_route(const float* logits, const float* add_bias, const float* sel_bias, int E, int n_group, int topk_group, int top_n, float scale, bool weights, int* out_idx,
                 float* out_w, int N, cudaStream_t s) {
    const int ncand = topk_group * (E / n_group);
    // the shape of Ling-3.2-Air, verified bit-identical to the one-warp kernel (other shapes use the reference kernel): the router's top 8 and the lookahead lists (top_n up to 64: 32 ranked experts) with up
    // to 4 selected groups.  Measured on an RTX 3060: the 32-expert lookahead route 34.6 -> 19.6 us per layer; with all 8 groups selectable (512 candidates) the rank loop is slower than the warp kernel
    // (66 against 42 us), so that case stays on the reference kernel
    if (E == 512 && n_group == 8 && top_n >= 1 && top_n <= (g_alflb_look ? 64 : 8) && topk_group >= 1 && topk_group <= 4 && ncand >= top_n && !g_alflb_ref) {
        alflb_par_kernel<<<N, 256, (3 * E + ncand) * sizeof(float), s>>>(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w);
        return;
    }
    alflb_kernel<<<N, 32, (2 * E) * sizeof(float) + E, s>>>(logits, add_bias, sel_bias, E, n_group, topk_group, top_n, scale, weights ? 1 : 0, out_idx, out_w);
}

// Dynamic expert skip (opt-in measurement, STRATA_L32_SKIP_TAU; NOT exact): per token, a routed expert whose share of the token's routing weight is below tau is dropped (the top expert is always kept):
// its slot gets the token's top expert id with weight 0 (the id is resident for the layer anyway, so the tier store fetches nothing for it, and the kernels add an exact zero), and the weights of the kept
// experts are scaled so that the sum of the token's routing weights stays the same.
__global__ void __launch_bounds__(32, 8) prune_experts_kernel(int* ridx, float* rw, int N, int top_k, float tau) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    int* ix = ridx + static_cast<size_t>(t) * top_k;
    float* w = rw + static_cast<size_t>(t) * top_k;
    float sum = 0.0f, wmax = -1.0f;
    int imax = 0;
    for (int j = 0; j < top_k; ++j) {
        sum += w[j];
        if (w[j] > wmax) { wmax = w[j]; imax = j; }
    }
    if (!(sum > 0.0f)) return;
    float kept = 0.0f;
    int drops = 0;
    for (int j = 0; j < top_k; ++j) {
        if (j != imax && w[j] < tau * sum) ++drops; else kept += w[j];
    }
    if (drops == 0 || !(kept > 0.0f)) return;
    const float scale = sum / kept;
    const int top_id = ix[imax];
    for (int j = 0; j < top_k; ++j) {
        if (j != imax && w[j] < tau * sum) { ix[j] = top_id; w[j] = 0.0f; }
        else w[j] *= scale;
    }
}

void prune_experts(int* ridx, float* rw, int N, int top_k, float tau, cudaStream_t s) {
    if (N <= 0 || top_k <= 0) return;
    prune_experts_kernel<<<(N + 31) >> 5, 32, 0, s>>>(ridx, rw, N, top_k, tau);
}

void swiglu(const float* g, int gs, const float* u, int us, float lim, bool post_silu, float* out, int os, int N, int I, cudaStream_t s) {
    if (N <= 0 || I <= 0) return;
    swiglu_kernel<<<dim3((I + 255) >> 8, N), 256, 0, s>>>(g, gs, u, us, lim, post_silu ? 1 : 0, out, os, I);
}


void gemv2_swiglu_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N, float lim, bool post_silu, float* out, int out_stride, cudaStream_t s) {
    if (N <= 0 || rows <= 0) return;
    const int gx = (rows + 3) >> 2;
    if (N <= 1) gemv2_swiglu_kernel<1><<<dim3(gx, N), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else if (N <= 4) gemv2_swiglu_kernel<4><<<dim3(gx, (N + 3) >> 2), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
    else gemv2_swiglu_kernel<8><<<dim3(gx, (N + 7) >> 3), 128, 0, s>>>(Wg, Wu, rows, K, act, N, lim, post_silu ? 1 : 0, out, out_stride);
}

bool moe_experts_fused_ok(int top_k, int D, int I) { return top_k == 8 && I == 768 && (D & 255) == 0 && (I & 255) == 0; }

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s) {
    static std::atomic<int> sms[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) dev = 0;
    int n = sms[dev & 63].load(std::memory_order_relaxed);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 1;
        sms[dev & 63].store(n, std::memory_order_relaxed);
    }
    const int units = top_k * ((2 * I + 6 * L32_FUSED_R - 1) / (6 * L32_FUSED_R)) + top_k * ((D + 6 * L32_FUSED_R - 1) / (6 * L32_FUSED_R));
    const int mult = std::clamp(l32_parse_env_int("L32_FUSED_BLK", 4), 1, 64);
    const int blocks = std::max(1, std::min(units, mult * n));
    moe_experts_fused_kernel<<<blocks, 192, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    if (N <= 0 || top_k <= 0 || I <= 0) return;
    const dim3 grid((2 * I + 3) >> 2, N * top_k);
    if (act_q8) moe_gemv_kernel<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, 2 * I, D, act, gu, slab_ptrs);
    else moe_gemv_kernel<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, 2 * I, D, act, gu, slab_ptrs);
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (N <= 0 || top_k <= 0 || I < 128) return;
    if (out_q8) moe_act_kernel<true><<<N * top_k, (I >> 7) << 5, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else moe_act_kernel<false><<<N * top_k, (I >> 7) << 5, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    if (N <= 0 || top_k <= 0 || D <= 0) return;
    const dim3 grid((D + 3) >> 2, N * top_k);
    if (act_q8) moe_gemv_kernel<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, D, I, act, ye, slab_ptrs);
    else moe_gemv_kernel<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, E, D, I, act, ye, slab_ptrs);
}

void moe_combine(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh) {
    if (N <= 0 || D <= 0) return;
    moe_combine_kernel<<<N, 256, 0, s>>>(x, ye, w, top_k, D, ysh);
}

void moe_combine_norm(float* x, const float* ye, const float* w, int N, int top_k, int D, cudaStream_t s, const float* ysh, const float* gamma, float eps, float* hout) {
    if (N <= 0 || D <= 0) return;
    moe_combine_norm_kernel<<<N, 256, 0, s>>>(x, ye, w, top_k, D, ysh, gamma, eps, hout);
}

void argmax_rows(const float* logits, int N, int V, int* out, cudaStream_t s) {
    if (N <= 0 || V <= 0) return;
    argmax_kernel<<<N, 256, 0, s>>>(logits, V, out);
}

}  // namespace strata::ling32::gpu
