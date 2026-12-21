// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's 10 experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the 512 unbiased logits), renormalised over the 10 picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
//
// PR #19 Wave 2 (W2-05): ROCm 10.2 64-bit kWarpFullMask, Wave32 __launch_bounds__, <= 65536 B/CU LDS static check,
// deterministic lowest-index tie-breaking, and NaN-safe softmax normalization (Delta-KLD = 0).
#include "strata/kernels/route_prior.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr int kRoutePriorThreads = 32;
constexpr int kRoutePriorExperts = 512;
constexpr int kRoutePriorTopK = 10;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr std::size_t kRoutePriorLdsBytes = 0u;
static_assert(kRoutePriorLdsBytes <= kGfx1101MaxLdsBytes,
              "route_prior_k LDS exceeds gfx1101 65536 B/CU budget");

template <int O>
__device__ __forceinline__ int rp_shfl_xor_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xF, 0xF, false);
    }
#else
    return __shfl_xor_sync(kWarpFullMask, v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float rp_shfl_xor_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    return __int_as_float(rp_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(kWarpFullMask, v, O, 32);
#endif
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, rp_shfl_xor_f32<16>(v));
    v = fmaxf(v, rp_shfl_xor_f32<8>(v));
    v = fmaxf(v, rp_shfl_xor_f32<4>(v));
    v = fmaxf(v, rp_shfl_xor_f32<2>(v));
    v = fmaxf(v, rp_shfl_xor_f32<1>(v));
    return v;
}

template <int O>
__device__ __forceinline__ void warp_argmax_step(float& best, int& be, float& bp) {
    const float ob = rp_shfl_xor_f32<O>(best);
    const int oe = rp_shfl_xor_i32<O>(be);
    const float op = rp_shfl_xor_f32<O>(bp);
    if (ob > best || (ob == best && oe < be)) {
        best = ob;
        be = oe;
        bp = op;
    }
}

__device__ __forceinline__ void warp_argmax_with_prob(float& best, int& be, float& bp) {
    warp_argmax_step<16>(best, be, bp);
    warp_argmax_step<8>(best, be, bp);
    warp_argmax_step<4>(best, be, bp);
    warp_argmax_step<2>(best, be, bp);
    warp_argmax_step<1>(best, be, bp);
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#define STRATA_ROUTE_PRIOR_LB __launch_bounds__(kRoutePriorThreads, 8)
#else
#define STRATA_ROUTE_PRIOR_LB __launch_bounds__(kRoutePriorThreads)
#endif

// One Wave32 per token; 512 experts = 16 values per lane (as the native router).
__global__ void STRATA_ROUTE_PRIOR_LB
route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
              int32_t* __restrict__ ids, float* __restrict__ weights) {
    const float* lg = logits + (size_t) blockIdx.x * kRoutePriorExperts;
    int32_t* id = ids + (size_t) blockIdx.x * kRoutePriorTopK;
    float* w = weights + (size_t) blockIdx.x * kRoutePriorTopK;
    const int lane = threadIdx.x;
    float p[16], s[16];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float raw = lg[lane + 32 * i];
        p[i] = raw;
        if (isfinite(raw)) mx = fmaxf(mx, raw);
    }
    mx = warp_max(mx);
    const bool finite_mx = isfinite(mx);
    const bool finite_lambda = isfinite(lambda);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        const float raw = p[i];
        const float score = (isfinite(raw) && finite_lambda) ? (raw + (res[e] >= 0 ? lambda : 0.0f)) : -INFINITY;
        s[i] = isfinite(score) ? score : ((isfinite(raw) && finite_lambda && !signbit(score)) ? 3.402823466e+38f : -INFINITY);
        p[i] = (isfinite(raw) && finite_mx) ? expf(raw - mx) : 0.0f;
    }
    float sel_p = 0.0f, sel_sum = 0.0f;
    int sel_id = -1, sel_n = 0;
    for (int rank = 0; rank < kRoutePriorTopK; ++rank) {
        float best = -INFINITY, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            if (s[i] > -INFINITY && (s[i] > best || (s[i] == best && e < be))) {
                best = s[i];
                be = e;
                bp = p[i];
            }
        }
        warp_argmax_with_prob(best, be, bp);
        // A fully degenerate token row (every s NaN or -inf: garbage logits) leaves be at the sentinel on every
        // lane: be >> 5 would index far past s[16], and writing the sentinel into ids kills the request on the
        // host's range check.
        if (be < kRoutePriorExperts && (be & 31) == lane) {
            const int win_idx = be >> 5;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (i == win_idx) s[i] = -INFINITY;
            }
        }
        if (lane == rank) { sel_id = be; sel_p = bp; }
        sel_sum += bp;  // identical on every lane
        sel_n += (be < kRoutePriorExperts);
    }
    // Commit ids and weights together, only when every rank found a real candidate and the picked mass is
    // finite-positive.  Otherwise - a fully degenerate row, or a partially degenerate one where the prior can
    // rank only k < 10 entries - the whole row keeps the router's own top-10 and its weights.
    if (lane < kRoutePriorTopK && sel_n == kRoutePriorTopK && isfinite(sel_sum) && sel_sum > 0.0f) {
        // Wave s11p34: branchless pure-FP32 kRouterRenormFloor (exact 2^-14 in binary32); zero FP64 on gfx1101.
        constexpr float kRouterRenormFloorF32 = 6.103515625e-5f;
        const float denom = fmaxf(sel_sum, kRouterRenormFloorF32);
        id[lane] = sel_id;
        w[lane] = isfinite(sel_p) ? (sel_p / denom) : 0.0f;
    }
}

}  // namespace

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights,
                       int n_tok, void* stream) {
    if (n_tok <= 0 || !logits || !res_layer || !ids || !weights || !std::isfinite(lambda)) return;
    route_prior_k<<<(unsigned) n_tok, kRoutePriorThreads, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "route_prior_top10 launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace strata::kernels
