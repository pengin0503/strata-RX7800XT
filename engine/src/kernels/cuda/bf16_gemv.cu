// src/kernels/cuda/bf16_gemv.cu - the BF16 GEMV.  See the header for why it is not `s_gemv`.
#include "strata/kernels/bf16_gemv.hpp"

#include "strata/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "bf16_gemv.cu requires gfx1101 Wave32");
#endif

constexpr int THREADS = 256;
constexpr float kFusedRouterNormMinSum = 6.103515625e-5f;  // 2^-14

std::atomic<int> g_fused_router_gemv_override{-1};
std::atomic<int> g_fused_router_gemv_last{-1};

inline int parse_env_flag_strtol(const char* name, int default_val) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(raw, &end, 10);
    if (end == raw) return default_val;
    return parsed != 0 ? 1 : 0;
}

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kBf16WarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kBf16WarpFullMask = 0xffffffffu;
#endif

template <int O>
__device__ __forceinline__ int bf16_shfl_xor_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, v, 0x160 | O, 0xF, 0xF, true);
    }
#else
    return __shfl_xor_sync(kBf16WarpFullMask, v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float bf16_shfl_xor_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __int_as_float(bf16_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(kBf16WarpFullMask, v, O, 32);
#endif
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kBf16WarpFullMask, v, off);
    return v;
#endif
}

__device__ __forceinline__ float warp_sum_xor_f32(float v) {
    v += bf16_shfl_xor_f32<16>(v);
    v += bf16_shfl_xor_f32<8>(v);
    v += bf16_shfl_xor_f32<4>(v);
    v += bf16_shfl_xor_f32<2>(v);
    v += bf16_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float warp_max_xor_f32(float v) {
    v = fmaxf(v, bf16_shfl_xor_f32<16>(v));
    v = fmaxf(v, bf16_shfl_xor_f32<8>(v));
    v = fmaxf(v, bf16_shfl_xor_f32<4>(v));
    v = fmaxf(v, bf16_shfl_xor_f32<2>(v));
    v = fmaxf(v, bf16_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ void warp_argmax_xor_f32(float& best, int& idx) {
    auto step = [&](float ov, int oi) {
        if (ov > best || (ov == best && oi >= 0 && (idx < 0 || oi < idx))) {
            best = ov;
            idx = oi;
        }
    };
    step(bf16_shfl_xor_f32<16>(best), bf16_shfl_xor_i32<16>(idx));
    step(bf16_shfl_xor_f32<8>(best), bf16_shfl_xor_i32<8>(idx));
    step(bf16_shfl_xor_f32<4>(best), bf16_shfl_xor_i32<4>(idx));
    step(bf16_shfl_xor_f32<2>(best), bf16_shfl_xor_i32<2>(idx));
    step(bf16_shfl_xor_f32<1>(best), bf16_shfl_xor_i32<1>(idx));
}

__device__ __forceinline__ float dot_bf16_u4(uint4 xv, uint4 wv, float acc) {
    acc += __uint_as_float(xv.x << 16) * __uint_as_float(wv.x << 16);
    acc += __uint_as_float(xv.x & 0xFFFF0000u) * __uint_as_float(wv.x & 0xFFFF0000u);
    acc += __uint_as_float(xv.y << 16) * __uint_as_float(wv.y << 16);
    acc += __uint_as_float(xv.y & 0xFFFF0000u) * __uint_as_float(wv.y & 0xFFFF0000u);
    acc += __uint_as_float(xv.z << 16) * __uint_as_float(wv.z << 16);
    acc += __uint_as_float(xv.z & 0xFFFF0000u) * __uint_as_float(wv.z & 0xFFFF0000u);
    acc += __uint_as_float(xv.w << 16) * __uint_as_float(wv.w << 16);
    acc += __uint_as_float(xv.w & 0xFFFF0000u) * __uint_as_float(wv.w & 0xFFFF0000u);
    return acc;
}

/// One thread per output row, walking it contiguously.  Kept as the naive reference the split version is
/// checked against, and used directly for the shapes where the output width is already large.
__global__ void __launch_bounds__(THREADS, 4) bf16_gemv_naive_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out) {
    const long long o = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
    for (long long i = 0; i < n_in; ++i)
        acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    y[o] = acc;
}

/// One WARP per output row, lanes striding the reduction axis.
__global__ void __launch_bounds__(THREADS, 4) bf16_gemv_warp_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                      float* __restrict__ y, long long n_in, long long n_out) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((n_in & 7) == 0 && is_aligned_16(x) && is_aligned_16(row)) {
        const long long n8 = n_in >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        for (long long i = lane; i < n8; i += 32) {
            acc = dot_bf16_u4(x4[i], r4[i], acc);
        }
    } else
#endif
    {
        for (long long i = lane; i < n_in; i += 32)
            acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) y[o] = acc;
}

/// gfx1101 Wave32 dwordx4 (8xBF16) multi-row GEMV: 1 Wave32 per output row, reading each weight
/// uint4 once across up to 4 tokens per pass to amortize router/QSA weight bandwidth.
template <int MAX_T>
__global__ void __launch_bounds__(THREADS, 4) bf16_gemv_multi_row_u4_kernel(
    const uint16_t* __restrict__ x, long long ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, long long ldy, long long n_in, long long n_out, int n_tok) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (o >= n_out) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w + o * n_in;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const bool can_u4 = ((n_in & 7) == 0) && ((ldx & 7) == 0) && is_aligned_16(x) && is_aligned_16(row);
    if (can_u4) {
        const long long n8 = n_in >> 3;
        const long long ldx8 = ldx >> 3;
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (long long i = lane; i < n8; i += 32) {
            const uint4 wv = r4[i];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_tok) acc[t] = dot_bf16_u4(x4[(long long) t * ldx8 + i], wv, acc[t]);
            }
        }
    } else {
        for (long long i = lane; i < n_in; i += 32) {
            const float wv = f32_from_bf16(row[i]);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_tok) acc[t] += f32_from_bf16(x[(long long) t * ldx + i]) * wv;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < n_tok) {
            const float sum = warp_sum_f32(acc[t]);
            if (lane == 0) y[(long long) t * ldy + o] = sum;
        }
    }
}

/// Fused gfx1101 Wave32 BF16 dwordx4 (8xBF16) multi-row router GEMV + direct softmax/Top-K.
/// Each CTA owns one token (8 Wave32s = 256 threads): waves compute 4 expert rows per pass reusing
/// x_bf16 dwordx4 loads into 16B-aligned LDS `smem_logits[NE]`, then wave 0 runs exact NaN-safe
/// softmax + Top-K directly from LDS with zero global router-logits write/read traffic.
template <int NE, int K>
__global__ void __launch_bounds__(THREADS, 2) bf16_gemv_bf16_router_topk_fused_kernel(
    const uint16_t* __restrict__ x_bf16, long long ldx, const uint16_t* __restrict__ w_router,
    int32_t* __restrict__ ids, float* __restrict__ weights, long long n_in, int n_tok,
    float* __restrict__ optional_logits) {
    static_assert(NE % 32 == 0 && K <= 32, "experts must be whole Wave32 multiples and K <= 32");
    __shared__ __align__(16) float smem_logits[NE];

    const int tok = (int) blockIdx.x;
    if (tok >= n_tok) return;
    const int tid = (int) threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    constexpr int kWarps = THREADS / 32;  // 8 waves
    constexpr int kRowsPerPass = 4;

    const uint16_t* xt = x_bf16 + (long long) tok * ldx;
    const bool can_u4 = ((n_in & 7) == 0) && is_aligned_16(xt) && is_aligned_16(w_router);

    for (int base = wid * kRowsPerPass; base < NE; base += kWarps * kRowsPerPass) {
        const uint16_t* r0 = w_router + (long long) (base + 0) * n_in;
        const uint16_t* r1 = w_router + (long long) (base + 1) * n_in;
        const uint16_t* r2 = w_router + (long long) (base + 2) * n_in;
        const uint16_t* r3 = w_router + (long long) (base + 3) * n_in;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (can_u4) {
            const long long n8 = n_in >> 3;
            const uint4* x4 = reinterpret_cast<const uint4*>(xt);
            const uint4* w0 = reinterpret_cast<const uint4*>(r0);
            const uint4* w1 = reinterpret_cast<const uint4*>(r1);
            const uint4* w2 = reinterpret_cast<const uint4*>(r2);
            const uint4* w3 = reinterpret_cast<const uint4*>(r3);
            for (long long i = lane; i < n8; i += 32) {
                const uint4 xv = x4[i];
                a0 = dot_bf16_u4(xv, w0[i], a0);
                a1 = dot_bf16_u4(xv, w1[i], a1);
                a2 = dot_bf16_u4(xv, w2[i], a2);
                a3 = dot_bf16_u4(xv, w3[i], a3);
            }
        } else {
            for (long long i = lane; i < n_in; i += 32) {
                const float xv = f32_from_bf16(xt[i]);
                a0 += xv * f32_from_bf16(r0[i]);
                a1 += xv * f32_from_bf16(r1[i]);
                a2 += xv * f32_from_bf16(r2[i]);
                a3 += xv * f32_from_bf16(r3[i]);
            }
        }
        a0 = warp_sum_f32(a0);
        a1 = warp_sum_f32(a1);
        a2 = warp_sum_f32(a2);
        a3 = warp_sum_f32(a3);
        if (lane == 0) {
            smem_logits[base + 0] = a0;
            smem_logits[base + 1] = a1;
            smem_logits[base + 2] = a2;
            smem_logits[base + 3] = a3;
        }
    }

    __syncthreads();

    if (optional_logits != nullptr) {
        float* dst_l = optional_logits + (size_t) tok * (size_t) NE;
        for (int e = tid; e < NE; e += THREADS) dst_l[e] = smem_logits[e];
    }

    if (wid != 0) return;

    constexpr int V = NE / 32;
    float values[V];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float v = smem_logits[lane + i * 32];
        values[i] = v;
        if (isfinite(v)) maximum = fmaxf(maximum, v);
    }
    maximum = warp_max_xor_f32(maximum);
    const bool finite_max = isfinite(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const float v = (isfinite(values[i]) && finite_max) ? expf(values[i] - maximum) : 0.0f;
        values[i] = v;
        sum += v;
    }
    const float total = warp_sum_xor_f32(sum);
    const float reciprocal = (total > 0.0f && isfinite(total)) ? (1.0f / total) : 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (!isfinite(values[i])) values[i] = -FLT_MAX;
    }

    float selected = 0.0f, ref_sum = 0.0f;
    int sel_id = 0;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) {
                best = values[i];
                expert = lane + i * 32;
            }
        }
        warp_argmax_xor_f32(best, expert);
        if ((expert & 31) == lane) {
            const int win_idx = expert >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                if (i == win_idx) values[i] = -INFINITY;
            }
            ref_sum += best;
        }
        if (rank == lane) {
            sel_id = expert;
            selected = best;
        }
    }
    ref_sum = fmaxf(warp_sum_xor_f32(ref_sum), kFusedRouterNormMinSum);
    const float inv_ref_sum = 1.0f / ref_sum;
    if (lane < K) {
        ids[(size_t) tok * (size_t) K + (size_t) lane] = sel_id;
        const float w = selected * inv_ref_sum;
        weights[(size_t) tok * (size_t) K + (size_t) lane] = isfinite(w) ? w : 0.0f;
    }
}

/// Wave32 on-device partial argmax slice reducer for split-K target LM head.
__global__ void __launch_bounds__(32, 8) reduce_partial_argmax_slices_kernel(
    const float* __restrict__ slice_vals, const int32_t* __restrict__ slice_ids,
    int n_tok, int n_slices, int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int tok = (int) blockIdx.x;
    if (tok >= n_tok) return;
    const int lane = (int) threadIdx.x;
    float best = -INFINITY;
    int best_id = -1;
    for (int s = lane; s < n_slices; s += 32) {
        const size_t off = (size_t) s * (size_t) n_tok + (size_t) tok;
        const float v = slice_vals[off];
        const int id = slice_ids[off];
        if (isfinite(v) && (v > best || (v == best && id >= 0 && (best_id < 0 || id < best_id)))) {
            best = v;
            best_id = id;
        }
    }
    warp_argmax_xor_f32(best, best_id);
    if (lane == 0) {
        out_ids[tok] = (best_id >= 0) ? best_id : 0;
        if (out_vals != nullptr) out_vals[tok] = best;
    }
}

/// TPR lanes cooperate on ONE row's reduction.
__global__ void __launch_bounds__(1024, 1) bf16_gemv_split_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                       float* __restrict__ y, long long n_in, long long n_out, int tpr) {
    extern __shared__ __align__(16) float scratch[];
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int t = threadIdx.x;                 // 0 .. tpr-1
    const uint16_t* row = w + o * n_in;
    float acc = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((n_in & 7) == 0 && is_aligned_16(x) && is_aligned_16(row)) {
        const long long n8 = n_in >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* r4 = reinterpret_cast<const uint4*>(row);
        for (long long i = t; i < n8; i += tpr) {
            acc = dot_bf16_u4(x4[i], r4[i], acc);
        }
    } else
#endif
    {
        for (long long i = t; i < n_in; i += tpr)
            acc += f32_from_bf16(x[i]) * f32_from_bf16(row[i]);
    }
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = t & 31;
    const int wid = t >> 5;
    const int nwarps = tpr >> 5;
    if (nwarps <= 1) {
        acc = warp_sum_f32(acc);
        if (t == 0) y[o] = acc;
        return;
    }
    acc = warp_sum_f32(acc);
    if (lane == 0) scratch[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < nwarps) ? scratch[lane] : 0.0f;
        v = warp_sum_f32(v);
        if (lane == 0) y[o] = v;
    }
#else
    // block reduction; `tpr` is at most a few hundred, so a tree in shared is enough
    scratch[t] = acc;
    __syncthreads();
    for (int off = tpr >> 1; off > 0; off >>= 1) {
        if (t < off) scratch[t] += scratch[t + off];
        __syncthreads();
    }
    if (t == 0) y[o] = scratch[0];
#endif
}

/// TWO weight matrices from one read of x - llama.cpp's `*_mul_mat_multi` shape.
__global__ void __launch_bounds__(THREADS, 4) bf16_gemv_pair_warp_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w1,
                                           float* __restrict__ y1, long long n_out1,
                                           const uint16_t* __restrict__ w2, float* __restrict__ y2,
                                           long long n_out2, long long n_in) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const long long n_out = n_out1 > n_out2 ? n_out1 : n_out2;
    if (o >= n_out) return;
    const int run1 = o < n_out1, run2 = o < n_out2;
    const uint16_t* r1 = w1 + o * n_in;
    const uint16_t* r2 = w2 + o * n_in;
    float acc1 = 0.0f, acc2 = 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    if ((n_in & 7) == 0 && is_aligned_16(x) && (!run1 || is_aligned_16(r1)) && (!run2 || is_aligned_16(r2))) {
        const long long n8 = n_in >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        const uint4* r1_4 = reinterpret_cast<const uint4*>(r1);
        const uint4* r2_4 = reinterpret_cast<const uint4*>(r2);
        for (long long i = lane; i < n8; i += 32) {
            const uint4 xv = x4[i];
            if (run1) acc1 = dot_bf16_u4(xv, r1_4[i], acc1);
            if (run2) acc2 = dot_bf16_u4(xv, r2_4[i], acc2);
        }
    } else
#endif
    {
        for (long long i = lane; i < n_in; i += 32) {
            const float xv = f32_from_bf16(x[i]);
            if (run1) acc1 += xv * f32_from_bf16(r1[i]);
            if (run2) acc2 += xv * f32_from_bf16(r2[i]);
        }
    }
    if (run1) {
        const float a = warp_sum_f32(acc1);
        if (lane == 0) y1[o] = a;
    }
    if (run2) {
        const float a = warp_sum_f32(acc2);
        if (lane == 0) y2[o] = a;
    }
}

inline void finish(void* stream, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
#if defined(__HIP_PLATFORM_AMD__)
    (void) stream;
    return;
#else
    if (stream != nullptr) return;
    const cudaError_t s = cudaDeviceSynchronize();
    if (s != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(s));
        std::exit(1);
    }
#endif
}

}  // namespace

bool gfx11_fused_router_gemv_enabled() noexcept {
    const int ov = g_fused_router_gemv_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    constexpr int kDefaultOn = 1;
#else
    constexpr int kDefaultOn = 0;
#endif
    const int resolved = parse_env_flag_strtol("STRATA_GFX11_FUSED_ROUTER_GEMV", kDefaultOn);
    g_fused_router_gemv_last.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

void gfx11_fused_router_gemv_set_override(int mode) noexcept {
    const int clamped = (mode < 0) ? -1 : (mode != 0 ? 1 : 0);
    g_fused_router_gemv_override.store(clamped, std::memory_order_release);
}

Gfx11FusedRouterGemvDesc plan_gfx11_fused_router_gemv(int64_t n_in, int n_expert, int k, int n_tok) noexcept {
    Gfx11FusedRouterGemvDesc d{};
    d.n_in = n_in;
    d.n_expert = n_expert;
    d.k = k;
    d.n_tok = n_tok;
    const bool shape_ok = n_in > 0 && n_tok >= 1 && n_tok <= 16 &&
                          ((n_expert == 256 && k == 8) || (n_expert == 512 && k == 10));
    d.vectorized_u4 = shape_ok && ((n_in & 7) == 0);
    d.enabled = shape_ok && gfx11_fused_router_gemv_enabled();
    return d;
}

void bf16_gemv_multi_row_u4(const uint16_t* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                            int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    const int warps = THREADS / 32;
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
    const auto st = static_cast<cudaStream_t>(stream);
    for (int off = 0; off < n_tok; off += 4) {
        const int chunk = (n_tok - off) < 4 ? (n_tok - off) : 4;
        const uint16_t* xc = x + (int64_t) off * ldx;
        float* yc = y + (int64_t) off * ldy;
        if (chunk == 1) {
            bf16_gemv_multi_row_u4_kernel<1><<<grid, THREADS, 0, st>>>(xc, ldx, w, yc, ldy, n_in, n_out, 1);
        } else if (chunk == 2) {
            bf16_gemv_multi_row_u4_kernel<2><<<grid, THREADS, 0, st>>>(xc, ldx, w, yc, ldy, n_in, n_out, 2);
        } else {
            bf16_gemv_multi_row_u4_kernel<4><<<grid, THREADS, 0, st>>>(xc, ldx, w, yc, ldy, n_in, n_out, chunk);
        }
    }
    finish(stream, "bf16_gemv_multi_row_u4");
}

bool bf16_gemv_bf16_router_topk_fused(const uint16_t* x_bf16, int64_t ldx, const uint16_t* w_router,
                                      int32_t* ids, float* weights, int64_t n_in, int n_expert, int k,
                                      int n_tok, void* stream, float* optional_logits) {
    const auto plan = plan_gfx11_fused_router_gemv(n_in, n_expert, k, n_tok);
    if (!plan.enabled || x_bf16 == nullptr || w_router == nullptr || ids == nullptr || weights == nullptr ||
        ldx < n_in) {
        return false;
    }
    const auto st = static_cast<cudaStream_t>(stream);
    if (n_expert == 256 && k == 8) {
        bf16_gemv_bf16_router_topk_fused_kernel<256, 8><<<unsigned(n_tok), THREADS, 0, st>>>(
            x_bf16, ldx, w_router, ids, weights, n_in, n_tok, optional_logits);
    } else if (n_expert == 512 && k == 10) {
        bf16_gemv_bf16_router_topk_fused_kernel<512, 10><<<unsigned(n_tok), THREADS, 0, st>>>(
            x_bf16, ldx, w_router, ids, weights, n_in, n_tok, optional_logits);
    } else {
        return false;
    }
    finish(stream, "bf16_gemv_bf16_router_topk_fused");
    return true;
}

void reduce_partial_argmax_slices(const float* slice_vals, const int32_t* slice_ids, int n_tok, int n_slices,
                                  int32_t* out_ids, float* out_vals, void* stream) {
    if (n_tok <= 0 || n_slices <= 0 || slice_vals == nullptr || slice_ids == nullptr || out_ids == nullptr) return;
    reduce_partial_argmax_slices_kernel<<<unsigned(n_tok), 32, 0, static_cast<cudaStream_t>(stream)>>>(
        slice_vals, slice_ids, n_tok, n_slices, out_ids, out_vals);
    finish(stream, "reduce_partial_argmax_slices");
}

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    const int warps = THREADS / 32;
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
    bf16_gemv_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
    finish(stream, "bf16_gemv(warp)");
#else
    if (n_out >= 64) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv(warp)");
        return;
    }
    const unsigned grid = (unsigned) ((n_out + THREADS - 1) / THREADS);
    bf16_gemv_naive_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
    finish(stream, "bf16_gemv");
#endif
}

void bf16_gemv_pair(const uint16_t* x, const uint16_t* w1, float* y1, int64_t n_out1, const uint16_t* w2,
                    float* y2, int64_t n_out2, int64_t n_in, void* stream) {
    if (n_in <= 0 || (n_out1 <= 0 && n_out2 <= 0)) return;
    const int warps = THREADS / 32;
    const long long n_out = n_out1 > n_out2 ? n_out1 : n_out2;
    const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
    bf16_gemv_pair_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(
        x, w1, y1, n_out1, w2, y2, n_out2, n_in);
    finish(stream, "bf16_gemv_pair");
}

void bf16_gemv_split(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                     int threads_per_row, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row == 32) {
        const int warps = THREADS / 32;
        const unsigned grid = (unsigned) ((n_out + warps - 1) / warps);
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv_split(warp)");
        return;
    }
    if (threads_per_row <= 0 || (threads_per_row & (threads_per_row - 1)) != 0) {
        std::fprintf(stderr, "bf16_gemv_split: threads_per_row %d must be a power of two (32 selects the "
                             "warp-per-row path)\n", threads_per_row);
        std::exit(1);
    }
    const unsigned grid = (unsigned) n_out;
#if defined(__HIP_PLATFORM_AMD__)
    const size_t smem = (threads_per_row > 32) ? (size_t) (threads_per_row >> 5) * sizeof(float) : 0u;
#else
    const size_t smem = (size_t) threads_per_row * sizeof(float);
#endif
    bf16_gemv_split_kernel<<<grid, threads_per_row, smem,
                             (cudaStream_t) stream>>>(x, w, y, n_in, n_out, threads_per_row);
    finish(stream, "bf16_gemv_split");
}

}  // namespace strata::kernels
