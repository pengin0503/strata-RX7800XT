// src/q4lite/q4_spec.cu - see q4_spec.hpp.  Plain float32 / int32 kernels, no tensor cores, no PTX.
#include "q4_spec.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cstdint>

#include "q4_env.hpp"

namespace strata::q4lite::gpu {

namespace {

// ---- RDNA3 gfx1101 Wave32 toggle (default ON, ΔKLD = 0.0, STRATA_Q4_SPEC_WAVE32=0 disables) + Wave64-safe guard
inline bool spec_dev_is_warp32(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp prop{};
    const bool ok = cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.warpSize == 32;
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

inline bool spec_wave32_enabled() {
    if (!env_default_on("STRATA_Q4_SPEC_WAVE32")) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    return spec_dev_is_warp32(dev);
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_Q4_SPEC_DPP_W32 1
#else
#define STRATA_Q4_SPEC_DPP_W32 0
#endif

template <int M>
__device__ __forceinline__ float w32_shfl_xor_f32(float v) {
#if STRATA_Q4_SPEC_DPP_W32
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else return __int_as_float(__builtin_amdgcn_update_dpp(x, x, 0x160 | M, 0xF, 0xF, false));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl_xor(v, M, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, M);
#endif
}

__device__ __forceinline__ int w32_bcast0(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32)
    return __builtin_amdgcn_readfirstlane(v);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl(v, 0, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#endif
}

__device__ __forceinline__ unsigned w32_ballot(int pred) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    const unsigned long long mask64 = __ballot(pred);
    return static_cast<unsigned>((threadIdx.x & 63) < 32 ? (mask64 & 0xFFFFFFFFull) : (mask64 >> 32));
#else
    return static_cast<unsigned>(__ballot_sync(0xFFFFFFFFu, pred));
#endif
}

__device__ __forceinline__ float w32_reduce_max(float v) {
    v = fmaxf(v, w32_shfl_xor_f32<16>(v));
    v = fmaxf(v, w32_shfl_xor_f32<8>(v));
    v = fmaxf(v, w32_shfl_xor_f32<4>(v));
    v = fmaxf(v, w32_shfl_xor_f32<2>(v));
    v = fmaxf(v, w32_shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ float w32_reduce_sum(float v) {
    v += w32_shfl_xor_f32<16>(v);
    v += w32_shfl_xor_f32<8>(v);
    v += w32_shfl_xor_f32<4>(v);
    v += w32_shfl_xor_f32<2>(v);
    v += w32_shfl_xor_f32<1>(v);
    return v;
}

__global__ void __launch_bounds__(32, 1) accept_kernel(const int* __restrict__ am, const int* __restrict__ ids, int N, int* __restrict__ keep) {
    const int lane = threadIdx.x & 31;
    const int mismatch = (lane < N - 1) && (am[lane] != ids[lane + 1]);
    const unsigned mm = w32_ballot(mismatch);
    if (lane == 0) {
        if (mm != 0u) {
            *keep = __ffs(static_cast<int>(mm));
        } else if (N <= 33) {
            *keep = (N > 1) ? N : 1;
        } else {
            int k = 33;
            while (k < N && am[k - 1] == ids[k]) ++k;
            *keep = k;
        }
    }
}
__device__ __forceinline__ float siluf2(float x) { return x / (1.0f + expf(-x)); }

// grid (ceil(ch/256), N): element (t, ch); identical to ple_conv_kernel of q4_glue.cu
__global__ void __launch_bounds__(256, 4) ple_conv_only_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w, const float* __restrict__ hist,
                                     int N, int ch, int K, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= ch) return;
    const int H = (K - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        const float x = src >= 0 ? gvn[static_cast<size_t>(src) * ch + c] : hist[static_cast<size_t>(c) * H + (H + src)];
        acc += w[static_cast<size_t>(c) * K + j] * x;
    }
    const size_t at = static_cast<size_t>(t) * ch + c;
    h[at] += gv[at] + siluf2(acc);
}

// Opt-in Wave32 vectorized PLE conv (STRATA_Q4_SPEC_WAVE32=1): 128-bit float4 loads/stores on gvn/gv/h
__global__ void __launch_bounds__(256, 4) ple_conv_only_w32_kernel(float* __restrict__ h, const float* __restrict__ gv, const float* __restrict__ gvn, const float* __restrict__ w,
                                                                const float* __restrict__ hist, int N, int ch, int K, int dil) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch4 = ch >> 2;
    if (c4 >= ch4) return;
    const int c = c4 << 2;
    const int t = blockIdx.y;
    const int H = (K - 1) * dil;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int j = 0; j < K; ++j) {
        const int src = t - (K - 1 - j) * dil;
        float x0, x1, x2, x3;
        if (src >= 0) {
            const float4 xv = reinterpret_cast<const float4*>(gvn)[static_cast<size_t>(src) * ch4 + c4];
            x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
        } else {
            const int hoff = H + src;
            x0 = hist[static_cast<size_t>(c + 0) * H + hoff];
            x1 = hist[static_cast<size_t>(c + 1) * H + hoff];
            x2 = hist[static_cast<size_t>(c + 2) * H + hoff];
            x3 = hist[static_cast<size_t>(c + 3) * H + hoff];
        }
        acc0 += w[static_cast<size_t>(c + 0) * K + j] * x0;
        acc1 += w[static_cast<size_t>(c + 1) * K + j] * x1;
        acc2 += w[static_cast<size_t>(c + 2) * K + j] * x2;
        acc3 += w[static_cast<size_t>(c + 3) * K + j] * x3;
    }
    const size_t at4 = static_cast<size_t>(t) * ch4 + c4;
    const float4 gvv = reinterpret_cast<const float4*>(gv)[at4];
    float4 hv = reinterpret_cast<const float4*>(h)[at4];
    hv.x += gvv.x + siluf2(acc0);
    hv.y += gvv.y + siluf2(acc1);
    hv.z += gvv.z + siluf2(acc2);
    hv.w += gvv.w + siluf2(acc3);
    reinterpret_cast<float4*>(h)[at4] = hv;
}

__global__ void __launch_bounds__(256, 4) ple_hist_keep_kernel(const float* __restrict__ gvn, const float* __restrict__ hist, float* __restrict__ out, const int* __restrict__ keep, int ch, int H) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ch * H) return;
    const int c = i / H, k = i % H;
    const int p = *keep + k - H;
    out[i] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
}
// In-place per-channel PLE history shift (H <= 16): eliminates scratch traffic and D2D memcpy launch.
__global__ void __launch_bounds__(256, 4) ple_hist_keep_inplace_kernel(const float* __restrict__ gvn, float* __restrict__ hist, const int* __restrict__ keep, int ch, int H) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch) return;
    const int kv = *keep;
    float tmp[16];
#pragma unroll 4
    for (int k = 0; k < H; ++k) {
        const int p = kv + k - H;
        tmp[k] = p >= 0 ? gvn[static_cast<size_t>(p) * ch + c] : hist[static_cast<size_t>(c) * H + (H + p)];
    }
#pragma unroll 4
    for (int k = 0; k < H; ++k) {
        hist[static_cast<size_t>(c) * H + k] = tmp[k];
    }
}
// Wave32 float4-vectorized in-place PLE history shift for common H (compile-time unrolled, zero local-array spills, Delta-KLD = 0.0).
template <int H_CONST>
__global__ void __launch_bounds__(256, 4) ple_hist_keep_inplace_w32_kernel(const float* __restrict__ gvn, float* __restrict__ hist, const int* __restrict__ keep, int ch) {
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch4 = ch >> 2;
    if (c4 >= ch4) return;
    const int c = c4 << 2;
    const int kv = *keep;
    const float4* gvn4 = reinterpret_cast<const float4*>(gvn);
    float4 tmp[H_CONST];
#pragma unroll
    for (int k = 0; k < H_CONST; ++k) {
        const int p = kv + k - H_CONST;
        if (p >= 0) {
            tmp[k] = gvn4[static_cast<size_t>(p) * ch4 + c4];
        } else {
            const int hoff = H_CONST + p;
            tmp[k] = make_float4(
                hist[static_cast<size_t>(c + 0) * H_CONST + hoff],
                hist[static_cast<size_t>(c + 1) * H_CONST + hoff],
                hist[static_cast<size_t>(c + 2) * H_CONST + hoff],
                hist[static_cast<size_t>(c + 3) * H_CONST + hoff]);
        }
    }
#pragma unroll
    for (int k = 0; k < H_CONST; ++k) {
        hist[static_cast<size_t>(c + 0) * H_CONST + k] = tmp[k].x;
        hist[static_cast<size_t>(c + 1) * H_CONST + k] = tmp[k].y;
        hist[static_cast<size_t>(c + 2) * H_CONST + k] = tmp[k].z;
        hist[static_cast<size_t>(c + 3) * H_CONST + k] = tmp[k].w;
    }
}
__global__ void __launch_bounds__(32, 1) refresh_ids_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, int n, int* __restrict__ out) {
    if (n <= 0) return;
    int k = *keep;
    if (k < 1) k = 1;
    if (k > n) k = n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = i < k - 1 ? win[i + 1] : (i == k - 1 ? am[k - 1] : 0);
    }
}
template <typename T>
__global__ void __launch_bounds__(256, 4) select_row_t_kernel(const float* __restrict__ R, const int* __restrict__ keep, int n, int elems, float* __restrict__ out) {
    if (n <= 0 || elems <= 0) return;
    int row = keep ? *keep - 1 : n - 1;
    if (row < 0) row = 0;
    if (row >= n) row = n - 1;
    const T* src = reinterpret_cast<const T*>(R) + static_cast<size_t>(row) * elems;
    T* dst = reinterpret_cast<T*>(out);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elems; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
__global__ void __launch_bounds__(32, 1) scalar_sum_kernel(int* dst, const int* a, const int* b, int add) {
    if (threadIdx.x == 0) *dst = *a + (b ? *b : 0) + add;
}
__global__ void __launch_bounds__(32, 1) pack_report_kernel(const int* keep, const int* am, const int* dr, const float* conf, int* report) {
    const int i = threadIdx.x;
    if (i == 0) report[0] = *keep;
    if (i < 16) report[1 + i] = am[i];
    if (i < 8) report[17 + i] = dr[i];
    if (i < 8) report[25 + i] = __float_as_int(conf[i]);
}
// out = the largest softmax probability of one logits row of n values (the draft head's confidence in its argmax); one block of 1024 threads
__global__ void __launch_bounds__(1024) top1_prob_kernel(const float* __restrict__ lg, int n, float* __restrict__ out) {
    __shared__ __align__(16) float sh[32];
    float mx = __int_as_float(0xff800000);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = lg[i];
        if (isfinite(x)) mx = fmaxf(mx, x);
    }
    mx = w32_reduce_max(mx);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
    STRATA_HIP_LDS_BARRIER();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : __int_as_float(0xff800000);
        v = w32_reduce_max(v);
        if (threadIdx.x == 0) sh[0] = v;
    }
    STRATA_HIP_LDS_BARRIER();
    mx = sh[0];
    STRATA_HIP_LDS_BARRIER();
    float sum = 0.f;
    if (isfinite(mx)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float x = lg[i];
            if (isfinite(x)) sum += __expf(x - mx);
        }
    }
    sum = w32_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = sum;
    STRATA_HIP_LDS_BARRIER();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.f;
        t = w32_reduce_sum(t);
        if (threadIdx.x == 0) *out = (t > 0.0f && isfinite(t)) ? (1.0f / t) : 0.0f;
    }
}

// Opt-in Wave32 vectorized top1_prob (STRATA_Q4_SPEC_WAVE32=1): float4 loads + two-stage Wave32 shuffle reduction (no serial thread-0 sum loop)
__global__ void __launch_bounds__(512, 2) top1_prob_w32_kernel(const float* __restrict__ lg, int n, float* __restrict__ out) {
    __shared__ __align__(16) float sh[16];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n4 = n >> 2;
    const float4* lg4 = reinterpret_cast<const float4*>(lg);

    float mx = __int_as_float(0xff800000);
    for (int i = tid; i < n4; i += 512) {
        const float4 v = lg4[i];
        if (isfinite(v.x)) mx = fmaxf(mx, v.x);
        if (isfinite(v.y)) mx = fmaxf(mx, v.y);
        if (isfinite(v.z)) mx = fmaxf(mx, v.z);
        if (isfinite(v.w)) mx = fmaxf(mx, v.w);
    }
    for (int i = (n4 << 2) + tid; i < n; i += 512) {
        const float x = lg[i];
        if (isfinite(x)) mx = fmaxf(mx, x);
    }
    mx = w32_reduce_max(mx);
    if (lane == 0) sh[warp] = mx;
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        float v = tid < 16 ? sh[tid] : __int_as_float(0xff800000);
        v = w32_reduce_max(v);
        if (tid == 0) sh[0] = v;
    }
    STRATA_HIP_LDS_BARRIER();
    mx = sh[0];
    STRATA_HIP_LDS_BARRIER();

    float sum = 0.0f;
    if (isfinite(mx)) {
        for (int i = tid; i < n4; i += 512) {
            const float4 v = lg4[i];
            if (isfinite(v.x)) sum += __expf(v.x - mx);
            if (isfinite(v.y)) sum += __expf(v.y - mx);
            if (isfinite(v.z)) sum += __expf(v.z - mx);
            if (isfinite(v.w)) sum += __expf(v.w - mx);
        }
        for (int i = (n4 << 2) + tid; i < n; i += 512) {
            const float x = lg[i];
            if (isfinite(x)) sum += __expf(x - mx);
        }
    }
    sum = w32_reduce_sum(sum);
    if (lane == 0) sh[warp] = sum;
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        float t = tid < 16 ? sh[tid] : 0.0f;
        t = w32_reduce_sum(t);
        if (tid == 0) *out = (t > 0.0f && isfinite(t)) ? (1.0f / t) : 0.0f;
    }
}

// the drafter's tail refresh: of the `*keep` kept rows of an N-row window only the last T are fed to the drafter (--mtp-tail).  grid (ceil(HD / 256), T).
// s = max(0, keep - T); row i of the tail is window row s + i (clamped for the padding rows past keep); ids as build_refresh_ids; aux[0] = p0 + s, aux[1] = keep - s
template <typename T>
__global__ void __launch_bounds__(256, 4) tail_prep_t_kernel(const int* __restrict__ win, const int* __restrict__ am, const int* __restrict__ keep, const float* __restrict__ R, int N, int T, int elems,
                                   const int* __restrict__ p0, int* __restrict__ ids_out, float* __restrict__ R_out, int* __restrict__ aux) {
    if (N <= 0 || T <= 0 || elems <= 0) return;
    int k = *keep;
    if (k < 1) k = 1;
    if (k > N) k = N;
    const int s = k > T ? k - T : 0;
    const int i = blockIdx.y;
    const int r = s + i < N - 1 ? s + i : N - 1;
    const T* src = reinterpret_cast<const T*>(R) + static_cast<size_t>(r) * elems;
    T* dst = reinterpret_cast<T*>(R_out) + static_cast<size_t>(i) * elems;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < elems; c += gridDim.x * blockDim.x) dst[c] = src[c];
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int rr = s + i;
        ids_out[i] = rr < k - 1 ? win[rr + 1] : (rr == k - 1 ? am[k - 1] : 0);
        if (i == 0) { aux[0] = *p0 + s; aux[1] = k - s; }
    }
}
}  // namespace

void tail_prep(const int* win, const int* am, const int* keep, const float* R, int N, int T, int HD, const int* p0, int* ids_out, float* R_out, int* aux, cudaStream_t s) {
    if (N <= 0 || T <= 0 || HD <= 0) return;
    if (spec_wave32_enabled() && (HD & 3) == 0 && is_aligned16(R) && is_aligned16(R_out)) {
        const int hd4 = HD >> 2;
        tail_prep_t_kernel<float4><<<dim3((hd4 + 255) / 256, T), 256, 0, s>>>(win, am, keep, R, N, T, hd4, p0, ids_out, R_out, aux);
        return;
    }
    tail_prep_t_kernel<float><<<dim3((HD + 255) / 256, T), 256, 0, s>>>(win, am, keep, R, N, T, HD, p0, ids_out, R_out, aux);
}

void spec_accept(const int* am, const int* ids, int N, int* keep, cudaStream_t s) { accept_kernel<<<1, 32, 0, s>>>(am, ids, N, keep); }
void ple_conv_only(float* h, const float* gv, const float* gvn, const float* w, const float* hist, int N, int ch, int K, int dil, cudaStream_t s) {
    if (spec_wave32_enabled() && (ch & 3) == 0 && is_aligned16(h) && is_aligned16(gv) && is_aligned16(gvn)) {
        ple_conv_only_w32_kernel<<<dim3(((ch >> 2) + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
        return;
    }
    ple_conv_only_kernel<<<dim3((ch + 255) / 256, N), 256, 0, s>>>(h, gv, gvn, w, hist, N, ch, K, dil);
}
void ple_hist_commit(const float* gvn, float* hist, float* scratch, const int* keep, int ch, int K, int dil, cudaStream_t s) {
    const int H = (K - 1) * dil;
    if (ch <= 0 || H <= 0) return;
    const bool legacy_copy = env_is_one("STRATA_Q4_PLE_HIST_LEGACY_COPY");
    if (!legacy_copy && H > 0 && H <= 16) {
        if (spec_wave32_enabled() && (ch & 3) == 0 && is_aligned16(gvn)) {
            const int g = ((ch >> 2) + 255) / 256;
            switch (H) {
                case 1: ple_hist_keep_inplace_w32_kernel<1><<<g, 256, 0, s>>>(gvn, hist, keep, ch); return;
                case 2: ple_hist_keep_inplace_w32_kernel<2><<<g, 256, 0, s>>>(gvn, hist, keep, ch); return;
                case 3: ple_hist_keep_inplace_w32_kernel<3><<<g, 256, 0, s>>>(gvn, hist, keep, ch); return;
                case 4: ple_hist_keep_inplace_w32_kernel<4><<<g, 256, 0, s>>>(gvn, hist, keep, ch); return;
                case 6: ple_hist_keep_inplace_w32_kernel<6><<<g, 256, 0, s>>>(gvn, hist, keep, ch); return;
                default: break;
            }
        }
        ple_hist_keep_inplace_kernel<<<(ch + 255) / 256, 256, 0, s>>>(gvn, hist, keep, ch, H);
        return;
    }
    ple_hist_keep_kernel<<<(ch * H + 255) / 256, 256, 0, s>>>(gvn, hist, scratch, keep, ch, H);
    cudaMemcpyAsync(hist, scratch, static_cast<size_t>(ch) * H * sizeof(float), cudaMemcpyDeviceToDevice, s);
}
void build_refresh_ids(const int* win, const int* am, const int* keep, int n, int* out, cudaStream_t s) { refresh_ids_kernel<<<1, 32, 0, s>>>(win, am, keep, n, out); }
void select_row(const float* R, const int* keep, int n, int HD, float* out, cudaStream_t s) {
    if (spec_wave32_enabled() && (HD & 3) == 0 && is_aligned16(R) && is_aligned16(out)) {
        const int hd4 = HD >> 2;
        select_row_t_kernel<float4><<<(hd4 + 255) / 256, 256, 0, s>>>(R, keep, n, hd4, out);
        return;
    }
    select_row_t_kernel<float><<<(HD + 255) / 256, 256, 0, s>>>(R, keep, n, HD, out);
}
void scalar_sum(int* dst, const int* a, const int* b, int add, cudaStream_t s) { scalar_sum_kernel<<<1, 32, 0, s>>>(dst, a, b, add); }
void pack_report(const int* keep, const int* am, const int* dr, const float* conf, int* report, cudaStream_t s) { pack_report_kernel<<<1, 32, 0, s>>>(keep, am, dr, conf, report); }
__global__ void __launch_bounds__(1024) logits_filter_rows_kernel(const float* __restrict__ lg, int V, float margin, FilteredLogitsRow* __restrict__ out) {
    __shared__ __align__(16) float sh_max[32];
    __shared__ int sh_cnt;
    __shared__ int sh_nan;

    const float* row_lg = lg + static_cast<size_t>(blockIdx.x) * V;
    FilteredLogitsRow* out_row = out + blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;

    if (tid == 0) { sh_cnt = 0; sh_nan = 0; }
    STRATA_HIP_LDS_BARRIER();

    float mx = -3.402823466e38f;
    int has_nan = 0;
    for (int base_i = 0; base_i < V; base_i += blockDim.x) {
        const int i = base_i + tid;
        if (i < V) {
            const float x = row_lg[i];
            has_nan |= !isfinite(x);
            mx = fmaxf(mx, x);
        }
    }
    if (w32_ballot(has_nan) != 0u && lane == 0) atomicOr(&sh_nan, 1);
    mx = w32_reduce_max(mx);
    if (lane == 0) sh_max[warp] = mx;
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        float v = tid < nwarps ? sh_max[tid] : -3.402823466e38f;
        v = w32_reduce_max(v);
        if (tid == 0) sh_max[0] = v;
    }
    STRATA_HIP_LDS_BARRIER();

    if (sh_nan != 0) {
        if (tid == 0) { out_row->count = kLogitsFilterCap + 1; out_row->max_val = 0.0f; }
        return;
    }

    const float row_max = sh_max[0];
    const float thresh = row_max - (margin > 0.0f ? margin : 0.0f);
    const unsigned lower_mask = (1u << lane) - 1u;
    for (int base_i = 0; base_i < V; base_i += blockDim.x) {
        const int i = base_i + tid;
        const float x = (i < V) ? row_lg[i] : 0.0f;
        const int pass = (i < V && x >= thresh) ? 1 : 0;
        const unsigned mask = w32_ballot(pass);
        if (mask != 0u) {
            const int wcnt = __popc(mask);
            int base = 0;
            if (lane == 0) base = atomicAdd(&sh_cnt, wcnt);
            base = w32_bcast0(base);
            if (pass) {
                const int pos = base + __popc(mask & lower_mask);
                if (pos < kLogitsFilterCap) {
                    out_row->ids[pos] = i;
                    out_row->vals[pos] = x;
                }
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (tid == 0) {
        out_row->count = sh_cnt;
        out_row->max_val = row_max;
    }
}

// Opt-in Wave32 vectorized logits filter (STRATA_Q4_SPEC_WAVE32=1): 128-bit float4 loads, deferred warp NaN ballot (zero inner-loop LDS atomics), 512 threads (16 Wave32 warps)
__global__ void __launch_bounds__(512, 2) logits_filter_rows_w32_kernel(const float* __restrict__ lg, int V, float margin, FilteredLogitsRow* __restrict__ out) {
    __shared__ __align__(16) float sh_max[16];
    __shared__ int sh_cnt;
    __shared__ int sh_nan;

    const int V4 = V >> 2;
    const float4* row_lg4 = reinterpret_cast<const float4*>(lg + static_cast<size_t>(blockIdx.x) * V);
    FilteredLogitsRow* out_row = out + blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid == 0) { sh_cnt = 0; sh_nan = 0; }
    STRATA_HIP_LDS_BARRIER();

    float mx = -3.402823466e38f;
    int has_nan = 0;
    for (int i4 = tid; i4 < V4; i4 += 512) {
        const float4 v = row_lg4[i4];
        has_nan |= (!isfinite(v.x)) | (!isfinite(v.y)) | (!isfinite(v.z)) | (!isfinite(v.w));
        mx = fmaxf(mx, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    if (w32_ballot(has_nan) != 0u && lane == 0) atomicOr(&sh_nan, 1);
    mx = w32_reduce_max(mx);
    if (lane == 0) sh_max[warp] = mx;
    STRATA_HIP_LDS_BARRIER();
    if (tid < 32) {
        float v = tid < 16 ? sh_max[tid] : -3.402823466e38f;
        v = w32_reduce_max(v);
        if (tid == 0) sh_max[0] = v;
    }
    STRATA_HIP_LDS_BARRIER();

    if (sh_nan != 0) {
        if (tid == 0) { out_row->count = kLogitsFilterCap + 1; out_row->max_val = 0.0f; }
        return;
    }

    const float row_max = sh_max[0];
    const float thresh = row_max - (margin > 0.0f ? margin : 0.0f);
    const unsigned lower_mask = (1u << lane) - 1u;
    for (int base4 = 0; base4 < V4; base4 += 512) {
        const int i4 = base4 + tid;
        const bool inb = i4 < V4;
        const float4 v = inb ? row_lg4[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int p0 = (inb && v.x >= thresh) ? 1 : 0;
        const int p1 = (inb && v.y >= thresh) ? 1 : 0;
        const int p2 = (inb && v.z >= thresh) ? 1 : 0;
        const int p3 = (inb && v.w >= thresh) ? 1 : 0;
        if (w32_ballot(p0 | p1 | p2 | p3) != 0u) {
            const float vals[4] = {v.x, v.y, v.z, v.w};
            const int passes[4] = {p0, p1, p2, p3};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int pass = passes[k];
                const unsigned mask = w32_ballot(pass);
                if (mask != 0u) {
                    const int wcnt = __popc(mask);
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&sh_cnt, wcnt);
                    base = w32_bcast0(base);
                    if (pass) {
                        const int pos = base + __popc(mask & lower_mask);
                        if (pos < kLogitsFilterCap) {
                            out_row->ids[pos] = (i4 << 2) + k;
                            out_row->vals[pos] = vals[k];
                        }
                    }
                }
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (tid == 0) {
        out_row->count = sh_cnt;
        out_row->max_val = row_max;
    }
}

void top1_prob(const float* lg, int n, float* out, cudaStream_t s) {
    if (spec_wave32_enabled() && is_aligned16(lg)) {
        top1_prob_w32_kernel<<<1, 512, 0, s>>>(lg, n, out);
        return;
    }
    top1_prob_kernel<<<1, 1024, 0, s>>>(lg, n, out);
}
void logits_filter_rows(const float* lg, int N, int V, float margin, FilteredLogitsRow* out, cudaStream_t s) {
    if (N <= 0 || V <= 0) return;
    if (spec_wave32_enabled() && (V & 3) == 0 && is_aligned16(lg)) {
        logits_filter_rows_w32_kernel<<<N, 512, 0, s>>>(lg, V, margin, out);
        return;
    }
    logits_filter_rows_kernel<<<N, 1024, 0, s>>>(lg, V, margin, out);
}

// Wave 8: coalesced scalar init kernels (values passed directly in kernarg packet, zero tiny H2D DMA overhead)
__global__ void __launch_bounds__(1) spec_prime_init_kernel(float* __restrict__ d_conf, int* __restrict__ d_pn, int* __restrict__ d_dr,
                                       float conf0, int pn, int d1) {
    if (threadIdx.x == 0) {
        *d_conf = conf0;
        *d_pn = pn;
        *d_dr = d1;
    }
}

__global__ void __launch_bounds__(1) spec_commit_init_kernel(int* __restrict__ d_keep, int* __restrict__ d_next_tok_slot,
                                        int keep, int next_tok) {
    if (threadIdx.x == 0) {
        *d_keep = keep;
        *d_next_tok_slot = next_tok;
    }
}

__global__ void __launch_bounds__(1) write_scalar_i32_kernel(int* __restrict__ dst, int val) {
    if (threadIdx.x == 0) {
        *dst = val;
    }
}

struct GatherRowIdx32 {
    int idx[32];
};

template <typename T>
__global__ void __launch_bounds__(256, 4) gather_rows_f32_t_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    GatherRowIdx32 rows, int n_rows, int elems) {
    const int r = blockIdx.y;
    if (r >= n_rows) return;
    const T* sr = reinterpret_cast<const T*>(src) + static_cast<size_t>(rows.idx[r]) * elems;
    T* dr = reinterpret_cast<T*>(dst) + static_cast<size_t>(r) * elems;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < elems; i += gridDim.x * blockDim.x) {
        dr[i] = sr[i];
    }
}

void spec_prime_init(float* d_conf, int* d_pn, int* d_dr, float conf0, int pn, int d1, cudaStream_t s) {
    spec_prime_init_kernel<<<1, 1, 0, s>>>(d_conf, d_pn, d_dr, conf0, pn, d1);
}

void spec_commit_init(int* d_keep, int* d_next_tok_slot, int keep, int next_tok, cudaStream_t s) {
    spec_commit_init_kernel<<<1, 1, 0, s>>>(d_keep, d_next_tok_slot, keep, next_tok);
}

void write_scalar_i32(int* dst, int val, cudaStream_t s) {
    write_scalar_i32_kernel<<<1, 1, 0, s>>>(dst, val);
}

void gather_rows_f32(const float* src, float* dst, const int* h_row_idx, int n_rows, int D, cudaStream_t s) {
    if (n_rows <= 0 || D <= 0) return;
    const bool vec4 = ((D & 3) == 0) && is_aligned16(src) && is_aligned16(dst);
    const int D4 = D >> 2;
    for (int base = 0; base < n_rows; base += 32) {
        const int chunk = (n_rows - base < 32) ? (n_rows - base) : 32;
        GatherRowIdx32 rows{};
        for (int j = 0; j < chunk; ++j) rows.idx[j] = h_row_idx[base + j];
        float* dst_chunk = dst + static_cast<size_t>(base) * D;
        if (vec4) {
            gather_rows_f32_t_kernel<float4><<<dim3((D4 + 255) / 256, chunk), 256, 0, s>>>(src, dst_chunk, rows, chunk, D4);
        } else {
            gather_rows_f32_t_kernel<float><<<dim3((D + 255) / 256, chunk), 256, 0, s>>>(src, dst_chunk, rows, chunk, D);
        }
    }
}

// Round-6 Lane 4: Single-wave (32-lane) bitmask tree greedy acceptance kernel (sm_86 & gfx1101 parity).
// Evaluates up to 64 nodes (2 nodes per lane) in parallel per tree depth step via w32_ballot.
__global__ void __launch_bounds__(32, 1) spec_tree_accept_kernel(
    const int* __restrict__ target_argmax,
    const int* __restrict__ token_ids,
    const std::uint64_t* __restrict__ children_mask,
    int N, int* __restrict__ keep, int* __restrict__ accepted_nodes,
    std::uint64_t* __restrict__ accepted_mask, int* __restrict__ next_tok) {
    const int lane = threadIdx.x & 31;
    const int n_clamped = (N > 64) ? 64 : N;
    if (n_clamped <= 0) {
        if (lane == 0) {
            if (keep) *keep = 0;
            if (accepted_mask) *accepted_mask = 0ULL;
            if (next_tok) *next_tok = 0;
        }
        return;
    }

    const int tok_lo = (lane < n_clamped) ? token_ids[lane] : -1;
    const int tok_hi = (lane + 32 < n_clamped) ? token_ids[lane + 32] : -1;

    int curr = 0;
    int k = 1;
    std::uint64_t acc_mask = 1ULL;
    if (lane == 0 && accepted_nodes) accepted_nodes[0] = 0;

    for (int step = 0; step < n_clamped - 1; ++step) {
        const std::uint64_t cmask = children_mask[curr] & ~acc_mask;
        if (cmask == 0ULL) break;
        const int target = target_argmax[curr];
        const unsigned lo_match = w32_ballot((lane < n_clamped) && ((cmask >> lane) & 1ULL) && (tok_lo == target));
        const unsigned hi_match = w32_ballot((lane + 32 < n_clamped) && ((cmask >> (lane + 32)) & 1ULL) && (tok_hi == target));

        int matched = -1;
        if (lo_match != 0u) {
            matched = __ffs(static_cast<int>(lo_match)) - 1;
        } else if (hi_match != 0u) {
            matched = 32 + (__ffs(static_cast<int>(hi_match)) - 1);
        }
        if (matched <= 0 || matched >= n_clamped) break;

        curr = matched;
        acc_mask |= (1ULL << static_cast<unsigned>(curr));
        if (lane == 0 && accepted_nodes) accepted_nodes[k] = curr;
        ++k;
    }

    if (lane == 0) {
        if (keep) *keep = k;
        if (accepted_mask) *accepted_mask = acc_mask;
        if (next_tok) *next_tok = target_argmax[curr];
    }
}

bool swift_tree_spec_enabled() noexcept {
    return env_is_one("STRATA_SWIFT_TREE_SPEC");
}

int swift_tree_max_nodes(int fallback) noexcept {
    const int fb = (fallback < 1) ? 1 : (fallback > 64 ? 64 : fallback);
    const int parsed = env_int("STRATA_SWIFT_TREE_MAX_NODES", -1);
    if (parsed <= 0) return fb;
    return (parsed > 64) ? 64 : parsed;
}

void spec_tree_accept(const int* target_argmax, const int* token_ids, const std::uint64_t* children_mask,
                      int N, int* keep, int* accepted_nodes, std::uint64_t* accepted_mask, int* next_tok,
                      cudaStream_t s) {
    if (N <= 0 || !target_argmax || !token_ids || !children_mask) return;
    int eff_n = (N > 64) ? 64 : N;
    if (swift_tree_spec_enabled()) {
        const int cap = swift_tree_max_nodes(eff_n);
        if (eff_n > cap) eff_n = cap;
    }
    spec_tree_accept_kernel<<<1, 32, 0, s>>>(
        target_argmax, token_ids, children_mask, eff_n, keep, accepted_nodes, accepted_mask, next_tok);
}

}  // namespace strata::q4lite::gpu
