// src/kernels/cuda/bf16_gemv.cu - the BF16 GEMV.  See the header for why it is not `s_gemv`.
#include "strata/kernels/bf16_gemv.hpp"

#include "strata/kernels/bf16_bits.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "bf16_gemv.cu requires gfx1101 Wave32");
#endif

constexpr int THREADS = 256;

__device__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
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
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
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
#endif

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

#if defined(__HIPCC__)
bool hip_bf16_short_w32_enabled() {
    const char* v = std::getenv("STRATA_HIP_BF16_SHORT_W32");
    return v && v[0] == '1' && v[1] == '\0';
}

/// Opt-in Wave32 1-warp-per-row zero-LDS kernel for short BF16 rows (64 < n_in <= 512, even n_in).
/// Ported from ggml-org/llama.cpp PR #34392 (commit 1f073164): 8 rows/block (256 threads),
/// uint32_t (2x BF16) vectorized loads, exact FP32 accumulation, pure Wave32 __shfl_xor_sync reduction.
template <int NW>
__global__ void __launch_bounds__(THREADS, 4) bf16_gemv_short_w32_kernel(
        const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
        float* __restrict__ y, long long n_in, long long n_out) {
    constexpr int kWarpSize = 32;
    constexpr int rows_per_block = THREADS / kWarpSize;  // 8
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    const long long row = static_cast<long long>(blockIdx.x) * rows_per_block + warp_id;
    if (row >= n_out) return;

    const long long n_in2 = n_in >> 1;
    const uint32_t* x2 = reinterpret_cast<const uint32_t*>(x);
    const uint32_t* r2 = reinterpret_cast<const uint32_t*>(w + row * n_in);

    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; ++k) {
        const long long col2 = static_cast<long long>(k) * kWarpSize + lane;
        if (col2 < n_in2) {
            const uint32_t xv = x2[col2];
            const uint32_t wv = r2[col2];
            acc += __uint_as_float(xv << 16) * __uint_as_float(wv << 16);
            acc += __uint_as_float(xv & 0xFFFF0000u) * __uint_as_float(wv & 0xFFFF0000u);
        }
    }

#pragma unroll
    for (int off = kWarpSize >> 1; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}
#endif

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

#if defined(__HIPCC__)
void launch_bf16_gemv_short_w32(const uint16_t* x, const uint16_t* w, float* y,
                                int64_t n_in, int64_t n_out, void* stream) {
    constexpr int kWarpSize = 32;
    constexpr int rows_per_block = THREADS / kWarpSize;  // 8
    const unsigned grid = static_cast<unsigned>((n_out + rows_per_block - 1) / rows_per_block);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int nw = static_cast<int>((n_in + 63) / 64);  // 2..8 for 64 < n_in <= 512
    switch (nw) {
    case 2: bf16_gemv_short_w32_kernel<2><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 3: bf16_gemv_short_w32_kernel<3><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 4: bf16_gemv_short_w32_kernel<4><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 5: bf16_gemv_short_w32_kernel<5><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 6: bf16_gemv_short_w32_kernel<6><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 7: bf16_gemv_short_w32_kernel<7><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    case 8: bf16_gemv_short_w32_kernel<8><<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out); break;
    default:
        bf16_gemv_warp_kernel<<<grid, THREADS, 0, s>>>(x, w, y, n_in, n_out);
        finish(stream, "bf16_gemv(warp)");
        return;
    }
    finish(stream, "bf16_gemv(short_w32)");
}
#endif

}  // namespace

void bf16_gemv(const uint16_t* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
#if defined(__HIPCC__)
    if (hip_bf16_short_w32_enabled() && n_in > 64 && n_in <= 512 && (n_in & 1) == 0 &&
        ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 3u) == 0u)) {
        launch_bf16_gemv_short_w32(x, w, y, n_in, n_out, stream);
        return;
    }
#endif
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
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__)
        if (hip_bf16_short_w32_enabled() && n_in > 64 && n_in <= 512 && (n_in & 1) == 0 &&
            ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(w) & 3u) == 0u)) {
            launch_bf16_gemv_short_w32(x, w, y, n_in, n_out, stream);
            return;
        }
#endif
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
