// src/kernels/cuda/s_gemv.cu - P2.S2: S-family GEMV kernels (fp16, Q8_K, Q8_0 activations).
#include "strata/kernels/s_gemv.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

// Non-linear IQ4NL codebook (copied once per block into LDS to avoid divergent constant-cache serialization).
__constant__ signed char kIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                       1,    13,   25,  38,  53,  69,  89,  113};

__device__ __forceinline__ float decode_tbl(int code, int bias, int codebook, const signed char* tbl) {
    return (codebook == (int) Codebook::Iq4Nl) ? (float) tbl[code & 0x0F] : (float) (code + bias);
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "s_gemv requires RDNA3 Wave32 (gfx1101)");
#endif

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_SGEMV_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_SGEMV_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

__device__ __forceinline__ void s_gemv_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

__device__ __forceinline__ float s_gemv_wsum32_down(float v) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
#define STRATA_SGEMV_DPP(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, true))
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += STRATA_SGEMV_DPP(v, 0x168);
    v += STRATA_SGEMV_DPP(v, 0x164);
    v += STRATA_SGEMV_DPP(v, 0x162);
    v += STRATA_SGEMV_DPP(v, 0x161);
#undef STRATA_SGEMV_DPP
#else
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, step, 32);
#endif
    return v;
}

__device__ __forceinline__ float s_gemv_wsum_sub32(float v, int n) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
#define STRATA_SGEMV_DPP_SUB(val, c) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), c, 0xf, 0xf, true))
    if (n >= 16) v += STRATA_SGEMV_DPP_SUB(v, 0x168);
    if (n >= 8)  v += STRATA_SGEMV_DPP_SUB(v, 0x164);
    if (n >= 4)  v += STRATA_SGEMV_DPP_SUB(v, 0x162);
    if (n >= 2)  v += STRATA_SGEMV_DPP_SUB(v, 0x161);
#undef STRATA_SGEMV_DPP_SUB
#else
    const unsigned mask = (n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    for (int step = n >> 1; step > 0; step >>= 1) v += __shfl_down_sync(mask, v, step, 32);
#endif
    return v;
}

constexpr int Q8K_BLOCK_BYTES = 292;
constexpr int Q8K_BLOCK_ELEMS = 256;
constexpr int Q8_0_BLOCK_BYTES = 34;
constexpr int Q8_0_BLOCK_ELEMS = 32;

__device__ __forceinline__ float q8k_at(const uint8_t* __restrict__ x, long long i) {
    const uint8_t* blk = x + (i >> 8) * Q8K_BLOCK_BYTES;
    return __ldg((const float*) blk) * (float) ((const int8_t*) (blk + 4))[i & 255];
}

__device__ __forceinline__ float q8_0_at(const uint8_t* __restrict__ x, long long i) {
    const uint8_t* blk = x + (i >> 5) * Q8_0_BLOCK_BYTES;
    return __half2float(__ushort_as_half(*(const uint16_t*) blk)) * (float) ((const int8_t*) (blk + 2))[i & 31];
}

// Reference one-thread-per-row GEMV shared by fp16 (Q8K=false) and Q8_K (Q8K=true) activations.
template <int CODE_BITS, bool Q8K, typename ActT>
__global__ void STRATA_SGEMV_LB(128, 4) s_gemv_naive_kernel(
    const ActT* __restrict__ x, const uint8_t* __restrict__ codes,
    const float* __restrict__ scales, const float* __restrict__ offset,
    float* __restrict__ y, long long n_in, long long n_out, int bias,
    int codebook, int group_elems, int has_offset) {
    __shared__ __align__(16) signed char s_iq4nl[16];
    if (codebook == (int) Codebook::Iq4Nl) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kIq4Nl[threadIdx.x];
        s_gemv_lds_barrier();
    }
    const long long o = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;

    constexpr int PER_BYTE_SHIFT = (CODE_BITS == 2 ? 2 : CODE_BITS == 4 ? 1 : 0);
    constexpr int PER_BYTE_MASK = (1 << PER_BYTE_SHIFT) - 1;
    constexpr unsigned MASK = (1u << CODE_BITS) - 1u;
    const long long n_groups = n_in / group_elems;
    const uint8_t* c = codes + o * (n_in >> PER_BYTE_SHIFT);
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc = 0.0f;
    for (long long g = 0; g < n_groups; ++g) {
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const long long base = g * (long long) group_elems;
        for (int j = 0; j < group_elems; ++j) {
            const long long i = base + j;
            const int code = (int) ((c[i >> PER_BYTE_SHIFT] >> (((int) i & PER_BYTE_MASK) * CODE_BITS)) & MASK);
            const float w = decode_tbl(code, bias, codebook, s_iq4nl) * d + b;
            const float xv = [&]() {
                if constexpr (Q8K) return q8k_at(x, i);
                else return __half2float(__ushort_as_half(x[i]));
            }();
            acc += w * xv;
        }
    }
    y[o] = acc;
}

// One warp per output row, 16 consecutive elements per lane-iteration (Q8_K or Q8_0 activations).
template <int CODE_BITS, bool Q8K>
__global__ void STRATA_SGEMV_LB(256, 2) s_gemv_q8_split_kernel(
    const uint8_t* __restrict__ x, const uint8_t* __restrict__ codes,
    const float* __restrict__ scales, const float* __restrict__ offset,
    float* __restrict__ y, long long n_in, long long n_out, int bias,
    int codebook, int group_shift, int has_offset) {
    constexpr int PER_BYTE_SHIFT = (CODE_BITS == 2 ? 2 : CODE_BITS == 4 ? 1 : 0);
    constexpr int PER_BYTE_MASK = (1 << PER_BYTE_SHIFT) - 1;
    constexpr int QE = 16;
    constexpr int QW = 4 * CODE_BITS / 8;  // 1 for S2, 2 for S4, 4 for S8
    constexpr unsigned MASK = (1u << CODE_BITS) - 1u;

    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long o = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;

    __shared__ __align__(16) signed char s_iq4nl[16];
    if (codebook == (int) Codebook::Iq4Nl) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kIq4Nl[threadIdx.x];
        s_gemv_lds_barrier();
    }
    if (o >= n_out) return;

    const long long n_groups = n_in >> group_shift;
    const uint8_t* c = codes + o * (n_in >> PER_BYTE_SHIFT);
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc[QE] = {};
    long long i = (long long) lane * QE;
    for (; i + QE <= n_in; i += 32 * QE) {
        const long long g = i >> group_shift;
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const uint8_t* cp = c + (i >> PER_BYTE_SHIFT);
        unsigned words[4];
        if constexpr (QW == 1) {
            words[0] = cp[0]; words[1] = cp[1]; words[2] = cp[2]; words[3] = cp[3];
        } else if constexpr (QW == 2) {
            words[0] = *(const uint16_t*) cp;       words[1] = *(const uint16_t*) (cp + 2);
            words[2] = *(const uint16_t*) (cp + 4); words[3] = *(const uint16_t*) (cp + 6);
        } else {
            words[0] = *(const uint32_t*) cp;       words[1] = *(const uint32_t*) (cp + 4);
            words[2] = *(const uint32_t*) (cp + 8); words[3] = *(const uint32_t*) (cp + 12);
        }
        constexpr int BLK_SHIFT = Q8K ? 8 : 5;
        constexpr int BLK_MASK = (1 << BLK_SHIFT) - 1;
        const uint8_t* xb = x + (i >> BLK_SHIFT) * (Q8K ? Q8K_BLOCK_BYTES : Q8_0_BLOCK_BYTES);
        const float xd = Q8K ? __ldg((const float*) xb)
                             : __half2float(__ushort_as_half(*(const uint16_t*) xb));
        const int8_t* xq = (const int8_t*) (xb + (Q8K ? 4 : 2)) + (int) (i & BLK_MASK);

#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const unsigned v = words[wi];
            const int base_k = wi * 4;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w = decode_tbl((int) ((v >> (k * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b;
                acc[base_k + k] += w * (xd * (float) xq[base_k + k]);
            }
        }
    }
    for (; i < n_in; i += 32 * QE) {
        for (int k = 0; k < QE && i + k < n_in; ++k) {
            const long long e = i + k;
            const long long g = e >> group_shift;
            const int code = (int) ((c[e >> PER_BYTE_SHIFT] >> (((int) e & PER_BYTE_MASK) * CODE_BITS)) & MASK);
            acc[0] += (decode_tbl(code, bias, codebook, s_iq4nl) * s[g] + (off ? off[g] : 0.0f)) *
                      (Q8K ? q8k_at(x, e) : q8_0_at(x, e));
        }
    }
    const float sum = (((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))) +
                      (((acc[8] + acc[9]) + (acc[10] + acc[11])) + ((acc[12] + acc[13]) + (acc[14] + acc[15])));
    const float total = s_gemv_wsum32_down(sum);
    if (lane == 0) y[o] = total;
}

// One block per output row, `threads_per_row` threads splitting the reduction axis (fp16 activations).
template <int CODE_BITS>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(1024, 1) s_gemv_split_kernel(
#else
__global__ void s_gemv_split_kernel(
#endif
    const uint16_t* __restrict__ x, const uint8_t* __restrict__ codes,
    const float* __restrict__ scales, const float* __restrict__ offset,
    float* __restrict__ y, long long n_in, long long n_out, int bias,
    int codebook, int group_shift, int has_offset, int threads_per_row) {
    extern __shared__ __align__(16) float partial[];
    __shared__ __align__(16) signed char s_iq4nl[16];
    if (codebook == (int) Codebook::Iq4Nl) {
        if (threadIdx.x < 16) s_iq4nl[threadIdx.x] = kIq4Nl[threadIdx.x];
#if defined(__HIP_PLATFORM_AMD__)
        if (threads_per_row > 32) s_gemv_lds_barrier();
        else __builtin_amdgcn_wave_barrier();
#else
        __syncthreads();
#endif
    }
    const long long o = blockIdx.x;
    if (o >= n_out) return;
    const int tid = threadIdx.x;

    constexpr int QE = 4;
    constexpr int QB = QE * CODE_BITS / 8;  // 1 for S2, 2 for S4, 4 for S8
    constexpr int PER_BYTE_SHIFT = (CODE_BITS == 2 ? 2 : CODE_BITS == 4 ? 1 : 0);
    constexpr int PER_BYTE_MASK = (1 << PER_BYTE_SHIFT) - 1;
    constexpr unsigned MASK = (1u << CODE_BITS) - 1u;

    const long long n_groups = n_in >> group_shift;
    const uint8_t* c = codes + o * (n_in >> PER_BYTE_SHIFT);
    const float* s = scales + o * n_groups;
    const float* off = has_offset ? offset + o * n_groups : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    long long i = (long long) tid * QE;
    for (; i + QE <= n_in; i += (long long) threads_per_row * QE) {
        const long long g = i >> group_shift;
        const float d = s[g];
        const float b = off ? off[g] : 0.0f;
        const uint8_t* cp = c + (i >> PER_BYTE_SHIFT);
        unsigned v;
        if constexpr (QB == 1) v = cp[0];
        else if constexpr (QB == 2) v = *(const uint16_t*) cp;
        else v = *(const uint32_t*) cp;
        const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(x + i));
        const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(x + i + 2));
        acc0 += (decode_tbl((int) (v & MASK), bias, codebook, s_iq4nl) * d + b) * f01.x;
        acc1 += (decode_tbl((int) ((v >> CODE_BITS) & MASK), bias, codebook, s_iq4nl) * d + b) * f01.y;
        acc2 += (decode_tbl((int) ((v >> (2 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b) * f23.x;
        acc3 += (decode_tbl((int) ((v >> (3 * CODE_BITS)) & MASK), bias, codebook, s_iq4nl) * d + b) * f23.y;
    }
    for (; i < n_in; i += (long long) threads_per_row * QE) {
        for (int k = 0; k < QE && i + k < n_in; ++k) {
            const long long e = i + k;
            const long long g = e >> group_shift;
            const int code = (int) ((c[e >> PER_BYTE_SHIFT] >> (((int) e & PER_BYTE_MASK) * CODE_BITS)) & MASK);
            acc0 += (decode_tbl(code, bias, codebook, s_iq4nl) * s[g] + (off ? off[g] : 0.0f)) *
                    __half2float(__ushort_as_half(x[e]));
        }
    }
#if defined(__HIP_PLATFORM_AMD__)
    float acc = (acc0 + acc1) + (acc2 + acc3);
    if (threads_per_row == 1) { y[o] = acc; return; }
    if (threads_per_row < 32) {
        const float v = s_gemv_wsum_sub32(acc, threads_per_row);
        if (tid == 0) y[o] = v;
        return;
    }
    acc = s_gemv_wsum32_down(acc);
    if (threads_per_row == 32) { if (tid == 0) y[o] = acc; return; }
    if ((tid & 31) == 0) partial[tid >> 5] = acc;
    s_gemv_lds_barrier();
    if (tid < 32) {
        const int n_waves = threads_per_row >> 5;
        float v = (tid < n_waves) ? partial[tid] : 0.0f;
        v = (n_waves < 32) ? s_gemv_wsum_sub32(v, n_waves) : s_gemv_wsum32_down(v);
        if (tid == 0) y[o] = v;
    }
#else
    partial[tid] = (acc0 + acc1) + (acc2 + acc3);
    __syncthreads();
    if (threads_per_row >= 32) {
        for (int step = threads_per_row / 2; step >= 32; step >>= 1) {
            if (tid < step) partial[tid] += partial[tid + step];
            __syncthreads();
        }
        if (tid < 32) {
            const float v = s_gemv_wsum32_down(partial[tid]);
            if (tid == 0) y[o] = v;
        }
    } else {
        for (int step = threads_per_row / 2; step > 0; step >>= 1) {
            if (tid < step) partial[tid] += partial[tid + step];
            __syncthreads();
        }
        if (tid == 0) y[o] = partial[0];
    }
#endif
}

int checked_group_shift(const char* who, int group_elems, int min_mult) {
    if (group_elems <= 0 || (group_elems & (group_elems - 1)) != 0) {
        std::fprintf(stderr, "%s: group_elems must be a power of two, got %d\n", who, group_elems);
        std::exit(1);
    }
    if (group_elems % min_mult != 0) {
        std::fprintf(stderr, "%s: group_elems %d is not a multiple of %d\n", who, group_elems, min_mult);
        std::exit(1);
    }
    int shift = 0;
    while ((1 << shift) < group_elems) ++shift;
    return shift;
}

void finish(const char* who, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", who, cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream != nullptr) return;
    const cudaError_t s = cudaDeviceSynchronize();
    if (s != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", who, cudaGetErrorString(s));
        std::exit(1);
    }
}

void s_gemv_split_impl(const uint16_t* x, const uint8_t* codes, const float* scales,
                       const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& form,
                       int threads_per_row, cudaStream_t stream, bool sync) {
    if (n_in <= 0 || n_out <= 0) return;
    if (threads_per_row < 1 || (threads_per_row & (threads_per_row - 1)) != 0 || threads_per_row > 1024) {
        std::fprintf(stderr, "s_gemv_split: threads_per_row must be a power of two in 1..1024, got %d\n", threads_per_row);
        std::exit(1);
    }
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "s_gemv_split: form.has_offset is true but offset is null\n");
        std::exit(1);
    }
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "s_gemv_split: n_in %lld is not a multiple of group_elems %d\n", (long long) n_in, form.group_elems);
        std::exit(1);
    }
    const int cb = (int) form.codebook;
    const int group_shift = checked_group_shift("s_gemv_split", form.group_elems, 4);
#if defined(__HIP_PLATFORM_AMD__)
    const size_t smem = (threads_per_row > 32) ? (size_t) (threads_per_row >> 5) * sizeof(float) : 0u;
#else
    const size_t smem = (size_t) threads_per_row * sizeof(float);
#endif
    const unsigned grid = (unsigned) n_out;
    const int ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 2:
            s_gemv_split_kernel<2><<<grid, threads_per_row, smem, stream>>>(
                x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho, threads_per_row);
            break;
        case 4:
            s_gemv_split_kernel<4><<<grid, threads_per_row, smem, stream>>>(
                x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho, threads_per_row);
            break;
        case 8:
            s_gemv_split_kernel<8><<<grid, threads_per_row, smem, stream>>>(
                x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho, threads_per_row);
            break;
        default:
            std::fprintf(stderr, "s_gemv_split: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    if (sync) {
        finish("s_gemv_split", nullptr);
    } else {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            std::fprintf(stderr, "s_gemv_split launch: %s\n", cudaGetErrorString(le));
            std::exit(1);
        }
    }
}

template <bool Q8K>
void s_gemv_q8_split_impl(const char* who, const uint8_t* x_q8, const uint8_t* codes, const float* scales,
                          const float* offset, float* y, int64_t n_in, int64_t n_out, const SForm& form,
                          void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "%s: form.has_offset is true but offset is null\n", who);
        std::exit(1);
    }
    constexpr int kBlk = Q8K ? Q8K_BLOCK_ELEMS : Q8_0_BLOCK_ELEMS;
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of group_elems %d\n", who, (long long) n_in, form.group_elems);
        std::exit(1);
    }
    if (n_in % kBlk != 0) {
        std::fprintf(stderr, "%s: n_in %lld is not a multiple of %d\n", who, (long long) n_in, kBlk);
        std::exit(1);
    }
    const int group_shift = checked_group_shift(who, form.group_elems, 16);
    const int threads = 256, warps = threads / 32;
    const unsigned blocks = (unsigned) ((n_out + warps - 1) / warps);
    const int cb = (int) form.codebook, ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 4:
            s_gemv_q8_split_kernel<4, Q8K><<<blocks, threads, 0, (cudaStream_t) stream>>>(
                x_q8, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        case 8:
            s_gemv_q8_split_kernel<8, Q8K><<<blocks, threads, 0, (cudaStream_t) stream>>>(
                x_q8, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, group_shift, ho);
            break;
        default:
            std::fprintf(stderr, "%s: code_bits %d has no %s contract\n", who, form.code_bits, Q8K ? "Q8_K" : "Q8_0");
            std::exit(1);
    }
    finish(who, stream);
}

}  // namespace

void s_gemv(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset, float* y,
            int64_t n_in, int64_t n_out, const SForm& form) {
    if (n_in <= 0 || n_out <= 0) return;
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "s_gemv: n_in %lld is not a multiple of group_elems %d\n", (long long) n_in, form.group_elems);
        std::exit(1);
    }
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "s_gemv: form says has_offset but offset is null\n");
        std::exit(1);
    }
    const int threads = 128;
    const unsigned blocks = (unsigned) ((n_out + threads - 1) / threads);
    const int cb = (int) form.codebook, ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 2: s_gemv_naive_kernel<2, false><<<blocks, threads>>>(x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho); break;
        case 4: s_gemv_naive_kernel<4, false><<<blocks, threads>>>(x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho); break;
        case 8: s_gemv_naive_kernel<8, false><<<blocks, threads>>>(x, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho); break;
        default:
            std::fprintf(stderr, "s_gemv: unsupported code_bits %d\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv", nullptr);
}

void s_gemv_split(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                  float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form, threads_per_row, (cudaStream_t) 0, true);
}

void s_gemv_split_async(const uint16_t* x, const uint8_t* codes, const float* scales, const float* offset,
                        float* y, int64_t n_in, int64_t n_out, const SForm& form, int threads_per_row,
                        void* stream) {
    s_gemv_split_impl(x, codes, scales, offset, y, n_in, n_out, form, threads_per_row, (cudaStream_t) stream, false);
}

void s_gemv_q8k(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset, float* y,
                int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    if (n_in <= 0 || n_out <= 0) return;
    if (form.has_offset && offset == nullptr) {
        std::fprintf(stderr, "s_gemv_q8k: form.has_offset is true but offset is null\n");
        std::exit(1);
    }
    if (form.group_elems <= 0 || n_in % form.group_elems != 0) {
        std::fprintf(stderr, "s_gemv_q8k: n_in %lld is not a multiple of group_elems %d\n", (long long) n_in, form.group_elems);
        std::exit(1);
    }
    if (n_in % Q8K_BLOCK_ELEMS != 0) {
        std::fprintf(stderr, "s_gemv_q8k: n_in %lld is not a multiple of the Q8_K block %d\n", (long long) n_in, Q8K_BLOCK_ELEMS);
        std::exit(1);
    }
    const int threads = 128;
    const unsigned blocks = (unsigned) ((n_out + threads - 1) / threads);
    const int cb = (int) form.codebook, ho = form.has_offset ? 1 : 0;
    switch (form.code_bits) {
        case 4:
            s_gemv_naive_kernel<4, true><<<blocks, threads, 0, (cudaStream_t) stream>>>(
                x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho);
            break;
        case 8:
            s_gemv_naive_kernel<8, true><<<blocks, threads, 0, (cudaStream_t) stream>>>(
                x_q8k, codes, scales, offset, y, n_in, n_out, form.code_bias, cb, form.group_elems, ho);
            break;
        default:
            std::fprintf(stderr, "s_gemv_q8k: code_bits %d has no Q8_K contract\n", form.code_bits);
            std::exit(1);
    }
    finish("s_gemv_q8k", stream);
}

void s_gemv_q8k_split(const uint8_t* x_q8k, const uint8_t* codes, const float* scales, const float* offset,
                      float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    s_gemv_q8_split_impl<true>("s_gemv_q8k_split", x_q8k, codes, scales, offset, y, n_in, n_out, form, stream);
}

void s_gemv_q8_0_split(const uint8_t* x_q8_0, const uint8_t* codes, const float* scales, const float* offset,
                       float* y, int64_t n_in, int64_t n_out, const SForm& form, void* stream) {
    s_gemv_q8_split_impl<false>("s_gemv_q8_0_split", x_q8_0, codes, scales, offset, y, n_in, n_out, form, stream);
}

}  // namespace strata::kernels
