// src/kernels/cuda/q8_sm60.cuh - a Q8_0 decode GEMV for Pascal GP100 (compute capability 6.0) and
// RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 KiB LDS) under __HIP_PLATFORM_AMD__, opt-in with STRATA_Q8_SM60=1.
#pragma once

#include "strata/core/emulate.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace q8sm60 {

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q8_sm60.cuh requires gfx1101 Wave32");
#endif

constexpr int THREADS = 256;
#if defined(__HIP_PLATFORM_AMD__)
constexpr std::size_t MAX_SMEM = 64 * 1024;   // gfx1101 64 KiB LDS per CU
#else
constexpr std::size_t MAX_SMEM = 48 * 1024;   // a Pascal workgroup's static + dynamic limit
#endif
constexpr int MAX_COLS = 8;                        // columns of one launch (a window of 9..16 rows runs in passes)

inline std::size_t smem_bytes(int ncols, int n_in) {
    return std::size_t(ncols) * std::size_t(n_in) + std::size_t(ncols) * std::size_t(n_in / 32) * sizeof(float);
}

inline std::size_t device_max_smem() {
#if defined(__HIP_PLATFORM_AMD__)
    return MAX_SMEM;
#else
    static std::size_t cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return MAX_SMEM;
    }
    if (cache[dev] == 0) {
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin > int(MAX_SMEM)) {
            cache[dev] = std::size_t(optin);
        } else {
            cudaGetLastError();
            cache[dev] = MAX_SMEM;
        }
    }
    return cache[dev];
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
template <int O>
__device__ __forceinline__ float dpp_xor_f32(float v) {
    const int x = __float_as_int(v);
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(x, x, 0x160 | O, 0xF, 0xF, false));
    }
}

template <int TPR>
__device__ __forceinline__ float subwarp_sum_f32(float v) {
    if constexpr (TPR >= 32) v += dpp_xor_f32<16>(v);
    if constexpr (TPR >= 16) v += dpp_xor_f32<8>(v);
    if constexpr (TPR >= 8)  v += dpp_xor_f32<4>(v);
    if constexpr (TPR >= 4)  v += dpp_xor_f32<2>(v);
    if constexpr (TPR >= 2)  v += dpp_xor_f32<1>(v);
    return v;
}
#endif

template<int NCOLS, int TPR>
#if defined(__HIP_PLATFORM_AMD__)
__launch_bounds__(THREADS, 4)
#else
__launch_bounds__(THREADS)
#endif
__global__ void kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out) {
    extern __shared__ int4 q8sm60_smem[];
    int8_t* sx = reinterpret_cast<int8_t*>(q8sm60_smem);                         // [NCOLS][n_in]
    float* sd = reinterpret_cast<float*>(sx + std::size_t(NCOLS) * n_in);       // [NCOLS][n_in / 32]
    const int nb = n_in / 32;
    for (int b = int(threadIdx.x); b < NCOLS * nb; b += THREADS) {               // column j = b / nb, block b % nb
        const Q81Block* xb = x + b;
        const int* src = reinterpret_cast<const int*>(xb->qs);
        int* dst = reinterpret_cast<int*>(sx + std::size_t(b) * 32);
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
        sd[b] = __low2float(xb->ds);
    }
    __syncthreads();

    constexpr int RPB = THREADS / TPR;
    const int lane = int(threadIdx.x) % TPR;
    const int rloc = int(threadIdx.x) / TPR;
    const int nch = n_in / 16;                                                   // 16-byte chunks, two per block
    const int groups = (n_out + RPB - 1) / RPB;
    for (int g = int(blockIdx.x); g < groups; g += int(gridDim.x)) {
        const int row = g * RPB + rloc;
        float acc[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
        if (row < n_out) {
            const int4* w = reinterpret_cast<const int4*>(qs + std::size_t(row) * n_in);
            const half* d = dpl + std::size_t(row) * nb;
            for (int c = lane; c < nch; c += TPR) {
                const int4 wv = __ldg(w + c);
                const float dw = __half2float(d[c >> 1]);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const int4 xv = reinterpret_cast<const int4*>(sx + std::size_t(j) * n_in)[c];
                    int s = STRATA_DP4A(wv.x, xv.x, 0);
                    s = STRATA_DP4A(wv.y, xv.y, s);
                    s = STRATA_DP4A(wv.z, xv.z, s);
                    s = STRATA_DP4A(wv.w, xv.w, s);
                    acc[j] += dw * sd[j * nb + (c >> 1)] * float(s);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {                                       // every lane takes part, row or not
#if defined(__HIP_PLATFORM_AMD__)
            const float v = subwarp_sum_f32<TPR>(acc[j]);
#else
            float v = acc[j];
#pragma unroll
            for (int o = TPR / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, TPR);
#endif
            if (lane == 0 && row < n_out) y[std::size_t(j) * n_out + row] = v;
        }
    }
}

// One workgroup per SM would leave too few rows in flight on a 48-SM die; four per SM is what Pascal measured best,
// and six per SM measured best on Volta's 80 SMs (STRATA_Q8_SM60_BPS overrides it).
inline int blocks_per_sm() {
    if (const char* e = std::getenv("STRATA_Q8_SM60_BPS"); e != nullptr && e[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(e, &end, 10);
        if (end != e && parsed > 0) return parsed > 64 ? 64 : (int) parsed;
    }
#if !defined(__HIPCC__)
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 4;
    }
    if (cache[dev] == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cache[dev] = ::strata::cc_of(major, minor) == 70 ? 6 : 4;
        } else {
            cudaGetLastError();
            return 4;
        }
    }
    return cache[dev];
#else
    return 4;
#endif
}

inline int sm_count() {
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int kDefaultSms = 60;
#else
    constexpr int kDefaultSms = 48;
#endif
    static int cache[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return kDefaultSms;
    }
    if (cache[dev] == 0) {
        int n = 0;
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && n > 0) {
            cache[dev] = n;
        } else {
            cudaGetLastError();
            cache[dev] = kDefaultSms;
        }
    }
    return cache[dev];
}

template<int NCOLS, int TPR>
inline bool configure_smem(std::size_t smem) {
#if defined(__HIP_PLATFORM_AMD__)
    return smem <= MAX_SMEM;
#else
    static std::size_t configured[64] = {};
    static bool carveout_done[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return smem <= MAX_SMEM;
    }
    if (!carveout_done[dev]) {
#if !defined(__HIPCC__)
        (void) cudaFuncSetAttribute(kernel<NCOLS, TPR>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
#endif
        carveout_done[dev] = true;
    }
    if (smem > MAX_SMEM && smem > configured[dev]) {
        if (cudaFuncSetAttribute(kernel<NCOLS, TPR>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        configured[dev] = smem;
    }
    return true;
#endif
}

template<int NCOLS, int TPR>
bool launch_one(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const std::size_t smem = smem_bytes(NCOLS, n_in);
    if (!configure_smem<NCOLS, TPR>(smem)) return false;
    constexpr int RPB = THREADS / TPR;
    const int groups = (n_out + RPB - 1) / RPB;
    const int grid = (std::min)(groups, sm_count() * blocks_per_sm());
    kernel<NCOLS, TPR><<<unsigned(grid), THREADS, smem, s>>>(qs, d, x, y, n_in, n_out);
    return true;
}

template<int NCOLS>
bool launch_cols(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if (n_in >= 2048) return launch_one<NCOLS, 32>(qs, d, x, y, n_in, n_out, s);
    else if (n_in >= 1024) return launch_one<NCOLS, 16>(qs, d, x, y, n_in, n_out, s);
    else return launch_one<NCOLS, 8>(qs, d, x, y, n_in, n_out, s);
}

// false: a shape this kernel does not take (the caller runs its usual kernel)
inline bool launch(const int8_t* qs, const half* d, const Q81Block* x, float* y, int n_in, int n_out, int ncols,
                   cudaStream_t s) {
    if (n_in % 32 != 0 || n_in < 128 || ncols < 1 || ncols > MAX_COLS || smem_bytes(ncols, n_in) > device_max_smem()) return false;
    switch (ncols) {
        case 1: return launch_cols<1>(qs, d, x, y, n_in, n_out, s);
        case 2: return launch_cols<2>(qs, d, x, y, n_in, n_out, s);
        case 3: return launch_cols<3>(qs, d, x, y, n_in, n_out, s);
        case 4: return launch_cols<4>(qs, d, x, y, n_in, n_out, s);
        case 5: return launch_cols<5>(qs, d, x, y, n_in, n_out, s);
        case 6: return launch_cols<6>(qs, d, x, y, n_in, n_out, s);
        case 7: return launch_cols<7>(qs, d, x, y, n_in, n_out, s);
        default: return launch_cols<8>(qs, d, x, y, n_in, n_out, s);
    }
}

// GGUF Q8_0 blocks (34 bytes, 2-byte aligned) -> the packed planes, on the device (the head's 0.6 GiB stays off the host)
#if defined(__HIP_PLATFORM_AMD__)
__launch_bounds__(256, 4)
#endif
__global__ void pack_kernel(const Q80Block* __restrict__ blocks, int8_t* __restrict__ qs, half* __restrict__ d,
                            std::size_t count) {
    const std::size_t b = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const Q80Block& src = blocks[b];
    const uint16_t* in = reinterpret_cast<const uint16_t*>(src.qs);
    uint16_t* out = reinterpret_cast<uint16_t*>(qs + b * 32);
#pragma unroll
    for (int i = 0; i < 16; ++i) out[i] = in[i];
    d[b] = src.d;
}

} // namespace q8sm60
