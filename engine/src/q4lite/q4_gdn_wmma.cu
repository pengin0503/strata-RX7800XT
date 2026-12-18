// src/q4lite/q4_gdn_wmma.cu - the chunked GDN prompt scan on the HIP matrix cores (gfx11 WMMA and gfx12 WMMA), for the Qwen4 pairing.  The kernels are src/prefill/kernels.cu's gfx11 chunked-GDN kernels
// (q4_gdn_wmma_g11.inc) and src/prefill/gdn_wmma12.inc (q4_gdn_wmma_g12.inc), copied with the key-head pairing vh / VPK; FP16 operands, FP32 accumulation and state, the output norm and the z gate fused,
// the result written as FP16 (y16) and widened to the FP32 y that the output projection reads.  HIP only: the CUDA build gets the stub.
#include "q4_gdn_tc.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/gfx_arch.hpp"

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <cuda_fp16.h>

#include "strata/core/geometry.hpp"

namespace strata::q4lite {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size, HK = strata::core::kCompiledGeometry.ssm_k_heads, HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int64_t CONV_TILE = 64;
#define Q4_GDN_VH(qh, j) ((qh) * (HV / HK) + (j))   // Qwen4 (HF order): the value heads of key head qh are qh * VPK .. qh * VPK + VPK - 1
#define Q4_GDN_QH(vh) ((vh) / (HV / HK))
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }   // as src/prefill/kernels.cu
#include "q4_gdn_wmma_g11.inc"
#include "q4_gdn_wmma_g12.inc"

__global__ void __launch_bounds__(256) k_h16_to_f32(const uint16_t* __restrict__ y16, float* __restrict__ y, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __half2float(__ushort_as_half(y16[i]));
}

// Cache gfx11/gfx12 device detection per thread to avoid 30x/chunk cudaGetDeviceProperties syscalls.
bool query_wmma_arch(bool& out_g11, bool& out_g12) {
    static thread_local int last_dev = -1;
    static thread_local bool cached_g11 = false, cached_g12 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != last_dev) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        cached_g11 = strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
        cached_g12 = strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName);
        last_dev = dev;
    }
    out_g11 = cached_g11;
    out_g12 = cached_g12;
    return out_g11 || out_g12;
}

}  // namespace

bool gdn_wmma_scan(float* state, const float* h, const float* gate, const float* beta, const float* z, const float* gamma, float eps, void* scratch, int64_t T, float* y, cudaStream_t s) {
    constexpr int64_t kMinT = 64;
    constexpr size_t kVal = static_cast<size_t>(HV) * S;   // value_dim; the y16 rows are kVal halves (a multiple of 8)
    if (T < kMinT) return false;
    bool g11 = false, g12 = false;
    if (!query_wmma_arch(g11, g12)) return false;
    // scratch (the caller's oc buffer: max_n * value_dim floats = max_n * 16 KiB): T and P of every chunk at the start (T * 2 KiB at HV = 32), the FP16 output after the first T * 8 KiB
    unsigned char* base = static_cast<unsigned char*>(scratch);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(T) * kVal * 2);
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t ld16 = static_cast<int64_t>(kVal);
    if (g12) {
        gdn_w12_prep_kernel<false><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        gdn_w12_scan_kernel<true, false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    } else {
        gdn_wmma_prep_kernel<false><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(h, nullptr, gate, beta, tp, T);
        gdn_wmma_scan_kernel<false><<<HV, GW_NW * 32, 0, s>>>(state, h, nullptr, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    }
    const size_t n = static_cast<size_t>(T) * kVal;
    k_h16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(y16, y, n);
    return true;
}

// Wave 18 (Muse #5 GDN conv-fold): write conv+SiLU+L2 output directly as compact FP16 into hbuf,
// halving h VRAM bandwidth (32 KB/tok -> 16 KB/tok), then run H16 WMMA prep + scan + norm.
// Caller updates conv history (conv_hist_kernel) after this returns (the conv kernel reads the old hist).
bool gdn_wmma_conv_scan(const float* hist, const float* qkv, const float* conv_w, void* hbuf, float* state,
                        const float* gate, const float* beta, const float* z, const float* gamma, float eps,
                        float l2eps, void* scratch, int64_t T, float* y, cudaStream_t s) {
    constexpr int64_t kMinT = 64;
    constexpr size_t kVal = static_cast<size_t>(HV) * S;
    if (T < kMinT) return false;
    bool g11 = false, g12 = false;
    if (!query_wmma_arch(g11, g12)) return false;
    _Float16* h16 = reinterpret_cast<_Float16*>(hbuf);
    gdn_conv_l2_h16_kernel<<<dim3(C / 128, static_cast<unsigned>((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, s>>>(
        hist, qkv, conv_w, h16, T, l2eps);
    unsigned char* base = static_cast<unsigned char*>(scratch);
    _Float16* tp = reinterpret_cast<_Float16*>(base);
    uint16_t* y16 = reinterpret_cast<uint16_t*>(base + static_cast<size_t>(T) * kVal * 2);
    const int64_t nch = (T + GW_CK - 1) / GW_CK;
    const int64_t ld16 = static_cast<int64_t>(kVal);
    if (g12) {
        gdn_w12_prep_kernel<true><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(nullptr, h16, gate, beta, tp, T);
        gdn_w12_scan_kernel<true, true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    } else {
        gdn_wmma_prep_kernel<true><<<dim3(HK, static_cast<unsigned>(nch)), 32 * GW_VPK, 0, s>>>(nullptr, h16, gate, beta, tp, T);
        gdn_wmma_scan_kernel<true><<<HV, GW_NW * 32, 0, s>>>(state, nullptr, h16, gate, beta, z, gamma, reinterpret_cast<const unsigned*>(tp), eps, y16, T, ld16);
    }
    const size_t n = static_cast<size_t>(T) * kVal;
    k_h16_to_f32<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(y16, y, n);
    return true;
}

}  // namespace strata::q4lite
#else
namespace strata::q4lite {
bool gdn_wmma_scan(float*, const float*, const float*, const float*, const float*, const float*, float, void*, int64_t, float*, cudaStream_t) { return false; }
bool gdn_wmma_conv_scan(const float*, const float*, const float*, void*, float*, const float*, const float*, const float*, const float*, float, float, void*, int64_t, float*, cudaStream_t) { return false; }
}  // namespace strata::q4lite
#endif
