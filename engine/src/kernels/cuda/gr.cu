// src/kernels/cuda/gr.cu - RX 7800 XT (gfx1101, 60 CUs, Wave32) gated residual / hyper-connection (`gr_read`, `gr_write`).
// Pure Wave32 DPP reductions, 128-bit vectorized loads/stores, STRATA_HIP_LDS_BARRIER(),
// 60-CU grid sizing, dynamic env toggles, and zero redundant device-sync stalls.
#include "strata/kernels/gr.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/native_gr_postops.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int kGfx1101MaxGrid = 60 * 8;
std::atomic<bool> fp32_activations{false};
std::atomic<bool> native_mmvf{false};

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kGrWarpFullMask = 0xFFFFFFFFull;
#else
constexpr unsigned int kGrWarpFullMask = 0xFFFFFFFFu;
#endif

__device__ __forceinline__ float activation_f32(float x) { return x; }
__device__ __forceinline__ float activation_f32(uint16_t x) { return f32_from_bf16(x); }
__device__ __forceinline__ void store_activation(float* dst, int i, float x) { dst[i] = x; }
__device__ __forceinline__ void store_activation(uint16_t* dst, int i, float x) { dst[i] = bf16_from_f32(x); }

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + exp2f(-x * 1.4426950408889634f)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f)); }

#if defined(__HIP_DEVICE_COMPILE__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_GR_DPP_WAVE32 1
#else
#define STRATA_GR_DPP_WAVE32 0
#endif

__device__ __forceinline__ float warp_sumf(float v) {
#if STRATA_GR_DPP_WAVE32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kGrWarpFullMask, v, off);
    return __shfl_sync(kGrWarpFullMask, v, 0);
#endif
}

__device__ __forceinline__ float block_sumf(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sumf(v);
    if (lane == 0) scratch[warp] = v;
    STRATA_HIP_LDS_BARRIER();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (lane < nw) ? scratch[lane] : 0.0f;
    return warp_sumf(v);
}

__device__ __forceinline__ float dot_bf16_vec8(uint4 wv, const float* __restrict__ xp) {
    const float4 x0 = __ldg(reinterpret_cast<const float4*>(xp));
    const float4 x1 = __ldg(reinterpret_cast<const float4*>(xp + 4));
    float a = 0.0f;
    a = fmaf(__uint_as_float(wv.x << 16), x0.x, a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), x0.y, a);
    a = fmaf(__uint_as_float(wv.y << 16), x0.z, a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), x0.w, a);
    a = fmaf(__uint_as_float(wv.z << 16), x1.x, a);
    a = fmaf(__uint_as_float(wv.z & 0xffff0000u), x1.y, a);
    a = fmaf(__uint_as_float(wv.w << 16), x1.z, a);
    a = fmaf(__uint_as_float(wv.w & 0xffff0000u), x1.w, a);
    return a;
}

__device__ __forceinline__ float dot_bf16_vec8(uint4 wv, const uint16_t* __restrict__ xp) {
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xp));
    float a = 0.0f;
    a = fmaf(__uint_as_float(wv.x << 16), __uint_as_float(xv.x << 16), a);
    a = fmaf(__uint_as_float(wv.x & 0xffff0000u), __uint_as_float(xv.x & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.y << 16), __uint_as_float(xv.y << 16), a);
    a = fmaf(__uint_as_float(wv.y & 0xffff0000u), __uint_as_float(xv.y & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.z << 16), __uint_as_float(xv.z << 16), a);
    a = fmaf(__uint_as_float(wv.z & 0xffff0000u), __uint_as_float(xv.z & 0xffff0000u), a);
    a = fmaf(__uint_as_float(wv.w << 16), __uint_as_float(xv.w << 16), a);
    a = fmaf(__uint_as_float(wv.w & 0xffff0000u), __uint_as_float(xv.w & 0xffff0000u), a);
    return a;
}

template <bool FP32_ACT>
__global__ void __launch_bounds__(THREADS, 4) gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w_norm, float eps,
                               int n_embd, float* __restrict__ xn, uint16_t* __restrict__ xq) {
    __shared__ __align__(16) float scratch[WARPS];
    const int c = blockIdx.x;
    const float* Rc = R + (size_t) c * n_embd;
    const float* wc = w_norm + (size_t) c * n_embd;
    float* xnc = xn + (size_t) c * n_embd;
    uint16_t* xqc = xq + (size_t) c * n_embd;

    const bool vec4 = (n_embd & 3) == 0 && (((uintptr_t) Rc | (uintptr_t) wc | (uintptr_t) xnc) & 15u) == 0 && (FP32_ACT || (((uintptr_t) xqc) & 7u) == 0);
    float ss = 0.0f;
    if (vec4) {
        const int n4 = n_embd >> 2;
        const float4* R4 = reinterpret_cast<const float4*>(Rc);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 v = __ldg(R4 + i);
            ss = fmaf(v.w, v.w, fmaf(v.z, v.z, fmaf(v.y, v.y, fmaf(v.x, v.x, ss))));
        }
    } else {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            const float v = __ldg(Rc + d);
            ss = fmaf(v, v, ss);
        }
    }
    const float ms = block_sumf(ss, scratch) / (float) n_embd;
    const float rs = rsqrtf(ms + eps);
    if (vec4) {
        const int n4 = n_embd >> 2;
        const float4* R4 = reinterpret_cast<const float4*>(Rc);
        const float4* W4 = reinterpret_cast<const float4*>(wc);
        float4* X4 = reinterpret_cast<float4*>(xnc);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 rv = __ldg(R4 + i);
            const float4 wv = __ldg(W4 + i);
            const float x0 = rv.x * rs * wv.x;
            const float x1 = rv.y * rs * wv.y;
            const float x2 = rv.z * rs * wv.z;
            const float x3 = rv.w * rs * wv.w;
            X4[i] = make_float4(x0, x1, x2, x3);
            if constexpr (!FP32_ACT) {
                const uint32_t p0 = (uint32_t) bf16_from_f32(x0) | ((uint32_t) bf16_from_f32(x1) << 16);
                const uint32_t p1 = (uint32_t) bf16_from_f32(x2) | ((uint32_t) bf16_from_f32(x3) << 16);
                *reinterpret_cast<uint2*>(xqc + (i << 2)) = make_uint2(p0, p1);
            }
        }
    } else {
        for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
            const float x = __ldg(Rc + d) * rs * __ldg(wc + d);
            xnc[d] = x;
            if constexpr (!FP32_ACT) xqc[d] = bf16_from_f32(x);
        }
    }
}

template <typename Activation>
__global__ void __launch_bounds__(THREADS, 4) gr_down_kernel(const Activation* __restrict__ xq, const uint16_t* __restrict__ w_down, int hc_dim,
                               int hc_lr, int hc, Activation* __restrict__ lq,
                               const uint16_t* __restrict__ w_inject, float* __restrict__ inject, bool do_inject) {
    const int k = blockIdx.x;
    if (do_inject && k == hc_lr) {
        const int c = threadIdx.x >> 5;
        if (c >= hc) return;
        const int lane = threadIdx.x & 31;
        const uint16_t* row = w_inject + (size_t) c * hc_dim;
        float acc = 0.0f;
        if ((hc_dim & 7) == 0 && (((uintptr_t) row | (uintptr_t) xq) & 15u) == 0) {
            const int n8 = hc_dim >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(row);
            for (int i = lane; i < n8; i += 32)
                acc += dot_bf16_vec8(__ldg(w4 + i), xq + (i << 3));
        } else {
            for (int i = lane; i < hc_dim; i += 32)
                acc = fmaf(activation_f32(__ldg(xq + i)), f32_from_bf16(__ldg(row + i)), acc);
        }
        acc = warp_sumf(acc);
        if (lane == 0) inject[c] = acc;
        return;
    }
    if (k >= hc_lr) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = (int) (blockDim.x >> 5);
    const uint16_t* row = w_down + (size_t) k * hc_dim;
    float acc = 0.0f;
    if ((hc_dim & 7) == 0 && (((uintptr_t) row | (uintptr_t) xq) & 15u) == 0) {
        const int n8 = hc_dim >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(row);
        for (int i = warp * 32 + lane; i < n8; i += nw * 32)
            acc += dot_bf16_vec8(__ldg(w4 + i), xq + (i << 3));
    } else {
        for (int i = warp * 32 + lane; i < hc_dim; i += nw * 32)
            acc = fmaf(activation_f32(__ldg(xq + i)), f32_from_bf16(__ldg(row + i)), acc);
    }
    acc = warp_sumf(acc);

    __shared__ __align__(16) float part[WARPS];
    if (lane == 0) part[warp] = acc;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        float t = (lane < nw) ? part[lane] : 0.0f;
        t = warp_sumf(t);
        if (lane == 0) store_activation(lq, k, silu_f(t / (float) hc));
    }
}

template <typename Activation>
__global__ void __launch_bounds__(THREADS, 4) gr_gate_kernel(const Activation* __restrict__ lq, const uint16_t* __restrict__ w_up,
                               const float* __restrict__ xn, int hc_dim, int hc_lr, float* __restrict__ gated) {
    const int i = blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (i >= hc_dim) return;
    const int lane = threadIdx.x & 31;
    const uint16_t* row = w_up + (size_t) i * hc_lr;
    float acc = 0.0f;
    if ((hc_lr & 7) == 0 && (((uintptr_t) row | (uintptr_t) lq) & 15u) == 0) {
        const int n8 = hc_lr >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(row);
        for (int k = lane; k < n8; k += 32)
            acc += dot_bf16_vec8(__ldg(w4 + k), lq + (k << 3));
    } else {
        for (int k = lane; k < hc_lr; k += 32)
            acc = fmaf(activation_f32(__ldg(lq + k)), f32_from_bf16(__ldg(row + k)), acc);
    }
    acc = warp_sumf(acc);
    if (lane == 0) gated[i] = __ldg(xn + i) * sigmoid_f(acc);
}

__global__ void __launch_bounds__(THREADS, 4) gr_mean_kernel(const float* __restrict__ gated, int n_embd, int hc, float* __restrict__ mixed) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) m += __ldg(gated + (size_t) c * n_embd + d);
    mixed[d] = m / (float) hc;
}

template <typename Activation>
__global__ void __launch_bounds__(THREADS, 4) gr_gate_mean_kernel(const Activation* __restrict__ lq, const uint16_t* __restrict__ w_up,
                                    const float* __restrict__ xn, int hc_lr, int n_embd, int hc,
                                    float* __restrict__ mixed) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int d = blockIdx.x * WARPS + warp;
    if (d >= n_embd) return;
    const bool vec8 = (hc_lr & 7) == 0 && (((uintptr_t) lq) & 15u) == 0;
    float m = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const int i = c * n_embd + d;
        const uint16_t* row = w_up + (size_t) i * hc_lr;
        float acc = 0.0f;
        if (vec8 && (((uintptr_t) row) & 15u) == 0) {
            const int n8 = hc_lr >> 3;
            const uint4* w4 = reinterpret_cast<const uint4*>(row);
            for (int k = lane; k < n8; k += 32)
                acc += dot_bf16_vec8(__ldg(w4 + k), lq + (k << 3));
        } else {
            for (int k = lane; k < hc_lr; k += 32)
                acc = fmaf(activation_f32(__ldg(lq + k)), f32_from_bf16(__ldg(row + k)), acc);
        }
        acc = warp_sumf(acc);
        if (lane == 0) m = __fadd_rn(m, __fmul_rn(__ldg(xn + i), sigmoid_f(acc)));
    }
    if (lane == 0) mixed[d] = m / (float) hc;
}

__global__ void __launch_bounds__(THREADS, 4) gr_write_kernel(const float* __restrict__ R, const float* __restrict__ block_out,
                                const float* __restrict__ inject, int n_embd, int hc, float* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* w = (float*) smem_raw;
    for (int c = (int) threadIdx.x; c < hc; c += (int) blockDim.x) w[c] = 2.0f * sigmoid_f(__ldg(inject + c) / (float) hc);
    STRATA_HIP_LDS_BARRIER();
    if ((n_embd & 3) == 0 && (((uintptr_t) R | (uintptr_t) block_out | (uintptr_t) out) & 15u) == 0) {
        const int n4_embd = n_embd >> 2;
        const long long n4 = (long long) hc * n4_embd;
        const float4* R4 = reinterpret_cast<const float4*>(R);
        const float4* B4 = reinterpret_cast<const float4*>(block_out);
        float4* O4 = reinterpret_cast<float4*>(out);
        for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4;
             i += (long long) gridDim.x * blockDim.x) {
            const int c = (int) (i / n4_embd), d = (int) (i - (long long) c * n4_embd);
            const float wc = w[c];
            const float4 rv = __ldg(R4 + i);
            const float4 bv = __ldg(B4 + d);
            O4[i] = make_float4(fmaf(bv.x, wc, rv.x), fmaf(bv.y, wc, rv.y),
                                fmaf(bv.z, wc, rv.z), fmaf(bv.w, wc, rv.w));
        }
        return;
    }
    const long long n = (long long) hc * n_embd;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (long long) gridDim.x * blockDim.x) {
        const int c = (int) (i / n_embd), d = (int) (i - (long long) c * n_embd);
        out[i] = fmaf(__ldg(block_out + d), w[c], __ldg(R + i));
    }
}

void check_gr_launch(const char* name, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", name, cudaGetErrorString(e));
        std::exit(1);
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", name, cudaGetErrorString(se));
            std::exit(1);
        }
    }
#else
    (void) stream;
#endif
}

template <bool FP32_ACT, typename Activation>
void launch_gr_read_fallback(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                             const uint16_t* w_inject, float eps, int n_embd, int hc, int hc_lr, int hc_dim,
                             bool fused_gm, const GrWorkspace& ws, const Activation* x_act, Activation* l_act,
                             float* mixed, float* inject, cudaStream_t st) {
    gr_norm_kernel<FP32_ACT><<<hc, THREADS, 0, st>>>(R, w_norm, eps, n_embd, ws.xn, ws.xq);
    gr_down_kernel<Activation><<<hc_lr + (w_inject != nullptr ? 1 : 0), THREADS, 0, st>>>(
        x_act, w_down, hc_dim, hc_lr, hc, l_act, w_inject, inject, w_inject != nullptr);
    if (fused_gm) {
        gr_gate_mean_kernel<Activation><<<(n_embd + WARPS - 1) / WARPS, THREADS, 0, st>>>(
            l_act, w_up, ws.xn, hc_lr, n_embd, hc, mixed);
    } else {
        gr_gate_kernel<Activation><<<(hc_dim + WARPS - 1) / WARPS, THREADS, 0, st>>>(
            l_act, w_up, ws.xn, hc_dim, hc_lr, ws.gated);
        gr_mean_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(ws.gated, n_embd, hc, mixed);
    }
}

inline bool no_multi_gr() {
    const int state = strata::common::detail::env_flag_tristate("STRATA_NO_MULTI_GR");
    if (state >= 0) return state == 1;
    static const bool fallback = []() {
        const char* v = std::getenv("STRATA_NO_MULTI_GR");
        return (v != nullptr && v[0] != '\0') ? (std::strtol(v, nullptr, 10) != 0) : false;
    }();
    return fallback;
}

}  // namespace

void gr_set_fp32_activations(bool enabled) { fp32_activations.store(enabled, std::memory_order_relaxed); }
void gr_set_native_mmvf(bool enabled) { native_mmvf.store(enabled, std::memory_order_relaxed); }
bool gr_native_mmvf_enabled() { return native_mmvf.load(std::memory_order_relaxed); }

size_t gr_workspace_init(const GrShapes& s, void* base, GrWorkspace& out) {
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    const size_t sz[5] = {
        hc_dim * sizeof(float),                // 0: xn
        hc_dim * sizeof(uint16_t),             // 1: xq
        (size_t) s.hc_lr * sizeof(uint16_t),   // 2: lq
        hc_dim * sizeof(float),                // 3: gated
        (size_t) s.hc_lr * sizeof(float),      // 4: lo
    };
    size_t al[5], bytes = 0;
    for (int k = 0; k < 5; ++k) {
        al[k] = (sz[k] + 15) & ~(size_t) 15;
        bytes += al[k];
    }
    out.bytes = bytes;
    if (base != nullptr) {
        unsigned char* p = (unsigned char*) base;
        void* ptr[5];
        for (int k = 0; k < 5; ++k) {
            ptr[k] = p;
            p += al[k];
        }
        out.xn = (float*) ptr[0];
        out.xq = (uint16_t*) ptr[1];
        out.lq = (uint16_t*) ptr[2];
        out.gated = (float*) ptr[3];
        out.lo = (float*) ptr[4];
    }
    return bytes;
}

void gr_read(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
             const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws, float* mixed,
             float* inject, void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0 || !R || !w_norm || !w_down || !w_up || !mixed || (w_inject && !inject)) return;
    if (ws.xn == nullptr || ws.xq == nullptr || ws.lq == nullptr || ws.gated == nullptr || ws.lo == nullptr) {
        std::fprintf(stderr, "gr_read: GrWorkspace is not initialised (see gr_workspace_init)\n");
        std::exit(1);
    }
    if (ws.bytes < gr_workspace_bytes(s)) {
        std::fprintf(stderr, "gr_read: GrWorkspace is %zu bytes but this geometry needs %zu\n",
                     ws.bytes, gr_workspace_bytes(s));
        std::exit(1);
    }
    const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
    const int hc_dim = (int) (s.hc * s.n_embd);
    cudaStream_t st = (cudaStream_t) stream;

    if (native_mmvf.load(std::memory_order_relaxed)) {
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted(R, w_norm, ws.xn, n_embd, hc, eps, stream);
        bf16_gemv_fp32_mmvf(ws.xn, w_down, ws.lo, hc_dim, hc_lr, stream);
        native_gr_down_silu(ws.lo, hc_lr, hc, stream);
        bf16_gemv_fp32_mmvf(ws.lo, w_up, ws.gated, hc_lr, hc_dim, stream);
        native_gr_pre_gated(ws.xn, ws.gated, mixed, n_embd, hc, w_inject != nullptr, stream);
        if (w_inject != nullptr)
            bf16_gemv_fp32_mmvf(ws.xn, w_inject, inject, hc_dim, hc, stream);
    } else if (fp32_activations.load(std::memory_order_relaxed)) {
        launch_gr_read_fallback<true, float>(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, hc_dim,
                                             hc <= 4, ws, ws.xn, ws.lo, mixed, inject, st);
    } else {
        launch_gr_read_fallback<false, uint16_t>(R, w_norm, w_down, w_up, w_inject, eps, n_embd, hc, hc_lr, hc_dim,
                                                 hc <= 4, ws, ws.xq, ws.lq, mixed, inject, st);
    }
    check_gr_launch("gr_read", stream);
}

void gr_read_multi(const float* R, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                   const uint16_t* w_inject, float eps, const GrShapes& s, const GrWorkspace& ws,
                   float* xn_multi, float* lo_multi, float* gated_multi, float* mixed, float* inject,
                   int n_tok, void* stream) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0 || s.hc_lr <= 0) return;
    if (!no_multi_gr() && native_mmvf.load(std::memory_order_relaxed) && n_tok > 1 && xn_multi != nullptr && lo_multi != nullptr && gated_multi != nullptr) {
        const int n_embd = (int) s.n_embd, hc = (int) s.hc, hc_lr = (int) s.hc_lr;
        const int hc_dim = (int) (s.hc * s.n_embd);
        if ((hc_dim & 1) != 0 || (hc_lr & 1) != 0)
            throw std::invalid_argument("gr_read native MMVF requires even hc*n_embd and hc_lr");
        native_gr_rms_norm_weighted_multi(R, w_norm, xn_multi, n_embd, hc, n_tok, eps, stream);
        bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_down, lo_multi, hc_lr, hc_dim, hc_lr, n_tok, stream);
        native_gr_down_silu(lo_multi, hc_lr * n_tok, hc, stream);
        bf16_gemv_fp32_mmvf_multi(lo_multi, hc_lr, w_up, gated_multi, hc_dim, hc_lr, hc_dim, n_tok, stream);
        native_gr_pre_gated_multi(xn_multi, gated_multi, mixed, n_embd, hc, n_tok, w_inject != nullptr, stream);
        if (w_inject != nullptr)
            bf16_gemv_fp32_mmvf_multi(xn_multi, hc_dim, w_inject, inject, hc, hc_dim, hc, n_tok, stream);
        check_gr_launch("gr_read_multi", stream);
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_read(R + (size_t) t * hc_dim, w_norm, w_down, w_up, w_inject, eps, s, ws,
                mixed + (size_t) t * s.n_embd, inject ? inject + (size_t) t * s.hc : nullptr, stream);
    }
}

void gr_write(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
              void* stream) {
    if (s.n_embd <= 0 || s.hc <= 0 || !R || !block_out || !inject || !R_out) return;
    if (native_mmvf.load(std::memory_order_relaxed)) {
        native_gr_post(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, stream);
    } else {
        const size_t smem_bytes = (size_t) s.hc * sizeof(float);
        constexpr size_t kMaxGrWriteSmem =
#if defined(__HIPCC__)
            32768u;
#else
            49152u;
#endif
        if (smem_bytes > kMaxGrWriteSmem) {
            std::fprintf(stderr, "gr_write: hc=%lld exceeds %zuB shared memory limit\n", (long long) s.hc, kMaxGrWriteSmem);
            std::exit(1);
        }
        const long long n = (long long) s.hc * s.n_embd;
        const bool vec4 = (s.n_embd & 3) == 0 && (((uintptr_t) R | (uintptr_t) block_out | (uintptr_t) R_out) & 15u) == 0;
        const long long work = vec4 ? (n >> 2) : n;
        int blocks = (int) ((work + THREADS - 1) / THREADS);
        if (blocks > kGfx1101MaxGrid) blocks = kGfx1101MaxGrid;
        gr_write_kernel<<<blocks, THREADS, smem_bytes, (cudaStream_t) stream>>>(
            R, block_out, inject, (int) s.n_embd, (int) s.hc, R_out);
    }
    check_gr_launch("gr_write", stream);
}

void gr_write_multi(const float* R, const float* block_out, const float* inject, const GrShapes& s, float* R_out,
                    int n_tok, void* stream) {
    if (n_tok <= 0 || s.n_embd <= 0 || s.hc <= 0 || !R || !block_out || !inject || !R_out) return;
    if (!no_multi_gr() && native_mmvf.load(std::memory_order_relaxed) && n_tok > 1) {
        native_gr_post_multi(R, block_out, inject, R_out, (int) s.n_embd, (int) s.hc, n_tok, stream);
        check_gr_launch("gr_write_multi", stream);
        return;
    }
    const size_t hc_dim = (size_t) s.hc * (size_t) s.n_embd;
    for (int t = 0; t < n_tok; ++t) {
        gr_write(R + (size_t) t * hc_dim, block_out + (size_t) t * s.n_embd, inject + (size_t) t * s.hc, s,
                 R_out + (size_t) t * hc_dim, stream);
    }
}

}  // namespace strata::kernels
