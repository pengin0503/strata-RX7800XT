// src/kernels/cuda/elementwise.cu - P2.S5 + PR #19 W2-04: Wave32-tuned glue kernels.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/dp4a.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
constexpr int kWarpSize = 32;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xFFFFFFFFull;
constexpr int kRx7800XtMaxGrid = 120;   // 2 workgroups/CU across 60 CUs
#else
constexpr unsigned kWarpFullMask = 0xFFFFFFFFu;
constexpr int kRx7800XtMaxGrid = 64;
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "elementwise.cu requires Wave32 (gfx1101)");
#endif

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_EW_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_EW_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#define STRATA_EW_DPP_WAVE32 1
#else
#define STRATA_EW_DPP_WAVE32 0
#endif

__device__ __forceinline__ void ew_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // WGP-safe lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float wave32_sum(float v) {
#if STRATA_EW_DPP_WAVE32
    // Bit-exact with the 16/8/4/2/1 reduction tree (IEEE-754 + is commutative);
    // in-register permlanex16 + row_xmask DPP (zero LDS traffic on gfx1101).
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off);
    return v;
#endif
}

__device__ __forceinline__ void doorbell_signal_seq(uint32_t* seq) {
    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: on RDNA3/4 the volatile store alone can sit in L2 until stream sync
    __threadfence_system();  // RDNA3 gfx1101: flush volatile doorbell past L2/MALL to host
#endif
}

inline bool is_aligned_f4(const void* a, const void* b, int64_t n) {
    return (n & 3) == 0 && ((uintptr_t) a & 15u) == 0u && ((uintptr_t) b & 15u) == 0u;
}

inline void require_aligned_f4(const char* what, const void* a, const void* b, int64_t n) {
    if (!is_aligned_f4(a, b, n)) {
        std::fprintf(stderr, "%s: count/width must be a multiple of 4 and both pointers 16-byte aligned\n", what);
        std::exit(1);
    }
}

inline unsigned grid_for(int64_t n, int threads = THREADS) {
    return (unsigned) ((n + threads - 1) / threads);
}

inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void sync_if_needed(void* stream, const char* what) {
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void finish_launch(const char* what, void* stream) {
    check_launch(what);
    sync_if_needed(stream, what);
}

inline bool universal_fused_act_enabled() {
    const char* e = std::getenv("STRATA_UNIVERSAL_FUSED_ACT");
    if (e == nullptr || e[0] == '\0') return false;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(e, "1") || eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
embedding_gather_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                        const float* __restrict__ offsets, int64_t n, int code_bits, int code_bias,
                        int group_elems, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), scales[group]);
    out[i] = __fadd_rn(product, offsets ? offsets[group] : 0.0f);
}

/// `ggml_compute_softplus_f32`: `log1p(exp(x))`, with large-x branch to avoid f32 overflow.
__device__ __forceinline__ float softplus_dev(float x) {
    if (isnan(x)) return x;
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x > 20.0f ? x : log1pf(expf(x));
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t n, int64_t h_v) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t h = (n == h_v) ? i : (i % h_v);
    gate[i] = softplus_dev(alpha[i] + __ldg(dt + h)) * __ldg(ssm_a + h);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
gdn_gate_f4_kernel(const float4* __restrict__ alpha, const float4* __restrict__ dt,
                   const float4* __restrict__ ssm_a, float4* __restrict__ gate, int64_t n4, int64_t hv4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int64_t h = (n4 == hv4) ? i : (i % hv4);
    const float4 a = alpha[i];
    const float4 d = __ldg(dt + h);
    const float4 s = __ldg(ssm_a + h);
    gate[i] = make_float4(softplus_dev(a.x + d.x) * s.x,
                          softplus_dev(a.y + d.y) * s.y,
                          softplus_dev(a.z + d.z) * s.z,
                          softplus_dev(a.w + d.w) * s.w);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
scale_f4_kernel(float4* __restrict__ x, int64_t n4, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 v = x[i];
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        x[i] = v;
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
add_kernel(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
add_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4 d = dst[i];
        const float4 s = src[i];
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        dst[i] = d;
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f16_from_f32(x[i]);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_f16_f4_kernel(const float4* __restrict__ x, uint2* __restrict__ y, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        const uint32_t h0 = (uint32_t) f16_from_f32(v.x) | ((uint32_t) f16_from_f32(v.y) << 16);
        const uint32_t h1 = (uint32_t) f16_from_f32(v.z) | ((uint32_t) f16_from_f32(v.w) << 16);
        y[i] = make_uint2(h0, h1);
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(x[i]);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_bf16_f4_kernel(const float4* __restrict__ x, uint2* __restrict__ y, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = x[i];
        const uint32_t h0 = (uint32_t) bf16_from_f32(v.x) | ((uint32_t) bf16_from_f32(v.y) << 16);
        const uint32_t h1 = (uint32_t) bf16_from_f32(v.z) | ((uint32_t) bf16_from_f32(v.w) << 16);
        y[i] = make_uint2(h0, h1);
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // Double precision then cast, matching `ref/gdn.py` bit-for-bit.
    const double v = (double) x[i];
    x[i] = (float) (v / (1.0 + exp(-v)));
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 2)
silu_f4_kernel(float4* __restrict__ x, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const double vx = (double) v.x, vy = (double) v.y, vz = (double) v.z, vw = (double) v.w;
    x[i] = make_float4((float) (vx / (1.0 + exp(-vx))),
                       (float) (vy / (1.0 + exp(-vy))),
                       (float) (vz / (1.0 + exp(-vz))),
                       (float) (vw / (1.0 + exp(-vw))));
}

/// Finite-safe FP32 fast SiLU (opt-in via STRATA_UNIVERSAL_FUSED_ACT=1): avoids 1/32-rate FP64 exp on
/// gfx1101 and sm_86 while clamping |v| >= 88 to prevent expf overflow/NaN.
__device__ __forceinline__ float silu_fast_safe(float v) {
    if (isnan(v)) return v;
    if (!isfinite(v)) return v > 0.0f ? v : 0.0f;
    if (v >= 88.0f) return v;
    if (v <= -88.0f) return 0.0f;
    return __fdividef(v, 1.0f + __expf(-v));
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
silu_fast_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_fast_safe(x[i]);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
silu_fast_f4_kernel(float4* __restrict__ x, int64_t n4) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    x[i] = make_float4(silu_fast_safe(v.x), silu_fast_safe(v.y), silu_fast_safe(v.z), silu_fast_safe(v.w));
}

/// One Wave32 warp per row, reduced through shuffles (no shared memory, no block barrier).
/// Caches rows up to 256 floats (8 VGPRs/lane) in registers to halve global VRAM reads while staying
/// 100% bit-exact with the two-pass loop (dKLD=0). Guards against zero-norm division and NaN/Inf sums.
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                         int64_t cols, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float* r = x + row * cols;
    constexpr int kRegCap = 8;  // 8 * 32 = 256 floats/row (covers attn_q/k 256, indexer 128)
    float reg[kRegCap];
    float acc = 0.0f;
    const bool cached = (cols <= (int64_t) (kRegCap * kWarpSize));
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegCap; ++k) {
            if ((int64_t) k * kWarpSize >= cols) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            const float v = (c < cols) ? r[c] : 0.0f;
            reg[k] = v;
            acc += v * v;
        }
    } else {
        for (int64_t c = lane; c < cols; c += kWarpSize) {
            const float v = r[c];
            acc += v * v;
        }
    }
    acc = wave32_sum(acc);
#if STRATA_EW_DPP_WAVE32
    const float mean_sq = acc / (float) cols + (eps > 0.0f ? eps : 0.0f);
    const float inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
#else
    float inv = 0.0f;
    if (lane == 0) {
        const float mean_sq = acc / (float) cols + (eps > 0.0f ? eps : 0.0f);
        inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
    }
    inv = __shfl_sync(kWarpFullMask, inv, 0);
#endif
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegCap; ++k) {
            if ((int64_t) k * kWarpSize >= cols) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            if (c < cols) r[c] = (w ? reg[k] * __ldg(w + c) : reg[k]) * inv;
        }
    } else {
        for (int64_t c = lane; c < cols; c += kWarpSize) r[c] = (w ? r[c] * __ldg(w + c) : r[c]) * inv;
    }
}

/// Opt-in 128-bit float4 vectorized RMSNorm for wide rows (cols > 256, 16-byte aligned) under
/// STRATA_UNIVERSAL_FUSED_ACT=1: 4x fewer global load/store instructions on gfx1101 and sm_86,
/// plus 4-float4/lane register cache for cols <= 512 to halve global reads.
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_f4_kernel(float4* __restrict__ x, const float4* __restrict__ w, int64_t rows,
                            int64_t cols4, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float4* r = x + row * cols4;
    constexpr int kRegF4 = 4;  // 4 * 32 * 4 = 512 floats/row
    float4 reg[kRegF4];
    float acc = 0.0f;
    const bool cached = (cols4 <= (int64_t) (kRegF4 * kWarpSize));
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            const float4 v = (c < cols4) ? r[c] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            reg[k] = v;
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) {
            const float4 v = r[c];
            acc += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    }
    acc = wave32_sum(acc);
    const float cols_f = (float) (cols4 << 2);
#if STRATA_EW_DPP_WAVE32
    const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
    const float inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
#else
    float inv = 0.0f;
    if (lane == 0) {
        const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
        inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
    }
    inv = __shfl_sync(kWarpFullMask, inv, 0);
#endif
    if (cached) {
        if (w != nullptr) {
#pragma unroll
            for (int k = 0; k < kRegF4; ++k) {
                if ((int64_t) k * kWarpSize >= cols4) break;
                const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
                if (c < cols4) {
                    const float4 v = reg[k];
                    const float4 wc = __ldg(w + c);
                    r[c] = make_float4((v.x * wc.x) * inv, (v.y * wc.y) * inv, (v.z * wc.z) * inv, (v.w * wc.w) * inv);
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kRegF4; ++k) {
                if ((int64_t) k * kWarpSize >= cols4) break;
                const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
                if (c < cols4) {
                    const float4 v = reg[k];
                    r[c] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                }
            }
        }
    } else if (w != nullptr) {
        for (int64_t c = lane; c < cols4; c += kWarpSize) {
            const float4 v = r[c];
            const float4 wc = __ldg(w + c);
            r[c] = make_float4((v.x * wc.x) * inv, (v.y * wc.y) * inv, (v.z * wc.z) * inv, (v.w * wc.w) * inv);
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) {
            const float4 v = r[c];
            r[c] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
scatter_rows_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows, int64_t w4) {
    const int64_t r = blockIdx.x;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0 || code_bits <= 0 || code_bits > 8 || (8 % code_bits) != 0 || group_elems <= 0) return;
    embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
    if ((h_v & 3) == 0 && is_aligned_f4(alpha, gate, n) && is_aligned_f4(dt, ssm_a, h_v)) {
        const int64_t n4 = n >> 2;
        gdn_gate_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>(
            (const float4*) alpha, (const float4*) dt, (const float4*) ssm_a, (float4*) gate, n4, h_v >> 2);
    } else {
        gdn_gate_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, n, h_v);
    }
    finish_launch("gdn_gate", stream);
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    if (is_aligned_f4(x, x, n)) {
        const int64_t n4 = n >> 2;
        scale_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4, s);
    } else {
        scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    }
    finish_launch("scale_inplace", stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (is_aligned_f4(dst, src, n)) {
        const int64_t n4 = n >> 2;
        add_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    } else {
        add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    }
    finish_launch("add_inplace", stream);
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) y & 7u) == 0u) {
        const int64_t n4 = n >> 2;
        to_f16_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((const float4*) x, (uint2*) y, n4);
    } else {
        to_f16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    }
    finish_launch("f32_to_f16_bulk", stream);
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) y & 7u) == 0u) {
        const int64_t n4 = n >> 2;
        to_bf16_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((const float4*) x, (uint2*) y, n4);
    } else {
        to_bf16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    }
    finish_launch("f32_to_bf16_bulk", stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    const bool fast_act = universal_fused_act_enabled();
    if (is_aligned_f4(x, x, n)) {
        const int64_t n4 = n >> 2;
        if (fast_act) {
            silu_fast_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4);
        } else {
            silu_f4_kernel<<<grid_for(n4), THREADS, 0, (cudaStream_t) stream>>>((float4*) x, n4);
        }
    } else {
        if (fast_act) {
            silu_fast_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
        } else {
            silu_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
        }
    }
    finish_launch("silu_inplace", stream);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1, 1) doorbell_ring_kernel(uint32_t* seq) {
    __threadfence_system();
    doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1, 1)
doorbell_wait_kernel(const volatile uint32_t* flag, const volatile uint32_t* seq) {
    const uint32_t want = *seq;
    while (*flag != want) strata_spin_pause();
    __threadfence_system();
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = const_cast<const float4*>(src)[i];
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                             const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                             const volatile uint32_t* wait_flag = nullptr, uint32_t wait_value = 0) {
    const int row = blockIdx.x;
    __shared__ int hit;
    if (threadIdx.x == 0) {
        if (wait_flag != nullptr) {
#if defined(__HIPCC__) && defined(_WIN32)
            uint32_t tdr_spins = 0;
            while (*wait_flag < wait_value) {
                strata_spin_pause();
                if (++tdr_spins > 60000000u) break;  // Win11 WDDM TDR safety guard (< 2s TdrDelay)
            }
#else
            while (*wait_flag < wait_value) strata_spin_pause();
#endif
            __threadfence_system();
        }
        int h = 0;
        const int c = *count;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit = h;
    }
    __syncthreads();
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = const_cast<const float4*>(sr)[i];
    }
}

void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    require_aligned_f4("scatter_rows_f32", dst, src, width);
    scatter_rows_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width >> 2);
    check_launch("scatter_rows_f32");
}

void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    require_aligned_f4("copy_rows_from_mapped", dst, src, width);
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count);
    check_launch("copy_rows_from_mapped");
}

void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0) return;
    require_aligned_f4("copy_rows_from_mapped_after", dst, src, width);
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count, (const volatile uint32_t*) flag, value);
    check_launch("copy_rows_from_mapped_after");
}

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    require_aligned_f4("copy_from_mapped", dst, src, n);
    const int64_t n4 = n >> 2;
    const int blocks = (int) ((n4 + 255) / 256 < kRx7800XtMaxGrid ? (n4 + 255) / 256 : kRx7800XtMaxGrid);
    copy_from_mapped_kernel<<<blocks, THREADS, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                        float* w_out, uint32_t* seq) {
    if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) x_out & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xo4 = reinterpret_cast<float4*>(x_out);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) xo4[i] = x4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    }
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr && w != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                            float* x_out, int32_t* ids_out, uint32_t* seq) {
    int any_miss = 0;
    if ((int) threadIdx.x < k) {
        const int32_t id = ids[threadIdx.x];
        ids_out[threadIdx.x] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) x_out & 15u) == 0u) {
            const float4* x4 = reinterpret_cast<const float4*>(x);
            float4* xo4 = reinterpret_cast<float4*>(x_out);
            const int n4 = n >> 2;
            for (int i = threadIdx.x; i < n4; i += blockDim.x) xo4[i] = x4[i];
        } else {
            for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        }
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_value_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                              const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                              float* w_out, uint32_t* seq, uint32_t value) {
    if ((n & 3) == 0 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) x_out & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xo4 = reinterpret_cast<float4*>(x_out);
        const int n4 = n >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) xo4[i] = x4[i];
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    }
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr && w != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = value;
        __threadfence_system();
    }
}

void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish: k out of range\n"); std::exit(1); }
    doorbell_publish_value_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq, value);
    check_launch("doorbell_publish_value");
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish: k out of range\n"); std::exit(1); }
    doorbell_publish_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq);
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > 1024) { std::fprintf(stderr, "doorbell_publish_res: k out of range\n"); std::exit(1); }
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, d_res, n_expert, (int) n, (int) k, x_out, ids_out, d_seq);
    check_launch("doorbell_publish_res");
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

struct MappedCopies {
    MappedCopy c[8];
};

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_multi_kernel(MappedCopies a) {
    const MappedCopy c = a.c[blockIdx.y];
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t st = (int64_t) gridDim.x * blockDim.x;
    if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15u) == 0u && ((uintptr_t) c.src & 15u) == 0u) {
        const volatile float4* s = (const volatile float4*) c.src;
        for (int64_t i = i0; i < (c.words >> 2); i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned bx = (unsigned) ((n + 127) / 128 < kRx7800XtMaxGrid ? (n + 127) / 128 : kRx7800XtMaxGrid);
    copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
        dst, (const volatile int32_t*) src, n);
    check_launch("copy_i32_from_mapped");
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    const char* multi_e = std::getenv("STRATA_MTP_MULTI_COPY");
    const bool multi_on = (multi_e == nullptr || multi_e[0] != '0');
    if (!multi_on) {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && is_aligned_f4(c.dst, c.src, c.words)) {
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            } else {
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
            }
        }
        return;
    }
    MappedCopies a{};
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        if (copies[i].words > most) most = copies[i].words;
    }
    const int64_t units = (most + 3) / 4;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
    copy_from_mapped_multi_kernel<<<dim3(bx < 1 ? 1 : bx, (unsigned) n), THREADS, 0, (cudaStream_t) stream>>>(a);
    check_launch("copy_from_mapped_multi");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
    doorbell_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq);
    finish_launch("doorbell_ring", stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    constexpr unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
    if (cols > 256 && universal_fused_act_enabled() && is_aligned_f4(x, w ? w : x, cols)) {
        rms_norm_weighted_f4_kernel<<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
            (float4*) x, (const float4*) w, rows, cols >> 2, eps);
    } else {
        rms_norm_weighted_kernel<<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
            x, w, rows, cols, eps);
    }
    finish_launch("rms_norm_weighted", stream);
}

}  // namespace strata::kernels
