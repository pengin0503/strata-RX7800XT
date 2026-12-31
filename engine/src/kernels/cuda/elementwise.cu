// src/kernels/cuda/elementwise.cu - P2.S5 + PR #19 W2-04: Wave32-tuned glue kernels.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/element_launch_geometry.hpp"
#include "strata/kernels/mapped_copy_grid.hpp"
#include "strata/kernels/swift_verify_positions.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/dp4a.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <climits>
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
constexpr int kRx7800XtMaxGrid = 120;  // 2 workgroups/CU across 60 CUs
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

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32))
#define STRATA_EW_DPP_WAVE32 1
#else
#define STRATA_EW_DPP_WAVE32 0
#endif


__device__ __forceinline__ float wave32_sum(float v) {
#if STRATA_EW_DPP_WAVE32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off);
    return v;
#endif
}

__device__ __forceinline__ void doorbell_signal_seq(uint32_t* seq) {
    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: on RDNA3/4 flush volatile doorbell past L2/MALL to host
    __threadfence_system();
#endif
}

__device__ __forceinline__ void copy_vec_block(const float* __restrict__ x, float* x_out, int n) {
    if (n >= 4 && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) x_out & 15u) == 0u) {
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float4* xo4 = reinterpret_cast<float4*>(x_out);
        const int n4 = n >> 2;
        for (int64_t i = threadIdx.x; i < n4; i += blockDim.x) xo4[i] = x4[i];
        const int tail0 = n4 << 2;
        for (int64_t i = int64_t(tail0) + threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    } else {
        for (int64_t i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    }
}

inline bool ptrs_aligned_16(const void* a, const void* b) {
    return a != nullptr && b != nullptr && ((uintptr_t) a & 15u) == 0u && ((uintptr_t) b & 15u) == 0u;
}

inline bool is_aligned_f4(const void* a, const void* b, int64_t n) {
    return (n & 3) == 0 && ptrs_aligned_16(a, b);
}

inline void require_f32(const char* what, const void* a, const void* b) {
    if (!a || !b || ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u)) {
        std::fprintf(stderr, "%s: expected nonnull 4-byte-aligned pointers\n", what);
        std::exit(1);
    }
}

inline unsigned grid_for(int64_t n, int threads = THREADS) {
    const unsigned blocks = element_grid(n, threads);
    if (!blocks) {
        std::fprintf(stderr, "elementwise: grid out of range\n");
        std::exit(1);
    }
    return (unsigned) blocks;
}
inline unsigned capped_grid(int64_t n, int threads, int cap = kRx7800XtMaxGrid) {
    const int64_t blocks = n > 0 ? (n - 1) / threads + 1 : 1;
    return unsigned(blocks < cap ? blocks : cap);
}

inline void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline void finish_launch(const char* what, void* stream) {
    check_launch(what);
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

inline bool universal_fused_act_enabled() {
    const bool s_on = [] {
        const char* e = std::getenv("STRATA_UNIVERSAL_FUSED_ACT");
        if (!e || !e[0]) return false;
        auto eq_ci = [](const char* a, const char* b) {
            for (; *a && *b; ++a, ++b) {
                const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
                if (ca != *b) return false;
            }
            return *a == '\0' && *b == '\0';
        };
        return eq_ci(e, "1") || eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on");
    }();
    return s_on;
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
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

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
embedding_gather_f4_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                           const float* __restrict__ offsets, int64_t n, int code_bits, int code_bias,
                           int group_elems, float* __restrict__ out) {
    const int64_t n4 = n >> 2;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 < n4) {
        const int64_t base = i4 << 2;
        const int64_t group = base / group_elems;
        const float sc = __ldg(scales + group);
        const float off = offsets ? __ldg(offsets + group) : 0.0f;
        int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
        if (code_bits == 4) {
            const uint8_t b0 = __ldg(codes + (i4 << 1));
            const uint8_t b1 = __ldg(codes + (i4 << 1) + 1);
            c0 = b0 & 0x0F;
            c1 = b0 >> 4;
            c2 = b1 & 0x0F;
            c3 = b1 >> 4;
        } else if (code_bits == 2) {
            const uint8_t b0 = __ldg(codes + i4);
            c0 = b0 & 3;
            c1 = (b0 >> 2) & 3;
            c2 = (b0 >> 4) & 3;
            c3 = (b0 >> 6) & 3;
        } else if (code_bits == 8) {
            c0 = __ldg(codes + base);
            c1 = __ldg(codes + base + 1);
            c2 = __ldg(codes + base + 2);
            c3 = __ldg(codes + base + 3);
        } else {
            const uint8_t b0 = __ldg(codes + (i4 >> 1));
            const int sh = (int) ((i4 & 1) << 2);
            c0 = (b0 >> sh) & 1;
            c1 = (b0 >> (sh + 1)) & 1;
            c2 = (b0 >> (sh + 2)) & 1;
            c3 = (b0 >> (sh + 3)) & 1;
        }
        reinterpret_cast<float4*>(out)[i4] = make_float4(
            __fadd_rn(__fmul_rn((float) (c0 + code_bias), sc), off),
            __fadd_rn(__fmul_rn((float) (c1 + code_bias), sc), off),
            __fadd_rn(__fmul_rn((float) (c2 + code_bias), sc), off),
            __fadd_rn(__fmul_rn((float) (c3 + code_bias), sc), off));
    } else if (i4 == n4) {
        const int per_byte = 8 / code_bits;
        const unsigned mask = (1u << code_bits) - 1u;
        for (int64_t j = n4 << 2; j < n; ++j) {
            const int code = (__ldg(codes + j / per_byte) >> ((j % per_byte) * code_bits)) & mask;
            const int64_t group = j / group_elems;
            const float product = __fmul_rn((float) (code + code_bias), __ldg(scales + group));
            out[j] = __fadd_rn(product, offsets ? __ldg(offsets + group) : 0.0f);
        }
    }
}

__device__ __forceinline__ float softplus_dev(float x) {
    if (isnan(x)) return x;
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    return x > 20.0f ? x : log1pf(expf(x));
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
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
    const float4 a = alpha[i], d = __ldg(dt + h), s = __ldg(ssm_a + h);
    gate[i] = make_float4(softplus_dev(a.x + d.x) * s.x, softplus_dev(a.y + d.y) * s.y,
                          softplus_dev(a.z + d.z) * s.z, softplus_dev(a.w + d.w) * s.w);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
scale_f4_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* x4 = reinterpret_cast<float4*>(x);
        float4 v = x4[i];
        v.x *= s; v.y *= s; v.z *= s; v.w *= s;
        x4[i] = v;
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) x[j] *= s;
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
add_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
add_f4_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* d4 = reinterpret_cast<float4*>(dst);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        float4 d = d4[i];
        const float4 s = s4[i];
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        d4[i] = d;
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) dst[j] += src[j];
    }
}

template <bool Bf16>
__device__ __forceinline__ uint16_t convert_half16(float v) {
    if constexpr (Bf16) return bf16_from_f32(v);
    else return f16_from_f32(v);
}

template <bool Bf16>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_half16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = convert_half16<Bf16>(x[i]);
}

template <bool Bf16>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
to_half16_f4_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        const float4 v = reinterpret_cast<const float4*>(x)[i];
        reinterpret_cast<uint2*>(y)[i] = make_uint2(
            (uint32_t) convert_half16<Bf16>(v.x) | ((uint32_t) convert_half16<Bf16>(v.y) << 16),
            (uint32_t) convert_half16<Bf16>(v.z) | ((uint32_t) convert_half16<Bf16>(v.w) << 16));
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) y[j] = convert_half16<Bf16>(x[j]);
    }
}

template <bool Fast>
__device__ __forceinline__ float silu_op(float v) {
    if constexpr (Fast) {
        if (isnan(v)) return v;
        if (!isfinite(v)) return v > 0.0f ? v : 0.0f;
        if (v >= 88.0f) return v;
        if (v <= -88.0f) return 0.0f;
        return __fdividef(v, 1.0f + __expf(-v));
    } else {
        // Wave s11p35: Pure-FP32 clamped expf (zero FP64 on RDNA3; identical precision for |v| <= 88).
        if (isnan(v)) return v;
        if (!isfinite(v)) return v > 0.0f ? v : 0.0f;
        if (v >= 88.0f) return v;
        if (v <= -88.0f) return 0.0f;
        return v / (1.0f + expf(-v));
    }
}

template <bool Fast>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, Fast ? 4 : 2)
silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = silu_op<Fast>(x[i]);
}

template <bool Fast>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, Fast ? 4 : 2)
silu_f4_kernel(float* __restrict__ x, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        float4* x4 = reinterpret_cast<float4*>(x);
        const float4 v = x4[i];
        x4[i] = make_float4(silu_op<Fast>(v.x), silu_op<Fast>(v.y), silu_op<Fast>(v.z), silu_op<Fast>(v.w));
    } else if (i == n4) {
        for (int64_t j = n4 << 2; j < n; ++j) x[j] = silu_op<Fast>(x[j]);
    }
}

__device__ __forceinline__ float rms_inv_from_acc(float acc, float cols_f, float eps, int lane) {
    acc = wave32_sum(acc);
#if STRATA_EW_DPP_WAVE32
    (void) lane;
    const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
    return (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
#else
    float inv = 0.0f;
    if (lane == 0) {
        const float mean_sq = acc / cols_f + (eps > 0.0f ? eps : 0.0f);
        inv = (mean_sq > 0.0f && isfinite(mean_sq)) ? rsqrtf(mean_sq) : 0.0f;
    }
    return __shfl_sync(kWarpFullMask, inv, 0);
#endif
}

template<int RegCap=8>
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                         int64_t cols, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float* r = x + row * cols;
    constexpr int kRegCap = RegCap;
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
    const float inv = rms_inv_from_acc(acc, (float) cols, eps, lane);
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

__device__ __forceinline__ float4 rms_scale_f4(float4 v, const float4* __restrict__ w, int64_t c, float inv) {
    if (w != nullptr) {
        const float4 wc = __ldg(w + c);
        return make_float4((v.x * wc.x) * inv, (v.y * wc.y) * inv, (v.z * wc.z) * inv, (v.w * wc.w) * inv);
    }
    return make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

template<int RegF4=4>
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
rms_norm_weighted_f4_kernel(float4* __restrict__ x, const float4* __restrict__ w, int64_t rows,
                            int64_t cols4, float eps) {
    const int lane = (int) (threadIdx.x & (kWarpSize - 1));
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float4* r = x + row * cols4;
    constexpr int kRegF4 = RegF4;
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
    const float inv = rms_inv_from_acc(acc, (float) (cols4 << 2), eps, lane);
    if (cached) {
#pragma unroll
        for (int k = 0; k < kRegF4; ++k) {
            if ((int64_t) k * kWarpSize >= cols4) break;
            const int64_t c = (int64_t) lane + (int64_t) k * kWarpSize;
            if (c < cols4) r[c] = rms_scale_f4(reg[k], w, c, inv);
        }
    } else {
        for (int64_t c = lane; c < cols4; c += kWarpSize) r[c] = rms_scale_f4(r[c], w, c, inv);
    }
}

template<class Word>
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
scatter_rows_kernel(const Word* __restrict__ src, Word* dst, const int32_t* __restrict__ rows, int64_t w4) {
    const int64_t r = blockIdx.x;
    const Word* s = src + r * w4;
    Word* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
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

template<class Word>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_kernel(Word* __restrict__ dst, const volatile Word* src, int64_t words) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < words; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = const_cast<const Word*>(src)[i];
}

template <bool MaskHits, class Word = float4>
__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_rows_from_mapped_kernel(Word* __restrict__ dst, const volatile Word* src, int64_t row4,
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
        if constexpr (MaskHits) {
            const int c = *count;
            for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        }
        hit = h;
    }
    __syncthreads();  // Full VMEM/system-fence visibility required before reading host-mapped src
    Word* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = Word{};
    } else {
        const volatile Word* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x)
            d[i] = const_cast<const Word*>(sr)[i];
    }
}

template <bool ExplicitValue>
__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                        float* w_out, uint32_t* seq, uint32_t value) {
    copy_vec_block(x, x_out, n);
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        ids_out[i] = ids[i];
        if (w_out != nullptr && w != nullptr) w_out[i] = w[i];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if constexpr (ExplicitValue) {
            *(volatile uint32_t*) seq = value;
            __threadfence_system();
        } else {
            doorbell_signal_seq(seq);
        }
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(1024, 1)
doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                            float* x_out, int32_t* ids_out, uint32_t* seq) {
    int any_miss = 0;
    for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
        const int32_t id = ids[i];
        ids_out[i] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        copy_vec_block(x, x_out, n);
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) doorbell_signal_seq(seq);
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(128, 4)
copy_i32_from_mapped_u4_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    const int64_t n4 = n >> 2;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const volatile uint4* s4 = reinterpret_cast<const volatile uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(dst);
    for (int64_t i = tid; i < n4; i += stride) d4[i] = const_cast<const uint4*>(s4)[i];
    const int64_t tail0 = n4 << 2;
    for (int64_t i = tail0 + tid; i < n; i += stride) dst[i] = src[i];
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
__global__ void STRATA_EW_LAUNCH_BOUNDS(32, 4)
copy_swift_verify_packet_kernel(SwiftVerifyPositions layout,
                               int32_t* tok, const volatile int32_t* mapped_tok,
                               int32_t* step, const volatile int32_t* mapped_step, int32_t* pos) {
    static_assert(kStepCount == 4 && kStepPos == 0);
    const int row = blockIdx.x, lane = threadIdx.x;
    const int off = row * kStepCount + lane;
    const int32_t word = lane < kStepCount ? mapped_step[off] : 0;
    if (lane < kStepCount) step[off] = word;
    if (lane == 0 && tok) tok[row] = mapped_tok[row];
    const int32_t cell = __shfl_sync(kWarpFullMask, word, 0);
    layout.write(pos, row, lane, cell);
}
#endif

struct MappedCopies { MappedCopy c[8]; };

__device__ __forceinline__ void copy_mapped_range(MappedCopy c, int64_t i0, int64_t st) {
    if (c.words >= 4 && ((uintptr_t) c.dst & 15u) == 0u && ((uintptr_t) c.src & 15u) == 0u) {
        const volatile float4* s = (const volatile float4*) c.src;
        const int64_t n4 = c.words >> 2;
        for (int64_t i = i0; i < n4; i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
        const int64_t tail0 = n4 << 2;
        if (tail0 < c.words) {
            const volatile int32_t* stail = (const volatile int32_t*) c.src;
            for (int64_t i = tail0 + i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = stail[i];
        }
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_packed_kernel(MappedCopies a, MappedCopyGrid g) {
    unsigned slot = 0;
    while (slot < 7 && blockIdx.x >= g.end[slot]) ++slot;
    const unsigned first = slot ? g.end[slot - 1] : 0;
    const int64_t i0 = (int64_t) (blockIdx.x - first) * blockDim.x + threadIdx.x;
    const int64_t st = (int64_t) (g.end[slot] - first) * blockDim.x;
    copy_mapped_range(a.c[slot], i0, st);
}

template <bool Compact>
__global__ void STRATA_EW_LAUNCH_BOUNDS(THREADS, 4)
copy_from_mapped_multi_kernel(MappedCopies a, MappedGrid grid) {
    MappedGrid::Slice slice{(int) blockIdx.y, (int) blockIdx.x, (int) gridDim.x};
    if constexpr (Compact) slice = grid.locate((int) blockIdx.x);
    const MappedCopy c = a.c[slice.copy];
    copy_mapped_range(c, (int64_t) slice.local * blockDim.x + threadIdx.x,
                      (int64_t) slice.width * blockDim.x);
}

template <bool Bf16>
void f32_to_half16_bulk_impl(const char* what, const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0 || !x || !y) return;
    if (n >= 4 && x != nullptr && y != nullptr && ((uintptr_t) x & 15u) == 0u && ((uintptr_t) y & 7u) == 0u) {
        const int64_t work = (n >> 2) + ((n & 3) ? 1 : 0);
        to_half16_f4_kernel<Bf16><<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    } else {
        to_half16_kernel<Bf16><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    }
    finish_launch(what, stream);
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0 || !codes || !scales || !out || code_bits <= 0 || code_bits > 8 || (8 % code_bits) != 0 || group_elems <= 0) return;
    if (n >= 4 && out != nullptr && ((uintptr_t) out & 15u) == 0u && (group_elems & 3) == 0) {
        const int64_t work = (n >> 2) + ((n & 3) ? 1 : 0);
        embedding_gather_f4_kernel<<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(
            codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    } else {
        embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
            codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    }
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0 || !alpha || !dt || !ssm_a || !gate) return;
    const int64_t n = positive_product(n_tokens, h_v);
    if (!n) {
        std::fprintf(stderr, "gdn_gate: element count overflow\n");
        std::exit(1);
    }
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
    if (n <= 0 || !x) return;
    if (n >= 4 && ptrs_aligned_16(x, x)) {
        const int64_t work = (n >> 2) + ((n & 3) ? 1 : 0);
        scale_f4_kernel<<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    } else {
        scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    }
    finish_launch("scale_inplace", stream);
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0 || !dst || !src) return;
    if (n >= 4 && ptrs_aligned_16(dst, src)) {
        const int64_t work = (n >> 2) + ((n & 3) ? 1 : 0);
        add_f4_kernel<<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    } else {
        add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    }
    finish_launch("add_inplace", stream);
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    f32_to_half16_bulk_impl<false>("f32_to_f16_bulk", x, y, n, stream);
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    f32_to_half16_bulk_impl<true>("f32_to_bf16_bulk", x, y, n, stream);
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0 || !x) return;
    const bool fast_act = universal_fused_act_enabled();
    if (n >= 4 && ptrs_aligned_16(x, x)) {
        const int64_t work = (n >> 2) + ((n & 3) ? 1 : 0);
        if (fast_act) silu_f4_kernel<true><<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(x, n);
        else silu_f4_kernel<false><<<grid_for(work), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    } else {
        if (fast_act) silu_kernel<true><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
        else silu_kernel<false><<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    }
    finish_launch("silu_inplace", stream);
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0 || width <= 0) return;
    if (rows == nullptr) { std::fprintf(stderr, "scatter_rows_f32: null rows\n"); std::exit(1); }
    require_f32("scatter_rows_f32", dst, src);
    const unsigned grid = grid_for(n, 1);
    if (is_aligned_f4(dst, src, width))
        scatter_rows_kernel<float4><<<grid, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width >> 2);
    else
        scatter_rows_kernel<float><<<grid, 128, 0, (cudaStream_t) stream>>>(src, dst, rows, width);
    check_launch("scatter_rows_f32");
}

void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0 || width <= 0 || !hit_rows || !count) return;
    require_f32("copy_rows_from_mapped", dst, src);
    const unsigned grid = grid_for(rows, 1);
    if (is_aligned_f4(dst, src, width))
        copy_rows_from_mapped_kernel<true, float4><<<grid, 128, 0, (cudaStream_t) stream>>>(
            (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count);
    else
        copy_rows_from_mapped_kernel<true, float><<<grid, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile float*) src, width, hit_rows, count);
    check_launch("copy_rows_from_mapped");
}

void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0 || width <= 0 || !hit_rows || !count) return;
    require_f32("copy_rows_from_mapped_after", dst, src);
    const unsigned grid = grid_for(rows, 1);
    if (is_aligned_f4(dst, src, width))
        copy_rows_from_mapped_kernel<true, float4><<<grid, 128, 0, (cudaStream_t) stream>>>(
            (float4*) dst, (const volatile float4*) src, width >> 2, hit_rows, count, (const volatile uint32_t*) flag, value);
    else
        copy_rows_from_mapped_kernel<true, float><<<grid, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile float*) src, width, hit_rows, count, (const volatile uint32_t*) flag, value);
    check_launch("copy_rows_from_mapped_after");
}

void copy_unmasked_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src,
                                         int64_t rows, int64_t width, void* stream) {
    if (rows <= 0 || width <= 0) return;
    require_f32("copy_unmasked_rows_from_mapped_after", dst, src);
    const unsigned grid = grid_for(rows, 1);
    if (is_aligned_f4(dst, src, width))
        copy_rows_from_mapped_kernel<false, float4><<<grid, 128, 0, (cudaStream_t) stream>>>(
            (float4*) dst, (const volatile float4*) src, width >> 2, nullptr, nullptr, (const volatile uint32_t*) flag, value);
    else
        copy_rows_from_mapped_kernel<false, float><<<grid, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile float*) src, width, nullptr, nullptr, (const volatile uint32_t*) flag, value);
    check_launch("copy_unmasked_rows_from_mapped_after");
}

void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    require_f32("copy_from_mapped", dst, src);
    if (!is_aligned_f4(dst, src, n)) {
        copy_from_mapped_kernel<float><<<capped_grid(n, THREADS), THREADS, 0, (cudaStream_t) stream>>>(
            dst, (const volatile float*) src, n);
        check_launch("copy_from_mapped scalar");
        return;
    }
    const int64_t n4 = n >> 2;
    const unsigned blocks = capped_grid(n4, THREADS);
    copy_from_mapped_kernel<float4><<<blocks, THREADS, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k < 0 || k > INT_MAX || n < 0 || n > INT_MAX || !d_seq || (n > 0 && (!x || !x_out)) || (k > 0 && (!ids || !ids_out))) { std::fprintf(stderr, "doorbell_publish: invalid arguments\n"); std::exit(1); }
    doorbell_publish_kernel<true><<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq, value);
    check_launch("doorbell_publish_value");
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > INT_MAX || n < 0 || n > INT_MAX || !d_seq || (n > 0 && (!x || !x_out)) || (k > 0 && (!ids || !ids_out))) { std::fprintf(stderr, "doorbell_publish: invalid arguments\n"); std::exit(1); }
    doorbell_publish_kernel<false><<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, weights, (int) n, (int) k, x_out, ids_out, weights_out, d_seq, 0u);
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k < 0 || k > INT_MAX || n < 0 || n > INT_MAX || !d_seq || (n > 0 && (!x || !x_out)) || (k > 0 && (!ids || !ids_out))) { std::fprintf(stderr, "doorbell_publish_res: invalid arguments\n"); std::exit(1); }
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(
        x, ids, d_res, n_expert, (int) n, (int) k, x_out, ids_out, d_seq);
    check_launch("doorbell_publish_res");
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n >= 4 && ptrs_aligned_16(dst, src)) {
        const int64_t n4 = (n - 1) / 4 + 1;
        const unsigned bx = capped_grid(n4, 128);
        copy_i32_from_mapped_u4_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile int32_t*) src, n);
    } else {
        const unsigned bx = capped_grid(n, 128);
        copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
            dst, (const volatile int32_t*) src, n);
    }
    check_launch("copy_i32_from_mapped");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
void copy_swift_verify_packet(int rows, int pitch, int32_t* tok, const int32_t* mapped_tok,
                              int32_t* step, const int32_t* mapped_step, int32_t* pos, void* stream) {
    if (rows <= 0 || rows > pitch || pitch > 32 || (tok && !mapped_tok) || !step || !mapped_step || !pos) {
        std::fprintf(stderr, "copy_swift_verify_packet: bad staging arguments\n");
        std::exit(1);
    }
    copy_swift_verify_packet_kernel<<<(unsigned) rows, 32, 0, (cudaStream_t) stream>>>(
        {pitch}, tok, mapped_tok, step, mapped_step, pos);
    check_launch("copy_swift_verify_packet");
}
#endif

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0 || copies == nullptr) return;
    // Validate before any launch, including when a longer list is split across
    // several argument packets. A caller may supply arbitrary copy count.
    for (int i = 0; i < n; ++i) {
        if (copies[i].words < 0 || (copies[i].words > 0 &&
            (!copies[i].dst || !copies[i].src))) {
            std::fprintf(stderr, "copy_from_mapped_multi: invalid copy span\n");
            std::exit(1);
        }
    }
    if (n > 8) {
        for (int i = 0; i < n;) {
            const int chunk = n - i < 8 ? n - i : 8;
            copy_from_mapped_multi(copies + i, chunk, stream);
            i += chunk;
        }
        return;
    }
    const bool s_disable_multi = [] {
        const char* multi_e = std::getenv("STRATA_MTP_MULTI_COPY");
        return multi_e != nullptr && multi_e[0] == '0';
    }();
    if (s_disable_multi) {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && is_aligned_f4(c.dst, c.src, c.words))
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            else
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
        }
        return;
    }
    MappedCopies a{};
    MappedGrid grid{};
    int widest = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        const int start = grid.total;
        grid.add(i, copies[i].words);
        if (grid.total - start > widest) widest = grid.total - start;
    }
    if (!grid.total) return;
    const bool s_packed = [] {
        const char* packed = std::getenv("STRATA_MTP_MULTI_COPY_PACK_GRID");
        return packed != nullptr && packed[0] == '1' && packed[1] == '\0';
    }();
    if (s_packed) {
        int64_t most = 0;
        for (int i = 0; i < n; ++i)
            if (copies[i].words > most) most = copies[i].words;
        const int64_t units = most > 0 ? (most - 1) / 4 + 1 : 0;
        const unsigned bx = capped_grid(units, THREADS, 32);
        const unsigned legacy_blocks = (bx < 1 ? 1 : bx) * (unsigned) n;
        const MappedCopyGrid g = mapped_copy_grid(copies, n, THREADS);
        if (g.blocks && g.blocks < legacy_blocks) {
            copy_from_mapped_packed_kernel<<<g.blocks, THREADS, 0, (cudaStream_t) stream>>>(a, g);
            check_launch("copy_from_mapped_packed");
            return;
        }
    }
    // Keep the direct 2-D dispatch for equal sizes, especially tiny inputs.
    if (grid.total == widest * n)
        copy_from_mapped_multi_kernel<false><<<dim3(widest, n), THREADS, 0, (cudaStream_t) stream>>>(a, grid);
    else
        copy_from_mapped_multi_kernel<true><<<grid.total, THREADS, 0, (cudaStream_t) stream>>>(a, grid);
    check_launch("copy_from_mapped_multi");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
    doorbell_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq);
    finish_launch("doorbell_ring", stream);
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0 || !x) return;
    const size_t xb=contiguous_span_bytes(rows,cols,sizeof(float)), wb=contiguous_span_bytes(1,cols,sizeof(float));
    if(!xb || !wb || xb>UINTPTR_MAX-uintptr_t(x) || (w && wb>UINTPTR_MAX-uintptr_t(w))) {
        std::fprintf(stderr,"rms_norm_weighted: overflowing row span\n"); std::exit(1);
    }
    const char* env=std::getenv("STRATA_RMS_LONG_REG_CACHE");
    const bool cache=env && env[0]=='1' && env[1]=='\0';
    constexpr unsigned warps_per_block = 4;
    const unsigned grid = grid_for(rows, warps_per_block);
    if (cols > 256 && universal_fused_act_enabled() && is_aligned_f4(x, w ? w : x, cols)) {
        if(cache && cols>512 && cols<=2048)
            rms_norm_weighted_f4_kernel<16><<<grid,warps_per_block*kWarpSize,0,(cudaStream_t)stream>>>((float4*)x,(const float4*)w,rows,cols>>2,eps);
        else
            rms_norm_weighted_f4_kernel<4><<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(
                (float4*) x, (const float4*) w, rows, cols >> 2, eps);
    } else {
        if(cache && cols>256 && cols<=512)
            rms_norm_weighted_kernel<16><<<grid,warps_per_block*kWarpSize,0,(cudaStream_t)stream>>>(x,w,rows,cols,eps);
        else if(cache && cols>512 && cols<=1024)
            rms_norm_weighted_kernel<32><<<grid,warps_per_block*kWarpSize,0,(cudaStream_t)stream>>>(x,w,rows,cols,eps);
        else
            rms_norm_weighted_kernel<8><<<grid, warps_per_block * kWarpSize, 0, (cudaStream_t) stream>>>(x,w,rows,cols,eps);
    }
    finish_launch("rms_norm_weighted", stream);
}

}  // namespace strata::kernels
