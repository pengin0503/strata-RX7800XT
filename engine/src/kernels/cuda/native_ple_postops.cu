// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu} (MIT License).

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9;
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_ple_postops requires gfx1101 Wave32");
#endif

__device__ __forceinline__ float warp_sum(float x) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    x += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(x), __float_as_int(x), 0x76543210u, 0xfedcba98u, false, false));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x168, 0xF, 0xF, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x164, 0xF, 0xF, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x162, 0xF, 0xF, true));
    x += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), 0x161, 0xF, 0xF, true));
    return x;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffull, x, offset, 32);
    return x;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffffu, x, offset);
    return x;
#endif
}

__device__ __forceinline__ void ple_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Lock-free tri-state env parser via std::strtol (never static const getenv, never atoi(getenv)).
inline int ple_postops_parse_env_value(const char* e) noexcept {
    if (!e || !e[0]) return -1;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        for (; *a && *b; ++a, ++b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a + ('a' - 'A')) : *a;
            if (ca != *b) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on")) return 1;
    if (eq_ci(e, "false") || eq_ci(e, "no") || eq_ci(e, "off")) return 0;
    char* end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end != e && *end == '\0') return (v != 0) ? 1 : 0;
    return -1;
}

inline int ple_postops_cached_env_tristate(std::atomic<int>& slot, const char* name) noexcept {
    int v = slot.load(std::memory_order_relaxed);
    if (v == -2) {
        v = ple_postops_parse_env_value(std::getenv(name));
        slot.store(v, std::memory_order_relaxed);
    }
    return v;
}

// Default ON on gfx1101 / HIP; override with STRATA_GFX11_SAMPLER_PLE_ROOFLINE=0|1.
inline bool ple_postops_roofline_enabled() noexcept {
    static std::atomic<int> cache{-2};
    const int st = ple_postops_cached_env_tristate(cache, "STRATA_GFX11_SAMPLER_PLE_ROOFLINE");
    if (st >= 0) return st == 1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || defined(STRATA_USE_HIP)
    return true;
#else
    return false;
#endif
}

inline bool ple_postops_aligned16(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

inline bool universal_fused_act_enabled() {
    return ple_postops_parse_env_value(std::getenv("STRATA_UNIVERSAL_FUSED_ACT")) == 1;
}

template<bool FastAct>
__device__ __forceinline__ float silu_ple_op(float x) {
    if constexpr (FastAct) {
        if (isnan(x)) return x;
        if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
        if (x >= 88.0f) return x;
        if (x <= -88.0f) return 0.0f;
        return __fdividef(x, 1.0f + __expf(-x));
    } else {
        return x / (1.0f + expf(-x));
    }
}

__device__ __forceinline__ void load_conv_taps(const uint16_t* __restrict__ weights, int c, uint16_t (&w_taps)[4]) {
    if ((reinterpret_cast<uintptr_t>(weights) & 7u) == 0u) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(weights) + c);
        w_taps[0] = static_cast<uint16_t>(w2.x & 0xffffu);
        w_taps[1] = static_cast<uint16_t>(w2.x >> 16);
        w_taps[2] = static_cast<uint16_t>(w2.y & 0xffffu);
        w_taps[3] = static_cast<uint16_t>(w2.y >> 16);
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) w_taps[k] = weights[size_t(c) * 4 + k];
    }
}

__global__ void __launch_bounds__(512, 2) gate_kernel(const float* key, const float* query, float* gate, float scale) {
    // Preserve exact SUM_ROWS sequential lane order and materialized MUL rounding (never dot FMA) without 8-VGPR array.
    constexpr int kLanes = (N + 511) / 512;
    const size_t row_off = size_t(blockIdx.x) * N;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kLanes; ++j) {
        const int d = threadIdx.x + j * 512;
        sum += (d < N) ? __fmul_rn(key[row_off + d], query[row_off + d]) : 0.0f;
    }
    __shared__ __align__(16) float partials[16];
    sum = warp_sum(sum);
    const int lane = threadIdx.x & 31;
    if (!lane) partials[threadIdx.x >> 5] = sum;
    ple_lds_barrier();
    if (threadIdx.x < 32) {
        sum = lane < 16 ? partials[lane] : 0.0f;
        sum = warp_sum(sum);
        if (threadIdx.x == 0) {
            const float s = __fmaf_rn(scale, sum, 0.0f);  // ggml SCALE's zero bias
            const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
            const float sign = float((s > 0.0f) - (s < 0.0f));
            gate[blockIdx.x] = 1.0f / (1.0f + expf(-__fmul_rn(sign, mag)));
        }
    }
}

__global__ void __launch_bounds__(256, 4) broadcast_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < D) {
        const int h = i / N;
        gated[i] = __fmul_rn(value[i - h * N], gate[h]);
    }
}

__global__ void __launch_bounds__(256, 4) broadcast_vec4_kernel(const float4* __restrict__ value4, const float* __restrict__ gate, float4* __restrict__ gated4) {
    constexpr int N4 = (N >= 4) ? (N / 4) : 1, D4 = (D >= 4) ? (D / 4) : 1;
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 < D4) {
        const int h = i4 / N4;
        const float4 v = value4[i4 - h * N4];
        const float g = __ldg(gate + h);
        gated4[i4] = make_float4(__fmul_rn(v.x, g), __fmul_rn(v.y, g), __fmul_rn(v.z, g), __fmul_rn(v.w, g));
    }
}

template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_kernel(const float* __restrict__ history, const float* __restrict__ normalized,
                                    const uint16_t* __restrict__ weights, const float* hidden,
                                    const float* __restrict__ gated, float* __restrict__ conv, float* result) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    uint16_t w_taps[4];
    load_conv_taps(weights, c, w_taps);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float x = k == 3 ? normalized[c] : history[size_t(c) * HISTORY + 3 * k];
        const float term = __fmul_rn(x, __half2float(__ushort_as_half(w_taps[k])));
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = silu_ple_op<FastAct>(sum);
    conv[c] = activation;
    result[c] = __fadd_rn(hidden[c], __fadd_rn(gated[c], activation));
}

// Vectorized 128-bit Wave32 conv+residual kernel (4 channels/thread, zero redundant BF16 casts, Delta-KLD = 0.0).
template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_vec4_wave32_kernel(
    const float* __restrict__ history, const float4* __restrict__ normalized4,
    const uint16_t* __restrict__ weights, const float4* hidden4,
    const float4* __restrict__ gated4, float4* __restrict__ conv4, float4* result4) {
    constexpr int D4 = (D >= 4) ? (D / 4) : 1;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= D4) return;
    const int c0 = c4 << 2;
    const float4 norm_v = __ldg(normalized4 + c4);
    const float4 hid_v = hidden4[c4];
    const float4 gat_v = __ldg(gated4 + c4);
    const float norm_arr[4] = {norm_v.x, norm_v.y, norm_v.z, norm_v.w};
    const float hid_arr[4] = {hid_v.x, hid_v.y, hid_v.z, hid_v.w};
    const float gat_arr[4] = {gat_v.x, gat_v.y, gat_v.z, gat_v.w};
    float act_arr[4];
    float res_arr[4];
#pragma unroll
    for (int lane_c = 0; lane_c < 4; ++lane_c) {
        const int c = c0 + lane_c;
        uint16_t w_taps[4];
        load_conv_taps(weights, c, w_taps);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float x = (k == 3) ? norm_arr[lane_c] : __ldg(history + size_t(c) * HISTORY + 3 * k);
            const float term = __fmul_rn(x, __half2float(__ushort_as_half(w_taps[k])));
            sum = (k == 0) ? term : __fadd_rn(sum, term);
        }
        const float activation = silu_ple_op<FastAct>(sum);
        act_arr[lane_c] = activation;
        res_arr[lane_c] = __fadd_rn(hid_arr[lane_c], __fadd_rn(gat_arr[lane_c], activation));
    }
    conv4[c4] = make_float4(act_arr[0], act_arr[1], act_arr[2], act_arr[3]);
    result4[c4] = make_float4(res_arr[0], res_arr[1], res_arr[2], res_arr[3]);
}

// ---- Batch kernels (T tokens)
__global__ void __launch_bounds__(1024, 1) rms_rep_kernel(const float* input, const float* __restrict__ gamma, float* output) {
    constexpr int BlockSize = 1024;
    constexpr int kRegs = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * N;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * N;
    float vals[kRegs];
    float partial = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        const float value = col < N ? input[col] : 0.0f;
        vals[r] = value;
        partial += value * value;
    }
    __shared__ __align__(16) float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = warp_sum(sums[lane]);
    const float denom = partial / N + NG_RMS_EPS;
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        if (col < N) output[col] = scale * vals[r] * __ldg(gamma + col);
    }
}

// R29: Pair independent key & query RMSNorms into one dim3(rows, 2) launch (doubles CU occupancy, -1 launch).
template <bool RuntimeDiv>
__global__ void __launch_bounds__(1024, 1) rms_rep_pair_kernel(
    const float* key_in, const float* __restrict__ key_gamma, float* key_out,
    const float* q_in, const float* __restrict__ q_gamma, float* q_out,
    int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int kRegs = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const bool is_q = (blockIdx.y != 0);
    const float* input = (is_q ? q_in : key_in) + size_t(blockIdx.x) * N;
    float* output = (is_q ? q_out : key_out) + size_t(blockIdx.x) * N;
    const float* gamma = (is_q ? q_gamma : key_gamma) + size_t(blockIdx.x % H) * N;
    float vals[kRegs];
    float partial = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        const float value = (col < N) ? input[col] : 0.0f;
        vals[r] = value;
        partial += value * value;
    }
    __shared__ __align__(16) float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = warp_sum(sums[lane]);
    const float denom = RuntimeDiv ? (partial / n_cols + epsilon) : (partial / N + NG_RMS_EPS);
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        if (col < N) output[col] = scale * vals[r] * __ldg(gamma + col);
    }
}

// R29: Fuse broadcast (value * gate -> gated) + weighted RMSNorm (gated -> normalized) in registers (-1 launch, -32 KiB readback).
template <bool RuntimeDiv>
__global__ void __launch_bounds__(1024, 1) broadcast_rms_kernel(
    const float* __restrict__ value, const float* __restrict__ gate,
    const float* __restrict__ gamma, float* __restrict__ gated,
    float* __restrict__ normalized, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int kRegs = (N + BlockSize - 1) / BlockSize;
    const int tid = threadIdx.x;
    const int row = int(blockIdx.x);
    const int tok = row / H;
    const int h = row % H;
    const float g = __ldg(gate + row);
    const float* val_row = value + size_t(tok) * N;
    float* gated_row = gated + size_t(row) * N;
    float* norm_row = normalized + size_t(row) * N;
    const float* gam_row = gamma + size_t(h) * N;
    float vals[kRegs];
    float partial = 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        float v = 0.0f;
        if (col < N) {
            v = __fmul_rn(val_row[col], g);
            gated_row[col] = v;
        }
        vals[r] = v;
        partial += v * v;
    }
    __shared__ __align__(16) float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = warp_sum(sums[lane]);
    const float denom = RuntimeDiv ? (partial / n_cols + epsilon) : (partial / N + NG_RMS_EPS);
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
#pragma unroll
    for (int r = 0; r < kRegs; ++r) {
        const int col = tid + r * BlockSize;
        if (col < N) norm_row[col] = scale * vals[r] * __ldg(gam_row + col);
    }
}

// Run-time divisor variant matching weighted_rms_norm<1024> rounding under --use_fast_math.
__global__ void __launch_bounds__(1024, 1) rms_rep_rt_kernel(const float* input, const float* __restrict__ gamma,
                                  float* output, int n_cols, float epsilon) {
    constexpr int BlockSize = 1024;
    constexpr int kRegCap = 4;
    const int tid = threadIdx.x;
    const size_t row_offset = size_t(blockIdx.x) * n_cols;
    input += row_offset;
    output += row_offset;
    gamma += size_t(blockIdx.x % H) * n_cols;
    float vals[kRegCap];
    float partial = 0.0f;
    const bool cached = (n_cols <= BlockSize * kRegCap);
    if (cached) {
#pragma unroll
        for (int r = 0; r < kRegCap; ++r) {
            if (r * BlockSize >= n_cols) break;
            const int col = tid + r * BlockSize;
            const float value = (col < n_cols) ? input[col] : 0.0f;
            vals[r] = value;
            partial += value * value;
        }
    } else {
        for (int col = tid; col < n_cols; col += BlockSize) {
            const float value = input[col];
            partial += value * value;
        }
    }
    __shared__ __align__(16) float sums[32];
    partial = warp_sum(partial);
    const int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = partial;
    ple_lds_barrier();
    partial = warp_sum(sums[lane]);
    const float denom = partial / n_cols + epsilon;
    const float scale = (denom > 0.0f && isfinite(denom)) ? rsqrtf(denom) : 0.0f;
    if (cached) {
#pragma unroll
        for (int r = 0; r < kRegCap; ++r) {
            if (r * BlockSize >= n_cols) break;
            const int col = tid + r * BlockSize;
            if (col < n_cols) output[col] = scale * vals[r] * __ldg(gamma + col);
        }
    } else {
        for (int col = tid; col < n_cols; col += BlockSize) output[col] = scale * input[col] * __ldg(gamma + col);
    }
}

__global__ void __launch_bounds__(256, 4) broadcast_batch_kernel(const float* __restrict__ value, const float* __restrict__ gate, float* __restrict__ gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const size_t t = i / D, d = i - t * D, h = d / N;
    gated[i] = __fmul_rn(value[t * N + (d - h * N)], gate[t * H + h]);
}

__global__ void __launch_bounds__(256, 4) broadcast_batch_vec4_kernel(const float4* __restrict__ value4, const float* __restrict__ gate, float4* __restrict__ gated4, int T) {
    constexpr int N4 = (N >= 4) ? (N / 4) : 1, D4 = (D >= 4) ? (D / 4) : 1;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 >= size_t(T) * D4) return;
    const size_t t = i4 / D4, d4 = i4 - t * D4, h = d4 / N4;
    const float4 v = value4[t * N4 + (d4 - h * N4)];
    const float g = __ldg(gate + (t * H + h));
    gated4[i4] = make_float4(__fmul_rn(v.x, g), __fmul_rn(v.y, g), __fmul_rn(v.z, g), __fmul_rn(v.w, g));
}

template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_batch_kernel(const float* __restrict__ history, const float* __restrict__ normalized, const uint16_t* __restrict__ weights,
                                           float* __restrict__ hidden, const float* __restrict__ gated, int T) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(T) * D) return;
    const int t = int(i / D), c = int(i - size_t(t) * D);
    uint16_t w_taps[4];
    load_conv_taps(weights, c, w_taps);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int p = t - 9 + 3 * k;
        const float x = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (9 + p)];
        const float term = __fmul_rn(x, __half2float(__ushort_as_half(w_taps[k])));
        sum = k == 0 ? term : __fadd_rn(sum, term);
    }
    const float activation = silu_ple_op<FastAct>(sum);
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(gated[i], activation));
}

template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_batch_vec4_wave32_kernel(
    const float* __restrict__ history, const float* __restrict__ normalized,
    const uint16_t* __restrict__ weights, float4* __restrict__ hidden4,
    const float4* __restrict__ gated4, int T) {
    constexpr int D4 = (D >= 4) ? (D / 4) : 1;
    const size_t i4 = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i4 >= size_t(T) * D4) return;
    const int t = int(i4 / D4);
    const int c0 = int(i4 - size_t(t) * D4) << 2;
    const float4 hid_v = hidden4[i4];
    const float4 gat_v = __ldg(gated4 + i4);
    const float hid_arr[4] = {hid_v.x, hid_v.y, hid_v.z, hid_v.w};
    const float gat_arr[4] = {gat_v.x, gat_v.y, gat_v.z, gat_v.w};
    float res_arr[4];
#pragma unroll
    for (int lane_c = 0; lane_c < 4; ++lane_c) {
        const int c = c0 + lane_c;
        uint16_t w_taps[4];
        load_conv_taps(weights, c, w_taps);
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int p = t - 9 + 3 * k;
            const float x = p >= 0 ? __ldg(normalized + size_t(p) * D + c)
                                   : __ldg(history + size_t(c) * HISTORY + (9 + p));
            const float term = __fmul_rn(x, __half2float(__ushort_as_half(w_taps[k])));
            sum = (k == 0) ? term : __fadd_rn(sum, term);
        }
        const float activation = silu_ple_op<FastAct>(sum);
        res_arr[lane_c] = __fadd_rn(hid_arr[lane_c], __fadd_rn(gat_arr[lane_c], activation));
    }
    hidden4[i4] = make_float4(res_arr[0], res_arr[1], res_arr[2], res_arr[3]);
}

__global__ void __launch_bounds__(256, 4) history_batch_kernel(float* __restrict__ history, const float* __restrict__ normalized, int T) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = T - HISTORY + r;
        h[r] = p >= 0 ? normalized[size_t(p) * D + c] : history[size_t(c) * HISTORY + (T + r)];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) history[size_t(c) * HISTORY + r] = h[r];
}

__global__ void __launch_bounds__(256, 4) history_batch_snap_kernel(float* __restrict__ history, const float* __restrict__ normalized, int T, float* __restrict__ snap) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    for (int t = 0; t < T; ++t) {
        float* out = snap + size_t(t) * HISTORY * D + size_t(c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) {
            const int p = r + t + 1 - HISTORY;
            out[r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + t + 1];
        }
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) {
        const int p = r + T - HISTORY;
        history[size_t(c) * HISTORY + r] = p >= 0 ? normalized[size_t(p) * D + c] : h0[r + T];
    }
}

struct Span { const void* p; size_t bytes; size_t alignment; };
bool overlaps(Span a, Span b) {
    const auto x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x < y + b.bytes && y < x + a.bytes;
}
void validate(Span span) {
    const auto p = reinterpret_cast<uintptr_t>(span.p);
    if (!p || p % span.alignment || p > std::numeric_limits<uintptr_t>::max() - span.bytes)
        throw std::invalid_argument("native PLE postops require nonnull aligned bounded spans");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("native PLE postops launch: ") + cudaGetErrorString(error));
}

template<bool Snap>
void native_ple_postops_batch_impl(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gated || !gate ||
        (Snap && !snap) || !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument(Snap ? "native PLE postops batch (snapshots): null input or empty batch"
                                         : "native PLE postops batch: null input or empty batch");
    if (size_t(T) * H > std::numeric_limits<unsigned>::max() ||
        (size_t(T) * D + 255) / 256 > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument(Snap ? "native PLE postops batch (snapshots): batch size overflows grid dimensions"
                                         : "native PLE postops batch: batch size overflows grid dimensions");
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_pair_kernel<Snap><<<dim3(rows, 2), 1024, 0, st>>>(
        key, w.norm_key, key, hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_rms_kernel<Snap><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, gated, query_norm, N, NG_RMS_EPS);
    const bool use_vec4_conv = ple_postops_roofline_enabled() && ((D & 3) == 0) &&
                               ple_postops_aligned16(hidden) && ple_postops_aligned16(gated);
    if (use_vec4_conv) {
        const unsigned blocks4 = unsigned((size_t(T) * (D >> 2) + 255) / 256);
        if (universal_fused_act_enabled())
            conv_residual_batch_vec4_wave32_kernel<true><<<blocks4, 256, 0, st>>>(
                history, query_norm, w.conv1d_f16, reinterpret_cast<float4*>(hidden),
                reinterpret_cast<const float4*>(gated), T);
        else
            conv_residual_batch_vec4_wave32_kernel<false><<<blocks4, 256, 0, st>>>(
                history, query_norm, w.conv1d_f16, reinterpret_cast<float4*>(hidden),
                reinterpret_cast<const float4*>(gated), T);
    } else if (universal_fused_act_enabled()) {
        conv_residual_batch_kernel<true><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    } else {
        conv_residual_batch_kernel<false><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    }
    if constexpr (Snap)
        history_batch_snap_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, snap);
    else
        history_batch_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T);
    launch_check();
}
} // namespace

void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& w, const NativePlePostopsBuffers& b, void* stream) {
    if (!stream) throw std::invalid_argument("native PLE postops require an explicit stream");
    const Span inputs[] = {{projected_key,D*4,4}, {hidden,D*4,4}, {value,N*4,4},
        {history,HISTORY*D*4,4}, {w.norm_key,D*4,4}, {w.norm_query,D*4,4},
        {w.norm_conv,D*4,4}, {w.conv1d_f16,4*D*2,2}};
    const Span outputs[] = {{b.key,D*4,4}, {b.query,D*4,4}, {b.gate,H*4,4},
        {b.gated,D*4,4}, {b.normalized,D*4,4}, {b.conv,D*4,4}, {b.result,D*4,4}};
    for (const auto& span : inputs) validate(span);
    for (const auto& span : outputs) validate(span);
    for (size_t i = 0; i < 7; ++i) {
        for (size_t j = 0; j < 8; ++j)
            if (!(i == 6 && j == 1 && b.result == hidden) && overlaps(outputs[i], inputs[j]))
                throw std::invalid_argument("native PLE postops output overlaps an input or weight");
        for (size_t j = i + 1; j < 7; ++j)
            if (!(i == 1 && j == 4 && b.query == b.normalized) && overlaps(outputs[i], outputs[j]))
                throw std::invalid_argument("native PLE postops writable spans overlap");
    }
    auto st = static_cast<cudaStream_t>(stream);
    rms_rep_pair_kernel<true><<<dim3(H, 2), 1024, 0, st>>>(
        projected_key, w.norm_key, b.key, hidden, w.norm_query, b.query, N, NG_RMS_EPS);
    gate_kernel<<<H, 512, 0, st>>>(b.key, b.query, b.gate, 1.0f / std::sqrt(float(N)));
    broadcast_rms_kernel<true><<<H, 1024, 0, st>>>(
        value, b.gate, w.norm_conv, b.gated, b.normalized, N, NG_RMS_EPS);
    launch_check();
    const bool use_vec4_conv = ple_postops_roofline_enabled() && ((D & 3) == 0) &&
                               ple_postops_aligned16(b.normalized) && ple_postops_aligned16(hidden) &&
                               ple_postops_aligned16(b.gated) && ple_postops_aligned16(b.conv) &&
                               ple_postops_aligned16(b.result);
    if (use_vec4_conv) {
        const unsigned blocks4 = unsigned(((D >> 2) + 255) / 256);
        if (universal_fused_act_enabled())
            conv_residual_vec4_wave32_kernel<true><<<blocks4, 256, 0, st>>>(
                history, reinterpret_cast<const float4*>(b.normalized), w.conv1d_f16,
                reinterpret_cast<const float4*>(hidden), reinterpret_cast<const float4*>(b.gated),
                reinterpret_cast<float4*>(b.conv), reinterpret_cast<float4*>(b.result));
        else
            conv_residual_vec4_wave32_kernel<false><<<blocks4, 256, 0, st>>>(
                history, reinterpret_cast<const float4*>(b.normalized), w.conv1d_f16,
                reinterpret_cast<const float4*>(hidden), reinterpret_cast<const float4*>(b.gated),
                reinterpret_cast<float4*>(b.conv), reinterpret_cast<float4*>(b.result));
    } else if (universal_fused_act_enabled()) {
        conv_residual_kernel<true><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    } else {
        conv_residual_kernel<false><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    }
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    native_ple_postops_batch_impl<false>(key, hidden, value, history, w, query_norm, gated, gate, T, nullptr, stream);
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    native_ple_postops_batch_impl<true>(key, hidden, value, history, w, query_norm, gated, gate, T, snap, stream);
}
} // namespace strata::kernels
