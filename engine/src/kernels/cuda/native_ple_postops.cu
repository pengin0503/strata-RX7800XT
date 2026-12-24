// Arithmetic adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// src/models/qwen4exp.cpp and ggml-cuda/{reduce_rows.cuh,sumrows.cu,unary.cu} (MIT License).

#include "strata/kernels/native_ple_postops.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/native_gr_norm.hpp"
#include "strata/kernels/ngram.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
constexpr int N = strata::core::kCompiledGeometry.n_embd, H = strata::core::kCompiledGeometry.hc, D = N * H, HISTORY = 9, TAP = 4;
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_ple_postops requires gfx1101 Wave32");
#endif

__device__ __forceinline__ float warp_sum(float x) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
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

// Wave s11p37: cache STRATA_UNIVERSAL_FUSED_ACT (0 dynamic toggles in tests).
inline bool universal_fused_act_enabled() {
    static const bool s_on = []() {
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

template<bool FastAct>
__device__ __forceinline__ float silu_ple_op(float x) {
    if (isnan(x)) return x;
    if (!isfinite(x)) return x > 0.0f ? x : 0.0f;
    if (x >= 88.0f) return x;
    if (x <= -88.0f) return 0.0f;
    if constexpr (FastAct) {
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
template <bool RuntimeDiv, bool StoreGated>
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
    float* gated_row = nullptr;
    if constexpr (StoreGated) gated_row = gated + size_t(row) * N;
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
            if constexpr (StoreGated) gated_row[col] = v;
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

// Same as conv_residual_batch_kernel, but reconstructs gated = value * gate in registers instead of
// reading the full T x hc*n_embd scratch. The multiply is the same __fmul_rn, so the output bits match.
template<bool FastAct>
__global__ void __launch_bounds__(256, 4) conv_residual_batch_recompute_kernel(
    const float* __restrict__ history, const float* __restrict__ normalized, const uint16_t* __restrict__ weights,
    float* __restrict__ hidden, const float* __restrict__ value, const float* __restrict__ gate, int T) {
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
    const int h = c / N;
    const float g = __fmul_rn(value[size_t(t) * N + (c - h * N)], __ldg(gate + size_t(t) * H + h));
    const float activation = silu_ple_op<FastAct>(sum);
    hidden[i] = __fadd_rn(hidden[i], __fadd_rn(g, activation));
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
    // Each thread owns one channel. Shift in registers instead of
    // dynamically indexing old history (9 KiB of LDS on gfx1101) and
    // reloading previous normalized tokens for each subsequent snapshot.
    float h[HISTORY]{};
    float* channel = history + size_t(c) * HISTORY;
#pragma unroll
    for (int r = 1; r < HISTORY; ++r) h[r] = channel[r];
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int r = 0; r + 1 < HISTORY; ++r) h[r] = h[r + 1];
        h[HISTORY - 1] = normalized[size_t(t) * D + c];
        float* out = snap + (size_t(t) * D + c) * HISTORY;
#pragma unroll
        for (int r = 0; r < HISTORY; ++r) out[r] = h[r];
    }
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) channel[r] = h[r];
}

// Keep only the row each step discards. The final window history stays in `history`, so the commit side can
// rebuild any accepted prefix from these rows and the final state. `base` is the window-global index of this
// token group's first row; global row 0 has no discarded predecessor to record.
__global__ void __launch_bounds__(256, 4) history_batch_evict_kernel(float* __restrict__ history,
                                                                     const float* __restrict__ normalized, int T,
                                                                     float* __restrict__ evicted, int base) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float h0[HISTORY];
#pragma unroll
    for (int r = 0; r < HISTORY; ++r) h0[r] = history[size_t(c) * HISTORY + r];
    if (evicted != nullptr) {
        for (int t = 0; t < T; ++t) {
            const int global = base + t;
            if (global <= 0) continue;
            const int p = t - HISTORY;
            const float v = p >= 0 ? normalized[size_t(p) * D + c] : h0[t];
            evicted[size_t(global - 1) * D + c] = v;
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
    const size_t t_d_bytes = size_t(T) * D * sizeof(float);
    const size_t t_n_bytes = size_t(T) * N * sizeof(float);
    const size_t t_h_bytes = size_t(T) * H * sizeof(float);
    validate({key, t_d_bytes, 4});
    validate({hidden, t_d_bytes, 4});
    validate({value, t_n_bytes, 4});
    validate({history, size_t(D) * HISTORY * sizeof(float), 4});
    validate({query_norm, t_d_bytes, 4});
    validate({gated, t_d_bytes, 4});
    validate({gate, t_h_bytes, 4});
    if constexpr (Snap) validate({snap, size_t(T) * D * HISTORY * sizeof(float), 4});
    validate({w.norm_key, size_t(N) * sizeof(float), 4});
    validate({w.norm_query, size_t(N) * sizeof(float), 4});
    validate({w.norm_conv, size_t(N) * sizeof(float), 4});
    validate({w.conv1d_f16, size_t(D) * TAP * sizeof(uint16_t), 2});
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_pair_kernel<Snap><<<dim3(rows, 2), 1024, 0, st>>>(
        key, w.norm_key, key, hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_rms_kernel<Snap, true><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, gated, query_norm, N, NG_RMS_EPS);
    if (universal_fused_act_enabled())
        conv_residual_batch_kernel<true><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    else
        conv_residual_batch_kernel<false><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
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
    broadcast_rms_kernel<true, true><<<H, 1024, 0, st>>>(
        value, b.gate, w.norm_conv, b.gated, b.normalized, N, NG_RMS_EPS);
    launch_check();
    if (universal_fused_act_enabled())
        conv_residual_kernel<true><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    else
        conv_residual_kernel<false><<<unsigned((D + 255) / 256), 256, 0, st>>>(history, b.normalized, w.conv1d_f16, hidden, b.gated, b.conv, b.result);
    launch_check();
}

void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream) {
    native_ple_postops_batch_impl<false>(key, hidden, value, history, w, query_norm, gated, gate, T, nullptr, stream);
}

void native_ple_postops_batch_recompute(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                        float* query_norm, float* gate, int T, void* stream) {
    if (!stream || T <= 0 || !key || !hidden || !value || !history || !query_norm || !gate ||
        !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops batch (recomputed gate): null input or empty batch");
    if (size_t(T) * H > std::numeric_limits<unsigned>::max() ||
        (size_t(T) * D + 255) / 256 > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("native PLE postops batch (recomputed gate): batch size overflows grid dimensions");
    const size_t t_d_bytes = size_t(T) * D * sizeof(float);
    const size_t t_n_bytes = size_t(T) * N * sizeof(float);
    const size_t t_h_bytes = size_t(T) * H * sizeof(float);
    validate({key, t_d_bytes, 4});
    validate({hidden, t_d_bytes, 4});
    validate({value, t_n_bytes, 4});
    validate({history, size_t(D) * HISTORY * sizeof(float), 4});
    validate({query_norm, t_d_bytes, 4});
    validate({gate, t_h_bytes, 4});
    validate({w.norm_key, size_t(N) * sizeof(float), 4});
    validate({w.norm_query, size_t(N) * sizeof(float), 4});
    validate({w.norm_conv, size_t(N) * sizeof(float), 4});
    validate({w.conv1d_f16, size_t(D) * TAP * sizeof(uint16_t), 2});
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_pair_kernel<false><<<dim3(rows, 2), 1024, 0, st>>>(
        key, w.norm_key, key, hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_rms_kernel<false, false><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, nullptr, query_norm, N, NG_RMS_EPS);
    if (universal_fused_act_enabled())
        conv_residual_batch_recompute_kernel<true><<<blocks, 256, 0, st>>>(
            history, query_norm, w.conv1d_f16, hidden, value, gate, T);
    else
        conv_residual_batch_recompute_kernel<false><<<blocks, 256, 0, st>>>(
            history, query_norm, w.conv1d_f16, hidden, value, gate, T);
    history_batch_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T);
    launch_check();
}

void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream) {
    native_ple_postops_batch_impl<true>(key, hidden, value, history, w, query_norm, gated, gate, T, snap, stream);
}

void native_ple_postops_batch_evict(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                    float* query_norm, float* gated, float* gate, int T, float* evicted,
                                    int base, void* stream) {
    if (!stream || T <= 0 || base < 0 || base > std::numeric_limits<int>::max() - T ||
        !key || !hidden || !value || !history || !query_norm || !gated || !gate ||
        ((T > 1 || base > 0) && !evicted) || !w.norm_key || !w.norm_query || !w.norm_conv || !w.conv1d_f16)
        throw std::invalid_argument("native PLE postops batch (eviction log): null input, empty batch, or bad base");
    if (size_t(T) * H > std::numeric_limits<unsigned>::max() ||
        (size_t(T) * D + 255) / 256 > std::numeric_limits<unsigned>::max())
        throw std::invalid_argument("native PLE postops batch (eviction log): batch size overflows grid dimensions");
    const size_t t_d_bytes = size_t(T) * D * sizeof(float);
    const size_t t_n_bytes = size_t(T) * N * sizeof(float);
    const size_t t_h_bytes = size_t(T) * H * sizeof(float);
    validate({key, t_d_bytes, 4});
    validate({hidden, t_d_bytes, 4});
    validate({value, t_n_bytes, 4});
    validate({history, size_t(D) * HISTORY * sizeof(float), 4});
    validate({query_norm, t_d_bytes, 4});
    validate({gated, t_d_bytes, 4});
    validate({gate, t_h_bytes, 4});
    if (evicted != nullptr && (T > 1 || base > 0))
        validate({evicted, size_t(base + T - 1) * D * sizeof(float), 4});
    validate({w.norm_key, size_t(N) * sizeof(float), 4});
    validate({w.norm_query, size_t(N) * sizeof(float), 4});
    validate({w.norm_conv, size_t(N) * sizeof(float), 4});
    validate({w.conv1d_f16, size_t(D) * TAP * sizeof(uint16_t), 2});
    auto st = static_cast<cudaStream_t>(stream);
    const unsigned rows = unsigned(size_t(T) * H);
    const unsigned blocks = unsigned((size_t(T) * D + 255) / 256);
    rms_rep_pair_kernel<true><<<dim3(rows, 2), 1024, 0, st>>>(
        key, w.norm_key, key, hidden, w.norm_query, query_norm, N, NG_RMS_EPS);
    gate_kernel<<<rows, 512, 0, st>>>(key, query_norm, gate, 1.0f / std::sqrt(float(N)));
    broadcast_rms_kernel<true, true><<<rows, 1024, 0, st>>>(
        value, gate, w.norm_conv, gated, query_norm, N, NG_RMS_EPS);
    if (universal_fused_act_enabled())
        conv_residual_batch_kernel<true><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    else
        conv_residual_batch_kernel<false><<<blocks, 256, 0, st>>>(history, query_norm, w.conv1d_f16, hidden, gated, T);
    history_batch_evict_kernel<<<unsigned((D + 255) / 256), 256, 0, st>>>(history, query_norm, T, evicted, base);
    launch_check();
}
} // namespace strata::kernels
