// Arithmetic adapted from gated_delta_net.cu at pinned llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. Only state addressing differs:
// each warp owns one Strata (head,column) and retains its four rows in registers.
// Compile with --use_fast_math to match the pinned CUDA implementation.
//
// PR #19 Wave 3 (W3-02): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// <= 65536 B/CU LDS static check, NaN/Inf/subnormal guards on decay & state, and unified
// step_opt<NAN_GUARD, READONLY> kernel (Delta-KLD = 0, STRATA_HIP_GRAPH=0 safe).
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
constexpr int S = 128;
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "native_gdn is compiled for core/geometry.hpp");

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_gdn RDNA3/RDNA4 path requires Wave32");
#endif

constexpr int kGdnTileCols = 32;
constexpr int kGdnBlockWarps = 8;
constexpr int kGdnBlockThreads = 32 * kGdnBlockWarps;  // 256 (8 Wave32 warps)
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr std::size_t kNativeGdnLdsBytes = (S * (kGdnTileCols + 1) + 2 * S) * sizeof(float);  // 17,920 B (3 blocks/CU)
static_assert(kNativeGdnLdsBytes <= kGfx1101MaxLdsBytes,
              "native_gdn step_opt LDS exceeds gfx1101 65536 B/CU budget");

constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

__device__ __forceinline__ float sanitize_gdn_scalar(float v) {
    if (!isfinite(v) || fabsf(v) < kGdnSubnormalFloor) return 0.0f;
    return v;
}

__device__ __forceinline__ float warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    value += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(value), __float_as_int(value), 0x76543210u, 0xfedcba98u, false, false));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x168, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x164, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x162, 0xF, 0xF, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x161, 0xF, 0xF, true));
    return value;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(kWarpFullMask, value, offset, 32);
    return value;
#endif
}

// Unified GDN recurrence kernel:
//   - NAN_GUARD: guards NaN/Inf/subnormals on decay, state, delta, and output (Delta-KLD = 0 on finite normals).
//   - READONLY: computes output without mutating global recurrent state (for Looped K=2 pass-1 stash).
// R29: Coalesced 32-column LDS-transposed state I/O (100% coalesced 128B global loads/stores, 8x fewer Q/K loads,
// zero LDS bank conflicts via stride 33, bit-exact per-lane arithmetic & warp_sum order).
template <bool NAN_GUARD, bool READONLY>
__global__ void __launch_bounds__(kGdnBlockThreads, 2)
step_opt(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
         const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
         float* __restrict__ output, int h_k, int h_v, float scale) {
    __shared__ __align__(16) float s_tile[S][kGdnTileCols + 1];
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int col_base = blockIdx.z * kGdnTileCols;
    const int q_head = STRATA_GDN_QH(head, h_k, h_v);
    const size_t row_stride = size_t(h_v) * S;
    float* const state_base = state + size_t(head) * S + col_base;

#pragma unroll
    for (int row = warp; row < S; row += kGdnBlockWarps) {
        s_tile[row][lane] = state_base[size_t(row) * row_stride + lane];
    }
    if (warp < 4) {
        const int i = warp * 32 + lane;
        sk[i] = k[q_head * S + i];
        sq[i] = q[q_head * S + i];
    }
    __syncthreads();

    float k_reg[4], q_reg[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int i = r * 32 + lane;
        k_reg[r] = sk[i];
        q_reg[r] = sq[i];
    }
    float g_val = expf(gate[head]);
    if constexpr (NAN_GUARD) g_val = sanitize_gdn_scalar(g_val);
    const float b_val = beta[head];

#pragma unroll
    for (int pass = 0; pass < kGdnTileCols / kGdnBlockWarps; ++pass) {
        const int c = pass * kGdnBlockWarps + warp;
        const int col = col_base + c;
        float s_shard[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sv = s_tile[r * 32 + lane][c];
            if constexpr (NAN_GUARD) sv = sanitize_gdn_scalar(sv);
            s_shard[r] = sv;
        }
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) kv_shard += s_shard[r] * k_reg[r];
        const float kv_col = warp_sum(kv_shard);
        float delta_col = (v[head * S + col] - g_val * kv_col) * b_val;
        if constexpr (NAN_GUARD) delta_col = sanitize_gdn_scalar(delta_col);
        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sn = g_val * s_shard[r] + k_reg[r] * delta_col;
            if constexpr (NAN_GUARD) sn = sanitize_gdn_scalar(sn);
            s_shard[r] = sn;
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_sum(attn_partial);
        if (lane == 0) {
            const float out_val = attn_col * scale;
            output[head * S + col] = (NAN_GUARD && !isfinite(out_val)) ? 0.0f : out_val;
        }
        if constexpr (!READONLY) {
#pragma unroll
            for (int r = 0; r < 4; ++r) s_tile[r * 32 + lane][c] = s_shard[r];
        }
    }

    if constexpr (!READONLY) {
        __syncthreads();
#pragma unroll
        for (int row = warp; row < S; row += kGdnBlockWarps) {
            state_base[size_t(row) * row_stride + lane] = s_tile[row][lane];
        }
    }
}

inline bool shelf_gdn_opt_enabled() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const char* e = std::getenv("STRATA_SHELF_GDN_OPT");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
#else
    return false;
#endif
}

__device__ __forceinline__ float wave32_shfl_lane(float v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(kWarpFullMask, v, src_lane, 32);
#endif
}

// Shelf EXP-11A port for native_gdn_step: register-tiled 128B-aligned float4 recurrence (v32_t128).
// Drops LDS from 17,920 B -> 1,040 B (17.2x reduction), eliminates s_tile LDS transpose round-trip,
// uses 1 STRATA_HIP_LDS_BARRIER() instead of 2 __syncthreads(), and preserves NAN_GUARD & READONLY.
constexpr int kShelfVTile = 32;
constexpr int kShelfV4 = kShelfVTile / 4;          // 8 float4s = 128 B cache line
constexpr int kShelfWarps = 4;
constexpr int kShelfThreads = kShelfWarps * 32;    // 128 threads
constexpr int kShelfRowsPerWave = S / kShelfWarps; // 32 rows/wave
constexpr int kShelfKStride = 32 / kShelfV4;       // 4 rows/wave-step
constexpr int kShelfReps = kShelfRowsPerWave / kShelfKStride;  // 8 float4 regs

struct NativeShelfDecodeLds {
    float4 kv[kShelfWarps][kShelfV4];
    float4 sq[kShelfWarps][kShelfV4];
    float kq[kShelfWarps];
};
static_assert(sizeof(NativeShelfDecodeLds) <= kGfx1101MaxLdsBytes,
              "NativeShelfDecodeLds exceeds gfx1101 65536 B/CU budget");

template <bool NAN_GUARD, bool READONLY>
__global__ void __launch_bounds__(kShelfThreads, 2)
step_shelf_v32_t128(float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
                    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
                    float* __restrict__ output, int h_k, int h_v, float scale) {
    __shared__ __align__(16) NativeShelfDecodeLds lds;
    const int vg = blockIdx.x & 3;
    const int head = blockIdx.x >> 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int lane_v4 = lane & (kShelfV4 - 1);
    const int lane_k = lane / kShelfV4;
    const int v0 = vg * kShelfVTile;
    const int k_wave_base = warp * kShelfRowsPerWave;
    const int q_head = STRATA_GDN_QH(head, h_k, h_v);

    const float kl = __ldg(k + size_t(q_head) * S + k_wave_base + lane);
    const float ql = __ldg(q + size_t(q_head) * S + k_wave_base + lane);
    const float kq_local = warp_sum(kl * ql);

    float* const state_base = state + size_t(head) * S + v0 + lane_v4 * 4;
    const size_t row_stride = size_t(h_v) * S;

    float4 s_reg[kShelfReps];
    float4 kv_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sq_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < kShelfReps; ++r) {
        const int kk = k_wave_base + r * kShelfKStride + lane_k;
        float4 sv = *reinterpret_cast<const float4*>(state_base + size_t(kk) * row_stride);
        if constexpr (NAN_GUARD) {
            sv.x = sanitize_gdn_scalar(sv.x);
            sv.y = sanitize_gdn_scalar(sv.y);
            sv.z = sanitize_gdn_scalar(sv.z);
            sv.w = sanitize_gdn_scalar(sv.w);
        }
        s_reg[r] = sv;
        const int src_lane = r * kShelfKStride + lane_k;
        const float kr = wave32_shfl_lane(kl, src_lane);
        const float qr = wave32_shfl_lane(ql, src_lane);
        kv_acc.x = fmaf(sv.x, kr, kv_acc.x);
        kv_acc.y = fmaf(sv.y, kr, kv_acc.y);
        kv_acc.z = fmaf(sv.z, kr, kv_acc.z);
        kv_acc.w = fmaf(sv.w, kr, kv_acc.w);
        sq_acc.x = fmaf(sv.x, qr, sq_acc.x);
        sq_acc.y = fmaf(sv.y, qr, sq_acc.y);
        sq_acc.z = fmaf(sv.z, qr, sq_acc.z);
        sq_acc.w = fmaf(sv.w, qr, sq_acc.w);
    }

    kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.x);
    kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.y);
    kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.z);
    kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.w);
    sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.x);
    sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.y);
    sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.z);
    sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.w);

    kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.x);
    kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.y);
    kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.z);
    kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.w);
    sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.x);
    sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.y);
    sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.z);
    sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.w);

    if (lane_k == 0) {
        lds.kv[warp][lane_v4] = kv_acc;
        lds.sq[warp][lane_v4] = sq_acc;
    }
    if (lane == 0) {
        lds.kq[warp] = kq_local;
    }
    STRATA_HIP_LDS_BARRIER();

    float4 kv_sum = lds.kv[0][lane_v4];
    float4 sq_sum = lds.sq[0][lane_v4];
    float kq_dot = lds.kq[0];
#pragma unroll
    for (int w = 1; w < kShelfWarps; ++w) {
        const float4 kvw = lds.kv[w][lane_v4];
        const float4 sqw = lds.sq[w][lane_v4];
        kv_sum.x += kvw.x; kv_sum.y += kvw.y; kv_sum.z += kvw.z; kv_sum.w += kvw.w;
        sq_sum.x += sqw.x; sq_sum.y += sqw.y; sq_sum.z += sqw.z; sq_sum.w += sqw.w;
        kq_dot += lds.kq[w];
    }

    float g_val = expf(__ldg(gate + head));
    if constexpr (NAN_GUARD) g_val = sanitize_gdn_scalar(g_val);
    const float b_val = __ldg(beta + head);
    const float4 vv = __ldg(reinterpret_cast<const float4*>(v + size_t(head) * S + v0) + lane_v4);
    float4 delta = make_float4((vv.x - g_val * kv_sum.x) * b_val, (vv.y - g_val * kv_sum.y) * b_val,
                               (vv.z - g_val * kv_sum.z) * b_val, (vv.w - g_val * kv_sum.w) * b_val);
    if constexpr (NAN_GUARD) {
        delta.x = sanitize_gdn_scalar(delta.x);
        delta.y = sanitize_gdn_scalar(delta.y);
        delta.z = sanitize_gdn_scalar(delta.z);
        delta.w = sanitize_gdn_scalar(delta.w);
    }

    if (warp == 0 && lane_k == 0) {
        float4 out4 = make_float4(fmaf(sq_sum.x, g_val, delta.x * kq_dot) * scale,
                                  fmaf(sq_sum.y, g_val, delta.y * kq_dot) * scale,
                                  fmaf(sq_sum.z, g_val, delta.z * kq_dot) * scale,
                                  fmaf(sq_sum.w, g_val, delta.w * kq_dot) * scale);
        if constexpr (NAN_GUARD) {
            if (!isfinite(out4.x)) out4.x = 0.0f;
            if (!isfinite(out4.y)) out4.y = 0.0f;
            if (!isfinite(out4.z)) out4.z = 0.0f;
            if (!isfinite(out4.w)) out4.w = 0.0f;
        }
        reinterpret_cast<float4*>(output + size_t(head) * S + v0)[lane_v4] = out4;
    }

    if constexpr (!READONLY) {
#pragma unroll
        for (int r = 0; r < kShelfReps; ++r) {
            const int kk = k_wave_base + r * kShelfKStride + lane_k;
            const float kr = wave32_shfl_lane(kl, r * kShelfKStride + lane_k);
            float4 s_new = make_float4(fmaf(g_val, s_reg[r].x, kr * delta.x),
                                       fmaf(g_val, s_reg[r].y, kr * delta.y),
                                       fmaf(g_val, s_reg[r].z, kr * delta.z),
                                       fmaf(g_val, s_reg[r].w, kr * delta.w));
            if constexpr (NAN_GUARD) {
                s_new.x = sanitize_gdn_scalar(s_new.x);
                s_new.y = sanitize_gdn_scalar(s_new.y);
                s_new.z = sanitize_gdn_scalar(s_new.z);
                s_new.w = sanitize_gdn_scalar(s_new.w);
            }
            *reinterpret_cast<float4*>(state_base + size_t(kk) * row_stride) = s_new;
        }
    }
}

bool valid_span(const void* pointer, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    return pointer && address % sizeof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}  // namespace

void native_gdn_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_gdn_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_gdn_step(float* state, const float* q, const float* k, const float* v,
                     const float* gate, const float* beta, float* output,
                     const GdnShapes& shape, void* stream) {
    if (!stream || shape.S != S || shape.h_k <= 0 || shape.h_v <= 0 ||
        shape.h_v > 65535 || shape.h_v % shape.h_k != 0)
        throw std::invalid_argument("native GDN requires a stream, S=128 and positive divisible head counts <=65535");
    const size_t state_bytes = size_t(S) * S * size_t(shape.h_v) * sizeof(float);
    const size_t qk_bytes = size_t(S) * size_t(shape.h_k) * sizeof(float);
    const size_t output_bytes = size_t(S) * size_t(shape.h_v) * sizeof(float);
    const size_t head_bytes = size_t(shape.h_v) * sizeof(float);
    if (!valid_span(state, state_bytes) || !valid_span(output, output_bytes) ||
        overlap(state, state_bytes, output, output_bytes))
        throw std::invalid_argument("native GDN requires aligned, disjoint state and output spans");
    const void* inputs[] = {q, k, v, gate, beta};
    const size_t bytes[] = {qk_bytes, qk_bytes, output_bytes, head_bytes, head_bytes};
    for (int i = 0; i < 5; ++i) {
        if (!valid_span(inputs[i], bytes[i]) || overlap(state, state_bytes, inputs[i], bytes[i]) ||
            overlap(output, output_bytes, inputs[i], bytes[i]))
            throw std::invalid_argument("native GDN requires aligned input spans disjoint from state and output");
    }
    const float scale = 1.0f / sqrtf(float(S));
    const char* ng_env = std::getenv("STRATA_GDN_NAN_GUARD");
    const bool nan_guard = (ng_env == nullptr || ng_env[0] != '0' || ng_env[1] != '\0');
    const char* ro_env = std::getenv("STRATA_GDN_READONLY");
    const bool readonly = (ro_env != nullptr && ro_env[0] == '1' && ro_env[1] == '\0');
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(state) | reinterpret_cast<uintptr_t>(v) | reinterpret_cast<uintptr_t>(output)) & 15u) == 0u;
    if (shelf_gdn_opt_enabled() && aligned16) {
        const unsigned shelf_grid = unsigned(shape.h_v) * 4u;
        if (nan_guard && readonly) {
            step_shelf_v32_t128<true, true><<<shelf_grid, kShelfThreads, 0, cs>>>(
                state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else if (nan_guard) {
            step_shelf_v32_t128<true, false><<<shelf_grid, kShelfThreads, 0, cs>>>(
                state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else if (readonly) {
            step_shelf_v32_t128<false, true><<<shelf_grid, kShelfThreads, 0, cs>>>(
                state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else {
            step_shelf_v32_t128<false, false><<<shelf_grid, kShelfThreads, 0, cs>>>(
                state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        }
    } else {
        const dim3 grid(unsigned(shape.h_v), 1, S / kGdnTileCols);
        const dim3 block(32, kGdnBlockWarps);
        if (nan_guard && readonly) {
            step_opt<true, true><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else if (nan_guard) {
            step_opt<true, false><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else if (readonly) {
            step_opt<false, true><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        } else {
            step_opt<false, false><<<grid, block, 0, cs>>>(state, q, k, v, gate, beta, output, int(shape.h_k), int(shape.h_v), scale);
        }
    }
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}  // namespace strata::kernels
