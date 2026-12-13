// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
//
// PR #19 Wave 3 (W3-02): ROCm 10.2 64-bit kWarpFullMask, gfx1101 Wave32 __launch_bounds__,
// <= 65536 B/CU LDS static checks, and deduplicated single/multi-token combine dispatch
// (Delta-KLD = 0, STRATA_HIP_GRAPH=0 safe).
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
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/core/geometry.hpp"
#include <cuda_runtime.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace strata::kernels {
namespace {
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // 10 for Flash-Next: the combine kernels below are written for exactly this many ranks (<= 16: the hit mask is an int)
static_assert(KU >= 1 && KU <= 16, "native_moe: top-k must be 1..16");
std::atomic<bool> enabled{false};

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_moe RDNA3/RDNA4 path requires Wave32");
#endif

constexpr int kMoeScalarThreads = 256;  // 8 Wave32 warps per block
constexpr int kMoeVec4Threads = 128;    // 4 Wave32 warps per block
#if defined(__HIP_PLATFORM_AMD__)
constexpr int kMoeVec4MinBlocks = 4;
#else
constexpr int kMoeVec4MinBlocks = 2;
#endif
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

__device__ __forceinline__ void moe_sync_lds() {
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

inline bool decoupled_skip_zero_enabled() {
    const char* v = std::getenv("STRATA_MOE_DECOUPLED_K1");
    return v != nullptr && std::atoi(v) > 0;
}

inline bool is_vec4_combine_eligible(const float* parts, const float* shared, const float* output,
                                     int64_t n_embd, int64_t k) {
    return k == KU && shared != nullptr && n_embd > 0 && (n_embd & 3) == 0 &&
           (((uintptr_t) parts | (uintptr_t) shared | (uintptr_t) output) & 15u) == 0;
}

inline void check_moe_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// GATED (S26 STRATA_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before
template<bool ZADD = false, bool GATED = false, bool SKIP_ZERO = false>
__global__ void __launch_bounds__(kMoeScalarThreads, 2)
combine(const float* __restrict__ parts, const float* __restrict__ weights,
        const float* __restrict__ shared, float* __restrict__ output,
        int64_t n_embd, int k, const float* __restrict__ sg = nullptr) {
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    // ZADD: a part is 0.0f + hit (the zeroed row plus moe_hit_add of the verify window), rounded as that add
    const float w0 = weights[0];
    float sum = 0.0f;
    if constexpr (SKIP_ZERO) {
        if (w0 != 0.0f) {
            float p0 = parts[col];
            if (ZADD) p0 = 0.0f + p0;
            sum = p0 * w0;
        }
    } else {
        float p0 = parts[col];
        if (ZADD) p0 = 0.0f + p0;
        sum = p0 * w0;
    }
    for (int expert = 1; expert < k; ++expert) {
        const float w = weights[expert];
        if constexpr (SKIP_ZERO) {
            if (w == 0.0f) continue;
        }
        float p = parts[int64_t(expert) * n_embd + col];
        if (ZADD) p = 0.0f + p;
        sum += p * w;
    }
    if constexpr (GATED) {
        // contraction off in this block only: the product is rounded on its own (scale_rows' store), then added
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
#if defined(__HIPCC__)
        const float sh = shared[col] * g;
#else
        const float sh = __fmul_rn(shared[col], g);   // nvcc ignores the clang pragma and fuses the product into the add (#5100): a rounded multiply by hand
#endif
        sum += sh;
    } else {
        if (shared) sum += shared[col];
    }
    output[col] = sum;
}

template<bool SKIP_ZERO = false>
__global__ void __launch_bounds__(kMoeVec4Threads, kMoeVec4MinBlocks)
combine_k10_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                 const float4* __restrict__ shared4, float4* __restrict__ output4,
                 int64_t n4) {
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!SKIP_ZERO || w0 != 0.0f) {
        const float4 p0 = parts4[c4];
        sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
    }
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        if constexpr (SKIP_ZERO) {
            if (w == 0.0f) continue;
        }
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}

__global__ void __launch_bounds__(kMoeVec4Threads, kMoeVec4MinBlocks)
combine_k10_vec4_hits(const float4* __restrict__ parts4, const float4* __restrict__ hits4,
                      const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                      const float* __restrict__ weights, const float4* __restrict__ shared4,
                      float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;
    __shared__ int hit_mask;
    static_assert(sizeof(hit_mask) <= kGfx1101MaxLdsBytes,
                  "combine_k10_vec4_hits LDS exceeds gfx1101 65536 B/CU budget");
    const int nh = *count;
    int mask = 0;
    if (nh > 0) {
        if (threadIdx.x == 0) hit_mask = 0;
        moe_sync_lds();
#if defined(__HIP_PLATFORM_AMD__)
        int local_mask = 0;
        for (int h = threadIdx.x; h < nh; h += blockDim.x) {
            const int r = dst[h];
            if (r >= 0 && (static_cast<unsigned>(r) / static_cast<unsigned>(KU)) == static_cast<unsigned>(tk)) {
                local_mask |= (1 << (static_cast<unsigned>(r) % static_cast<unsigned>(KU)));
            }
        }
        local_mask |= __builtin_amdgcn_permlanex16(local_mask, local_mask, 0x76543210u, 0xfedcba98u, false, false);
        local_mask |= __builtin_amdgcn_mov_dpp(local_mask, 0x168, 0xF, 0xF, false);
        local_mask |= __builtin_amdgcn_mov_dpp(local_mask, 0x164, 0xF, 0xF, false);
        local_mask |= __builtin_amdgcn_mov_dpp(local_mask, 0x162, 0xF, 0xF, false);
        local_mask |= __builtin_amdgcn_mov_dpp(local_mask, 0x161, 0xF, 0xF, false);
        if ((threadIdx.x & 31) == 0 && local_mask != 0) atomicOr(&hit_mask, local_mask);
#else
        for (int h = threadIdx.x; h < nh; h += blockDim.x) {
            const int r = dst[h];
            if (r >= 0 && (static_cast<unsigned>(r) / static_cast<unsigned>(KU)) == static_cast<unsigned>(tk)) {
                atomicOr(&hit_mask, 1 << (static_cast<unsigned>(r) % static_cast<unsigned>(KU)));
            }
        }
#endif
        moe_sync_lds();
        mask = hit_mask;
    }
    parts4 += tk * KU * n4;
    hits4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    float4 p0 = parts4[c4];
    if (mask & 1) { const float4 hh = hits4[c4]; p0.x += hh.x; p0.y += hh.y; p0.z += hh.z; p0.w += hh.w; }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        float4 p = parts4[int64_t(expert) * n4 + c4];
        if ((mask >> expert) & 1) { const float4 hh = hits4[int64_t(expert) * n4 + c4]; p.x += hh.x; p.y += hh.y; p.z += hh.z; p.w += hh.w; }
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}

#if defined(__HIP_PLATFORM_AMD__)
template<bool GATED = false, bool SKIP_ZERO = false>
__global__ void __launch_bounds__(kMoeVec4Threads, kMoeVec4MinBlocks)
combine_k10_vec4_zadd(const float4* __restrict__ parts4, const float* __restrict__ weights,
                      const float4* __restrict__ shared4, float4* __restrict__ output4,
                      int64_t n4, const float* __restrict__ sg = nullptr) {
    const int64_t tk = blockIdx.y;
    parts4 += tk * KU * n4;
    weights += tk * KU;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!SKIP_ZERO || w0 != 0.0f) {
        const float4 p0 = parts4[c4];
        sum = make_float4((0.0f + p0.x) * w0, (0.0f + p0.y) * w0, (0.0f + p0.z) * w0, (0.0f + p0.w) * w0);
    }
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        if constexpr (SKIP_ZERO) {
            if (w == 0.0f) continue;
        }
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        sum.x = fmaf(0.0f + p.x, w, sum.x);
        sum.y = fmaf(0.0f + p.y, w, sum.y);
        sum.z = fmaf(0.0f + p.z, w, sum.z);
        sum.w = fmaf(0.0f + p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    if constexpr (GATED) {
#pragma clang fp contract(off)
        const float g = __fdividef(1.0f, 1.0f + __expf(-sg[tk]));
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    output4[c4] = sum;
}
#endif

bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

void launch_moe_combine_dispatch(const float* parts, const float* weights, const float* shared,
                                 float* output, int64_t n_embd, int64_t k, int n_tok, void* stream) {
    const bool skip_zero = decoupled_skip_zero_enabled();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (is_vec4_combine_eligible(parts, shared, output, n_embd, k)) {
        const int64_t n4 = n_embd >> 2;
        const dim3 grid(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), unsigned(n_tok));
        if (skip_zero) {
            combine_k10_vec4<true><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4);
        } else {
            combine_k10_vec4<false><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4);
        }
    } else {
        const dim3 grid(unsigned((n_embd + kMoeScalarThreads - 1) / kMoeScalarThreads), unsigned(n_tok));
        if (skip_zero) {
            combine<false, false, true><<<grid, kMoeScalarThreads, 0, cs>>>(
                parts, weights, shared, output, n_embd, int(k));
        } else {
            combine<false, false, false><<<grid, kMoeScalarThreads, 0, cs>>>(
                parts, weights, shared, output, n_embd, int(k));
        }
    }
    check_moe_launch();
}
}  // namespace

void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    if (!stream || n_embd <= 0 || n_embd > std::numeric_limits<int>::max() || k < 1 || k > 15)
        throw std::invalid_argument("native MoE combine requires a stream, positive width and 1..15 experts");
    const size_t row_bytes = size_t(n_embd) * sizeof(float);
    const size_t part_bytes = row_bytes * size_t(k), weight_bytes = size_t(k) * sizeof(float);
    if (!valid_span(parts, part_bytes) || !valid_span(weights, weight_bytes) || !valid_span(output, row_bytes)
            || (shared && !valid_span(shared, row_bytes))
            || overlap(output, row_bytes, parts, part_bytes)
            || overlap(output, row_bytes, weights, weight_bytes)
            || (shared && overlap(output, row_bytes, shared, row_bytes)))
        throw std::invalid_argument("native MoE combine requires aligned spans and disjoint output");
    launch_moe_combine_dispatch(parts, weights, shared, output, n_embd, k, 1, stream);
}

bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return n_tok >= 1 && n_tok <= kVerifyMaxT && is_vec4_combine_eligible(parts, shared, output, n_embd, k);
}

void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) || ((uintptr_t) hits & 15u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k = 10, aligned spans, 1..8 tokens (16 in a wide build)");
    const int64_t n4 = n_embd >> 2;
    combine_k10_vec4_hits<<<dim3(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), (unsigned) n_tok),
                            kMoeVec4Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(parts), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4);
    check_moe_launch();
}

void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (multi) requires a stream, width, 1..15 experts, tokens");
    launch_moe_combine_dispatch(parts, weights, shared, output, n_embd, k, n_tok, stream);
}

void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1 || !shared || !shared_gate)
        throw std::invalid_argument("native MoE combine (hits, gated) requires a stream, width, 1..15 experts, tokens");
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool skip_zero = decoupled_skip_zero_enabled();
#if defined(__HIP_PLATFORM_AMD__)
    if (is_vec4_combine_eligible(hits, shared, output, n_embd, k)) {
        const int64_t n4 = n_embd >> 2;
        const dim3 grid(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), unsigned(n_tok));
        if (skip_zero) {
            combine_k10_vec4_zadd<true, true><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(hits), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4, shared_gate);
        } else {
            combine_k10_vec4_zadd<true, false><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(hits), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4, shared_gate);
        }
        check_moe_launch();
        return;
    }
#endif
    const dim3 grid(unsigned((n_embd + kMoeScalarThreads - 1) / kMoeScalarThreads), unsigned(n_tok));
    if (skip_zero) {
        combine<true, true, true><<<grid, kMoeScalarThreads, 0, cs>>>(
            hits, weights, shared, output, n_embd, int(k), shared_gate);
    } else {
        combine<true, true, false><<<grid, kMoeScalarThreads, 0, cs>>>(
            hits, weights, shared, output, n_embd, int(k), shared_gate);
    }
    check_moe_launch();
}

void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    if (!stream || n_embd <= 0 || k < 1 || k > 15 || n_tok < 1)
        throw std::invalid_argument("native MoE combine (hits) requires a stream, width, 1..15 experts, tokens");
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool skip_zero = decoupled_skip_zero_enabled();
#if defined(__HIP_PLATFORM_AMD__)
    if (is_vec4_combine_eligible(hits, shared, output, n_embd, k)) {
        const int64_t n4 = n_embd >> 2;
        const dim3 grid(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), unsigned(n_tok));
        if (skip_zero) {
            combine_k10_vec4_zadd<false, true><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(hits), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4);
        } else {
            combine_k10_vec4_zadd<false, false><<<grid, kMoeVec4Threads, 0, cs>>>(
                reinterpret_cast<const float4*>(hits), weights, reinterpret_cast<const float4*>(shared),
                reinterpret_cast<float4*>(output), n4);
        }
        check_moe_launch();
        return;
    }
#endif
    const dim3 grid(unsigned((n_embd + kMoeScalarThreads - 1) / kMoeScalarThreads), unsigned(n_tok));
    if (skip_zero) {
        combine<true, false, true><<<grid, kMoeScalarThreads, 0, cs>>>(
            hits, weights, shared, output, n_embd, int(k));
    } else {
        combine<true, false, false><<<grid, kMoeScalarThreads, 0, cs>>>(
            hits, weights, shared, output, n_embd, int(k));
    }
    check_moe_launch();
}
}  // namespace strata::kernels
