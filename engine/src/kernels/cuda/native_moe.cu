// Arithmetic adapted from the MIT-licensed pinned ggml CUDA
// moe-weighted-reduction.cu at 3cf03257f219afbe7334045ff7c6a06ac68c627d.
//
// PR #19 Wave 3 (W3-02): gfx1101 Wave32 __launch_bounds__, <= 65536 B/CU LDS
// static checks, and unified single/multi-token combine dispatch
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
#include "strata/core/hip_wave32_primitives.cuh"
#include <cuda_runtime.h>
#include "strata/kernels/moe_rank_source.hpp"
#include "strata/kernels/element_launch_geometry.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#if defined(__HIP_PLATFORM_AMD__)
#include "../hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#include "../hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

namespace strata::kernels {
namespace {
constexpr int KU = strata::core::kCompiledGeometry.n_expert_used;   // 10 for Flash-Next: the combine kernels below are written for exactly this many ranks (<= 16: the hit mask is an int)
static_assert(KU >= 1 && KU <= 16, "native_moe: top-k must be 1..16");
std::atomic<bool> enabled{false};

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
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
    STRATA_HIP_LDS_BARRIER();
}

// Wave s11p37: cache STRATA_MOE_DECOUPLED_K1 (0 dynamic toggles in tests).
inline bool decoupled_skip_zero_enabled() {
    const bool s_on = []() {
        const char* v = std::getenv("STRATA_MOE_DECOUPLED_K1");
        if (v == nullptr || v[0] == '\0') return false;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return end != v && parsed > 0;
    }();
    return s_on;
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

__device__ __forceinline__ float shared_gate_value(float v) {
    return !isfinite(v) ? 0.0f : (v <= -80.0f ? 0.0f : (v >= 80.0f ? 1.0f : __fdividef(1.0f, 1.0f + __expf(-v))));
}
// Each token has one shared logit, not n_embd independent sigmoid inputs.
template<bool GATED, bool Once>
__device__ __forceinline__ float shared_gate_load(const float* sg,int64_t tk) {
    if constexpr (GATED && Once) {
        __shared__ float gain;
        if (threadIdx.x == 0) gain=shared_gate_value(sg[tk]);
        moe_sync_lds();
        return gain;
    }
    return 0.0f;
}

// GATED (S26 STRATA_LFUSE): `shared` is the shared expert's unscaled output and sg its raw gate logit per token;
// the row is scaled here as shared_expert_multi did (native_scalar_sigmoid_multi_kernel's expression, then one
// rounded multiply = scale_rows_kernel's `out *= g`), then added as before
template<bool ZADD = false, bool GATED = false, bool SKIP_ZERO = false, bool GateOnce = false>
__global__ void __launch_bounds__(kMoeScalarThreads, 2)
combine(const float* __restrict__ parts, const float* __restrict__ weights,
        const float* __restrict__ shared, float* __restrict__ output,
        int64_t n_embd, int k, const float* __restrict__ sg = nullptr) {
    // blockIdx.y = the token of a multi-token launch (0 for the single one)
    const int64_t tk = blockIdx.y;
    parts += tk * k * n_embd; weights += tk * k; if (shared) shared += tk * n_embd; output += tk * n_embd;
    const float gain=shared_gate_load<GATED,GateOnce>(sg,tk);
    const int64_t col = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= n_embd) return;
    // ZADD: a part is 0.0f + hit (the zeroed row plus moe_hit_add of the verify window), rounded as that add
    const float w0 = weights[0];
    float sum = 0.0f;
    if (!SKIP_ZERO || w0 != 0.0f) {
        float p0 = parts[col];
        if constexpr (ZADD) p0 = 0.0f + p0;
        sum = p0 * w0;
    }
    for (int expert = 1; expert < k; ++expert) {
        const float w = weights[expert];
        if constexpr (SKIP_ZERO) {
            if (w == 0.0f) continue;
        }
        float p = parts[int64_t(expert) * n_embd + col];
        if constexpr (ZADD) p = 0.0f + p;
        sum += p * w;
    }
    if constexpr (GATED) {
        // contraction off in this block only: the product is rounded on its own (scale_rows' store), then added
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = GateOnce ? gain : shared_gate_value(sg[tk]);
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

template<bool ZADD = false, bool GATED = false, bool SKIP_ZERO = false, bool GateOnce = false, bool Generic = false>
__global__ void __launch_bounds__(kMoeVec4Threads, kMoeVec4MinBlocks)
combine_k10_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                 const float4* __restrict__ shared4, float4* __restrict__ output4,
                 int64_t n4, const float* __restrict__ sg = nullptr,int k_runtime=KU) {
    const int64_t tk = blockIdx.y;
    const int k=Generic?k_runtime:KU;
    parts4 += tk * k * n4;
    weights += tk * k;
    if (shared4) shared4 += tk * n4;
    const float gain=shared_gate_load<GATED,GateOnce>(sg,tk);
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (!SKIP_ZERO || w0 != 0.0f) {
        const float4 p0 = parts4[c4];
        if constexpr (ZADD) {
            sum = make_float4((0.0f + p0.x) * w0, (0.0f + p0.y) * w0, (0.0f + p0.z) * w0, (0.0f + p0.w) * w0);
        } else {
            sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
        }
    }
#pragma unroll
    for (int expert = 1; expert < k; ++expert) {
        const float w = __ldg(weights + expert);
        if constexpr (SKIP_ZERO) {
            if (w == 0.0f) continue;
        }
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        // the documented contract spelled out: the first product rounded, then one FMA per expert in order. Left to the
        // compiler's contraction, a build may fuse a different product (gfx1151: the float4 kernel then differed from the
        // scalar one, native_multi_parity)
        if constexpr (ZADD) {
            sum.x = fmaf(0.0f + p.x, w, sum.x);
            sum.y = fmaf(0.0f + p.y, w, sum.y);
            sum.z = fmaf(0.0f + p.z, w, sum.z);
            sum.w = fmaf(0.0f + p.w, w, sum.w);
        } else {
            sum.x = fmaf(p.x, w, sum.x);
            sum.y = fmaf(p.y, w, sum.y);
            sum.z = fmaf(p.z, w, sum.z);
            sum.w = fmaf(p.w, w, sum.w);
        }
    }
    if (!Generic || shared4) {
    const float4 sh = shared4[c4];
    if constexpr (GATED) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
        const float g = GateOnce ? gain : shared_gate_value(sg[tk]);
#if defined(__HIPCC__)
        sum.x += sh.x * g;
        sum.y += sh.y * g;
        sum.z += sh.z * g;
        sum.w += sh.w * g;
#else
        sum.x += __fmul_rn(sh.x, g);
        sum.y += __fmul_rn(sh.y, g);
        sum.z += __fmul_rn(sh.z, g);
        sum.w += __fmul_rn(sh.w, g);
#endif
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    }
    output4[c4] = sum;
}

template<bool Direct>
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
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
        unsigned local_mask = 0u;
        for (int h = threadIdx.x; h < nh; h += blockDim.x) {
            const int r = dst[h];
            if (r >= 0 && (static_cast<unsigned>(r) / static_cast<unsigned>(KU)) == static_cast<unsigned>(tk)) {
                local_mask |= (1u << (static_cast<unsigned>(r) % static_cast<unsigned>(KU)));
            }
        }
        int lm = static_cast<int>(local_mask);
        lm |= __builtin_amdgcn_permlanex16(lm, lm, 0x76543210u, 0xfedcba98u, false, false);
        lm |= __builtin_amdgcn_update_dpp(0, lm, 0x168, 0xF, 0xF, true);
        lm |= __builtin_amdgcn_update_dpp(0, lm, 0x164, 0xF, 0xF, true);
        lm |= __builtin_amdgcn_update_dpp(0, lm, 0x162, 0xF, 0xF, true);
        lm |= __builtin_amdgcn_update_dpp(0, lm, 0x161, 0xF, 0xF, true);
        if ((threadIdx.x & 31) == 0 && lm != 0) atomicOr(&hit_mask, lm);
#else
        for (int h = threadIdx.x; h < nh; h += blockDim.x) {
            const int r = dst[h];
            if (r >= 0 && (static_cast<unsigned>(r) / static_cast<unsigned>(KU)) == static_cast<unsigned>(tk)) {
                atomicOr(&hit_mask, static_cast<int>(1u << (static_cast<unsigned>(r) % static_cast<unsigned>(KU))));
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
    float4 p0;
    if constexpr (Direct) p0 = moe_rank_source((mask & 1) != 0, parts4, hits4, c4);
    else {
        p0 = parts4[c4];
        if (mask & 1) { const float4 hh = hits4[c4]; p0.x += hh.x; p0.y += hh.y; p0.z += hh.z; p0.w += hh.w; }
    }
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < KU; ++expert) {
        const float w = __ldg(weights + expert);
        const int64_t at = int64_t(expert) * n4 + c4;
        float4 p;
        if constexpr (Direct) p = moe_rank_source(((mask >> expert) & 1) != 0, parts4, hits4, at);
        else {
            p = parts4[at];
            if ((mask >> expert) & 1) { const float4 hh = hits4[at]; p.x += hh.x; p.y += hh.y; p.z += hh.z; p.w += hh.w; }
        }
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

bool valid_span(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % alignof(float) == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}

bool generic_vector_enabled() {
    return strata::common::env_flag_enabled("STRATA_NATIVE_MOE_GENERIC_VEC4");
}
void check_combine_buffers(const float* parts,const float* weights,const float* shared,const float* shared_gate,
                           float* output,int64_t n_embd,int64_t k,int n_tok,void* stream) {
    const int64_t row_width=positive_product(k,n_embd);
    const size_t parts_bytes=contiguous_span_bytes(n_tok,row_width,sizeof(float));
    const size_t rows_bytes=contiguous_span_bytes(n_tok,n_embd,sizeof(float));
    const size_t weights_bytes=contiguous_span_bytes(n_tok,k,sizeof(float));
    const size_t gate_bytes=contiguous_span_bytes(n_tok,1,sizeof(float));
    // Scalar grid is the fallback for any alignment; k is the actual kernel loop's int.
    if (!stream || k>INT32_MAX || !parts_bytes || !rows_bytes || !weights_bytes || !gate_bytes ||
        !element_grid(n_embd,kMoeScalarThreads) ||
        !valid_span(parts,parts_bytes) || !valid_span(weights,weights_bytes) || !valid_span(output,rows_bytes) ||
        (shared && !valid_span(shared,rows_bytes)) || (shared_gate && !valid_span(shared_gate,gate_bytes)) ||
        overlap(output,rows_bytes,parts,parts_bytes) || overlap(output,rows_bytes,weights,weights_bytes) ||
        (shared && overlap(output,rows_bytes,shared,rows_bytes)) ||
        (shared_gate && overlap(output,rows_bytes,shared_gate,gate_bytes)))
        throw std::invalid_argument("native MoE combine requires valid geometry, aligned bounded spans and disjoint output");
}
template<bool ZADD, bool GATED>
void launch_moe_combine_impl(const float* parts, const float* weights, const float* shared,
                             float* output, int64_t n_embd, int64_t k, int n_tok, void* stream,
                             const float* shared_gate = nullptr) {
    const bool skip_zero = decoupled_skip_zero_enabled();
    check_combine_buffers(parts,weights,shared,shared_gate,output,n_embd,k,n_tok,stream);
    const bool gate_once=GATED && strata::common::env_flag_enabled("STRATA_NATIVE_MOE_GATE_ONCE");
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    static_assert(w7b::kScratchBytes == 0 && w7b::kLdsBytes == 0,
                  "native_moe W7 bridge requires SCR=0 B and 0 B LDS");
    static_assert(strata::kernels::swift_w11_vec4_moe_combine::kScratchBytes == 0 &&
                      strata::kernels::swift_w11_vec4_moe_combine::kLdsBytes == 0,
                  "native_moe W11 vec4 combine requires SCR=0 B and 0 B LDS");
    static_assert(strata::kernels::swift_w11_deferred_moe_hc_qsa::kScratchBytes == 0 &&
                      strata::kernels::swift_w11_deferred_moe_hc_qsa::kLdsBytes == 0,
                  "native_moe W11 deferred combine requires SCR=0 B and 0 B LDS");
    const bool kAllowVec4 = strata::kernels::swift_w11_vec4_moe_combine::env_enabled();
#else
    constexpr bool kAllowVec4 = !ZADD;
#endif
    if (!parts || !weights || !output)
        throw std::invalid_argument("native MoE combine requires non-null parts, weights, and output");
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
    if constexpr (!ZADD && !GATED) {
        if (k == w7b::kTopK && n_tok == 1 && shared == nullptr && n_embd <= INT32_MAX &&
            w7b::try_launch_moe_down_top8_reduce_w7(parts, weights, output, static_cast<int>(n_embd), cs, skip_zero)) {
            check_moe_launch();
            return;
        }
    }
#endif
    constexpr int kMaxGridY = 65535;
    const bool old_vec4 = kAllowVec4 && is_vec4_combine_eligible(parts, shared, output, n_embd, k);
    const bool generic_vec4= !old_vec4 && generic_vector_enabled() && n_embd%4==0 &&
        ((uintptr_t(parts)|uintptr_t(shared)|uintptr_t(output)) & 15u)==0;
    const bool use_vec4=old_vec4 || generic_vec4;
    for (int64_t t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const unsigned chunk = unsigned((n_tok - t0 < kMaxGridY) ? (n_tok - t0) : kMaxGridY);
        const float* p_cur = parts + size_t(t0) * size_t(k) * size_t(n_embd);
        const float* w_cur = weights + size_t(t0) * size_t(k);
        const float* s_cur = shared ? (shared + size_t(t0) * size_t(n_embd)) : nullptr;
        const float* g_cur = shared_gate ? (shared_gate + size_t(t0)) : nullptr;
        float* o_cur = output + size_t(t0) * size_t(n_embd);
        if (use_vec4) {
            const int64_t n4 = n_embd >> 2;
            const dim3 grid(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), chunk);
            auto launch_vec = [&]<bool Skip,bool Once,bool Generic>() {
                combine_k10_vec4<ZADD,GATED,Skip,Once,Generic><<<grid,kMoeVec4Threads,0,cs>>>(
                    reinterpret_cast<const float4*>(p_cur),w_cur,reinterpret_cast<const float4*>(s_cur),
                    reinterpret_cast<float4*>(o_cur),n4,g_cur,int(k));
            };
            auto dispatch_vec = [&]<bool Generic>() {
                if constexpr (GATED) {
                    if (gate_once) {
                        if (skip_zero) launch_vec.template operator()<true,true,Generic>();
                        else launch_vec.template operator()<false,true,Generic>();
                        return;
                    }
                }
                if (skip_zero) launch_vec.template operator()<true,false,Generic>();
                else launch_vec.template operator()<false,false,Generic>();
            };
            if(generic_vec4) dispatch_vec.template operator()<true>();
            else dispatch_vec.template operator()<false>();
        } else {
            const dim3 grid(unsigned((n_embd + kMoeScalarThreads - 1) / kMoeScalarThreads), chunk);
            if constexpr (GATED) {
                if(gate_once) {
                    if(skip_zero) combine<ZADD,GATED,true,true><<<grid,kMoeScalarThreads,0,cs>>>(p_cur,w_cur,s_cur,o_cur,n_embd,int(k),g_cur);
                    else combine<ZADD,GATED,false,true><<<grid,kMoeScalarThreads,0,cs>>>(p_cur,w_cur,s_cur,o_cur,n_embd,int(k),g_cur);
                    check_moe_launch();
                    continue;
                }
            }
            if(skip_zero) combine<ZADD,GATED,true,false><<<grid,kMoeScalarThreads,0,cs>>>(p_cur,w_cur,s_cur,o_cur,n_embd,int(k),g_cur);
            else combine<ZADD,GATED,false,false><<<grid,kMoeScalarThreads,0,cs>>>(p_cur,w_cur,s_cur,o_cur,n_embd,int(k),g_cur);
        }
        check_moe_launch();
    }
}
}  // namespace

void native_moe_combine_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_moe_combine_enabled() { return enabled.load(std::memory_order_relaxed); }

void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream) {
    launch_moe_combine_impl<false, false>(parts, weights, shared, output, n_embd, k, 1, stream);
}

bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok) {
    return n_tok >= 1 && n_tok <= kVerifyMaxT && is_vec4_combine_eligible(parts, shared, output, n_embd, k);
}

void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream) {
    if (!stream || !hits || !dst || !count || !weights || n_embd > std::numeric_limits<int>::max() ||
        !native_moe_combine_hits_supported(parts, shared, output, n_embd, k, n_tok) ||
        ((uintptr_t) hits & 15u) != 0 || ((uintptr_t) weights & 3u) != 0 ||
        ((uintptr_t) dst & 3u) != 0 || ((uintptr_t) count & 3u) != 0)
        throw std::invalid_argument("native MoE combine (hits added) requires k = 10, aligned spans, 1..8 tokens (16 in a wide build)");
    const int64_t n4 = n_embd >> 2;
    combine_k10_vec4_hits<false><<<dim3(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), (unsigned) n_tok),
                            kMoeVec4Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(parts), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4);
    check_moe_launch();
}

void native_moe_combine_multi_rank_direct(const float* cpu, const float* hits, const int32_t* dst, const int32_t* count,
                                          const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                          int n_tok, void* stream) {
    if (!stream || !cpu || !hits || !dst || !count || !weights || !output || n_embd > std::numeric_limits<int>::max() ||
        !native_moe_combine_hits_supported(cpu, shared, output, n_embd, k, n_tok) ||
        ((uintptr_t) hits & 15u) != 0 || ((uintptr_t) weights & 3u) != 0 ||
        ((uintptr_t) dst & 3u) != 0 || ((uintptr_t) count & 3u) != 0)
        throw std::invalid_argument("native MoE rank-direct combine requires aligned nonnull spans and compiled top-k");
    const int64_t n4 = n_embd >> 2;
    combine_k10_vec4_hits<true><<<dim3(unsigned((n4 + kMoeVec4Threads - 1) / kMoeVec4Threads), (unsigned) n_tok),
                           kMoeVec4Threads, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float4*>(cpu), reinterpret_cast<const float4*>(hits), dst, count, weights,
        reinterpret_cast<const float4*>(shared), reinterpret_cast<float4*>(output), n4);
    check_moe_launch();
}

void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream) {
    launch_moe_combine_impl<false, false>(parts, weights, shared, output, n_embd, k, n_tok, stream);
}

void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream) {
    if (!shared || !shared_gate) throw std::invalid_argument("native MoE gated combine needs shared rows and gate logits");
    launch_moe_combine_impl<true, true>(hits, weights, shared, output, n_embd, k, n_tok, stream, shared_gate);
}

void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream) {
    launch_moe_combine_impl<true, false>(hits, weights, shared, output, n_embd, k, n_tok, stream);
}
}  // namespace strata::kernels
