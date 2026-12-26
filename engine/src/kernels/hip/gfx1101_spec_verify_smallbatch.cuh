// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: S
// @strata-lane: L4
//
// engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh
//
// Tier S (Lane 4): Universal Small-Batch K=2..4 (N=2..5) Speculative Verification
// for AMD RX 7800 XT (gfx1101, RDNA3 Wave32) on Windows 11 HIP.
//
// Components:
//   1. PR #8737 Win11 HIP guardrail validator (opt-in STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1,
//      default OFF; hard-forbids STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM,
//      STRATA_MTP_FAST_PROB_SAMPLE, STRATA_VERIFY_ASYNC_LAUNCH!=0; enforces
//      STRATA_SPEC_PROB_GATE=top when tau > 0).
//   2. Model-agnostic Wave32 fused small-batch (N=2..5) quantized weight-reuse GEMV/verify
//      kernel with LDS activation caching (16x activation traffic reduction, 2 rows/wave,
//      native v_dot4_i32_i8 via __builtin_amdgcn_sudot4, 5-op zero-LDS DPP sum):
//        - Q4_K (GGUF 12)      : Gemma 4/5 MTP, DeepSeek DSpark
//        - Q8_0 (GGUF 8)       : Gemma 4/5 MTP, DeepSeek DSpark, Q8_0 lm_head
//        - S8_K_PACKED         : Qwen4-35B-A3B Q4Lite repacked S8_K
//        - S4_K_STRATA         : Qwen4-35B-A3B Q4Lite S4_K (134 B superblocks, screen/head)
//   3. Model-agnostic Wave32 exact rejection sampler (Delta-KLD = 0.0):
//        - Greedy mode (temp <= 0): fused float4 argmax + prefix accept + bonus select
//          + refresh IDs in a single launch (lowest-index tie-breaking).
//        - Stochastic mode (temp > 0): exact FP64 softmax / top-K / min-P / top-P
//          rejection sampling (point-mass or general draft q_j) + exact FP64 residual/bonus
//          CDF draw in a single stream (zero full-vocab D2H logits copy).
//        - Top-1 confidence gate (STRATA_SPEC_PROB_GATE=top) for tau > 0.
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include "strata/core/hip_wave32_primitives.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::kernels::hip_gfx1101_verify {

// ============================================================================
// 1. PR #8737 Win11 HIP Guardrails & Opt-In Gate (default OFF)
// ============================================================================

inline bool env_is_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

struct GuardrailStatus {
    bool enabled = false;
    bool wave32_ok = false;
    bool gfx1101_ok = false;
    bool guardrails_ok = false;
    const char* reason = "opt-in disabled";
};

/// Validates opt-in flag `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` (default OFF) and
/// enforces all PR #8737 Win11 HIP invariants. Pass `tau > 0.0f` when cumulative
/// probability gating is active so `STRATA_SPEC_PROB_GATE=top` is verified.
inline GuardrailStatus check_guardrails(float tau = 0.0f) noexcept {
    GuardrailStatus st{};
    struct GuardEnvCache {
        bool enabled;
        bool force_w32;
        bool cond_graph;
        bool dual_stream;
        bool fast_prob;
        bool async_launch;
        bool bad_prob_gate;
    };
    static const GuardEnvCache kEnv = []() noexcept {
        const char* opt = std::getenv("STRATA_HIP_GFX1101_SPEC_VERIFY_SB");
        const bool fw = (opt != nullptr && std::strcmp(opt, "force") == 0);
        const bool en = fw || (opt != nullptr && opt[0] == '1' && opt[1] == '\0');
        const char* gate = std::getenv("STRATA_SPEC_PROB_GATE");
        const bool bad_gate = (gate != nullptr && gate[0] != '\0' && std::strcmp(gate, "top") != 0);
        return GuardEnvCache{
            en, fw,
            env_is_nonzero("STRATA_MTP_COND_GRAPH"),
            env_is_nonzero("STRATA_MTP_DUAL_STREAM"),
            env_is_nonzero("STRATA_MTP_FAST_PROB_SAMPLE"),
            env_is_nonzero("STRATA_VERIFY_ASYNC_LAUNCH"),
            bad_gate,
        };
    }();
    const bool force_w32 = kEnv.force_w32;
    if (!kEnv.enabled) {
        st.reason = "STRATA_HIP_GFX1101_SPEC_VERIFY_SB is OFF (default)";
        return st;
    }

    // PR #8737 hard prohibitions on Win11 HIP:
    if (kEnv.cond_graph) {
        st.reason = "blocked: STRATA_MTP_COND_GRAPH forbidden on Win11 HIP (PR #8737)";
        return st;
    }
    if (kEnv.dual_stream) {
        st.reason = "blocked: STRATA_MTP_DUAL_STREAM forbidden on Win11 HIP (PR #8737)";
        return st;
    }
    if (kEnv.fast_prob) {
        st.reason = "blocked: STRATA_MTP_FAST_PROB_SAMPLE CUDA-only path forbidden (PR #8737)";
        return st;
    }
    if (kEnv.async_launch) {
        st.reason = "blocked: STRATA_VERIFY_ASYNC_LAUNCH must be 0 on Win11 HIP (PR #8737)";
        return st;
    }
    if (tau > 0.0f && kEnv.bad_prob_gate) {
        st.reason = "blocked: STRATA_SPEC_PROB_GATE must be 'top' when tau > 0 (PR #8737)";
        return st;
    }
    st.guardrails_ok = true;

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    struct DeviceCapsCache {
        std::atomic<uint8_t> state{0};  // 0=uninit, 1=populating, 2=valid, 3=failed
        bool wave32_ok = false;
        bool gfx1101_ok = false;
    };
    static DeviceCapsCache dev_cache[64];
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        st.reason = "hipGetDeviceProperties failed";
        return st;
    }
    DeviceCapsCache& ce = dev_cache[dev];
    uint8_t cs = ce.state.load(std::memory_order_acquire);
    if (cs == 0u) {
        uint8_t expected = 0u;
        if (ce.state.compare_exchange_strong(expected, 1u, std::memory_order_acq_rel, std::memory_order_acquire)) {
            hipDeviceProp_t prop{};
            if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
                ce.wave32_ok = (prop.warpSize == 32);
                ce.gfx1101_ok = (std::strncmp(prop.gcnArchName, "gfx1101", 7) == 0 && (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':'));
                ce.state.store(2u, std::memory_order_release);
                cs = 2u;
            } else {
                ce.state.store(3u, std::memory_order_release);
                cs = 3u;
            }
        } else {
            while ((cs = ce.state.load(std::memory_order_acquire)) == 1u) {}
        }
    } else if (cs == 1u) {
        while ((cs = ce.state.load(std::memory_order_acquire)) == 1u) {}
    }
    if (cs != 2u) {
        st.reason = "hipGetDeviceProperties failed";
        return st;
    }
    st.wave32_ok = ce.wave32_ok;
    st.gfx1101_ok = ce.gfx1101_ok;
    if (!st.wave32_ok) {
        st.reason = "device is not Wave32";
        return st;
    }
    if (!st.gfx1101_ok && !force_w32) {
        st.reason = "device is not gfx1101 (set STRATA_HIP_GFX1101_SPEC_VERIFY_SB=force to override on Wave32)";
        return st;
    }
    st.enabled = true;
    st.reason = "enabled";
#else
    st.reason = "not compiled with HIP";
#endif
    return st;
}

inline bool smallbatch_verify_enabled(float tau = 0.0f) noexcept {
    return check_guardrails(tau).enabled;
}

inline bool swift_tree_spec_enabled() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_SWIFT_TREE_SPEC");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return cached;
}

inline int swift_tree_max_nodes(int fallback = 16) noexcept {
    static const int kParsed = []() noexcept {
        const char* v = std::getenv("STRATA_SWIFT_TREE_MAX_NODES");
        if (v == nullptr || v[0] == '\0') return -1;
        char* end = nullptr;
        const long long parsed = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || parsed <= 0) return -1;
        return (parsed > 64) ? 64 : static_cast<int>(parsed);
    }();
    if (kParsed > 0) return kParsed;
    return (fallback < 1) ? 1 : (fallback > 64 ? 64 : fallback);
}

// ============================================================================
// 2. Shared Data Types (GGUF & Q4Lite Binary Layouts)
// ============================================================================

enum class VerifyQuantType : int {
    Q8_0        = 8,    // GGUF Q8_0 (34 B / 32 weights)
    Q4_K        = 12,   // GGUF Q4_K (144 B / 256 weights)
    S8_K_PACKED = 108,  // Q4Lite repacked S8_K: int8_t q[rows][K] + float ep[rows][K/64]
    S4_K_STRATA = 104,  // Q4Lite S4_K file form (134 B / 256 weights: fp16 D, u8 u[4], 128 B nibbles)
};

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// Self-contained binary-compatible block structs (guarded to avoid redefinition if
// strata-quant-common.h is already included in the same translation unit).
struct alignas(4) VerifyBlockQ8_1 {
    __half2 ds;      // .x = d, .y = s = d * sum(qs)
    int8_t  qs[32];
};
static_assert(sizeof(VerifyBlockQ8_1) == 36, "VerifyBlockQ8_1 must match GGUF block_q8_1 (36 B)");

struct VerifyBlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(VerifyBlockQ8_0) == 34, "VerifyBlockQ8_0 must match GGUF block_q8_0 (34 B)");

struct VerifyBlockQ4_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(VerifyBlockQ4_K) == 144, "VerifyBlockQ4_K must match GGUF block_q4_K (144 B)");

// Compact 64-byte device-to-host verify result (replaces multi-MB logits D2H copy).
struct alignas(64) SpecVerifyResult {
    int32_t keep;             // Accepted tokens + 1 bonus/corrected token in [1..N]
    int32_t next_tok;         // Newly sampled / argmax token at position keep - 1
    int32_t accepted_mask;    // Bit j = 1 iff draft j (0..K-1) was accepted
    int32_t n_valid;          // Window size N = K + 1 (2..5)
    int32_t argmax_ids[5];    // Per-row argmax (greedy mode) or sampled token ids
    int32_t refresh_ids[5];   // Ready-to-feed drafter refresh token ids (win[i+1] or next_tok)
    float   top1_conf[4];     // Optional top-1 softmax probability for STRATA_SPEC_PROB_GATE=top
};

struct SpecSampleParams {
    float    temperature = 0.0f;  // <= 0 => exact greedy
    float    top_p       = 1.0f;  // (0, 1]
    float    min_p       = 0.0f;  // [0, 1)
    int32_t  top_k       = 0;     // <= 0 => full vocab; > 0 => capped at kMaxTopK (64)
    uint64_t seed        = 0;
    uint64_t round_idx   = 0;
};

static constexpr int kMaxSmallBatchN = 5;   // K=1..4 => N = K+1 in 2..5
static constexpr int kMaxTopK        = 64;  // Matches q4_mtp.cu SpecSampling::top_k cap

// ============================================================================
// 3. gfx1101 Wave32 Device Primitives (Zero-LDS DPP + Native sudot4)
// ============================================================================

namespace detail {

__device__ __forceinline__ int w32_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)) && \
      __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
        const int sb = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

__device__ __forceinline__ void gfx11_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

template <int O, bool ZeroOutOfBounds = false>
__device__ __forceinline__ int w32_shfl_xor_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    if constexpr (ZeroOutOfBounds) {
        if constexpr (O == 16) return __builtin_amdgcn_permlanex16(0, v, 0x76543210u, 0xfedcba98u, false, true);
        else return __builtin_amdgcn_update_dpp(0, v, 0x160 | O, 0xF, 0xF, true);
    } else {
        if constexpr (O == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
        else return __builtin_amdgcn_update_dpp(v, v, 0x160 | O, 0xF, 0xF, false);
    }
#else
    return __shfl_xor(v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float w32_shfl_xor_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __int_as_float(w32_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor(v, O, 32);
#endif
}

template <int O>
__device__ __forceinline__ float w32_shfl_xor_f32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, true));
    } else {
        return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x160 | O, 0xF, 0xF, true));
    }
#else
    return __shfl_xor(v, O, 32);
#endif
}

__device__ __forceinline__ float w32_sum_f32(float v) {
    v += w32_shfl_xor_f32_sum<16>(v);
    v += w32_shfl_xor_f32_sum<8>(v);
    v += w32_shfl_xor_f32_sum<4>(v);
    v += w32_shfl_xor_f32_sum<2>(v);
    v += w32_shfl_xor_f32_sum<1>(v);
    return v;
}

__device__ __forceinline__ float w32_fmax_safe(float a, float b) {
    if (isnan(a)) return b;
    if (isnan(b)) return a;
    return fmaxf(a, b);
}

__device__ __forceinline__ float w32_max_f32(float v) {
    v = w32_fmax_safe(v, w32_shfl_xor_f32<16>(v));
    v = w32_fmax_safe(v, w32_shfl_xor_f32<8>(v));
    v = w32_fmax_safe(v, w32_shfl_xor_f32<4>(v));
    v = w32_fmax_safe(v, w32_shfl_xor_f32<2>(v));
    v = w32_fmax_safe(v, w32_shfl_xor_f32<1>(v));
    return v;
}

// Exact FP64 Wave32 reduction via lo/hi 32-bit DPP (or __shfl_xor fallback).
__device__ __forceinline__ double w32_sum_f64(double v) {
    auto step = [&](auto tag) {
        constexpr int O = decltype(tag)::value;
        const int lo = w32_shfl_xor_i32<O, true>(__double2loint(v));
        const int hi = w32_shfl_xor_i32<O, true>(__double2hiint(v));
        v += __hiloint2double(hi, lo);
    };
    step(std::integral_constant<int, 16>{});
    step(std::integral_constant<int, 8>{});
    step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 1>{});
    return v;
}

__device__ __forceinline__ void w32_argmax_reduce(float& val, int32_t& idx) {
    auto step = [&](auto tag) {
        constexpr int O = decltype(tag)::value;
        const float   ov = w32_shfl_xor_f32<O>(val);
        const int32_t oi = static_cast<int32_t>(w32_shfl_xor_i32<O>(static_cast<int>(idx)));
        const bool better = (!isnan(ov)) && (isnan(val) || ov > val || (ov == val && oi < idx));
        if (better) {
            val = ov;
            idx = oi;
        }
    };
    step(std::integral_constant<int, 16>{});
    step(std::integral_constant<int, 8>{});
    step(std::integral_constant<int, 4>{});
    step(std::integral_constant<int, 2>{});
    step(std::integral_constant<int, 1>{});
}

// Cached weight loads on RDNA3/gfx1101 (avoids slc=1 non-temporal regression).
template <typename T>
__device__ __forceinline__ T nt_ld(const T* p) {
    return *p;
}

__device__ __forceinline__ int nt_ld_b2_i32(const void* ptr, int i32) {
    const uint16_t* p16 = static_cast<const uint16_t*>(ptr) + 2 * i32;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p16);
    if ((addr & 3u) == 0u) {
        return static_cast<int>(*reinterpret_cast<const uint32_t*>(addr));
    }
    const uint32_t lo = p16[0];
    const uint32_t hi = p16[1];
    return static_cast<int>(lo | (hi << 16));
}

__device__ __forceinline__ void q4k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    uint16_t scales[6];
    __builtin_memcpy(scales, scales8, sizeof(scales));
    const int j  = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// Deterministic SplitMix64 uniform [0, 1) draw for reproducible Delta-KLD=0 rejection sampling.
__device__ __forceinline__ double uniform_u01(uint64_t seed, uint64_t round_idx, uint64_t stream_id) {
    uint64_t z = seed ^ (round_idx * 0x9E3779B97F4A7C15ull) ^ (stream_id * 0xBF58476D1CE4E5B9ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    // Top 53 bits -> exact IEEE-754 double in [0, 1)
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// 4. Fused Small-Batch Q8_1 Activation Quantizer (N=2..5 in 1 launch)
// ============================================================================

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define STRATA_VERIFY_SB_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_VERIFY_SB_LB(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

__global__ void STRATA_VERIFY_SB_LB(256, 4)
quantize_q8_1_smallbatch_kernel(const float* __restrict__ X, VerifyBlockQ8_1* __restrict__ Y,
                                int n_in, int n_tok) {
    const int blk_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int tok     = static_cast<int>(blockIdx.y);
    const int nb      = n_in >> 5;
    if (tok >= n_tok || blk_idx >= nb) return;

    const int lane = threadIdx.x & 31;
    const float x = X[static_cast<std::size_t>(tok) * n_in + blk_idx * 32 + lane];
    const float amax = w32_max_f32(fabsf(x));
    const float sum  = w32_sum_f32(x);
    const float d    = amax * (1.0f / 127.0f);

    VerifyBlockQ8_1* dst = Y + static_cast<std::size_t>(tok) * nb + blk_idx;
    if (lane == 0) {
        constexpr float kHMax = 65504.0f;
        const float df = !isfinite(d)   ? 0.0f : (fabsf(d)   > kHMax ? copysignf(kHMax, d)   : d);
        const float sf = !isfinite(sum) ? 0.0f : (fabsf(sum) > kHMax ? copysignf(kHMax, sum) : sum);
        dst->ds = __halves2half2(__float2half(df), __float2half(sf));
    }
    int8_t q = 0;
    if (amax > 0.0f && d > 0.0f && isfinite(d)) {
        float qf = rintf(x / d);
        if (!isfinite(qf)) qf = 0.0f;
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst->qs[lane] = q;
}

// ============================================================================
// 5. Wave32 Fused K=2..4 Quantized Weight-Reuse Verify Kernel (LDS-Cached X)
//    - 256 threads/block = 8 Wave32 waves, 2 output rows/wave = 16 rows/block
//    - Tiles K in 512-element chunks (16 q8_1 blocks/token staged in LDS once
//      and reused across all 16 output rows -> 16x reduction in X L2/VRAM reads)
//    - Decodes each weight block once into VGPRs and dots across all N_TOK tokens
// ============================================================================

template <int N_TOK>
__global__ void STRATA_VERIFY_SB_LB(256, 2)
verify_mmvq_q4k_w32_kernel(const uint8_t* __restrict__ W, std::size_t row_bytes,
                           const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                           int n_in, int n_out, int out_stride, float global_scale) {
    // 16 q8_1 blocks = 512 elements per tile; SoA stride-10 qs eliminates 2-way LDS bank conflicts
    // (for even b = 2*g, bank = (20*g + q8_sub) mod 32 hits all 32 banks exactly once; <= 3520 B LDS).
    __shared__ alignas(16) __half2 sx_ds[N_TOK][16];
    __shared__ alignas(16) int     sx_qs[N_TOK][16][10];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;  // 256-weight superblocks
    const int xb   = n_in >> 5;  // 32-weight q8_1 blocks

    const uint8_t* wr0 = r0_ok ? (W + static_cast<std::size_t>(row0) * row_bytes) : W;
    const uint8_t* wr1 = r1_ok ? (wr0 + row_bytes) : wr0;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    // Each Wave32 covers 2 superblocks (512 elements) per tile:
    // lanes 0..15 -> sb_local = 0, lanes 16..31 -> sb_local = 1
    const int sb_local = lane >> 4;
    const int bq8_off  = (lane & 12) >> 1;
    const int q8_sub   = lane & 3;

    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        const int sb_rem = (sb0 + 2 <= n_sb) ? 2 : 1;
        const int n_q8   = sb_rem * 8;
        // Cooperative SoA LDS load of N_TOK x n_q8 blocks (zero integer division, shift-only indexing)
        const int total_q8_words = N_TOK * n_q8 * 8;
        for (int idx = tid; idx < total_q8_words; idx += 256) {
            const int blk_flat = idx >> 3;
            const int w_off    = idx & 7;
            const int t        = (n_q8 == 16) ? (blk_flat >> 4) : (blk_flat >> 3);
            const int b        = (n_q8 == 16) ? (blk_flat & 15) : (blk_flat & 7);
            const VerifyBlockQ8_1* src_b = X + static_cast<std::size_t>(t) * xb + sb0 * 8 + b;
            int w_tmp = 0;
            __builtin_memcpy(&w_tmp, src_b->qs + w_off * 4, sizeof(int));
            sx_qs[t][b][w_off] = w_tmp;
            if (w_off == 0) sx_ds[t][b] = src_b->ds;
        }
        gfx11_lds_barrier();

        const int sb = sb0 + sb_local;
        if (sb < n_sb) {
            auto run_row = [&](const uint8_t* wr, float (&acc)[N_TOK]) {
                const auto* blk = reinterpret_cast<const VerifyBlockQ4_K*>(wr) + sb;
                const int* q4 = reinterpret_cast<const int*>(blk->qs + 16 * bq8_off + 4 * q8_sub);
                const int raw0 = nt_ld(q4 + 0), raw1 = nt_ld(q4 + 4);
                uint16_t aux[2];
                q4k_scale_min(blk->scales, bq8_off, aux);
                const int v0_0 = (raw0 >> 0) & 0x0F0F0F0F;
                const int v1_0 = (raw1 >> 0) & 0x0F0F0F0F;
                const int v0_1 = (raw0 >> 4) & 0x0F0F0F0F;
                const int v1_1 = (raw1 >> 4) & 0x0F0F0F0F;
                const float2 dm = __half22float2(blk->dm);
                const int sc0 = static_cast<int>(aux[0] & 0xFFu);
                const int sc1 = static_cast<int>(aux[0] >> 8);
                const int m0  = static_cast<int>(aux[1] & 0xFFu);
                const int m1  = static_cast<int>(aux[1] >> 8);

                const int base_b = sb_local * 8 + bq8_off;
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    const int* q8_0 = &sx_qs[t][base_b + 0][q8_sub];
                    const int* q8_1 = &sx_qs[t][base_b + 1][q8_sub];
                    const int u0_0 = q8_0[0], u1_0 = q8_0[4];
                    const int u0_1 = q8_1[0], u1_1 = q8_1[4];

                    const int d1_0 = w32_dp4a(v1_0, u1_0, w32_dp4a(v0_0, u0_0, 0));
                    const int d2_0 = w32_dp4a(0x01010101, u1_0, w32_dp4a(0x01010101, u0_0, 0));
                    const int d1_1 = w32_dp4a(v1_1, u1_1, w32_dp4a(v0_1, u0_1, 0));
                    const int d2_1 = w32_dp4a(0x01010101, u1_1, w32_dp4a(0x01010101, u0_1, 0));

                    const float d8_0 = __low2float(sx_ds[t][base_b + 0]);
                    const float d8_1 = __low2float(sx_ds[t][base_b + 1]);
                    const float sumf_d = d8_0 * static_cast<float>(d1_0 * sc0) +
                                         d8_1 * static_cast<float>(d1_1 * sc1);
                    const float sumf_m = d8_0 * static_cast<float>(d2_0 * m0) +
                                         d8_1 * static_cast<float>(d2_1 * m1);
                    acc[t] += dm.x * sumf_d - dm.y * sumf_m;
                }
            };
            if (r0_ok) run_row(wr0, acc0);
            if (r1_ok) run_row(wr1, acc1);
        }
        if (sb0 + 2 < n_sb) gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        if (r0_ok) {
            const float y0 = w32_sum_f32(acc0[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0] = y0 * global_scale;
        }
        if (r1_ok) {
            const float y1 = w32_sum_f32(acc1[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1 * global_scale;
        }
    }
}

template <int N_TOK>
__global__ void STRATA_VERIFY_SB_LB(256, 2)
verify_mmvq_q80_w32_kernel(const uint8_t* __restrict__ W, std::size_t row_bytes,
                           const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                           int n_in, int n_out, int out_stride, float global_scale) {
    // 8 q8_1 blocks = 256 elements per tile; XOR-swizzled SoA (col ^ (b >> 2)) gives 0 LDS bank conflicts.
    __shared__ alignas(16) __half2 sx_ds[N_TOK][8];
    __shared__ alignas(16) int     sx_qs[N_TOK][8][8];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int xb = n_in >> 5;
    const uint8_t* wr0 = r0_ok ? (W + static_cast<std::size_t>(row0) * row_bytes) : W;
    const uint8_t* wr1 = r1_ok ? (wr0 + row_bytes) : wr0;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int b_local = lane >> 2;      // 0..7
    const int iqs     = (lane & 3) * 2; // 0, 2, 4, 6 (8 int8 weights per lane)

    for (int b0 = 0; b0 < xb; b0 += 8) {
        const int n_q8 = (b0 + 8 <= xb) ? 8 : (xb - b0);
        const int total_q8_words = N_TOK * n_q8 * 8;
        for (int idx = tid; idx < total_q8_words; idx += 256) {
            const int blk_flat = idx >> 3;
            const int w_off    = idx & 7;
            const int t        = (n_q8 == 8) ? (blk_flat >> 3) : (blk_flat / n_q8);
            const int b        = (n_q8 == 8) ? (blk_flat & 7)  : (blk_flat - t * n_q8);
            const VerifyBlockQ8_1* src_b = X + static_cast<std::size_t>(t) * xb + b0 + b;
            int w_tmp = 0;
            __builtin_memcpy(&w_tmp, src_b->qs + w_off * 4, sizeof(int));
            sx_qs[t][b][w_off ^ (b >> 2)] = w_tmp;
            if (w_off == 0) sx_ds[t][b] = src_b->ds;
        }
        gfx11_lds_barrier();

        const int kb = b0 + b_local;
        if (kb < xb) {
            auto run_row = [&](const uint8_t* wr, float (&acc)[N_TOK]) {
                const auto* blk = reinterpret_cast<const VerifyBlockQ8_0*>(wr) + kb;
                const int w0 = nt_ld_b2_i32(blk->qs, iqs + 0);
                const int w1 = nt_ld_b2_i32(blk->qs, iqs + 1);
                const float dw = __half2float(blk->d);
                const int c0 = (iqs + 0) ^ (b_local >> 2);
                const int c1 = (iqs + 1) ^ (b_local >> 2);
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    int sumi = w32_dp4a(w0, sx_qs[t][b_local][c0], 0);
                    sumi     = w32_dp4a(w1, sx_qs[t][b_local][c1], sumi);
                    acc[t]  += dw * __low2float(sx_ds[t][b_local]) * static_cast<float>(sumi);
                }
            };
            if (r0_ok) run_row(wr0, acc0);
            if (r1_ok) run_row(wr1, acc1);
        }
        if (b0 + 8 < xb) gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        if (r0_ok) {
            const float y0 = w32_sum_f32(acc0[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0] = y0 * global_scale;
        }
        if (r1_ok) {
            const float y1 = w32_sum_f32(acc1[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1 * global_scale;
        }
    }
}

// Q4Lite S8_K_PACKED (int8_t q[rows][K], float ep[rows][K/64]) with LDS q8_1 reuse + sudot4
template <int N_TOK>
__global__ void STRATA_VERIFY_SB_LB(256, 2)
verify_mmvq_s8k_packed_w32_kernel(const int8_t* __restrict__ q, const float* __restrict__ ep,
                                  const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                                  int n_in, int n_out, int out_stride) {
    __shared__ alignas(16) __half2 sx_ds[N_TOK][8];  // 256 elements (1 superblock) per tile, 0 LDS bank conflicts
    __shared__ alignas(16) int     sx_qs[N_TOK][8][8];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;
    const int xb   = n_in >> 5;
    const int g    = lane >> 3;        // group 0..3 (64 weights each)
    const int q8_b = lane >> 2;        // 0..7 (32-weight q8_1 block)
    const int sub  = (lane & 3) * 2;   // 0, 2, 4, 6 -> 8 int8 weights per lane

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int total_q8_words = N_TOK * 8 * 8;
        for (int idx = tid; idx < total_q8_words; idx += 256) {
            const int blk_flat = idx >> 3;
            const int w_off    = idx & 7;
            const int t        = blk_flat >> 3;
            const int b        = blk_flat & 7;
            const VerifyBlockQ8_1* src_b = X + static_cast<std::size_t>(t) * xb + sb * 8 + b;
            int w_tmp = 0;
            __builtin_memcpy(&w_tmp, src_b->qs + w_off * 4, sizeof(int));
            sx_qs[t][b][w_off ^ (b >> 2)] = w_tmp;
            if (w_off == 0) sx_ds[t][b] = src_b->ds;
        }
        gfx11_lds_barrier();

        auto run_row = [&](int r, float (&acc)[N_TOK]) {
            const float eff = ep[static_cast<std::size_t>(r) * (n_in >> 6) + sb * 4 + g];
            const int* wp   = reinterpret_cast<const int*>(
                q + static_cast<std::size_t>(r) * n_in + sb * 256 + q8_b * 32) + sub;
            const int w0 = nt_ld(wp + 0), w1 = nt_ld(wp + 1);
            const int c0 = (sub + 0) ^ (q8_b >> 2);
            const int c1 = (sub + 1) ^ (q8_b >> 2);
#pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                int sumi = w32_dp4a(w0, sx_qs[t][q8_b][c0], 0);
                sumi     = w32_dp4a(w1, sx_qs[t][q8_b][c1], sumi);
                acc[t]  += eff * __low2float(sx_ds[t][q8_b]) * static_cast<float>(sumi);
            }
        };
        if (r0_ok) run_row(row0, acc0);
        if (r1_ok) run_row(row0 + 1, acc1);
        if (sb + 1 < n_sb) gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        if (r0_ok) {
            const float y0 = w32_sum_f32(acc0[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0] = y0;
        }
        if (r1_ok) {
            const float y1 = w32_sum_f32(acc1[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1;
        }
    }
}

// Q4Lite S4_K_STRATA (134 B/256 weights: fp16 D, u8 u[4], 128 B nibbles, q = bits - 7.5)
// Uses exact integer identity: (bits - 7.5) = 0.5 * (2*bits - 15) in int8 -> native sudot4!
template <int N_TOK>
__global__ void STRATA_VERIFY_SB_LB(256, 2)
verify_mmvq_s4k_strata_w32_kernel(const uint8_t* __restrict__ W,
                                  const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                                  int n_in, int n_out, int out_stride) {
    __shared__ alignas(16) __half2 sx_ds[N_TOK][8];  // 256 weights per superblock tile, 0 LDS bank conflicts
    __shared__ alignas(16) int     sx_qs[N_TOK][8][8];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;
    const int xb   = n_in >> 5;
    const int g    = lane >> 3;        // 0..3
    const int q8_b = lane >> 2;        // 0..7
    const int sub  = (lane & 3) * 2;   // 8 weights = 4 packed bytes per lane
    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * 134u;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int total_q8_words = N_TOK * 8 * 8;
        for (int idx = tid; idx < total_q8_words; idx += 256) {
            const int blk_flat = idx >> 3;
            const int w_off    = idx & 7;
            const int t        = blk_flat >> 3;
            const int b        = blk_flat & 7;
            const VerifyBlockQ8_1* src_b = X + static_cast<std::size_t>(t) * xb + sb * 8 + b;
            int w_tmp = 0;
            __builtin_memcpy(&w_tmp, src_b->qs + w_off * 4, sizeof(int));
            sx_qs[t][b][w_off ^ (b >> 2)] = w_tmp;
            if (w_off == 0) sx_ds[t][b] = src_b->ds;
        }
        gfx11_lds_barrier();

        auto run_row = [&](int r, float (&acc)[N_TOK]) {
            const uint8_t* sbp = W + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(sb) * 134u;
            uint16_t d_bits;
            __builtin_memcpy(&d_bits, sbp, 2);
            const float eff_half = 0.5f * __half2float(__ushort_as_half(d_bits)) *
                                   (static_cast<float>(sbp[2 + g]) * (1.0f / 255.0f));
            // Coalesced cached load of 4 nibble bytes covering weights [lane*8 .. lane*8 + 7]
            // Exact SWAR nibble -> int8(2*n - 15) transform (zero stack array, bit-exact).
            const uint32_t raw_nib = static_cast<uint32_t>(nt_ld_b2_i32(sbp + 6 + lane * 4, 0));
            const uint32_t u0 = (raw_nib & 0x0000000Fu) | ((raw_nib & 0x000000F0u) << 4) |
                                ((raw_nib & 0x00000F00u) << 8) | ((raw_nib & 0x0000F000u) << 12);
            const uint32_t u1 = ((raw_nib >> 16) & 0x0000000Fu) | (((raw_nib >> 16) & 0x000000F0u) << 4) |
                                (((raw_nib >> 16) & 0x00000F00u) << 8) | (((raw_nib >> 16) & 0x0000F000u) << 12);
            const int w0 = static_cast<int>((((u0 << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);
            const int w1 = static_cast<int>((((u1 << 1) | 0x80808080u) - 0x0F0F0F0Fu) ^ 0x80808080u);
            const int c0 = (sub + 0) ^ (q8_b >> 2);
            const int c1 = (sub + 1) ^ (q8_b >> 2);
#pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                int sumi = w32_dp4a(w0, sx_qs[t][q8_b][c0], 0);
                sumi     = w32_dp4a(w1, sx_qs[t][q8_b][c1], sumi);
                acc[t]  += eff_half * __low2float(sx_ds[t][q8_b]) * static_cast<float>(sumi);
            }
        };
        if (r0_ok) run_row(row0, acc0);
        if (r1_ok) run_row(row0 + 1, acc1);
        if (sb + 1 < n_sb) gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        if (r0_ok) {
            const float y0 = w32_sum_f32(acc0[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0] = y0;
        }
        if (r1_ok) {
            const float y1 = w32_sum_f32(acc1[t]);
            if (lane == 0) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1;
        }
    }
}

// Section 6 (Wave32 Exact Rejection Sampler kernels) split into companion header to stay <= 52 KB.
#include "gfx1101_spec_verify_smallbatch_sampler.cuh"

}  // namespace detail

// ============================================================================
// 7. Public Host Launchers (Single-Stream, PR #8737 Guarded)
// ============================================================================

/// Quantize N in [2..5] FP32 activation rows to VerifyBlockQ8_1 in a single launch.
inline bool launch_quantize_q8_1_smallbatch(const float* X_f32, VerifyBlockQ8_1* X_q8_1,
                                            int n_in, int n_tok, hipStream_t stream) {
    if (!smallbatch_verify_enabled() || !X_f32 || !X_q8_1 || n_in <= 0 || n_tok < 2 || n_tok > kMaxSmallBatchN || (n_in & 31) != 0) {
        return false;
    }
    const unsigned nb = static_cast<unsigned>(n_in >> 5);
    const dim3 grid((nb + 7u) / 8u, static_cast<unsigned>(n_tok));
    detail::quantize_q8_1_smallbatch_kernel<<<grid, 256, 0, stream>>>(X_f32, X_q8_1, n_in, n_tok);
    return hipGetLastError() == hipSuccess;
}

/// Fused Wave32 K=2..4 (N=2..5) quantized weight-reuse verify GEMV.
/// For S8_K_PACKED, pass `W_quant = int8_t* q` and `aux_scales = float* ep`.
/// For Q4_K, Q8_0, S4_K_STRATA, pass `aux_scales = nullptr`.
inline bool launch_verify_mmvq_smallbatch(VerifyQuantType qtype,
                                          const void* W_quant,
                                          const float* aux_scales,
                                          const VerifyBlockQ8_1* X_q8_1,
                                          float* Y,
                                          int n_in, int n_out, int n_tok,
                                          int out_stride, float global_scale,
                                          hipStream_t stream) {
    if (!smallbatch_verify_enabled() || !W_quant || !X_q8_1 || !Y || n_in <= 0 || n_out <= 0 ||
        n_tok < 2 || n_tok > kMaxSmallBatchN) {
        return false;
    }
    const int stride = (out_stride > 0) ? out_stride : n_out;
    if (stride < n_out) return false;
    const unsigned blocks = static_cast<unsigned>((n_out + 15) / 16);  // 8 waves * 2 rows/wave

    auto dispatch = [&](auto tag) -> bool {
        constexpr int NT = decltype(tag)::value;
        switch (qtype) {
            case VerifyQuantType::Q4_K: {
                if ((n_in & 255) != 0) return false;
                const std::size_t rb = static_cast<std::size_t>(n_in >> 8) * 144u;
                detail::verify_mmvq_q4k_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), rb, X_q8_1, Y, n_in, n_out, stride, global_scale);
                return hipGetLastError() == hipSuccess;
            }
            case VerifyQuantType::Q8_0: {
                if ((n_in & 31) != 0) return false;
                const std::size_t rb = static_cast<std::size_t>(n_in >> 5) * 34u;
                detail::verify_mmvq_q80_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), rb, X_q8_1, Y, n_in, n_out, stride, global_scale);
                return hipGetLastError() == hipSuccess;
            }
            case VerifyQuantType::S8_K_PACKED: {
                if ((n_in & 255) != 0 || aux_scales == nullptr) return false;
                detail::verify_mmvq_s8k_packed_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const int8_t*>(W_quant), aux_scales, X_q8_1, Y, n_in, n_out, stride);
                return hipGetLastError() == hipSuccess;
            }
            case VerifyQuantType::S4_K_STRATA: {
                if ((n_in & 255) != 0) return false;
                detail::verify_mmvq_s4k_strata_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), X_q8_1, Y, n_in, n_out, stride);
                return hipGetLastError() == hipSuccess;
            }
            default:
                return false;
        }
    };

    switch (n_tok) {
        case 2: return dispatch(std::integral_constant<int, 2>{});
        case 3: return dispatch(std::integral_constant<int, 3>{});
        case 4: return dispatch(std::integral_constant<int, 4>{});
        case 5: return dispatch(std::integral_constant<int, 5>{});
        default: return false;
    }
}

/// Fused Wave32 exact rejection sampler (Delta-KLD = 0.0) for N=2..5 verify rows.
/// Single-stream, zero full-vocab logits D2H. Pass `tau > 0.0f` when probability gating is active.
inline bool launch_verify_rejection_sampler(const float* target_logits,
                                            const float* draft_probs,
                                            const int32_t* win_ids,
                                            int N, int V,
                                            const SpecSampleParams& sp,
                                            float tau,
                                            SpecVerifyResult* d_out,
                                            hipStream_t stream) {
    if (!smallbatch_verify_enabled(tau) || !target_logits || !win_ids || N < 2 || N > kMaxSmallBatchN || V <= 0 || !d_out) {
        return false;
    }
    if (!(sp.temperature > 0.0f) || !std::isfinite(sp.temperature)) {
        detail::verify_greedy_fused_w32_kernel<<<1, 512, 0, stream>>>(
            target_logits, win_ids, N, V, /*compute_top1_conf=*/(tau > 0.0f), d_out);
    } else {
        // Full-vocab stochastic path does not apply top_p/min_p; reject so callers fall back
        // rather than silently ignoring requested nucleus/min_p filtering.
        if (sp.top_k <= 0 && (sp.top_p < 1.0f || sp.min_p > 0.0f)) {
            return false;
        }
        detail::verify_stochastic_exact_w32_kernel<<<1, 512, 0, stream>>>(
            target_logits, draft_probs, win_ids, N, V, sp, d_out);
    }
    return hipGetLastError() == hipSuccess;
}

#undef STRATA_VERIFY_SB_LB
#endif  // defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace strata::kernels::hip_gfx1101_verify
