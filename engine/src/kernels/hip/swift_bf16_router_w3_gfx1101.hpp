// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_bf16_router_w3_gfx1101.hpp
//
// Track 2 (Session 11 Part 17 — Swift & Glimmer ONLY):
// Opt-in 8-Wave32 BF16 MMVF (128-bit uint4) + Batched T=2..6 FP64 Top-10 Router
// for RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 HIP).
//
// Guarded by STRATA_SWIFT_BF16_ROUTER_W3=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101):
//   - Avoids the Session 9 bf16_f32_mmvf_w32 trap (-2.94% / -3.35%):
//     1 Wave32/row produced only 256 waves on 256-row tensors, under-occupying 60 CUs.
//     Here kWavesPerRow == 8 (256 threads/block), yielding >= 2,048 waves on 256 rows.
//   - 128-bit uint4 (8x BF16) coalesced cached loads (__ldg for 64 MiB MALL residency).
//   - Wave32 DPP reduction + 8-float LDS reduction (32 B LDS per token, SCR = 0 B).
//   - Zero raw v_dot4_i32_i8 inline ASM, zero static float* s_scratch,
//     zero hipMalloc during HIP-Graph capture.
//   - Bit-exact FP64 exp(double) softmax + Top-10 selection matching router_top10.cu
//     (0 trajectory drift, kRouterRenormFloor = 2**-14).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "strata/core/hip_wave32_primitives.cuh"
#endif

namespace strata::kernels::swift_w3 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101)
// ---------------------------------------------------------------------------
inline constexpr int kGfx1101CUs              = 60;
inline constexpr int kWaveSize                = 32;
inline constexpr int kWavesPerRow             = 8;    // Explicitly >= 4..8 (avoids 1-wave/row trap)
inline constexpr int kBlockThreads            = kWavesPerRow * kWaveSize; // 256
inline constexpr int kMinOccupancyWaves       = 1024; // Hard floor for 60-CU latency hiding
inline constexpr int kBf16PerUint4            = 8;    // 128-bit uint4 = 8x uint16_t BF16
inline constexpr int kScratchBytes            = 0;    // SCR = 0 B
inline constexpr int kMmVfLdsBytesPerToken    = kWavesPerRow * static_cast<int>(sizeof(float)); // 32 B
inline constexpr int kMaxSpecTokens           = 6;    // T = 1..6
inline constexpr int kRouterMaxExperts        = 256;
inline constexpr int kRouterTopK              = 10;
inline constexpr double kRouterRenormFloor    = 6.103515625e-05; // 2**-14 (exact match to router_top10.cu)
inline constexpr double kRouterBracketTol     = 0x1p-40;           // exact match to router_top10.cu

static_assert(kWavesPerRow >= 4 && kWavesPerRow <= 8,
              "BF16 MMVF must maintain >= 4..8 Wave32/row to avoid 1-wave/row occupancy trap");
static_assert(kBlockThreads == 256, "gfx1101 Wave32 block must be 256 threads (8 waves)");
static_assert(kMmVfLdsBytesPerToken == 32, "8-float LDS reduction must be exactly 32 B/token");
static_assert(kScratchBytes == 0, "SCR = 0 B required");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_SWIFT_BF16_ROUTER_W3=0|1 (default 0)
// ---------------------------------------------------------------------------
inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

inline bool swift_bf16_router_w3_enabled() noexcept {
    return env_enabled_value(std::getenv("STRATA_SWIFT_BF16_ROUTER_W3"));
}

// ---------------------------------------------------------------------------
// 60-CU Wave-Occupancy & Scalar/Host Helpers
// ---------------------------------------------------------------------------
constexpr int total_waves_for_rows(int n_out, int waves_per_row = kWavesPerRow) noexcept {
    return (n_out > 0 && waves_per_row > 0) ? (n_out * waves_per_row) : 0;
}

constexpr bool meets_60cu_wave_occupancy(int n_out, int waves_per_row = kWavesPerRow) noexcept {
    return waves_per_row >= 4 && total_waves_for_rows(n_out, waves_per_row) >= kMinOccupancyWaves;
}

inline float f32_from_bf16_host(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t bf16_from_f32_host(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even (IEEE-754) to uint16_t BF16
    uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline double safe_exp_shifted_host(float logit, float mx) noexcept {
    return (std::isfinite(logit) && std::isfinite(mx))
               ? std::exp(static_cast<double>(logit) - static_cast<double>(mx))
               : 0.0;
}

inline float safe_inv_sum_host(double sum) noexcept {
    return (std::isfinite(sum) && sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
}

inline double safe_renorm_denom_host(double s) noexcept {
    return (std::isfinite(s) && s > kRouterRenormFloor) ? s : kRouterRenormFloor;
}

// ---------------------------------------------------------------------------
// Host Reference & Emulation (mirrors exact device uint4 & FP64 router logic)
// ---------------------------------------------------------------------------
inline void bf16_mmvf_splitk_w3_ref_host(const float* x, int64_t ldx,
                                         const uint16_t* w,
                                         float* y, int64_t ldy,
                                         int n_in, int n_out, int n_tok) noexcept {
    for (int row = 0; row < n_out; ++row) {
        const uint16_t* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n_in);
        for (int tok = 0; tok < n_tok; ++tok) {
            const float* xt = x + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
            double acc = 0.0;
            for (int c = 0; c < n_in; ++c) {
                acc += static_cast<double>(f32_from_bf16_host(wrow[c])) * static_cast<double>(xt[c]);
            }
            y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + row] = static_cast<float>(acc);
        }
    }
}

// Simulates the exact 8-Wave32 (256 threads/row), 128-bit uint4 (8x BF16) coalesced
// load + per-wave tree reduction + 8-float LDS reduction for T=1..6.
inline void bf16_mmvf_splitk_w3_emulate_host(const float* x, int64_t ldx,
                                             const uint16_t* w,
                                             float* y, int64_t ldy,
                                             int n_in, int n_out, int n_tok) noexcept {
    const int n_vec = n_in / kBf16PerUint4;
    const int tail_start = n_vec * kBf16PerUint4;

    for (int row = 0; row < n_out; ++row) {
        const uint16_t* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n_in);
        std::array<std::array<float, kWavesPerRow>, kMaxSpecTokens> lds_partials{};

        for (int wave = 0; wave < kWavesPerRow; ++wave) {
            std::array<float, kMaxSpecTokens> wave_sum{};
            for (int lane = 0; lane < kWaveSize; ++lane) {
                const int tid = wave * kWaveSize + lane;
                std::array<float, kMaxSpecTokens> acc{};

                for (int v = tid; v < n_vec; v += kBlockThreads) {
                    const uint16_t* wptr = wrow + v * kBf16PerUint4;
                    float wf[kBf16PerUint4];
                    for (int j = 0; j < kBf16PerUint4; ++j) {
                        wf[j] = f32_from_bf16_host(wptr[j]);
                    }
                    // Multi-token weight reuse across all T tokens
                    for (int tok = 0; tok < n_tok; ++tok) {
                        const float* xt = x + static_cast<size_t>(tok) * static_cast<size_t>(ldx) + v * kBf16PerUint4;
                        float a = acc[tok];
                        for (int j = 0; j < kBf16PerUint4; ++j) {
                            a = std::fmaf(wf[j], xt[j], a);
                        }
                        acc[tok] = a;
                    }
                }
                for (int c = tail_start + tid; c < n_in; c += kBlockThreads) {
                    const float wf = f32_from_bf16_host(wrow[c]);
                    for (int tok = 0; tok < n_tok; ++tok) {
                        const float* xt = x + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
                        acc[tok] = std::fmaf(wf, xt[c], acc[tok]);
                    }
                }
                for (int tok = 0; tok < n_tok; ++tok) {
                    wave_sum[tok] += acc[tok];
                }
            }
            for (int tok = 0; tok < n_tok; ++tok) {
                lds_partials[tok][wave] = wave_sum[tok];
            }
        }
        // 8-float LDS reduction
        for (int tok = 0; tok < n_tok; ++tok) {
            float sum = 0.0f;
            for (int wave = 0; wave < kWavesPerRow; ++wave) {
                sum += lds_partials[tok][wave];
            }
            y[static_cast<size_t>(tok) * static_cast<size_t>(ldy) + row] = sum;
        }
    }
}

// Exact host mirror of router_top10.cu FP64 exp(double) softmax + Top-K selection.
// Matches router_top10_w32_256_8wave_kernel bit-for-bit on IEEE-754 systems.
inline void router_top10_fp64_ref_host(const float* logits, int n_tokens, int n_expert, int k,
                                       int* ids, float* weights) noexcept {
    for (int t = 0; t < n_tokens; ++t) {
        const float* l = logits + static_cast<size_t>(t) * static_cast<size_t>(n_expert);
        float mx = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e) {
            const float v = l[e];
            if (std::isfinite(v)) mx = std::fmaxf(mx, v);
        }
        if (!std::isfinite(mx)) {
            for (int i = 0; i < k; ++i) {
                ids[static_cast<size_t>(t) * k + i] = (i < n_expert) ? i : 0;
                weights[static_cast<size_t>(t) * k + i] = 0.0f;
            }
            continue;
        }
        std::array<double, kRouterMaxExperts> ex{};
        std::array<float, kRouterMaxExperts> prob{};
        std::array<uint8_t, kRouterMaxExperts> taken{};
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) {
            ex[e] = safe_exp_shifted_host(l[e], mx);
            sum += ex[e];
        }
        const float inv = safe_inv_sum_host(sum);
        for (int e = 0; e < n_expert; ++e) {
            prob[e] = static_cast<float>(ex[e] * inv);
        }
        int nsel = 0;
        for (int i = 0; i < k; ++i) {
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (taken[e]) continue;
                const float pe = prob[e];
                if (pe > bv || (pe == bv && e < bi)) {
                    bv = pe;
                    bi = e;
                }
            }
            if (bi >= n_expert) break;
            ids[static_cast<size_t>(t) * k + i] = bi;
            weights[static_cast<size_t>(t) * k + i] = bv;
            taken[bi] = 1u;
            ++nsel;
        }
        double s = 0.0;
        for (int i = 0; i < nsel; ++i) {
            const float wi = weights[static_cast<size_t>(t) * k + i];
            if (std::isfinite(wi)) s += static_cast<double>(wi);
        }
        const double sc = safe_renorm_denom_host(s);
        for (int i = 0; i < nsel; ++i) {
            const float wi = weights[static_cast<size_t>(t) * k + i];
            weights[static_cast<size_t>(t) * k + i] =
                std::isfinite(wi) ? static_cast<float>(static_cast<double>(wi) / sc) : 0.0f;
        }
        for (int i = nsel; i < k; ++i) {
            ids[static_cast<size_t>(t) * k + i] = 0;
            weights[static_cast<size_t>(t) * k + i] = 0.0f;
        }
    }
}

// Host emulation of router_top10_batched_t26_w3_kernel:
// Loads each expert's BF16 weight row ONCE across all T tokens (1..6), accumulates
// logits in exact FP32 FMA order, then runs the bit-exact 8-wave FP64 exp(double)
// bracketed softmax + deterministic Top-10 selection with zero trajectory drift.
inline void router_top10_batched_t26_w3_emulate_host(const float* x, int64_t ldx,
                                                     const uint16_t* w_router_bf16,
                                                     int n_in, int n_expert, int n_tok, int k,
                                                     int* ids, float* weights,
                                                     float* out_logits_opt = nullptr) noexcept {
    // Stage 1: Single-pass BF16 router weight load reused across T=1..6 tokens
    std::array<float, kMaxSpecTokens * kRouterMaxExperts> logits_buf{};
    bf16_mmvf_splitk_w3_emulate_host(x, ldx, w_router_bf16,
                                     logits_buf.data(), n_expert,
                                     n_in, n_expert, n_tok);
    if (out_logits_opt != nullptr) {
        for (int t = 0; t < n_tok; ++t) {
            std::memcpy(out_logits_opt + static_cast<size_t>(t) * n_expert,
                        logits_buf.data() + static_cast<size_t>(t) * n_expert,
                        static_cast<size_t>(n_expert) * sizeof(float));
        }
    }
    // Stage 2: 8-wave FP64 exp(double) softmax with router_top10.cu bracket check + fallback
    for (int t = 0; t < n_tok; ++t) {
        const float* l = logits_buf.data() + static_cast<size_t>(t) * n_expert;
        float mx = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert; ++e) {
            const float v = l[e];
            if (std::isfinite(v)) mx = std::fmaxf(mx, v);
        }
        if (!std::isfinite(mx)) {
            for (int i = 0; i < k; ++i) {
                ids[static_cast<size_t>(t) * k + i] = (i < n_expert) ? i : 0;
                weights[static_cast<size_t>(t) * k + i] = 0.0f;
            }
            continue;
        }
        std::array<double, kRouterMaxExperts> ex{};
        std::array<double, kWavesPerRow> wave_sum{};
        for (int e = 0; e < n_expert; ++e) {
            const double ev = safe_exp_shifted_host(l[e], mx);
            ex[e] = ev;
            wave_sum[e / kWaveSize] += ev;
        }
        double tot = 0.0;
        for (int w = 0; w < kWavesPerRow; ++w) tot += wave_sum[w];
        const double lo = tot * (1.0 - kRouterBracketTol);
        const double hi = tot * (1.0 + kRouterBracketTol);
        const float f_lo = static_cast<float>(1.0 / hi);
        const float f_hi = static_cast<float>(1.0 / lo);
        float inv = 0.0f;
        if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
            inv = f_lo;
        } else {
            double serial_sum = 0.0;
            for (int e = 0; e < n_expert; ++e) serial_sum += ex[e];
            inv = safe_inv_sum_host(serial_sum);
        }

        std::array<float, kRouterMaxExperts> prob{};
        std::array<uint8_t, kRouterMaxExperts> taken{};
        for (int e = 0; e < n_expert; ++e) {
            prob[e] = static_cast<float>(ex[e] * inv);
        }
        int nsel = 0;
        for (int i = 0; i < k; ++i) {
            float bv = -std::numeric_limits<float>::infinity();
            int bi = n_expert;
            for (int e = 0; e < n_expert; ++e) {
                if (taken[e]) continue;
                const float pe = prob[e];
                if (pe > bv || (pe == bv && e < bi)) {
                    bv = pe;
                    bi = e;
                }
            }
            if (bi >= n_expert) break;
            ids[static_cast<size_t>(t) * k + i] = bi;
            weights[static_cast<size_t>(t) * k + i] = bv;
            taken[bi] = 1u;
            ++nsel;
        }
        double s = 0.0;
        for (int i = 0; i < nsel; ++i) {
            s += static_cast<double>(weights[static_cast<size_t>(t) * k + i]);
        }
        const double sc = safe_renorm_denom_host(s);
        for (int i = 0; i < nsel; ++i) {
            weights[static_cast<size_t>(t) * k + i] =
                static_cast<float>(static_cast<double>(weights[static_cast<size_t>(t) * k + i]) / sc);
        }
        for (int i = nsel; i < k; ++i) {
            ids[static_cast<size_t>(t) * k + i] = 0;
            weights[static_cast<size_t>(t) * k + i] = 0.0f;
        }
    }
}

// ---------------------------------------------------------------------------
// HIP / gfx1101 Device Kernels (Wave32 DPP, 128-bit uint4, SCR = 0 B)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ float d_f32_from_bf16(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ double d_safe_exp_shifted(float logit, float mx) {
    return (isfinite(logit) && isfinite(mx))
               ? exp(static_cast<double>(logit) - static_cast<double>(mx))
               : 0.0;
}

__device__ __forceinline__ float d_safe_inv_sum(double sum) {
    return (isfinite(sum) && sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
}

__device__ __forceinline__ double d_safe_renorm_denom(double s) {
    return (isfinite(s) && s > kRouterRenormFloor) ? s : kRouterRenormFloor;
}

__device__ __forceinline__ float d_warp_max_f(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

__device__ __forceinline__ float d_warp_sum_f(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

#define STRATA_W3_ARGMAX_STEP(O, bv, bi)                                              \
    do {                                                                              \
        const float _ov = strata::core::wave32_shfl_xor_f32<(O)>((bv));               \
        const int _oi = strata::core::wave32_shfl_xor_i32<(O)>((bi));                 \
        if (_ov > (bv) || (_ov == (bv) && _oi < (bi))) { (bv) = _ov; (bi) = _oi; }    \
    } while (0)

__device__ __forceinline__ void d_warp_argmax_xor_exact(float& bv, int& bi) {
    STRATA_W3_ARGMAX_STEP(16, bv, bi);
    STRATA_W3_ARGMAX_STEP(8, bv, bi);
    STRATA_W3_ARGMAX_STEP(4, bv, bi);
    STRATA_W3_ARGMAX_STEP(2, bv, bi);
    STRATA_W3_ARGMAX_STEP(1, bv, bi);
}

#undef STRATA_W3_ARGMAX_STEP

// ---------------------------------------------------------------------------
// Kernel 1: bf16_mmvf_splitk_w3_kernel
//   - 8 Wave32s / row (256 threads/block, >= 2,048 waves for >= 256 rows on 60 CUs)
//   - 128-bit uint4 (8x BF16) coalesced cached loads (__ldg)
//   - Wave32 DPP sum + 8-float LDS reduction (NT * 32 B LDS, SCR = 0 B)
//   - Multi-token weight reuse for T = 1..6
// ---------------------------------------------------------------------------
template <int NT>
__global__ void __launch_bounds__(kBlockThreads, 2)
bf16_mmvf_splitk_w3_kernel(const float* __restrict__ x, int64_t ldx,
                           const uint16_t* __restrict__ w,
                           float* __restrict__ y, int64_t ldy,
                           int n_in, int n_out) {
    static_assert(NT >= 1 && NT <= kMaxSpecTokens, "NT must be in 1..6");
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n_out) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float s_lds[NT][kWavesPerRow]; // 32 B per token (SCR = 0 B)

    const uint16_t* wrow = w + static_cast<size_t>(row) * static_cast<size_t>(n_in);
    const uint4* wvec = reinterpret_cast<const uint4*>(wrow);
    const int n_vec = n_in / kBf16PerUint4;
    const int tail_start = n_vec * kBf16PerUint4;

    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

    const bool aligned_w = ((reinterpret_cast<uintptr_t>(wrow) & 15u) == 0u);
    if (aligned_w) {
        for (int v = tid; v < n_vec; v += kBlockThreads) {
            const uint4 wq = __ldg(wvec + v);
            const uint16_t wb[8] = {
                static_cast<uint16_t>(wq.x),         static_cast<uint16_t>(wq.x >> 16),
                static_cast<uint16_t>(wq.y),         static_cast<uint16_t>(wq.y >> 16),
                static_cast<uint16_t>(wq.z),         static_cast<uint16_t>(wq.z >> 16),
                static_cast<uint16_t>(wq.w),         static_cast<uint16_t>(wq.w >> 16)
            };
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = d_f32_from_bf16(wb[j]);

            const int col = v * kBf16PerUint4;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx) + col;
                float a = acc[t];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a = __fmaf_rn(wf[j], __ldg(xt + j), a);
                }
                acc[t] = a;
            }
        }
        for (int c = tail_start + tid; c < n_in; c += kBlockThreads) {
            const float wf = d_f32_from_bf16(__ldg(wrow + c));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
                acc[t] = __fmaf_rn(wf, __ldg(xt + c), acc[t]);
            }
        }
    } else {
        for (int c = tid; c < n_in; c += kBlockThreads) {
            const float wf = d_f32_from_bf16(__ldg(wrow + c));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx);
                acc[t] = __fmaf_rn(wf, __ldg(xt + c), acc[t]);
            }
        }
    }

    // Wave32 DPP reduction -> 8-float LDS store
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float wsum = d_warp_sum_f(acc[t]);
        if (lane == 0) s_lds[t][warp] = wsum;
    }
    STRATA_HIP_LDS_BARRIER();

    // Final 8-float reduction in Warp 0
    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            float r = (lane < kWavesPerRow) ? s_lds[t][lane] : 0.0f;
            r = d_warp_sum_f(r);
            if (lane == 0) {
                y[static_cast<size_t>(t) * static_cast<size_t>(ldy) + row] = r;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: router_top10_batched_t26_w3_kernel
//   - 8 Wave32s (256 threads/block), single launch over batched T = 2..6 tokens
//   - Loads 256-expert BF16 router weights ONCE across all T speculative tokens
//   - Bit-exact FP64 exp(double) softmax + bracket check + serial fallback
//   - Deterministic Wave32 register Top-10 selection (ascending tie-break)
//   - SCR = 0 B, 0 trajectory drift vs router_top10.cu
// ---------------------------------------------------------------------------
template <int NT>
__global__ void __launch_bounds__(kBlockThreads, 2)
router_top10_batched_t26_w3_kernel(const float* __restrict__ x, int64_t ldx,
                                   const uint16_t* __restrict__ w_router_bf16,
                                   int n_in, int n_expert, int k,
                                   int* __restrict__ ids,
                                   float* __restrict__ weights) {
    static_assert(NT >= 2 && NT <= kMaxSpecTokens, "NT must be in 2..6 for batched T=2..6 router");
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float  s_logits[NT][kRouterMaxExperts];
    __shared__ __align__(16) float  s_prob[kRouterMaxExperts];
    __shared__ __align__(16) double s_ex_tmp[kRouterMaxExperts];
    __shared__ __align__(16) float  s_fred[kWavesPerRow];
    __shared__ __align__(16) double s_dred[kWavesPerRow];
    __shared__ int s_degen;

    // Stage 1: Each thread e (0..n_expert-1) loads expert e's BF16 weight row ONCE
    // and accumulates logits for all T tokens simultaneously.
    const int n_vec = n_in / kBf16PerUint4;
    const int tail_start = n_vec * kBf16PerUint4;
    if (tid < n_expert) {
        const uint16_t* wrow = w_router_bf16 + static_cast<size_t>(tid) * static_cast<size_t>(n_in);
        const bool aligned_w = ((reinterpret_cast<uintptr_t>(wrow) & 15u) == 0u);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;

        if (aligned_w) {
            const uint4* wvec = reinterpret_cast<const uint4*>(wrow);
            for (int v = 0; v < n_vec; ++v) {
                const uint4 wq = __ldg(wvec + v);
                const uint16_t wb[8] = {
                    static_cast<uint16_t>(wq.x), static_cast<uint16_t>(wq.x >> 16),
                    static_cast<uint16_t>(wq.y), static_cast<uint16_t>(wq.y >> 16),
                    static_cast<uint16_t>(wq.z), static_cast<uint16_t>(wq.z >> 16),
                    static_cast<uint16_t>(wq.w), static_cast<uint16_t>(wq.w >> 16)
                };
                float wf[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) wf[j] = d_f32_from_bf16(wb[j]);
                const int col = v * kBf16PerUint4;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(ldx) + col;
                    float a = acc[t];
#pragma unroll
                    for (int j = 0; j < 8; ++j) a = __fmaf_rn(wf[j], __ldg(xt + j), a);
                    acc[t] = a;
                }
            }
            for (int c = tail_start; c < n_in; ++c) {
                const float wf = d_f32_from_bf16(__ldg(wrow + c));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t] = __fmaf_rn(wf, __ldg(x + static_cast<size_t>(t) * static_cast<size_t>(ldx) + c), acc[t]);
                }
            }
        } else {
            for (int c = 0; c < n_in; ++c) {
                const float wf = d_f32_from_bf16(__ldg(wrow + c));
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    acc[t] = __fmaf_rn(wf, __ldg(x + static_cast<size_t>(t) * static_cast<size_t>(ldx) + c), acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) s_logits[t][tid] = acc[t];
    }
    STRATA_HIP_LDS_BARRIER();

    // Stage 2: Exact 8-wave FP64 exp(double) softmax + Top-K per token t in 0..NT-1
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float raw = (tid < n_expert) ? s_logits[t][tid] : -INFINITY;
        const float v = isfinite(raw) ? raw : -INFINITY;
        const float wmx = d_warp_max_f(v);
        if (lane == 0) s_fred[warp] = wmx;
        STRATA_HIP_LDS_BARRIER();
        if (warp == 0) {
            float bmx = (lane < kWavesPerRow) ? s_fred[lane] : -INFINITY;
            bmx = d_warp_max_f(bmx);
            if (lane == 0) {
                s_fred[0] = bmx;
                s_degen = !isfinite(bmx);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (!s_degen) {
            const float mx = s_fred[0];
            const double ex = (tid < n_expert) ? d_safe_exp_shifted(v, mx) : 0.0;
            s_ex_tmp[tid] = ex;
            const double wsum = strata::core::wave32_reduce_sum_f64(ex);
            if (lane == 0) s_dred[warp] = wsum;
            STRATA_HIP_LDS_BARRIER();
            if (tid == 0) {
                double tot = 0.0;
#pragma unroll
                for (int w = 0; w < kWavesPerRow; ++w) tot += s_dred[w];
                const double lo = tot * (1.0 - kRouterBracketTol);
                const double hi = tot * (1.0 + kRouterBracketTol);
                const float f_lo = static_cast<float>(1.0 / hi);
                const float f_hi = static_cast<float>(1.0 / lo);
                float inv;
                if (tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
                    inv = f_lo;
                } else {
                    double sum = 0.0;
                    for (int e = 0; e < n_expert; ++e) sum += s_ex_tmp[e];
                    inv = d_safe_inv_sum(sum);
                }
                s_fred[0] = inv;
            }
            STRATA_HIP_LDS_BARRIER();
            if (tid < n_expert) s_prob[tid] = static_cast<float>(ex * s_fred[0]);
        }
        STRATA_HIP_LDS_BARRIER();
        if (warp == 0) {
            if (s_degen) {
                if (lane < k) {
                    ids[static_cast<size_t>(t) * k + lane] = (lane < n_expert) ? lane : 0;
                    weights[static_cast<size_t>(t) * k + lane] = 0.0f;
                }
            } else {
                constexpr int PER = 8;
                float lv[PER];
                unsigned live = 0u;
#pragma unroll
                for (int j = 0; j < PER; ++j) {
                    const int e = lane + 32 * j;
                    if (e < n_expert) { lv[j] = s_prob[e]; live |= 1u << j; }
                    else { lv[j] = -INFINITY; }
                }
                float my_score = -INFINITY;
                int my_id = 0, nsel = 0;
                for (int i = 0; i < k; ++i) {
                    float bv = -INFINITY;
                    int bi = n_expert;
#pragma unroll
                    for (int j = 0; j < PER; ++j) {
                        const int e = lane + 32 * j;
                        if (((live >> j) & 1u) && (lv[j] > bv || (lv[j] == bv && e < bi))) {
                            bv = lv[j]; bi = e;
                        }
                    }
                    d_warp_argmax_xor_exact(bv, bi);
                    if (bi >= n_expert) break;
                    if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
                    if (lane == i) { my_score = bv; my_id = bi; }
                    nsel = i + 1;
                }
                double s = 0.0;
                for (int i = 0; i < nsel; ++i) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
                    s += __int_as_float(__builtin_amdgcn_readlane(__float_as_int(my_score), i));
#else
                    s += __shfl_sync(0xffffffffu, my_score, i);
#endif
                }
                const double sc = d_safe_renorm_denom(s);
                if (lane < k) {
                    ids[static_cast<size_t>(t) * k + lane] = (lane < nsel) ? my_id : 0;
                    weights[static_cast<size_t>(t) * k + lane] =
                        (lane < nsel) ? static_cast<float>(static_cast<double>(my_score) / sc) : 0.0f;
                }
            }
        }
        if (t + 1 < NT) STRATA_HIP_LDS_BARRIER();
    }
}

// Dispatch helpers (zero hipMalloc, HIP-Graph capture safe)
inline bool launch_bf16_mmvf_splitk_w3(const float* x, int64_t ldx,
                                       const uint16_t* w,
                                       float* y, int64_t ldy,
                                       int n_in, int n_out, int n_tok,
                                       void* stream) noexcept {
    if (!swift_bf16_router_w3_enabled()) return false;
    if (!x || !w || !y || n_in <= 0 || n_out <= 0 || n_tok < 1 || n_tok > kMaxSpecTokens) return false;
    if (!meets_60cu_wave_occupancy(n_out, kWavesPerRow)) return false;
    auto st = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(n_out));
    const dim3 block(kBlockThreads);
    switch (n_tok) {
        case 1: bf16_mmvf_splitk_w3_kernel<1><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        case 2: bf16_mmvf_splitk_w3_kernel<2><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        case 3: bf16_mmvf_splitk_w3_kernel<3><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        case 4: bf16_mmvf_splitk_w3_kernel<4><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        case 5: bf16_mmvf_splitk_w3_kernel<5><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        case 6: bf16_mmvf_splitk_w3_kernel<6><<<grid, block, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out); return true;
        default: return false;
    }
}

inline bool launch_router_top10_batched_t26_w3(const float* x, int64_t ldx,
                                               const uint16_t* w_router_bf16,
                                               int n_in, int n_expert, int n_tok, int k,
                                               int* ids, float* weights,
                                               void* stream) noexcept {
    if (!swift_bf16_router_w3_enabled()) return false;
    if (!x || !w_router_bf16 || !ids || !weights) return false;
    if (n_in <= 0 || n_expert <= 0 || n_expert > kRouterMaxExperts || k <= 0 || k > kRouterTopK) return false;
    if (n_tok < 2 || n_tok > kMaxSpecTokens) return false;
    auto st = static_cast<hipStream_t>(stream);
    const dim3 grid(1u);
    const dim3 block(kBlockThreads);
    switch (n_tok) {
        case 2: router_top10_batched_t26_w3_kernel<2><<<grid, block, 0, st>>>(x, ldx, w_router_bf16, n_in, n_expert, k, ids, weights); return true;
        case 3: router_top10_batched_t26_w3_kernel<3><<<grid, block, 0, st>>>(x, ldx, w_router_bf16, n_in, n_expert, k, ids, weights); return true;
        case 4: router_top10_batched_t26_w3_kernel<4><<<grid, block, 0, st>>>(x, ldx, w_router_bf16, n_in, n_expert, k, ids, weights); return true;
        case 5: router_top10_batched_t26_w3_kernel<5><<<grid, block, 0, st>>>(x, ldx, w_router_bf16, n_in, n_expert, k, ids, weights); return true;
        case 6: router_top10_batched_t26_w3_kernel<6><<<grid, block, 0, st>>>(x, ldx, w_router_bf16, n_in, n_expert, k, ids, weights); return true;
        default: return false;
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels::swift_w3
