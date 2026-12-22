#pragma once
// RX 7800 XT (gfx1101) opt-in prefill tail fusion kernels & host exact references.
// Toggle: STRATA_PF_TAIL_VEC4=0|1 (default 0 for safe A/B).
//
// Targets measured Session 10 Wave 1 bottlenecks in 8K fresh prefill (docs/RX7800XT_MEASURED_LEDGER.md):
//   - moe_combine16:   30.03 ms -> 128-bit uint4 (8x FP16) vectorized gather + NT streaming, 0 B LDS, SCR=0 B.
//   - gdn_conv_l2_h16: 26.73 ms -> 4-channel-per-thread float4 causal conv1d (K=4) + SiLU + L2-norm fused, SCR=0 B.
//
// LOCKED CONSTRAINTS:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B, STRATA_KV_FP8 = 0
//   - Scalar tail safe for odd D / odd C

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::tail_vec4 {

inline constexpr int kMaxScratchBytes   = 0;
inline constexpr int kMoeCombineLdsBytes = 0;
inline constexpr int kConvWidth         = 4;
inline constexpr int kConvTile          = 64;
inline constexpr int kGdnHeadDim        = 128;

/// Opt-in environment toggle: STRATA_PF_TAIL_VEC4=0|1 (default 0).
inline bool pf_tail_vec4_enabled() noexcept {
    const char* env = std::getenv("STRATA_PF_TAIL_VEC4");
    if (!env || env[0] == '\0') return false;
    return env[0] == '1';
}

inline bool is_aligned_16(const void* ptr) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 15u) == 0u;
}

/// Exact IEEE-754 binary16 -> binary32 conversion (host-safe, zero intrinsics).
inline float fp16_bits_to_f32(std::uint16_t h) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t out_bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            out_bits = sign;
        } else {
            // Subnormal binary16 -> normal binary32
            std::uint32_t m = mant;
            std::uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out_bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        out_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out_bits, sizeof(f));
    return f;
}

/// Exact IEEE-754 binary32 -> binary16 conversion (round-to-nearest-even).
inline std::uint16_t f32_to_fp16_bits(float f) noexcept {
    std::uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::int32_t  exp  = static_cast<std::int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = x & 0x007FFFFFu;

    if (((x >> 23) & 0xFFu) == 0xFFu) {
        // Inf / NaN
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp >= 31) {
        // Overflow -> +/- Inf
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<std::uint16_t>(sign);
        mant |= 0x00800000u;
        const std::uint32_t shift = static_cast<std::uint32_t>(14 - exp);
        const std::uint32_t round_bit = 1u << (shift - 1);
        const std::uint32_t mask = (1u << shift) - 1u;
        std::uint32_t res = mant >> shift;
        const std::uint32_t rem = mant & mask;
        if (rem > round_bit || (rem == round_bit && (res & 1u))) {
            ++res;
        }
        return static_cast<std::uint16_t>(sign | res);
    }
    const std::uint32_t round_bit = 0x00001000u;
    const std::uint32_t mask = 0x00001FFFu;
    std::uint32_t res = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    const std::uint32_t rem = mant & mask;
    if (rem > round_bit || (rem == round_bit && (res & 1u))) {
        ++res;
    }
    return static_cast<std::uint16_t>(sign | res);
}

inline float host_sigm(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float host_silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

// ============================================================================
// 1. moe_combine16_vec4: exact host reference & vec4 simulator
// ============================================================================

/// Scalar reference matching kernels_moe_qsa.cuh::moe_combine16_kernel arithmetic:
///   bo[t, d] = sum_{k=0}^{top_k-1} fmaf(w[t, k], fp16(Dm[slot[t, k], d]), 0) + shared[t, d] * sigm(sg[t])
inline void moe_combine16_ref(
    const std::uint16_t* dm16,
    const std::int32_t*  slot,
    const float*         w,
    const float*         shared,
    const float*         sg,
    float*               bo,
    std::int64_t         T,
    std::int64_t         D,
    int                  top_k) noexcept
{
    for (std::int64_t t = 0; t < T; ++t) {
        const float g = host_sigm(sg[t]);
        const std::int64_t base = t * D;
        for (std::int64_t d = 0; d < D; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const std::int64_t r = slot[t * top_k + k];
                const float v = fp16_bits_to_f32(dm16[r * D + d]);
                acc = std::fmaf(w[t * top_k + k], v, acc);
            }
            bo[base + d] = acc + shared[base + d] * g;
        }
    }
}

/// Exact host simulator of moe_combine16_vec4_kernel:
///   - Vectorized 8-FP16 (128-bit uint4) loop for d in [0, D8 * 8)
///   - Scalar tail loop for d in [D8 * 8, D) (safe for odd D such as D=2053)
inline void moe_combine16_vec4_host(
    const std::uint16_t* dm16,
    const std::int32_t*  slot,
    const float*         w,
    const float*         shared,
    const float*         sg,
    float*               bo,
    std::int64_t         T,
    std::int64_t         D,
    int                  top_k) noexcept
{
    const std::int64_t D8 = D / 8;
    for (std::int64_t t = 0; t < T; ++t) {
        const float g = host_sigm(sg[t]);
        const std::int64_t t_base = t * D;
        const std::int64_t r_base = t * top_k;

        // 128-bit (8x FP16 = 16 B) vectorized body
        for (std::int64_t v = 0; v < D8; ++v) {
            const std::int64_t d0 = v * 8;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int k = 0; k < top_k; ++k) {
                const std::int64_t row_off = static_cast<std::int64_t>(slot[r_base + k]) * D + d0;
                const float wk = w[r_base + k];
                std::uint16_t raw[8];
                std::memcpy(raw, dm16 + row_off, sizeof(raw)); // 128-bit uint4 load equivalent
                for (int j = 0; j < 8; ++j) {
                    acc[j] = std::fmaf(wk, fp16_bits_to_f32(raw[j]), acc[j]);
                }
            }
            for (int j = 0; j < 8; ++j) {
                bo[t_base + d0 + j] = acc[j] + shared[t_base + d0 + j] * g;
            }
        }

        // Scalar tail for odd D (D % 8 != 0)
        for (std::int64_t d = D8 * 8; d < D; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const std::int64_t row_off = static_cast<std::int64_t>(slot[r_base + k]) * D + d;
                acc = std::fmaf(w[r_base + k], fp16_bits_to_f32(dm16[row_off]), acc);
            }
            bo[t_base + d] = acc + shared[t_base + d] * g;
        }
    }
}

// ============================================================================
// 2. gdn_conv_l2_h16_vec4: exact host reference & vec4 simulator
// ============================================================================

/// Scalar reference matching gdn_wmma12.inc::gdn_conv_l2_h16_kernel:
///   - Causal depthwise conv1d (width 4):
///       s(t, c) = sum_{j=0}^{3} x(t - 3 + j, c) * w[c * 4 + j]
///     where x(t, c) = qkv[t * C + c] for t >= 0, else (hist ? hist[c * 3 + (t + 3)] : 0.0f).
///   - SiLU activation: y = s / (1 + exp(-s))
///   - For Q/K heads (head_idx < 2 * n_qk_heads, head_dim = 128):
///       inv = 1 / sqrt(sum_{c in head} y(t, c)^2 + eps); y *= inv
///   - Cast to IEEE FP16 bits -> h16[t * C + c]
inline void gdn_conv_l2_h16_ref(
    const float*   hist,
    const float*   qkv,
    const float*   conv_w,
    std::uint16_t* h16,
    std::int64_t   T,
    int            C,
    int            n_qk_heads,
    int            head_dim,
    float          eps) noexcept
{
    auto input_at = [&](std::int64_t t, int c) -> float {
        if (t >= 0) return qkv[t * C + c];
        if (!hist) return 0.0f;
        return hist[c * 3 + static_cast<int>(t + 3)];
    };

    const int n_heads = C / head_dim;
    for (std::int64_t t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            const int c0 = h * head_dim;
            const bool do_norm = (h < 2 * n_qk_heads);
            float sum_sq = 0.0f;
            for (int i = 0; i < head_dim; ++i) {
                const int c = c0 + i;
                const float s = input_at(t - 3, c) * conv_w[c * 4 + 0]
                              + input_at(t - 2, c) * conv_w[c * 4 + 1]
                              + input_at(t - 1, c) * conv_w[c * 4 + 2]
                              + input_at(t,     c) * conv_w[c * 4 + 3];
                const float y = host_silu(s);
                if (do_norm) sum_sq += y * y;
                h16[t * C + c] = f32_to_fp16_bits(y);
            }
            if (do_norm) {
                const float inv = 1.0f / std::sqrt(sum_sq + eps);
                for (int i = 0; i < head_dim; ++i) {
                    const int c = c0 + i;
                    const float s = input_at(t - 3, c) * conv_w[c * 4 + 0]
                                  + input_at(t - 2, c) * conv_w[c * 4 + 1]
                                  + input_at(t - 1, c) * conv_w[c * 4 + 2]
                                  + input_at(t,     c) * conv_w[c * 4 + 3];
                    const float y = host_silu(s) * inv;
                    h16[t * C + c] = f32_to_fp16_bits(y);
                }
            }
        }
    }
}

/// Exact host simulator of gdn_conv_l2_h16_vec4_kernel:
///   - Processes 4 channels per lane (float4 input, 4x4 conv weights in registers)
///   - Computes causal depthwise conv1d + SiLU across CONV_TILE tokens
///   - Fuses L2 norm in registers (no global intermediate read/write!)
///   - Stores 4x FP16 packed per lane (uint2 equivalent)
inline void gdn_conv_l2_h16_vec4_host(
    const float*   hist,
    const float*   qkv,
    const float*   conv_w,
    std::uint16_t* h16,
    std::int64_t   T,
    int            C,
    int            n_qk_heads,
    int            head_dim,
    float          eps) noexcept
{
    auto input_at = [&](std::int64_t t, int c) -> float {
        if (t >= 0) return qkv[t * C + c];
        if (!hist) return 0.0f;
        return hist[c * 3 + static_cast<int>(t + 3)];
    };

    const int n_heads = C / head_dim;
    const int lanes4 = head_dim / 4; // 32 lanes per 128-channel head

    for (std::int64_t t0 = 0; t0 < T; t0 += kConvTile) {
        const std::int64_t t1 = (t0 + kConvTile < T) ? (t0 + kConvTile) : T;
        for (int h = 0; h < n_heads; ++h) {
            const int c0 = h * head_dim;
            const bool do_norm = (h < 2 * n_qk_heads);

            // Per-token register state across the 32 float4 lanes of this head
            for (std::int64_t t = t0; t < t1; ++t) {
                float reg_y[kGdnHeadDim];
                float sum_sq = 0.0f;
                for (int l4 = 0; l4 < lanes4; ++l4) {
                    const int cl = c0 + l4 * 4;
                    float lane_sq = 0.0f;
                    for (int k = 0; k < 4; ++k) {
                        const int c = cl + k;
                        const float s = input_at(t - 3, c) * conv_w[c * 4 + 0]
                                      + input_at(t - 2, c) * conv_w[c * 4 + 1]
                                      + input_at(t - 1, c) * conv_w[c * 4 + 2]
                                      + input_at(t,     c) * conv_w[c * 4 + 3];
                        const float y = host_silu(s);
                        reg_y[l4 * 4 + k] = y;
                        lane_sq += y * y;
                    }
                    if (do_norm) sum_sq += lane_sq;
                }
                const float inv = do_norm ? (1.0f / std::sqrt(sum_sq + eps)) : 1.0f;
                for (int l4 = 0; l4 < lanes4; ++l4) {
                    const int cl = c0 + l4 * 4;
                    std::uint16_t packed[4];
                    for (int k = 0; k < 4; ++k) {
                        const float val = do_norm ? (reg_y[l4 * 4 + k] * inv) : reg_y[l4 * 4 + k];
                        packed[k] = f32_to_fp16_bits(val);
                    }
                    std::memcpy(h16 + t * C + cl, packed, sizeof(packed)); // uint2 store equivalent
                }
            }
        }
    }
}

// ============================================================================
// 3. HIP gfx1101 Device Kernels (zero LDS for moe_combine16_vec4, SCR=0 B)
// ============================================================================
#if defined(__HIPCC__) && defined(__linux__)

__device__ __forceinline__ float dev_sigm(float x) {
    if (!isfinite(x)) return (x > 0.0f) ? 1.0f : 0.0f;
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 1.0f;
    return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ float dev_silu(float x) {
    if (!isfinite(x)) return (x > 0.0f) ? x : 0.0f;
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return x;
    return x / (1.0f + exp2f(-x * 1.4426950408889634f));
}

__device__ __forceinline__ uint4 dev_nt_load_u4(const uint4* ptr) {
#if defined(__clang__)
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ void dev_nt_store_f4(float4* ptr, float4 val) {
#if defined(__clang__)
    __builtin_nontemporal_store(val, ptr);
#else
    *ptr = val;
#endif
}

/// 128-bit uint4 (8x FP16) vectorized moe_combine16 kernel with NT streaming.
/// 0 B LDS, SCR = 0 B, scalar tail safe for arbitrary D (including odd D=2053).
__global__ void __launch_bounds__(256, 4) moe_combine16_vec4_kernel(
    const std::uint16_t* __restrict__ Dm16,
    const std::int32_t* __restrict__ slot,
    const float* __restrict__ w,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ bo,
    std::int64_t T,
    std::int64_t D,
    int top_k)
{
    const std::int64_t d8 = D >> 3;
    const std::int64_t tail_start = d8 << 3;
    const std::int64_t has_tail = (D > tail_start) ? 1 : 0;
    const std::int64_t work_per_tok = d8 + has_tail;
    const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= T * work_per_tok) return;

    const std::int64_t t = idx / work_per_tok;
    const std::int64_t local_idx = idx - t * work_per_tok;
    const float g = dev_sigm(sg[t]);
    const std::int64_t t_base = t * D;
    const std::int64_t r_base = t * top_k;

    if (local_idx < d8) {
        const std::int64_t d0 = local_idx << 3;
        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
        float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;

        const bool aligned_dm = ((D & 7) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(Dm16) & 15u) == 0u);
        for (int k = 0; k < top_k; ++k) {
            const float wk = w[r_base + k];
            const std::int64_t row_off = static_cast<std::int64_t>(slot[r_base + k]) * D + d0;
            uint4 raw;
            if (aligned_dm) {
                raw = dev_nt_load_u4(reinterpret_cast<const uint4*>(Dm16 + row_off));
            } else {
                const std::uint16_t* p = Dm16 + row_off;
                raw.x = static_cast<unsigned>(p[0]) | (static_cast<unsigned>(p[1]) << 16);
                raw.y = static_cast<unsigned>(p[2]) | (static_cast<unsigned>(p[3]) << 16);
                raw.z = static_cast<unsigned>(p[4]) | (static_cast<unsigned>(p[5]) << 16);
                raw.w = static_cast<unsigned>(p[6]) | (static_cast<unsigned>(p[7]) << 16);
            }
            acc0 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x & 0xFFFFu))), acc0);
            acc1 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.x >> 16))),      acc1);
            acc2 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y & 0xFFFFu))), acc2);
            acc3 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.y >> 16))),      acc3);
            acc4 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.z & 0xFFFFu))), acc4);
            acc5 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.z >> 16))),      acc5);
            acc6 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.w & 0xFFFFu))), acc6);
            acc7 = fmaf(wk, __half2float(__ushort_as_half(static_cast<unsigned short>(raw.w >> 16))),      acc7);
        }

        const bool aligned_io = ((D & 3) == 0) &&
            (((reinterpret_cast<std::uintptr_t>(shared) | reinterpret_cast<std::uintptr_t>(bo)) & 15u) == 0u);
        if (aligned_io) {
            const float4 sh0 = *reinterpret_cast<const float4*>(shared + t_base + d0);
            const float4 sh1 = *reinterpret_cast<const float4*>(shared + t_base + d0 + 4);
            dev_nt_store_f4(reinterpret_cast<float4*>(bo + t_base + d0),
                make_float4(acc0 + sh0.x * g, acc1 + sh0.y * g, acc2 + sh0.z * g, acc3 + sh0.w * g));
            dev_nt_store_f4(reinterpret_cast<float4*>(bo + t_base + d0 + 4),
                make_float4(acc4 + sh1.x * g, acc5 + sh1.y * g, acc6 + sh1.z * g, acc7 + sh1.w * g));
        } else {
            bo[t_base + d0 + 0] = acc0 + shared[t_base + d0 + 0] * g;
            bo[t_base + d0 + 1] = acc1 + shared[t_base + d0 + 1] * g;
            bo[t_base + d0 + 2] = acc2 + shared[t_base + d0 + 2] * g;
            bo[t_base + d0 + 3] = acc3 + shared[t_base + d0 + 3] * g;
            bo[t_base + d0 + 4] = acc4 + shared[t_base + d0 + 4] * g;
            bo[t_base + d0 + 5] = acc5 + shared[t_base + d0 + 5] * g;
            bo[t_base + d0 + 6] = acc6 + shared[t_base + d0 + 6] * g;
            bo[t_base + d0 + 7] = acc7 + shared[t_base + d0 + 7] * g;
        }
    } else {
        // Scalar tail for odd D (D % 8 != 0)
        for (std::int64_t d = tail_start; d < D; ++d) {
            float acc = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const std::int64_t row_off = static_cast<std::int64_t>(slot[r_base + k]) * D + d;
                acc = fmaf(w[r_base + k], __half2float(__ushort_as_half(Dm16[row_off])), acc);
            }
            bo[t_base + d] = acc + shared[t_base + d] * g;
        }
    }
}

/// 4-channel-per-thread causal depthwise conv1d (width 4) + SiLU + register-fused L2 norm.
/// Grid: (C / 128, ceil(T / 64)), Block: 32 threads (1 wave32 per 128-channel head -> 0 B LDS reduction!).
/// Eliminates redundant global intermediate read/write AND eliminates cross-warp LDS barriers!
__global__ void __launch_bounds__(32) gdn_conv_l2_h16_vec4_kernel(
    const float* __restrict__ hist,
    const float* __restrict__ qkv,
    const float* __restrict__ conv_w,
    _Float16* __restrict__ h16,
    std::int64_t T,
    int C,
    int n_qk_heads,
    float eps)
{
    const int lane = threadIdx.x; // 0..31, each owns 4 contiguous channels -> 128 channels/head
    const int head = blockIdx.x;
    const int c0 = head * 128 + lane * 4;
    const std::int64_t t0 = static_cast<std::int64_t>(blockIdx.y) * kConvTile;
    if (t0 >= T) return;
    const std::int64_t t1 = (t0 + kConvTile < T) ? (t0 + kConvTile) : T;
    const bool do_norm = (head < 2 * n_qk_heads);

    auto load4 = [&](std::int64_t t) -> float4 {
        if (t >= 0) {
            return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        }
        if (!hist) return make_float4(0.f, 0.f, 0.f, 0.f);
        const int off = static_cast<int>(t + 3);
        return make_float4(
            hist[(c0 + 0) * 3 + off],
            hist[(c0 + 1) * 3 + off],
            hist[(c0 + 2) * 3 + off],
            hist[(c0 + 3) * 3 + off]);
    };

    // Load 4x4 depthwise conv weights for this lane's 4 channels into registers.
    const float4 wc0 = *reinterpret_cast<const float4*>(conv_w + (c0 + 0) * 4);
    const float4 wc1 = *reinterpret_cast<const float4*>(conv_w + (c0 + 1) * 4);
    const float4 wc2 = *reinterpret_cast<const float4*>(conv_w + (c0 + 2) * 4);
    const float4 wc3 = *reinterpret_cast<const float4*>(conv_w + (c0 + 3) * 4);

    float4 v0 = load4(t0 - 3);
    float4 v1 = load4(t0 - 2);
    float4 v2 = load4(t0 - 1);

    for (std::int64_t t = t0; t < t1; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const float s0 = v0.x * wc0.x + v1.x * wc0.y + v2.x * wc0.z + x.x * wc0.w;
        const float s1 = v0.y * wc1.x + v1.y * wc1.y + v2.y * wc1.z + x.y * wc1.w;
        const float s2 = v0.z * wc2.x + v1.z * wc2.y + v2.z * wc2.z + x.z * wc2.w;
        const float s3 = v0.w * wc3.x + v1.w * wc3.y + v2.w * wc3.z + x.w * wc3.w;
        v0 = v1; v1 = v2; v2 = x;

        float y0 = dev_silu(s0);
        float y1 = dev_silu(s1);
        float y2 = dev_silu(s2);
        float y3 = dev_silu(s3);

        if (do_norm) {
            float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor(sq, o);
            const float inv = rsqrtf(sq + eps);
            y0 *= inv; y1 *= inv; y2 *= inv; y3 *= inv;
        }

        _Float16* out = h16 + t * C + c0;
        const unsigned short h0 = __half_as_ushort(__float2half(y0));
        const unsigned short h1 = __half_as_ushort(__float2half(y1));
        const unsigned short h2 = __half_as_ushort(__float2half(y2));
        const unsigned short h3 = __half_as_ushort(__float2half(y3));
        uint2 packed;
        packed.x = static_cast<unsigned>(h0) | (static_cast<unsigned>(h1) << 16);
        packed.y = static_cast<unsigned>(h2) | (static_cast<unsigned>(h3) << 16);
        *reinterpret_cast<uint2*>(out) = packed;
    }
}

#endif // defined(__HIPCC__) && defined(__linux__)

} // namespace strata::prefill::tail_vec4
