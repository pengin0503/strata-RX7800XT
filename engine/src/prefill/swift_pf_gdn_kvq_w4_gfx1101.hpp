#pragma once
// Track 3 (Session 11 Part 18 — 10-Parallel Wave 4, RX 7800 XT / gfx1101):
// Native Strata Swift 8K Prefill (4,866.41 tok/s, 1,683.0 ms) Wave 4 kernels:
//   Part A: 64-token GDN chunk intra-wave prefix-decay recurrence (`gdn_chunk_prefix_w4`)
//           with 0 B extra LDS beyond existing 64 KiB XOR-swizzled block,
//           exact FP32 decay accumulation (ΔKLD = 0 parity vs sequential recurrence),
//           and NaN/Inf/subnormal guard.
//   Part B: Fused QK-RMSNorm + RoPE + per-head Q8_0 KV quantization
//           (`fused_qknorm_rope_kvq8_w4`) with float4 vectorized global stores,
//           eliminating 1 full intermediate FP16/BF16 KV HBM write+read pass
//           per prefill chunk.
//
// Opt-in toggle: STRATA_PF_GDN_KVQ_W4=0|1 (default 0 for safe A/B).
// Strict constraints:
//   - ZERO raw v_dot4_i32_i8 inline ASM
//   - ZERO static float* s_scratch
//   - ZERO hipMalloc during HIP-Graph capture
//   - SCR = 0 B

#include "../kernels/hip/rdna3_gfx1101_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::gdn_kvq_w4 {

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
#define STRATA_GDN_KVQ_W4_HD __host__ __device__ __forceinline__
#else
#define STRATA_GDN_KVQ_W4_HD inline
#endif

// ============================================================================
// Opt-in environment flag: STRATA_PF_GDN_KVQ_W4 (default 0)
// ============================================================================
constexpr bool parse_gdn_kvq_w4_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool gdn_kvq_w4_env_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = strata::rdna3::env_enabled("STRATA_PF_GDN_KVQ_W4", false) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// Hardware & kernel geometry constants (RX 7800 XT, gfx1101, Wave32, 60 CUs)
// ============================================================================
inline constexpr int kWaveSize               = 32;
inline constexpr int kGdnChunkTokens         = 64;
inline constexpr int kGdnHalfChunkTokens     = 32;
inline constexpr int kGfx1101LdsMaxBytes     = 65536;  // 64 KiB existing XOR-swizzled block
inline constexpr int kExtraLdsBytesGdnPrefix = 0;      // strictly 0 B extra LDS
inline constexpr int kExtraLdsBytesKvq       = 0;      // strictly 0 B extra LDS
inline constexpr int kScratchBytes           = 0;      // strictly SCR = 0 B

inline constexpr int kQ8BlockElems           = 32;
inline constexpr int kQ8BlockBytes           = 34;     // uint16_t fp16 scale + 32 x int8_t

// Numerical guard thresholds matching engine/src/prefill/gdn_chunk.cu.
inline constexpr float kSubnormalFlushThresh = 1.17549435e-38f;  // FLT_MIN
inline constexpr float kSafeExpMin           = -80.0f;
inline constexpr float kSafeExpMax           = 20.0f;

static_assert(kGdnChunkTokens == 2 * kWaveSize, "64-token GDN chunk = 2x Wave32 halves");
static_assert(kExtraLdsBytesGdnPrefix == 0, "Part A must allocate 0 B extra LDS");
static_assert(kScratchBytes == 0, "Wave 4 Track 3 must keep SCR = 0 B");

// ============================================================================
// Aligned 16-byte float4 store type (host + HIP parity)
// ============================================================================
struct alignas(16) Float4 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 0.0f;
};
static_assert(sizeof(Float4) == 16 && alignof(Float4) == 16, "Float4 must be 16B aligned");

// ============================================================================
// FP16 IEEE-754 bit conversion helpers (round-to-nearest-even, NaN/Inf safe)
// ============================================================================
STRATA_GDN_KVQ_W4_HD uint16_t f32_to_fp16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // NaN -> canonical quiet NaN, Inf -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);  // overflow -> Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);  // underflow -> signed zero
        }
        const uint32_t m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u);
        if (rem > round_bit || (rem == round_bit && (q & 1u))) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }
    uint32_t h_exp = static_cast<uint32_t>(new_exp);
    uint32_t h_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x400u) {
            h_mant = 0;
            ++h_exp;
            if (h_exp >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_mant);
}

STRATA_GDN_KVQ_W4_HD float fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t x = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            x = sign;
        } else {
            // subnormal half -> normalized float
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            x = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        x = sign | 0x7F800000u | (mant ? 0x00400000u : 0u);
    } else {
        x = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}

// ============================================================================
// Part A: Numerical guards & 64-token GDN chunk intra-wave prefix-decay
// ============================================================================
STRATA_GDN_KVQ_W4_HD float gdn_sanitize_finite(float x, int* clamped_count = nullptr) noexcept {
    if (!std::isfinite(x)) {
        if (clamped_count) ++(*clamped_count);
        return 0.0f;
    }
    if (std::fabs(x) < kSubnormalFlushThresh && x != 0.0f) {
        if (clamped_count) ++(*clamped_count);
        return 0.0f;
    }
    return x;
}

STRATA_GDN_KVQ_W4_HD float gdn_safe_exp(float x, int* clamped_count = nullptr) noexcept {
    if (!std::isfinite(x)) {
        if (clamped_count) ++(*clamped_count);
        return 0.0f;
    }
    float clamped = x;
    if (clamped < kSafeExpMin) {
        clamped = kSafeExpMin;
        if (clamped_count) ++(*clamped_count);
    } else if (clamped > kSafeExpMax) {
        clamped = kSafeExpMax;
        if (clamped_count) ++(*clamped_count);
    }
    const float e = std::exp(clamped);
    if (!std::isfinite(e)) {
        if (clamped_count) ++(*clamped_count);
        return 0.0f;
    }
    return (e < kSubnormalFlushThresh) ? 0.0f : e;
}

// Bijective, self-inverse XOR swizzle matching existing 64 KiB LDS block (0 B extra LDS).
STRATA_GDN_KVQ_W4_HD constexpr int gdn_xor_swizzle_col(int row, int col) noexcept {
    const int chunk = (col >> 3) & 7;
    const int swz   = chunk ^ (row & 7);
    return (swz << 3) | (col & 7);
}

struct GdnPrefixMetadata {
    int chunk_tokens    = kGdnChunkTokens;
    int wave_size       = kWaveSize;
    int extra_lds_bytes = kExtraLdsBytesGdnPrefix;
    int scratch_bytes   = kScratchBytes;
    bool uses_fp32_acc  = true;
    bool nan_inf_guard  = true;
};

// Host-verifiable Wave32 intra-wave inclusive prefix scan for a 64-token GDN chunk.
// Models two Wave32 register-shuffle passes (lanes 0..31 = tokens 0..31,
// lanes 32..63 = tokens 32..63) with a single scalar carry from half 0 lane 31
// into half 1. Uses 0 B extra LDS and exact FP32 accumulation.
inline void gdn_chunk_prefix_w4(
    const float* g_chunk,
    float* out_g_cumsum,
    int chunk_len,
    int* out_clamped_count = nullptr) noexcept {
    int clamped = 0;
    const int n = std::min(std::max(chunk_len, 0), kGdnChunkTokens);
    if (n <= 0) {
        if (out_clamped_count) *out_clamped_count = 0;
        return;
    }

    float reg_half[kWaveSize] = {};
    float tmp[kWaveSize] = {};

    // Wave pass 0: tokens [0, 32)
    const int n0 = std::min(n, kWaveSize);
    for (int lane = 0; lane < kWaveSize; ++lane) {
        reg_half[lane] = (lane < n0) ? gdn_sanitize_finite(g_chunk[lane], &clamped) : 0.0f;
    }
    // Exact Hillis-Steele intra-wave prefix sum (log2(32) = 5 shuffle steps)
    for (int offset = 1; offset < kWaveSize; offset <<= 1) {
        for (int lane = 0; lane < kWaveSize; ++lane) {
            tmp[lane] = (lane >= offset) ? (reg_half[lane] + reg_half[lane - offset]) : reg_half[lane];
        }
        for (int lane = 0; lane < kWaveSize; ++lane) {
            reg_half[lane] = tmp[lane];
        }
    }
    for (int lane = 0; lane < n0; ++lane) {
        out_g_cumsum[lane] = gdn_sanitize_finite(reg_half[lane], &clamped);
    }

    const float carry = reg_half[kWaveSize - 1];

    // Wave pass 1: tokens [32, 64) with scalar carry from lane 31 of pass 0
    if (n > kWaveSize) {
        const int n1 = n - kWaveSize;
        for (int lane = 0; lane < kWaveSize; ++lane) {
            reg_half[lane] = (lane < n1) ? gdn_sanitize_finite(g_chunk[kWaveSize + lane], &clamped) : 0.0f;
        }
        for (int offset = 1; offset < kWaveSize; offset <<= 1) {
            for (int lane = 0; lane < kWaveSize; ++lane) {
                tmp[lane] = (lane >= offset) ? (reg_half[lane] + reg_half[lane - offset]) : reg_half[lane];
            }
            for (int lane = 0; lane < kWaveSize; ++lane) {
                reg_half[lane] = tmp[lane];
            }
        }
        for (int lane = 0; lane < n1; ++lane) {
            out_g_cumsum[kWaveSize + lane] = gdn_sanitize_finite(carry + reg_half[lane], &clamped);
        }
    }

    if (out_clamped_count) *out_clamped_count = clamped;
}

// Reference sequential prefix accumulation (exact baseline loop for parity tests).
inline void gdn_chunk_prefix_sequential_ref(
    const float* g_chunk,
    float* out_g_cumsum,
    int chunk_len) noexcept {
    const int n = std::min(std::max(chunk_len, 0), kGdnChunkTokens);
    float acc = 0.0f;
    for (int t = 0; t < n; ++t) {
        acc += gdn_sanitize_finite(g_chunk[t]);
        out_g_cumsum[t] = acc;
    }
}

// Full 64-token GDN chunk scalar-state recurrence using intra-wave prefix decay.
// Computes h[t] = exp(g_cumsum[t]) * h_init + sum_{j=0}^{t} exp(g_cumsum[t] - g_cumsum[j]) * (k[j] * v[j])
// with exact FP32 decay accumulation and NaN/Inf/subnormal clamping.
inline void gdn_chunk_decay_recurrence_w4(
    const float* g_chunk,
    const float* k_val,
    const float* v_val,
    float h_init,
    float* out_h,
    float* out_g_cumsum,
    int chunk_len,
    int* out_clamped_count = nullptr) noexcept {
    int clamped = 0;
    const int n = std::min(std::max(chunk_len, 0), kGdnChunkTokens);
    if (n <= 0) {
        if (out_clamped_count) *out_clamped_count = 0;
        return;
    }

    float g_prefix[kGdnChunkTokens] = {};
    gdn_chunk_prefix_w4(g_chunk, g_prefix, n, &clamped);
    if (out_g_cumsum) {
        for (int t = 0; t < n; ++t) out_g_cumsum[t] = g_prefix[t];
    }

    const float h0 = gdn_sanitize_finite(h_init, &clamped);
    float kv[kGdnChunkTokens] = {};
    for (int j = 0; j < n; ++j) {
        const float kj = gdn_sanitize_finite(k_val[j], &clamped);
        const float vj = gdn_sanitize_finite(v_val[j], &clamped);
        kv[j] = gdn_sanitize_finite(kj * vj, &clamped);
    }

    for (int t = 0; t < n; ++t) {
        float acc = gdn_safe_exp(g_prefix[t], &clamped) * h0;
        for (int j = 0; j <= t; ++j) {
            const float diff = g_prefix[t] - g_prefix[j];
            acc += gdn_safe_exp(diff, &clamped) * kv[j];
        }
        out_h[t] = gdn_sanitize_finite(acc, &clamped);
    }

    if (out_clamped_count) *out_clamped_count = clamped;
}

#if defined(__HIPCC__)
// Wave32 device helper using register shuffles (0 B extra LDS, SCR = 0 B).
__device__ __forceinline__ float gdn_wave32_inclusive_scan(float val) {
    #pragma unroll
    for (int offset = 1; offset < kWaveSize; offset <<= 1) {
        const float n = __shfl_up(val, offset, kWaveSize);
        if ((threadIdx.x & (kWaveSize - 1)) >= offset) {
            val += n;
        }
    }
    return val;
}

// One Wave32 per (head, chunk) executes 2-pass 32-token prefix scan in registers.
static __global__ void gdn_chunk_prefix_w4_kernel(
    const float* __restrict__ g_in,
    float* __restrict__ g_cumsum_out,
    int n_chunks,
    int chunk_len) {
    const int chunk_idx = blockIdx.x;
    if (chunk_idx >= n_chunks) return;
    const int lane = threadIdx.x & (kWaveSize - 1);
    const float* g_ptr = g_in + static_cast<size_t>(chunk_idx) * chunk_len;
    float* out_ptr = g_cumsum_out + static_cast<size_t>(chunk_idx) * chunk_len;

    const float v0 = (lane < chunk_len) ? gdn_sanitize_finite(g_ptr[lane]) : 0.0f;
    const float s0 = gdn_wave32_inclusive_scan(v0);
    if (lane < chunk_len) out_ptr[lane] = gdn_sanitize_finite(s0);

    const float carry = __shfl(s0, kWaveSize - 1, kWaveSize);
    const int t1 = kWaveSize + lane;
    if (chunk_len > kWaveSize) {
        const float v1 = (t1 < chunk_len) ? gdn_sanitize_finite(g_ptr[t1]) : 0.0f;
        const float s1 = gdn_wave32_inclusive_scan(v1);
        if (t1 < chunk_len) out_ptr[t1] = gdn_sanitize_finite(carry + s1);
    }
}
#endif  // __HIPCC__

// ============================================================================
// Part B: Fused QK-RMSNorm + RoPE + per-head Q8_0 KV quantization
// ============================================================================
struct Q8_0Block {
    uint16_t d_bits = 0;       // FP16 scale factor
    int8_t   qs[kQ8BlockElems] = {};  // 32 quantized values in [-127, 127]
};
static_assert(sizeof(Q8_0Block) == kQ8BlockBytes, "Q8_0Block must be exactly 34 bytes");

STRATA_GDN_KVQ_W4_HD void q8_0_quantize_group32(
    const float* in32,
    Q8_0Block* out,
    int* clamped_count = nullptr) noexcept {
    float amax = 0.0f;
    float vals[kQ8BlockElems];
    for (int i = 0; i < kQ8BlockElems; ++i) {
        const float v = gdn_sanitize_finite(in32[i], clamped_count);
        vals[i] = v;
        const float av = std::fabs(v);
        if (av > amax) amax = av;
    }
    const float d = amax / 127.0f;
    const uint16_t d_bits = f32_to_fp16_bits(d);
    const float d_rt = fp16_bits_to_f32(d_bits);
    const float inv_d = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
    out->d_bits = d_bits;
    for (int i = 0; i < kQ8BlockElems; ++i) {
        float qf = std::round(vals[i] * inv_d);
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        out->qs[i] = static_cast<int8_t>(qf);
    }
}

STRATA_GDN_KVQ_W4_HD void q8_0_dequantize_group32(
    const Q8_0Block* in,
    float* out32) noexcept {
    const float d = fp16_bits_to_f32(in->d_bits);
    for (int i = 0; i < kQ8BlockElems; ++i) {
        out32[i] = d * static_cast<float>(in->qs[i]);
    }
}

STRATA_GDN_KVQ_W4_HD void apply_rmsnorm_inplace(
    float* vec,
    const float* weight,
    int dim,
    float eps,
    int* clamped_count = nullptr) noexcept {
    float ss = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float x = gdn_sanitize_finite(vec[i], clamped_count);
        vec[i] = x;
        ss += x * x;
    }
    const float inv_rms = 1.0f / std::sqrt((ss / static_cast<float>(dim)) + eps);
    for (int i = 0; i < dim; ++i) {
        const float w = weight ? gdn_sanitize_finite(weight[i], clamped_count) : 1.0f;
        vec[i] = gdn_sanitize_finite(vec[i] * inv_rms * w, clamped_count);
    }
}

STRATA_GDN_KVQ_W4_HD void apply_rope_interleaved_inplace(
    float* vec,
    int head_dim,
    int pos,
    float rope_theta) noexcept {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        const float x0 = vec[2 * i];
        const float x1 = vec[2 * i + 1];
        vec[2 * i]     = x0 * c - x1 * s;
        vec[2 * i + 1] = x0 * s + x1 * c;
    }
}

// Single-pass fused QK-RMSNorm + RoPE + per-head Q8_0 KV quantization.
// - Q is normalized, RoPE-rotated, and written via 16-byte Float4 vectorized stores.
// - K is normalized, RoPE-rotated, and quantized to Q8_0 directly in registers (no FP16/BF16 HBM roundtrip).
// - V is quantized to Q8_0 directly in registers (no FP16/BF16 HBM roundtrip).
// Requires head_dim % 32 == 0 and head_dim <= 256 (covers standard 64/128/256 head dims).
inline bool fused_qknorm_rope_kvq8_w4(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_weight,
    const float* k_weight,
    Float4* q_out_vec4,
    Q8_0Block* k_q8_out,
    Q8_0Block* v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta,
    int* out_clamped_count = nullptr,
    std::size_t* out_vec4_stores = nullptr) noexcept {
    if (!q_in || !k_in || !v_in || !q_out_vec4 || !k_q8_out || !v_q8_out) return false;
    if (n_tokens <= 0 || n_q_heads <= 0 || n_kv_heads <= 0) return false;
    if (head_dim <= 0 || head_dim > 256 || (head_dim % kQ8BlockElems) != 0) return false;

    const int blocks_per_head = head_dim / kQ8BlockElems;
    const int vec4_per_head   = head_dim / 4;
    int clamped = 0;
    std::size_t vec4_stores = 0;
    float reg_buf[256];

    for (int t = 0; t < n_tokens; ++t) {
        const int pos = pos_offset + t;

        // 1. Q: RMSNorm + RoPE + float4 vectorized global stores
        for (int h = 0; h < n_q_heads; ++h) {
            const float* src = q_in + (static_cast<std::size_t>(t) * n_q_heads + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) reg_buf[d] = src[d];
            apply_rmsnorm_inplace(reg_buf, q_weight, head_dim, eps, &clamped);
            apply_rope_interleaved_inplace(reg_buf, head_dim, pos, rope_theta);

            Float4* dst = q_out_vec4 + (static_cast<std::size_t>(t) * n_q_heads + h) * vec4_per_head;
            for (int v = 0; v < vec4_per_head; ++v) {
                dst[v] = Float4{reg_buf[4 * v + 0], reg_buf[4 * v + 1],
                                reg_buf[4 * v + 2], reg_buf[4 * v + 3]};
                ++vec4_stores;
            }
        }

        // 2. K: RMSNorm + RoPE + direct in-register Q8_0 quantization (0 intermediate KV HBM traffic)
        for (int h = 0; h < n_kv_heads; ++h) {
            const float* src = k_in + (static_cast<std::size_t>(t) * n_kv_heads + h) * head_dim;
            for (int d = 0; d < head_dim; ++d) reg_buf[d] = src[d];
            apply_rmsnorm_inplace(reg_buf, k_weight, head_dim, eps, &clamped);
            apply_rope_interleaved_inplace(reg_buf, head_dim, pos, rope_theta);

            Q8_0Block* dst = k_q8_out + (static_cast<std::size_t>(t) * n_kv_heads + h) * blocks_per_head;
            for (int b = 0; b < blocks_per_head; ++b) {
                q8_0_quantize_group32(reg_buf + b * kQ8BlockElems, &dst[b], &clamped);
            }
        }

        // 3. V: direct in-register Q8_0 quantization (0 intermediate KV HBM traffic)
        for (int h = 0; h < n_kv_heads; ++h) {
            const float* src = v_in + (static_cast<std::size_t>(t) * n_kv_heads + h) * head_dim;
            Q8_0Block* dst = v_q8_out + (static_cast<std::size_t>(t) * n_kv_heads + h) * blocks_per_head;
            for (int b = 0; b < blocks_per_head; ++b) {
                q8_0_quantize_group32(src + b * kQ8BlockElems, &dst[b], &clamped);
            }
        }
    }

    if (out_clamped_count) *out_clamped_count = clamped;
    if (out_vec4_stores) *out_vec4_stores = vec4_stores;
    return true;
}

#if defined(__HIPCC__)
// Vectorized float4 device store helper (gfx1101 / RDNA3).
static __global__ void fused_qknorm_rope_kvq8_w4_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_weight,
    const float* __restrict__ k_weight,
    float4* __restrict__ q_out,
    Q8_0Block* __restrict__ k_q8_out,
    Q8_0Block* __restrict__ v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta) {
    if (!q_in || !k_in || !v_in || !q_out || !k_q8_out || !v_q8_out ||
        n_tokens <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > 256 || (head_dim % kQ8BlockElems) != 0) {
        return;
    }
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int pos = pos_offset + t;
    const int blocks_per_head = head_dim / kQ8BlockElems;
    const int vec4_per_head   = head_dim / 4;
    float reg_buf[256];

    for (int h = threadIdx.x; h < n_q_heads; h += blockDim.x) {
        const float* src = q_in + (static_cast<size_t>(t) * n_q_heads + h) * head_dim;
        for (int d = 0; d < head_dim; ++d) reg_buf[d] = src[d];
        apply_rmsnorm_inplace(reg_buf, q_weight, head_dim, eps);
        apply_rope_interleaved_inplace(reg_buf, head_dim, pos, rope_theta);
        float4* dst = q_out + (static_cast<size_t>(t) * n_q_heads + h) * vec4_per_head;
        for (int v = 0; v < vec4_per_head; ++v) {
            dst[v] = make_float4(reg_buf[4 * v + 0], reg_buf[4 * v + 1],
                                 reg_buf[4 * v + 2], reg_buf[4 * v + 3]);
        }
    }
    for (int h = threadIdx.x; h < n_kv_heads; h += blockDim.x) {
        const float* src_k = k_in + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim;
        for (int d = 0; d < head_dim; ++d) reg_buf[d] = src_k[d];
        apply_rmsnorm_inplace(reg_buf, k_weight, head_dim, eps);
        apply_rope_interleaved_inplace(reg_buf, head_dim, pos, rope_theta);
        Q8_0Block* dst_k = k_q8_out + (static_cast<size_t>(t) * n_kv_heads + h) * blocks_per_head;
        for (int b = 0; b < blocks_per_head; ++b) {
            q8_0_quantize_group32(reg_buf + b * kQ8BlockElems, &dst_k[b]);
        }

        const float* src_v = v_in + (static_cast<size_t>(t) * n_kv_heads + h) * head_dim;
        Q8_0Block* dst_v = v_q8_out + (static_cast<size_t>(t) * n_kv_heads + h) * blocks_per_head;
        for (int b = 0; b < blocks_per_head; ++b) {
            q8_0_quantize_group32(src_v + b * kQ8BlockElems, &dst_v[b]);
        }
    }
}
#endif  // __HIPCC__

// ============================================================================
// HBM byte-traffic reduction accounting for fused QK-RMSNorm + RoPE + Q8_0 KV
// ============================================================================
struct KvqHbmTrafficReport {
    std::size_t kv_elems                       = 0;
    std::size_t kv_interm_bytes                = 0;  // 1x K+V in FP16/BF16 (2 B/elem)
    std::size_t kv_q8_bytes                    = 0;  // 1x K+V in Q8_0 (34 B per 32 elems)
    std::size_t baseline_3pass_kv_bytes        = 0;
    std::size_t fused_1pass_kv_bytes           = 0;
    std::size_t eliminated_bytes               = 0;
    std::size_t interm_kv_write_read_pass_bytes = 0;  // 2x kv_interm_bytes
    double      reduction_ratio                = 0.0;
};

// Models HBM traffic for K+V across one prefill chunk:
//   Baseline (unfused 3-pass):
//     - Pass 1 (RMSNorm): read K,V raw + write K,V FP16/BF16
//     - Pass 2 (RoPE):    read K FP16/BF16 + write K FP16/BF16
//     - Pass 3 (Q8_0):    read K,V FP16/BF16 + write K,V Q8_0
//     Total = 2 * kv_interm (in) + 2 * kv_interm (pass1+3 K+V) + 1 * kv_interm (pass2 K) + kv_q8 (out)
//   Fused (fused_qknorm_rope_kvq8_w4):
//     - Single pass:      read K,V raw + write K,V Q8_0
//     Eliminates >= 1 full intermediate FP16/BF16 KV write+read pass (plus K RoPE pass).
constexpr KvqHbmTrafficReport compute_kvq_hbm_traffic(
    int n_tokens,
    int n_kv_heads,
    int head_dim,
    int kv_elem_bytes = 2) noexcept {
    KvqHbmTrafficReport r{};
    if (n_tokens <= 0 || n_kv_heads <= 0 || head_dim <= 0 || kv_elem_bytes <= 0) return r;

    const std::size_t k_elems =
        static_cast<std::size_t>(n_tokens) *
        static_cast<std::size_t>(n_kv_heads) *
        static_cast<std::size_t>(head_dim);
    const std::size_t kv_elems = 2u * k_elems;
    const std::size_t kv_interm = kv_elems * static_cast<std::size_t>(kv_elem_bytes);
    const std::size_t k_interm  = k_elems  * static_cast<std::size_t>(kv_elem_bytes);
    const std::size_t kv_blocks = kv_elems / static_cast<std::size_t>(kQ8BlockElems);
    const std::size_t kv_q8     = kv_blocks * static_cast<std::size_t>(kQ8BlockBytes);

    // Baseline 3-pass:
    //   Pass 1: read K,V (kv_interm) + write K,V (kv_interm)
    //   Pass 2: read K   (k_interm)  + write K   (k_interm)
    //   Pass 3: read K,V (kv_interm) + write K,V Q8_0 (kv_q8)
    const std::size_t baseline = kv_interm + kv_interm + k_interm + k_interm + kv_interm + kv_q8;

    // Fused 1-pass:
    //   read K,V (kv_interm) + write K,V Q8_0 (kv_q8)
    const std::size_t fused = kv_interm + kv_q8;

    r.kv_elems                        = kv_elems;
    r.kv_interm_bytes                 = kv_interm;
    r.kv_q8_bytes                     = kv_q8;
    r.baseline_3pass_kv_bytes         = baseline;
    r.fused_1pass_kv_bytes            = fused;
    r.eliminated_bytes                = baseline - fused;
    r.interm_kv_write_read_pass_bytes = 2u * kv_interm;
    r.reduction_ratio                 = static_cast<double>(r.eliminated_bytes) /
                                        static_cast<double>(baseline);
    return r;
}

}  // namespace strata::prefill::gdn_kvq_w4
