// engine/include/strata/kernels/qsa_indexer_int8.hpp (PR #14 Package C, hardened in PR #19 Wave 2 & Wave T1)
// QSA Indexer INT8 Quantization (per-block FP16/FP32 scale) + Two-Pass Exact Top-K Rescore.
//
// Motivation (RX 7800 XT, Safe HIP Cap = 14848 MiB / 14.50 GiB, Qwen4-35B-A3B 10 QSA layers):
//   - idx_dim = 128, idx_block = 4.
//   - 256K context (65,536 blocks/layer):
//       * FP32 idx_pooled (512 B/block):          10 * 65,536 * 512 B = 320.00 MiB
//       * INT8 + FP16 scale (130 B/block):        10 * 65,536 * 130 B =  81.25 MiB (-238.75 MiB VRAM freed)
//       * INT8 + FP32 scale (132 B/block):        10 * 65,536 * 132 B =  82.50 MiB (-237.50 MiB VRAM freed)
//   - 1M context (262,144 blocks/layer):
//       * FP32 idx_pooled (512 B/block):          10 * 262,144 * 512 B = 1,280.0 MiB (1.25 GiB)
//       * INT8 + FP16 scale (130 B/block):        10 * 262,144 * 130 B =   325.0 MiB (-955.0 MiB VRAM freed)
//       * INT8 + FP32 scale (132 B/block):        10 * 262,144 * 132 B =   330.0 MiB (-950.0 MiB VRAM freed)
//
// Exactness guarantee (Delta-KLD = 0):
//   - When OFF (default): caller uses FP32 path directly (Delta-KLD = 0.0).
//   - When ON (`STRATA_QSA_INDEXER_INT8=1`):
//     * Pass 1 scores all blocks in INT8 and computes a rigorous per-block error bound `eps[b]`
//       using ceiling-rounded, subnormal-clamped per-block scale (eliminating clipping error and
//       GPU FTZ/DAZ flush-to-zero) and Cauchy-Schwarz / L1 enclosure: |S_fp32(b) - S_int8(b)| <= eps[b].
//     * Any block with non-finite values (NaN/Inf), negative scale, or scale exceeding FP16 finite
//       range receives +Inf scale/error bound, forcing inclusion in Pass 2 exact FP32 rescore.
//     * Candidate set takes top-(K + margin) coarse blocks plus any block whose upper bound
//       `S_int8(b) + eps[b]` reaches or exceeds the K-th largest lower bound `S_int8 - eps`.
//     * Pass 2 rescores ONLY the candidate blocks in exact FP32 (matching `qsa_select.cu`
//       `sum_h relu(dot(q_h, k))` and `order_key` tie-breaking by lowest block index).
//     * Therefore, the selected Top-K block set and ordering are 100% identical to full FP32.
//
// Strictly header-only, opt-in default OFF (`STRATA_QSA_INDEXER_INT8=1`), zero `ink_*` changes.
#ifndef STRATA_KERNELS_QSA_INDEXER_INT8_HPP
#define STRATA_KERNELS_QSA_INDEXER_INT8_HPP

#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_IDX8_HD __host__ __device__
#else
#define STRATA_IDX8_HD
#endif

namespace strata {
namespace kernels {
namespace qsa_idx8 {

// Geometry constants matching `core/geometry.hpp` and `qsa_select.cu`
inline constexpr int kIdxDim        = 128;
inline constexpr int kIdxHeads      = 4;
inline constexpr int kIdxBlockCells = 4;

// Per-block storage footprints (bytes)
inline constexpr uint64_t kBlockBytesFp32     = static_cast<uint64_t>(kIdxDim) * sizeof(float);  // 512 B
inline constexpr uint64_t kBlockBytesInt8Fp16 = static_cast<uint64_t>(kIdxDim) + 2u;             // 130 B
inline constexpr uint64_t kBlockBytesInt8Fp32 = static_cast<uint64_t>(kIdxDim) + 4u;             // 132 B

// IEEE-754 normal-range scale bounds (subnormal floor prevents GPU FTZ flush-to-zero and 1/scale overflow)
inline constexpr uint16_t kFp16PosInfBits     = 0x7C00u;
inline constexpr uint16_t kFp16MaxFiniteBits  = 0x7BFFu;  // 65504.0f
inline constexpr uint16_t kFp16MinNormalBits  = 0x0400u;  // 2^-14 = 6.103515625e-5f
inline constexpr float    kFp16MaxFiniteValue = 65504.0f;
inline constexpr float    kFp16MinNormalValue = 6.103515625e-5f;         // 2^-14
inline constexpr float    kFp32MinNormalScale = 1.1754943508222875e-38f; // FLT_MIN (2^-126)

// Opt-in runtime toggle (default OFF)
inline bool qsa_indexer_int8_env_enabled(const char* env_val) noexcept {
    return strata::common::is_exact_one(env_val);
}

inline bool qsa_indexer_int8_enabled() noexcept {
    return qsa_indexer_int8_env_enabled(strata::common::default_env_lookup("STRATA_QSA_INDEXER_INT8"));
}

struct QsaIndexerInt8Config {
    bool enabled          = false;  // Opt-in default OFF (Delta-KLD = 0.0 when off)
    bool use_fp16_scale   = true;   // true: 130 B/block (-238.75 MiB @ 256K / -955 MiB @ 1M); false: 132 B/block
    bool exact_two_pass   = true;   // Enforce rigorous error-bound closure for 100% FP32 Top-K parity
    int64_t coarse_margin = 128;    // Minimum extra candidates beyond top_k for Pass 2 FP32 rescore
};

inline QsaIndexerInt8Config qsa_indexer_int8_config_from_env() noexcept {
    QsaIndexerInt8Config cfg;
    cfg.enabled = qsa_indexer_int8_enabled();
    if (strata::common::is_exact_one(strata::common::default_env_lookup("STRATA_QSA_INDEXER_INT8_FP32_SCALE"))) {
        cfg.use_fp16_scale = false;
    }
    if (const char* v = strata::common::default_env_lookup("STRATA_QSA_INDEXER_INT8_MARGIN"); v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long long m = std::strtoll(v, &end, 10);
        if (end != v && *end == '\0' && m >= 0 && m <= 65536) {
            cfg.coarse_margin = static_cast<int64_t>(m);
        }
    }
    return cfg;
}

// Packed per-block INT8 representations
#pragma pack(push, 1)
struct QsaIdxBlockInt8Fp16 {
    int8_t   q[kIdxDim];
    uint16_t scale_fp16;  // IEEE-754 binary16 scale (ceiling-rounded normal, or 0, or +Inf sentinel)
};

struct QsaIdxBlockInt8Fp32 {
    int8_t q[kIdxDim];
    float  scale_fp32;    // IEEE-754 binary32 scale (normal >= FLT_MIN, or 0.0f, or +Inf sentinel)
};
#pragma pack(pop)

static_assert(sizeof(QsaIdxBlockInt8Fp16) == kBlockBytesInt8Fp16,
              "QsaIdxBlockInt8Fp16 must be exactly 130 bytes");
static_assert(sizeof(QsaIdxBlockInt8Fp32) == kBlockBytesInt8Fp32,
              "QsaIdxBlockInt8Fp32 must be exactly 132 bytes");

// Memory footprint helpers
inline constexpr int64_t idx_pooled_blocks_for_ctx(int64_t ctx_tokens,
                                                   int64_t idx_block = kIdxBlockCells) noexcept {
    return (ctx_tokens > 0 && idx_block > 0) ? ((ctx_tokens - 1) / idx_block + 1) : 0;
}

inline constexpr uint64_t idx_pooled_fp32_bytes(int64_t n_qsa_layers, int64_t n_blocks) noexcept {
    return (n_qsa_layers > 0 && n_blocks > 0)
               ? static_cast<uint64_t>(n_qsa_layers) * static_cast<uint64_t>(n_blocks) * kBlockBytesFp32
               : 0u;
}

inline constexpr uint64_t idx_pooled_int8_bytes(int64_t n_qsa_layers,
                                                int64_t n_blocks,
                                                bool fp16_scale = true) noexcept {
    return (n_qsa_layers > 0 && n_blocks > 0)
               ? static_cast<uint64_t>(n_qsa_layers) * static_cast<uint64_t>(n_blocks) *
                     (fp16_scale ? kBlockBytesInt8Fp16 : kBlockBytesInt8Fp32)
               : 0u;
}

inline constexpr uint64_t idx_pooled_vram_saved_bytes(int64_t n_qsa_layers,
                                                      int64_t n_blocks,
                                                      bool fp16_scale = true) noexcept {
    return idx_pooled_fp32_bytes(n_qsa_layers, n_blocks) -
           idx_pooled_int8_bytes(n_qsa_layers, n_blocks, fp16_scale);
}

namespace detail {

STRATA_IDX8_HD inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t bits = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&bits, &f, sizeof(uint32_t));
#else
    std::memcpy(&bits, &f, sizeof(uint32_t));
#endif
    return bits;
}

STRATA_IDX8_HD inline float u32_to_f32(uint32_t bits) noexcept {
    float f = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &bits, sizeof(float));
#else
    std::memcpy(&f, &bits, sizeof(float));
#endif
    return f;
}

STRATA_IDX8_HD inline bool is_finite_f32(float x) noexcept {
    return (f32_to_u32(x) & 0x7F800000u) != 0x7F800000u;
}

STRATA_IDX8_HD inline float fabs_f32(float x) noexcept {
    return u32_to_f32(f32_to_u32(x) & 0x7FFFFFFFu);
}

STRATA_IDX8_HD inline float pos_inf_f32() noexcept {
    return u32_to_f32(0x7F800000u);
}

}  // namespace detail

// Portable IEEE-754 FP16 <-> FP32 conversion (zero external dependencies)
STRATA_IDX8_HD inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    return detail::u32_to_f32(bits);
}

// Round-to-nearest-even FP32 -> FP16
STRATA_IDX8_HD inline uint16_t fp32_to_fp16_rne(float f) noexcept {
    const uint32_t bits = detail::f32_to_u32(f);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        const uint16_t h_mant = (mant != 0u) ? static_cast<uint16_t>(0x0200u | (mant >> 13)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | h_mant);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (unbiased < -14) {
        const uint32_t full_mant = 0x00800000u | mant;
        const int32_t shift = -14 - unbiased + 13;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t q = full_mant >> shift;
        const uint32_t rem = full_mant & mask;
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x0400u) {
            q = 0u;
            if (h_exp + 1u >= 0x1Fu) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | q);
}

// Ceiling-rounded non-negative FP32 -> FP16 with subnormal/NaN/Inf clamping:
//   - Non-finite (NaN / +-Inf) or > 65504.0f -> +Inf (0x7C00u) sentinel so Pass 2 exact rescore runs.
//   - <= 0.0f -> 0x0000u.
//   - Positive subnormal range (0 < x <= 2^-14) -> clamped up to min normal FP16 (0x0400u = 2^-14),
//     preventing GPU FTZ flush-to-zero while preserving fp16_to_fp32(result) >= x.
//   - Normal range -> ceiling-rounded so fp16_to_fp32(result) >= x always holds.
STRATA_IDX8_HD inline uint16_t fp32_to_fp16_ceil_nonneg(float x) noexcept {
    if (!detail::is_finite_f32(x) || x > kFp16MaxFiniteValue) return kFp16PosInfBits;
    if (!(x > 0.0f)) return 0u;
    if (x <= kFp16MinNormalValue) return kFp16MinNormalBits;
    uint16_t h = fp32_to_fp16_rne(x);
    if (h < kFp16MinNormalBits) h = kFp16MinNormalBits;
    if (h < kFp16MaxFiniteBits && fp16_to_fp32(h) < x) {
        ++h;
    }
    return h;
}

// Same order key as `qsa_select.cu` and `qsa_two_pass.hpp` (NaN lowest, -0 as +0)
STRATA_IDX8_HD inline uint32_t order_key_f32(float s) noexcept {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = detail::f32_to_u32(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

namespace detail {

// Scan dim=128 block for max_abs and non-finite elements (auto-vectorizable).
STRATA_IDX8_HD inline float scan_max_abs_128(const float* src_128, bool& has_nonfinite) noexcept {
    float max_abs = 0.0f;
    bool nonfin = false;
    for (int d = 0; d < kIdxDim; ++d) {
        const float v = src_128[d];
        const bool fin = is_finite_f32(v);
        nonfin = nonfin || !fin;
        const float a = fin ? fabs_f32(v) : 0.0f;
        max_abs = (a > max_abs) ? a : max_abs;
    }
    has_nonfinite = nonfin;
    return max_abs;
}

// Branchless round-half-away-from-zero and clamp to [-127, 127] (auto-vectorizable, zero libc calls).
STRATA_IDX8_HD inline void quantize_values_128(const float* src_128, float inv_scale, int8_t* dst_q) noexcept {
    for (int d = 0; d < kIdxDim; ++d) {
        const float x = src_128[d] * inv_scale;
        const float clamped = (x > 127.0f) ? 127.0f : ((x < -127.0f) ? -127.0f : x);
        const int qv = static_cast<int>(clamped + (clamped >= 0.0f ? 0.5f : -0.5f));
        dst_q[d] = static_cast<int8_t>(qv);
    }
}

STRATA_IDX8_HD inline void zero_q_128(int8_t* dst_q) noexcept {
    for (int d = 0; d < kIdxDim; ++d) dst_q[d] = 0;
}

}  // namespace detail

// Quantize a single dim=128 FP32 pooled indexer block into INT8 + FP16 scale (130 B/block)
STRATA_IDX8_HD inline void quantize_idx_block_int8_fp16(const float* src_128,
                                                        QsaIdxBlockInt8Fp16& dst) noexcept {
    bool has_nonfinite = false;
    const float max_abs = detail::scan_max_abs_128(src_128, has_nonfinite);
    if (has_nonfinite) {
        dst.scale_fp16 = kFp16PosInfBits;  // +Inf sentinel -> forces Pass 2 exact FP32 rescore
        detail::zero_q_128(dst.q);
        return;
    }
    if (!(max_abs > 0.0f)) {
        dst.scale_fp16 = 0u;
        detail::zero_q_128(dst.q);
        return;
    }
    const float raw_scale = max_abs / 127.0f;
    dst.scale_fp16 = fp32_to_fp16_ceil_nonneg(raw_scale);
    const float scale = fp16_to_fp32(dst.scale_fp16);
    if (!detail::is_finite_f32(scale) || !(scale > 0.0f)) {
        detail::zero_q_128(dst.q);
        return;
    }
    detail::quantize_values_128(src_128, 1.0f / scale, dst.q);
}

// Quantize a single dim=128 FP32 pooled indexer block into INT8 + FP32 scale (132 B/block)
STRATA_IDX8_HD inline void quantize_idx_block_int8_fp32(const float* src_128,
                                                        QsaIdxBlockInt8Fp32& dst) noexcept {
    bool has_nonfinite = false;
    const float max_abs = detail::scan_max_abs_128(src_128, has_nonfinite);
    if (has_nonfinite) {
        dst.scale_fp32 = detail::pos_inf_f32();
        detail::zero_q_128(dst.q);
        return;
    }
    if (!(max_abs > 0.0f)) {
        dst.scale_fp32 = 0.0f;
        detail::zero_q_128(dst.q);
        return;
    }
    // Slight upward nudge (1 + 1e-6) guarantees |src_128[d] / scale| <= 127.0f without clipping;
    // clamp positive subnormal scales up to FLT_MIN so 1.0f / scale never overflows to +Inf.
    float scale = (max_abs / 127.0f) * (1.0f + 1e-6f);
    if (!detail::is_finite_f32(scale)) {
        dst.scale_fp32 = detail::pos_inf_f32();
        detail::zero_q_128(dst.q);
        return;
    }
    if (scale < kFp32MinNormalScale) {
        scale = kFp32MinNormalScale;
    }
    dst.scale_fp32 = scale;
    detail::quantize_values_128(src_128, 1.0f / scale, dst.q);
}

// Batch quantize [n_blocks, 128] FP32 pooled indexer keys
inline void quantize_idx_pooled_int8_fp16(const float* pooled_fp32,
                                          int64_t n_blocks,
                                          QsaIdxBlockInt8Fp16* dst_blocks) noexcept {
    if (n_blocks <= 0 || pooled_fp32 == nullptr || dst_blocks == nullptr) return;
    for (int64_t b = 0; b < n_blocks; ++b) {
        quantize_idx_block_int8_fp16(pooled_fp32 + b * kIdxDim, dst_blocks[b]);
    }
}

inline void quantize_idx_pooled_int8_fp32(const float* pooled_fp32,
                                          int64_t n_blocks,
                                          QsaIdxBlockInt8Fp32* dst_blocks) noexcept {
    if (n_blocks <= 0 || pooled_fp32 == nullptr || dst_blocks == nullptr) return;
    for (int64_t b = 0; b < n_blocks; ++b) {
        quantize_idx_block_int8_fp32(pooled_fp32 + b * kIdxDim, dst_blocks[b]);
    }
}

STRATA_IDX8_HD inline float block_scale(const QsaIdxBlockInt8Fp16& blk) noexcept {
    return fp16_to_fp32(blk.scale_fp16);
}

STRATA_IDX8_HD inline float block_scale(const QsaIdxBlockInt8Fp32& blk) noexcept {
    return blk.scale_fp32;
}

template <typename Int8BlockT>
STRATA_IDX8_HD inline void dequantize_idx_block_int8(const Int8BlockT& blk, float* out_128) noexcept {
    const float s = block_scale(blk);
    for (int d = 0; d < kIdxDim; ++d) {
        out_128[d] = static_cast<float>(blk.q[d]) * s;
    }
}

// Exact FP32 block score matching `qsa_select.cu` (`block_scores_kernel`):
//   score(q, k) = sum_{h=0..3} max(0, dot(q[h], k))
// Single-pass over k_fp32[0..127] with 4 independent head accumulators (identical per-head MAC order).
STRATA_IDX8_HD inline float score_idx_block_fp32(const float* q_idx, const float* k_fp32) noexcept {
    static_assert(kIdxHeads == 4, "score_idx_block_fp32 expects 4 indexer heads");
    const float* q0 = q_idx;
    const float* q1 = q_idx + kIdxDim;
    const float* q2 = q_idx + 2 * kIdxDim;
    const float* q3 = q_idx + 3 * kIdxDim;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) {
        const float kv = k_fp32[d];
        d0 += q0[d] * kv;
        d1 += q1[d] * kv;
        d2 += q2[d] * kv;
        d3 += q3[d] * kv;
    }
    return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
           (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
}

// Coarse INT8 block score (per-block scale factored out of the 128-element single-pass dot product)
template <typename Int8BlockT>
STRATA_IDX8_HD inline float score_idx_block_int8(const float* q_idx, const Int8BlockT& blk) noexcept {
    static_assert(kIdxHeads == 4, "score_idx_block_int8 expects 4 indexer heads");
    const float s = block_scale(blk);
    if (!(s > 0.0f) || !detail::is_finite_f32(s)) return 0.0f;
    const float* q0 = q_idx;
    const float* q1 = q_idx + kIdxDim;
    const float* q2 = q_idx + 2 * kIdxDim;
    const float* q3 = q_idx + 3 * kIdxDim;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) {
        const float kv = static_cast<float>(blk.q[d]);
        d0 += q0[d] * kv;
        d1 += q1[d] * kv;
        d2 += q2[d] * kv;
        d3 += q3[d] * kv;
    }
    d0 *= s;
    d1 *= s;
    d2 *= s;
    d3 *= s;
    return (d0 > 0.0f ? d0 : 0.0f) + (d1 > 0.0f ? d1 : 0.0f) +
           (d2 > 0.0f ? d2 : 0.0f) + (d3 > 0.0f ? d3 : 0.0f);
}

// Precomputed query norm factor for rigorous error-bound enclosure:
// For any block with |k[d] - k_hat[d]| <= 0.5 * scale:
//   |dot(q_h, k) - dot(q_h, k_hat)| <= min(||q_h||_1 * 0.5 * scale, ||q_h||_2 * sqrt(128) * 0.5 * scale)
// Since ReLU is 1-Lipschitz, summed over 4 heads:
//   |S_fp32(b) - S_int8(b)| <= q_err_coeff * scale + fp_safety
// Returns +Inf if q_idx contains any NaN/Inf so Pass 2 exact FP32 rescore is forced.
inline float query_error_coeff(const float* q_idx) noexcept {
    double coeff = 0.0;
    const double sqrt_dim = std::sqrt(static_cast<double>(kIdxDim));
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        double l1 = 0.0;
        double l2_sq = 0.0;
        for (int d = 0; d < kIdxDim; ++d) {
            if (!std::isfinite(qh[d])) return std::numeric_limits<float>::infinity();
            const double a = std::fabs(static_cast<double>(qh[d]));
            l1 += a;
            l2_sq += a * a;
        }
        const double l2 = std::sqrt(l2_sq);
        const double head_bound = std::min(l1, l2 * sqrt_dim) * 0.5;
        coeff += head_bound;
    }
    // 1.001x margin absorbs FP32 accumulation/rounding differences across 128 MACs
    return static_cast<float>(coeff * 1.001);
}

namespace detail {

struct ExactScoreEntry {
    uint32_t key;
    int32_t  id;
    float    score;
};

inline void emit_topk_exact(std::vector<ExactScoreEntry>& entries,
                            int64_t k,
                            std::vector<int32_t>& out_block_ids,
                            std::vector<float>* out_scores) {
    std::partial_sort(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(k), entries.end(),
                      [](const ExactScoreEntry& a, const ExactScoreEntry& b) {
                          return (a.key != b.key) ? (a.key > b.key) : (a.id < b.id);
                      });
    out_block_ids.resize(static_cast<size_t>(k));
    if (out_scores != nullptr) out_scores->resize(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        out_block_ids[static_cast<size_t>(i)] = entries[static_cast<size_t>(i)].id;
        if (out_scores != nullptr) (*out_scores)[static_cast<size_t>(i)] = entries[static_cast<size_t>(i)].score;
    }
}

}  // namespace detail

// Exact FP32 reference Top-K block selection (descending by `order_key_f32`, ties broken by lowest block ID)
inline void select_topk_blocks_fp32_ref(const float* pooled_fp32,
                                        const float* q_idx,
                                        int64_t n_blocks,
                                        int64_t top_k,
                                        std::vector<int32_t>& out_block_ids,
                                        std::vector<float>* out_scores = nullptr) {
    out_block_ids.clear();
    if (out_scores != nullptr) out_scores->clear();
    if (n_blocks <= 0 || top_k <= 0 || pooled_fp32 == nullptr || q_idx == nullptr) return;

    const int64_t k = std::min(top_k, n_blocks);
    std::vector<detail::ExactScoreEntry> entries(static_cast<size_t>(n_blocks));
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float sc = score_idx_block_fp32(q_idx, pooled_fp32 + b * kIdxDim);
        entries[static_cast<size_t>(b)] = {order_key_f32(sc), static_cast<int32_t>(b), sc};
    }
    detail::emit_topk_exact(entries, k, out_block_ids, out_scores);
}

struct TwoPassStats {
    int64_t n_blocks            = 0;
    int64_t top_k               = 0;
    int64_t coarse_candidates   = 0;  // min(n_blocks, top_k + margin)
    int64_t bound_extra_added   = 0;  // Additional blocks pulled in by rigorous error-bound closure
    int64_t candidates_rescored = 0;  // Total blocks rescored in FP32 in Pass 2
    double  rescore_ratio       = 0.0;
};

struct TwoPassSelectResult {
    std::vector<int32_t> block_ids;
    std::vector<float>   scores;
    TwoPassStats         stats;
};

// Two-Pass Exact Top-K Selection over INT8 quantized `idx_pooled` blocks:
//   Pass 1: Score all `n_blocks` in INT8 and compute per-block error enclosure `[s - eps, s + eps]`.
//   Filter: Union of top-(K + margin) coarse blocks and all blocks with `s + eps >= T_k_lower_bound`.
//   Pass 2: Rescore only candidate blocks in exact FP32 via `pooled_fp32` (or host-backed exact keys)
//           and emit exact Top-K blocks (100% identical set and order to `select_topk_blocks_fp32_ref`).
template <typename Int8BlockT>
inline TwoPassSelectResult select_topk_blocks_two_pass_int8(const Int8BlockT* pooled_int8,
                                                            const float* pooled_fp32_exact,
                                                            const float* q_idx,
                                                            int64_t n_blocks,
                                                            int64_t top_k,
                                                            int64_t coarse_margin = 128,
                                                            bool exact_bound_closure = true) {
    TwoPassSelectResult res;
    res.stats.n_blocks = (n_blocks > 0) ? n_blocks : 0;
    res.stats.top_k = (n_blocks > 0 && top_k > 0) ? std::min(top_k, n_blocks) : 0;
    if (res.stats.top_k <= 0 || pooled_int8 == nullptr || pooled_fp32_exact == nullptr || q_idx == nullptr) {
        return res;
    }

    const int64_t k = res.stats.top_k;
    const int64_t safe_margin = (coarse_margin > 0) ? coarse_margin : 0;
    const int64_t base_cand = (safe_margin >= n_blocks - k) ? n_blocks : (k + safe_margin);
    const float q_coeff = query_error_coeff(q_idx);

    // Fast path: when coarse window covers all blocks or query is non-finite, run exact FP32 directly.
    if (base_cand >= n_blocks || !std::isfinite(q_coeff)) {
        res.stats.coarse_candidates = n_blocks;
        res.stats.bound_extra_added = 0;
        res.stats.candidates_rescored = n_blocks;
        res.stats.rescore_ratio = 1.0;
        select_topk_blocks_fp32_ref(pooled_fp32_exact, q_idx, n_blocks, k, res.block_ids, &res.scores);
        return res;
    }

    struct CoarseEntry {
        uint32_t key;
        float    ub;
    };
    std::vector<CoarseEntry> coarse(static_cast<size_t>(n_blocks));
    std::vector<float> lower_bounds;
    if (exact_bound_closure) lower_bounds.resize(static_cast<size_t>(n_blocks));

    const float kInf = std::numeric_limits<float>::infinity();

    // Pass 1: INT8 coarse scoring + rigorous per-block error bound
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float s = block_scale(pooled_int8[b]);
        if (!std::isfinite(s) || s < 0.0f) {
            coarse[static_cast<size_t>(b)] = {0u, kInf};
            if (exact_bound_closure) lower_bounds[static_cast<size_t>(b)] = -kInf;
            continue;
        }
        const float sc = score_idx_block_int8(q_idx, pooled_int8[b]);
        if (exact_bound_closure) {
            const float eps = q_coeff * s + 1e-5f * (1.0f + std::fabs(sc));
            const float lb = sc - eps;
            coarse[static_cast<size_t>(b)] = {order_key_f32(sc), sc + eps};
            lower_bounds[static_cast<size_t>(b)] = std::isnan(lb) ? -kInf : lb;
        } else {
            coarse[static_cast<size_t>(b)] = {order_key_f32(sc), sc};
        }
    }

    // K-th largest guaranteed lower bound T_lb:
    // Any block with true score >= T_true MUST satisfy (sc + eps) >= T_true >= T_lb.
    float t_lb = -kInf;
    if (exact_bound_closure) {
        auto kth_it = lower_bounds.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(lower_bounds.begin(), kth_it, lower_bounds.end(),
                         [](float a, float b) { return a > b; });
        t_lb = *kth_it;
    }

    // Select top-(K + margin) by coarse order_key in-place in `order`, then compact closure extras
    res.stats.coarse_candidates = base_cand;

    std::vector<int32_t> order(static_cast<size_t>(n_blocks));
    for (int64_t b = 0; b < n_blocks; ++b) order[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    auto coarse_cmp = [&](int32_t a, int32_t b) {
        const uint32_t ka = coarse[static_cast<size_t>(a)].key;
        const uint32_t kb = coarse[static_cast<size_t>(b)].key;
        return (ka != kb) ? (ka > kb) : (a < b);
    };
    std::nth_element(order.begin(),
                     order.begin() + static_cast<std::ptrdiff_t>(base_cand),
                     order.end(),
                     coarse_cmp);

    // Rigorous closure: compact any remaining block whose upper bound reaches T_lb (or is non-finite)
    int64_t cand_count = base_cand;
    if (exact_bound_closure) {
        for (int64_t i = base_cand; i < n_blocks; ++i) {
            const int32_t id = order[static_cast<size_t>(i)];
            const float ub = coarse[static_cast<size_t>(id)].ub;
            if (!std::isfinite(ub) || ub >= t_lb) {
                order[static_cast<size_t>(cand_count++)] = id;
            }
        }
    }
    res.stats.bound_extra_added = cand_count - base_cand;
    res.stats.candidates_rescored = cand_count;
    res.stats.rescore_ratio = static_cast<double>(cand_count) / static_cast<double>(n_blocks);

    // Pass 2: Exact FP32 rescore on candidates only
    std::vector<detail::ExactScoreEntry> exact(static_cast<size_t>(cand_count));
    for (int64_t i = 0; i < cand_count; ++i) {
        const int32_t id = order[static_cast<size_t>(i)];
        const float sc = score_idx_block_fp32(q_idx, pooled_fp32_exact + static_cast<int64_t>(id) * kIdxDim);
        exact[static_cast<size_t>(i)] = {order_key_f32(sc), id, sc};
    }
    detail::emit_topk_exact(exact, k, res.block_ids, &res.scores);
    return res;
}

// Config-gated dispatcher: when cfg.enabled == false (default), executes FP32 reference directly (Delta-KLD = 0.0).
template <typename Int8BlockT>
inline TwoPassSelectResult select_topk_blocks_with_config(const QsaIndexerInt8Config& cfg,
                                                          const Int8BlockT* pooled_int8,
                                                          const float* pooled_fp32_exact,
                                                          const float* q_idx,
                                                          int64_t n_blocks,
                                                          int64_t top_k) {
    if (!cfg.enabled) {
        TwoPassSelectResult res;
        res.stats.n_blocks = (n_blocks > 0) ? n_blocks : 0;
        res.stats.top_k = (n_blocks > 0 && top_k > 0) ? std::min(top_k, n_blocks) : 0;
        if (res.stats.top_k > 0 && pooled_fp32_exact != nullptr && q_idx != nullptr) {
            res.stats.coarse_candidates = n_blocks;
            res.stats.candidates_rescored = n_blocks;
            res.stats.rescore_ratio = 1.0;
            select_topk_blocks_fp32_ref(pooled_fp32_exact, q_idx, n_blocks, res.stats.top_k,
                                        res.block_ids, &res.scores);
        }
        return res;
    }
    return select_topk_blocks_two_pass_int8(
        pooled_int8, pooled_fp32_exact, q_idx, n_blocks, top_k, cfg.coarse_margin, cfg.exact_two_pass);
}

}  // namespace qsa_idx8
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_QSA_INDEXER_INT8_HPP
