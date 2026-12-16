#pragma once

// R21 Lane 02: Fused QSA QK-RMSNorm + Shared Per-Position RoPE + Symmetric INT8 K Quantization
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 10 QSA layers, ROCm 10.2)
// Track A Exact: Delta-KLD = 0.0, bit-exact FP32 Q/K and exact INT8 K parity vs unfused 3-pass.

#include "strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::kernels::r21 {

using strata::common::kWave32Size;
inline constexpr uint32_t kMaxHeadDim = 256u;
inline constexpr uint32_t kMaxHalfDim = kMaxHeadDim / 2u;
inline constexpr uint32_t kDefaultQsaLayers = 10u;
inline constexpr float kInt8SymMax = 127.0f;

// Explicit default-OFF opt-in configuration.
// Must remain disabled by default until physical RX 7800 XT A/B gate passes.
struct QsaQkNormRopeQuantConfig {
    bool enabled = false;
    uint32_t num_qsa_layers = kDefaultQsaLayers;
    uint32_t num_q_heads = 32u;
    uint32_t num_kv_heads = 8u;
    uint32_t head_dim = 128u;
    float rms_eps = 1e-6f;
    double rope_theta = 1000000.0;
    bool rope_neox_half_split = true;
    bool emit_fp16_scale = true;

    [[nodiscard]] constexpr bool is_valid() const noexcept {
        return head_dim >= 2u && (head_dim % 2u == 0u) && head_dim <= kMaxHeadDim &&
               num_q_heads > 0u && num_kv_heads > 0u && num_qsa_layers > 0u &&
               rms_eps > 0.0f && rope_theta > 0.0;
    }
};

// 16-byte aligned LDS scratchpad for gfx1101 Wave32 execution.
// Holds shared per-position RoPE (cos, sin) pairs, Wave32 reduction slots,
// and in-LDS K head staging to eliminate global memory store+reload roundtrips.
struct alignas(16) QsaFuseLdsBlock {
    alignas(16) std::array<float, kMaxHalfDim> rope_cos{};
    alignas(16) std::array<float, kMaxHalfDim> rope_sin{};
    alignas(16) std::array<float, kWave32Size> wave_reduce{};
    alignas(16) std::array<float, kMaxHeadDim> k_head_staging{};
};

static_assert(alignof(QsaFuseLdsBlock) >= 16u, "QsaFuseLdsBlock must be at least 16-byte aligned");
static_assert(sizeof(QsaFuseLdsBlock) % 16u == 0u, "QsaFuseLdsBlock size must be a multiple of 16 bytes");
static_assert(offsetof(QsaFuseLdsBlock, rope_cos) % 16u == 0u, "rope_cos must be 16-byte aligned");
static_assert(offsetof(QsaFuseLdsBlock, rope_sin) % 16u == 0u, "rope_sin must be 16-byte aligned");
static_assert(offsetof(QsaFuseLdsBlock, wave_reduce) % 16u == 0u, "wave_reduce must be 16-byte aligned");
static_assert(offsetof(QsaFuseLdsBlock, k_head_staging) % 16u == 0u, "k_head_staging must be 16-byte aligned");

// Launch, global memory traffic, and transcendental reduction accounting.
struct QsaFusionAccounting {
    uint32_t unfused_launches_per_token = 0u;
    uint32_t fused_launches_per_token = 0u;
    uint32_t eliminated_launches_per_token = 0u;

    uint64_t unfused_fp32_bytes_per_token = 0u;
    uint64_t fused_fp32_bytes_per_token = 0u;
    uint64_t eliminated_fp32_bytes_per_token = 0u;

    uint64_t unfused_fp16_bytes_per_token = 0u;
    uint64_t fused_fp16_bytes_per_token = 0u;
    uint64_t eliminated_fp16_bytes_per_token = 0u;

    uint64_t unfused_sincos_pairs_per_token = 0u;
    uint64_t fused_sincos_pairs_per_token = 0u;
    uint64_t eliminated_sincos_pairs_per_token = 0u;

    [[nodiscard]] static constexpr QsaFusionAccounting compute(const QsaQkNormRopeQuantConfig& cfg) noexcept {
        QsaFusionAccounting acc{};
        if (!cfg.is_valid()) {
            return acc;
        }
        const uint64_t layers = cfg.num_qsa_layers;
        const uint64_t hq = cfg.num_q_heads;
        const uint64_t hk = cfg.num_kv_heads;
        const uint64_t d = cfg.head_dim;
        const uint64_t scale_bytes = cfg.emit_fp16_scale ? 2u : 4u;

        // 3 separate launches per QSA layer (QK-RMSNorm, RoPE, INT8 K Quant) -> 1 fused launch.
        acc.unfused_launches_per_token = static_cast<uint32_t>(3u * layers);
        acc.fused_launches_per_token = static_cast<uint32_t>(1u * layers);
        acc.eliminated_launches_per_token = static_cast<uint32_t>(2u * layers);

        // Per-layer traffic helper for element width `elem_bytes` (4 for FP32, 2 for FP16):
        //   Unfused:
        //     Pass 1 (QK-RMSNorm): read Q + K + Q_w + K_w, write Q_norm + K_norm
        //     Pass 2 (RoPE):       read Q_norm + K_norm,    write Q_rot  + K_rot
        //     Pass 3 (K Quant):    read K_rot,              write K_int8 + K_scale
        //   Fused:
        //     Single pass:         read Q + K + Q_w + K_w,  write Q_rot + K_int8 + K_scale
        //   Eliminated intermediate store+reload:
        //     (2 * Hq + 4 * Hk) * D * elem_bytes per layer.
        const auto compute_traffic = [&](uint64_t elem_bytes,
                                         uint64_t& unfused_out,
                                         uint64_t& fused_out,
                                         uint64_t& elim_out) noexcept {
            const uint64_t q_bytes = hq * d * elem_bytes;
            const uint64_t k_bytes = hk * d * elem_bytes;
            const uint64_t norm_w_bytes = 2u * d * 4u; // FP32 norm weights for Q and K
            const uint64_t k_quant_out_bytes = hk * d * 1u + hk * scale_bytes;

            const uint64_t pass1 = q_bytes + k_bytes + norm_w_bytes + q_bytes + k_bytes;
            const uint64_t pass2 = q_bytes + k_bytes + q_bytes + k_bytes;
            const uint64_t pass3 = k_bytes + k_quant_out_bytes;

            const uint64_t fused_layer = q_bytes + k_bytes + norm_w_bytes + q_bytes + k_quant_out_bytes;
            const uint64_t unfused_layer = pass1 + pass2 + pass3;

            unfused_out = unfused_layer * layers;
            fused_out = fused_layer * layers;
            elim_out = (unfused_layer - fused_layer) * layers;
        };

        compute_traffic(4u, acc.unfused_fp32_bytes_per_token, acc.fused_fp32_bytes_per_token,
                        acc.eliminated_fp32_bytes_per_token);
        compute_traffic(2u, acc.unfused_fp16_bytes_per_token, acc.fused_fp16_bytes_per_token,
                        acc.eliminated_fp16_bytes_per_token);

        // Per-position RoPE sin/cos pairs computed once per layer instead of once per head.
        const uint64_t half_d = d / 2u;
        acc.unfused_sincos_pairs_per_token = layers * (hq + hk) * half_d;
        acc.fused_sincos_pairs_per_token = layers * half_d;
        acc.eliminated_sincos_pairs_per_token =
            acc.unfused_sincos_pairs_per_token - acc.fused_sincos_pairs_per_token;

        return acc;
    }
};

// Exact IEEE-754 binary16 conversion (round-to-nearest-even).
[[nodiscard]] inline uint16_t float_to_fp16_bits(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp = (bits >> 23u) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>(sign | 0x7C00u); // Inf
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13u)); // NaN
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u); // Overflow to Inf
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign); // Underflow to signed zero
    }
    if (unbiased < -14) {
        // Subnormal binary16
        const uint32_t shift = static_cast<uint32_t>(-14 - unbiased);
        const uint32_t full_mant = 0x800000u | mant;
        const uint32_t sub = full_mant >> (shift + 13u);
        const uint32_t rem = full_mant & ((1u << (shift + 13u)) - 1u);
        const uint32_t half = 1u << (shift + 12u);
        uint32_t rounded = sub;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++rounded;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t result = (h_exp << 10u) | h_mant;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++result;
    }
    return static_cast<uint16_t>(sign | result);
}

[[nodiscard]] inline float fp16_bits_to_float(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return std::bit_cast<float>(sign);
        }
        // Normalize subnormal
        uint32_t m = mant;
        int32_t e = -14;
        while ((m & 0x400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x3FFu;
        const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23u;
        return std::bit_cast<float>(sign | f_exp | (m << 13u));
    }
    if (exp == 31u) {
        const uint32_t f_mant = (mant == 0u) ? 0u : (0x400000u | (mant << 13u));
        return std::bit_cast<float>(sign | 0x7F800000u | f_mant);
    }
    const uint32_t f_exp = (exp + 112u) << 23u;
    return std::bit_cast<float>(sign | f_exp | (mant << 13u));
}

// Single-token input/output buffers for one QSA layer.
struct QsaTokenBuffers {
    // Inputs:
    //   q_in:        [num_q_heads * head_dim]
    //   k_in:        [num_kv_heads * head_dim]
    //   q_norm_w:    [head_dim]
    //   k_norm_w:    [head_dim]
    const float* q_in = nullptr;
    const float* k_in = nullptr;
    const float* q_norm_w = nullptr;
    const float* k_norm_w = nullptr;

    // Outputs:
    //   q_out:            [num_q_heads * head_dim] (normed + rotated FP32 Q)
    //   k_int8_out:       [num_kv_heads * head_dim] (exact symmetric INT8 K)
    //   k_scale_fp32_out: [num_kv_heads] (exact FP32 per-head scale)
    //   k_scale_fp16_out: optional [num_kv_heads] (binary16 per-head scale)
    //   k_fp32_out:       optional [num_kv_heads * head_dim] (rotated FP32 K for audit/debug)
    float* q_out = nullptr;
    int8_t* k_int8_out = nullptr;
    float* k_scale_fp32_out = nullptr;
    uint16_t* k_scale_fp16_out = nullptr;
    float* k_fp32_out = nullptr;
};

enum class ExecutionPath : uint8_t {
    InvalidConfig = 0u,
    UnfusedFallback = 1u,
    FusedSinglePass = 2u,
};

// Wave32 single-pass QK-RMSNorm + Shared Per-Position RoPE + Symmetric INT8 K Quantizer.
class QsaQkNormRopeQuantFuser {
public:
    explicit constexpr QsaQkNormRopeQuantFuser(QsaQkNormRopeQuantConfig cfg = {}) noexcept
        : cfg_(cfg) {}

    [[nodiscard]] constexpr const QsaQkNormRopeQuantConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] constexpr QsaFusionAccounting accounting() const noexcept {
        return QsaFusionAccounting::compute(cfg_);
    }

    // Dispatches according to explicit opt-in flag (default OFF -> UnfusedFallback).
    [[nodiscard]] ExecutionPath execute(uint64_t token_position, const QsaTokenBuffers& io) const {
        if (!validate_buffers(io)) {
            return ExecutionPath::InvalidConfig;
        }
        if (!cfg_.enabled) {
            run_unfused_3pass_reference(token_position, io);
            return ExecutionPath::UnfusedFallback;
        }
        run_fused_single_pass(token_position, io);
        return ExecutionPath::FusedSinglePass;
    }

    // Fused single-pass Wave32 kernel model:
    // 1. Computes shared RoPE (cos, sin) pairs ONCE for `token_position` into alignas(16) LDS.
    // 2. Processes all Q heads in registers/LDS: RMSNorm -> RoPE -> direct global store `q_out`.
    // 3. Processes all K heads in registers/LDS: RMSNorm -> RoPE -> LDS staging -> Wave32 max-abs
    //    -> symmetric INT8 quant -> direct global store `k_int8_out` + `k_scale_*_out`.
    // Zero intermediate Q or K global store+reload roundtrips.
    void run_fused_single_pass(uint64_t token_position, const QsaTokenBuffers& io) const {
        if (!validate_buffers(io)) {
            return;
        }

        QsaFuseLdsBlock lds{};
        const uint32_t d = cfg_.head_dim;
        const uint32_t half_d = d / 2u;

        // Step 1: Compute per-position RoPE (cos, sin) once into alignas(16) LDS.
        fill_shared_rope_table(token_position, d, cfg_.rope_theta, lds);

        // Step 2: Q heads — fused RMSNorm + shared-LDS RoPE -> q_out.
        for (uint32_t h = 0u; h < cfg_.num_q_heads; ++h) {
            const float* q_src = io.q_in + static_cast<size_t>(h) * d;
            float* q_dst = io.q_out + static_cast<size_t>(h) * d;

            const float sum_sq = wave32_sum_squares(q_src, d, lds);
            const float inv_rms = compute_inv_rms(sum_sq, d, cfg_.rms_eps);

            apply_norm_and_rope_pairs(q_src, io.q_norm_w, inv_rms, d, half_d,
                                      cfg_.rope_neox_half_split, lds, q_dst);
        }

        // Step 3: K heads — fused RMSNorm + shared-LDS RoPE -> LDS staging -> INT8 quant.
        for (uint32_t h = 0u; h < cfg_.num_kv_heads; ++h) {
            const float* k_src = io.k_in + static_cast<size_t>(h) * d;
            int8_t* k_qdst = io.k_int8_out + static_cast<size_t>(h) * d;

            const float sum_sq = wave32_sum_squares(k_src, d, lds);
            const float inv_rms = compute_inv_rms(sum_sq, d, cfg_.rms_eps);

            apply_norm_and_rope_pairs(k_src, io.k_norm_w, inv_rms, d, half_d,
                                      cfg_.rope_neox_half_split, lds, lds.k_head_staging.data());

            if (io.k_fp32_out != nullptr) {
                float* k_fdst = io.k_fp32_out + static_cast<size_t>(h) * d;
                for (uint32_t i = 0u; i < d; ++i) {
                    k_fdst[i] = lds.k_head_staging[i];
                }
            }

            const float max_abs = wave32_max_abs(lds.k_head_staging.data(), d, lds);
            const float scale_f32 = (max_abs > 0.0f) ? (max_abs / kInt8SymMax) : 0.0f;
            const float inv_scale = (max_abs > 0.0f) ? (kInt8SymMax / max_abs) : 0.0f;

            io.k_scale_fp32_out[h] = scale_f32;
            if (cfg_.emit_fp16_scale && io.k_scale_fp16_out != nullptr) {
                io.k_scale_fp16_out[h] = float_to_fp16_bits(scale_f32);
            }

            for (uint32_t i = 0u; i < d; ++i) {
                k_qdst[i] = quantize_sym_int8(lds.k_head_staging[i], inv_scale);
            }
        }
    }

    // Unfused 3-pass reference (models the baseline 3 separate launches with global roundtrips).
    // Uses the exact same Wave32 reduction tree so bit-exact parity is mathematically verifiable.
    void run_unfused_3pass_reference(uint64_t token_position, const QsaTokenBuffers& io) const {
        if (!validate_buffers(io)) {
            return;
        }

        const uint32_t d = cfg_.head_dim;
        const uint32_t half_d = d / 2u;
        QsaFuseLdsBlock lds{};

        // Global intermediate buffers representing unfused store+reload traffic.
        std::vector<float> q_normed(static_cast<size_t>(cfg_.num_q_heads) * d);
        std::vector<float> k_normed(static_cast<size_t>(cfg_.num_kv_heads) * d);
        std::vector<float> k_rotated(static_cast<size_t>(cfg_.num_kv_heads) * d);

        // Pass 1: Separate QK-RMSNorm launch.
        for (uint32_t h = 0u; h < cfg_.num_q_heads; ++h) {
            const float* src = io.q_in + static_cast<size_t>(h) * d;
            float* dst = q_normed.data() + static_cast<size_t>(h) * d;
            const float inv_rms = compute_inv_rms(wave32_sum_squares(src, d, lds), d, cfg_.rms_eps);
            for (uint32_t i = 0u; i < d; ++i) {
                dst[i] = src[i] * inv_rms * io.q_norm_w[i];
            }
        }
        for (uint32_t h = 0u; h < cfg_.num_kv_heads; ++h) {
            const float* src = io.k_in + static_cast<size_t>(h) * d;
            float* dst = k_normed.data() + static_cast<size_t>(h) * d;
            const float inv_rms = compute_inv_rms(wave32_sum_squares(src, d, lds), d, cfg_.rms_eps);
            for (uint32_t i = 0u; i < d; ++i) {
                dst[i] = src[i] * inv_rms * io.k_norm_w[i];
            }
        }

        // Pass 2: Separate RoPE launch (recomputes sin/cos per head in baseline).
        for (uint32_t h = 0u; h < cfg_.num_q_heads; ++h) {
            const float* src = q_normed.data() + static_cast<size_t>(h) * d;
            float* dst = io.q_out + static_cast<size_t>(h) * d;
            for (uint32_t p = 0u; p < half_d; ++p) {
                const auto [c, s] = compute_rope_pair(token_position, p, d, cfg_.rope_theta);
                const uint32_t i0 = cfg_.rope_neox_half_split ? p : (2u * p);
                const uint32_t i1 = cfg_.rope_neox_half_split ? (p + half_d) : (2u * p + 1u);
                const float x0 = src[i0];
                const float x1 = src[i1];
                rotate_rope_fp32(x0, x1, c, s, dst[i0], dst[i1]);
            }
        }
        for (uint32_t h = 0u; h < cfg_.num_kv_heads; ++h) {
            const float* src = k_normed.data() + static_cast<size_t>(h) * d;
            float* dst = k_rotated.data() + static_cast<size_t>(h) * d;
            for (uint32_t p = 0u; p < half_d; ++p) {
                const auto [c, s] = compute_rope_pair(token_position, p, d, cfg_.rope_theta);
                const uint32_t i0 = cfg_.rope_neox_half_split ? p : (2u * p);
                const uint32_t i1 = cfg_.rope_neox_half_split ? (p + half_d) : (2u * p + 1u);
                const float x0 = src[i0];
                const float x1 = src[i1];
                rotate_rope_fp32(x0, x1, c, s, dst[i0], dst[i1]);
            }
            if (io.k_fp32_out != nullptr) {
                float* k_fdst = io.k_fp32_out + static_cast<size_t>(h) * d;
                for (uint32_t i = 0u; i < d; ++i) {
                    k_fdst[i] = dst[i];
                }
            }
        }

        // Pass 3: Separate symmetric INT8 K quantization launch.
        for (uint32_t h = 0u; h < cfg_.num_kv_heads; ++h) {
            const float* src = k_rotated.data() + static_cast<size_t>(h) * d;
            int8_t* qdst = io.k_int8_out + static_cast<size_t>(h) * d;
            const float max_abs = wave32_max_abs(src, d, lds);
            const float scale_f32 = (max_abs > 0.0f) ? (max_abs / kInt8SymMax) : 0.0f;
            const float inv_scale = (max_abs > 0.0f) ? (kInt8SymMax / max_abs) : 0.0f;

            io.k_scale_fp32_out[h] = scale_f32;
            if (cfg_.emit_fp16_scale && io.k_scale_fp16_out != nullptr) {
                io.k_scale_fp16_out[h] = float_to_fp16_bits(scale_f32);
            }
            for (uint32_t i = 0u; i < d; ++i) {
                qdst[i] = quantize_sym_int8(src[i], inv_scale);
            }
        }
    }

private:
    QsaQkNormRopeQuantConfig cfg_;

    [[nodiscard]] bool validate_buffers(const QsaTokenBuffers& io) const noexcept {
        return cfg_.is_valid() && io.q_in != nullptr && io.k_in != nullptr &&
               io.q_norm_w != nullptr && io.k_norm_w != nullptr && io.q_out != nullptr &&
               io.k_int8_out != nullptr && io.k_scale_fp32_out != nullptr;
    }

    struct RopeCosSin {
        float cos_val;
        float sin_val;
    };

    [[nodiscard]] static RopeCosSin compute_rope_pair(uint64_t token_position,
                                                      uint32_t pair_idx,
                                                      uint32_t head_dim,
                                                      double rope_theta) noexcept {
        const double exponent = (2.0 * static_cast<double>(pair_idx)) / static_cast<double>(head_dim);
        const double inv_freq = 1.0 / std::pow(rope_theta, exponent);
        const double angle = static_cast<double>(token_position) * inv_freq;
        return RopeCosSin{
            static_cast<float>(std::cos(angle)),
            static_cast<float>(std::sin(angle)),
        };
    }

    static void fill_shared_rope_table(uint64_t token_position,
                                       uint32_t head_dim,
                                       double rope_theta,
                                       QsaFuseLdsBlock& lds) noexcept {
        const uint32_t half_d = head_dim / 2u;
        for (uint32_t p = 0u; p < half_d; ++p) {
            const auto pair = compute_rope_pair(token_position, p, head_dim, rope_theta);
            lds.rope_cos[p] = pair.cos_val;
            lds.rope_sin[p] = pair.sin_val;
        }
    }

    // Match the two FP32 roundings of the unfused reference, regardless of
    // whether the compiler would use FMA in one loop context but not another.
    [[nodiscard]] static float rounded_product(float a, float b) noexcept {
        const volatile float product = a * b;
        return product;
    }

    static void rotate_rope_fp32(float x0, float x1, float c, float s,
                                float& out0, float& out1) noexcept {
        out0 = rounded_product(x0, c) - rounded_product(x1, s);
        out1 = rounded_product(x0, s) + rounded_product(x1, c);
    }

    [[nodiscard]] static float wave32_sum_squares(const float* data,
                                                  uint32_t head_dim,
                                                  QsaFuseLdsBlock& lds) noexcept {
        for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
            float acc = 0.0f;
            for (uint32_t i = lane; i < head_dim; i += kWave32Size) {
                const float v = data[i];
                acc += rounded_product(v, v);
            }
            lds.wave_reduce[lane] = acc;
        }
        // Deterministic Wave32 binary tree reduction via aligned LDS.
        for (uint32_t stride = kWave32Size / 2u; stride > 0u; stride >>= 1u) {
            for (uint32_t lane = 0u; lane < stride; ++lane) {
                lds.wave_reduce[lane] += lds.wave_reduce[lane + stride];
            }
        }
        return lds.wave_reduce[0u];
    }

    [[nodiscard]] static float wave32_max_abs(const float* data,
                                              uint32_t head_dim,
                                              QsaFuseLdsBlock& lds) noexcept {
        for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
            float m = 0.0f;
            for (uint32_t i = lane; i < head_dim; i += kWave32Size) {
                const float a = std::fabs(data[i]);
                if (a > m) {
                    m = a;
                }
            }
            lds.wave_reduce[lane] = m;
        }
        for (uint32_t stride = kWave32Size / 2u; stride > 0u; stride >>= 1u) {
            for (uint32_t lane = 0u; lane < stride; ++lane) {
                if (lds.wave_reduce[lane + stride] > lds.wave_reduce[lane]) {
                    lds.wave_reduce[lane] = lds.wave_reduce[lane + stride];
                }
            }
        }
        return lds.wave_reduce[0u];
    }

    [[nodiscard]] static float compute_inv_rms(float sum_sq,
                                               uint32_t head_dim,
                                               float rms_eps) noexcept {
        const volatile float mean_sq = sum_sq / static_cast<float>(head_dim);
        return 1.0f / std::sqrt(mean_sq + rms_eps);
    }

    static void apply_norm_and_rope_pairs(const float* src,
                                          const float* norm_w,
                                          float inv_rms,
                                          uint32_t /*head_dim*/,
                                          uint32_t half_d,
                                          bool neox_half_split,
                                          const QsaFuseLdsBlock& lds,
                                          float* dst) noexcept {
        for (uint32_t p = 0u; p < half_d; ++p) {
            const uint32_t i0 = neox_half_split ? p : (2u * p);
            const uint32_t i1 = neox_half_split ? (p + half_d) : (2u * p + 1u);
            const float x0 = src[i0] * inv_rms * norm_w[i0];
            const float x1 = src[i1] * inv_rms * norm_w[i1];
            const float c = lds.rope_cos[p];
            const float s = lds.rope_sin[p];
            rotate_rope_fp32(x0, x1, c, s, dst[i0], dst[i1]);
        }
    }

    [[nodiscard]] static int8_t quantize_sym_int8(float value, float inv_scale) noexcept {
        if (inv_scale == 0.0f) {
            return 0;
        }
        const long rounded = std::lrintf(value * inv_scale);
        const long clamped = std::clamp<long>(rounded, -127L, 127L);
        return static_cast<int8_t>(clamped);
    }
};

} // namespace strata::kernels::r21
