#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace strata {
namespace mix {

// -----------------------------------------------------------------------------
// IEEE-754 half-precision (FP16) conversion helpers (C++17, header-only)
// -----------------------------------------------------------------------------
inline uint16_t float_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Overflow to max finite or Inf
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t sub_mant = (mant | 0x800000u) >> static_cast<uint32_t>(1 - new_exp);
        const uint32_t rounded = (sub_mant + 0x1000u) >> 13;
        return static_cast<uint16_t>(sign | rounded);
    }

    uint32_t rounded_mant = mant + 0x1000u;
    if (rounded_mant & 0x800000u) {
        rounded_mant = 0;
        ++new_exp;
        if (new_exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) |
                                 (rounded_mant >> 13));
}

inline float fp16_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127) << 23;
            bits = sign | f_exp | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp - 15u + 127u) << 23;
        bits = sign | f_exp | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// =============================================================================
// (a) Track 4 YaRN RoPE (--yarn-orig-ctx 262144)
// =============================================================================
struct YarnRopeConfig {
    uint32_t dim = 64;             // RoPE head dimension (must be even)
    double rope_theta = 1000000.0; // Base frequency theta
    uint32_t orig_ctx = 262144;    // --yarn-orig-ctx 262144
    uint32_t target_ctx = 524288;  // 524288 (512K) or 1048576 (1M)
    double beta_fast = 32.0;       // High-frequency boundary rotations
    double beta_slow = 1.0;        // Low-frequency boundary rotations
    double mscale_coeff = 0.1;     // mscale = 0.1 * ln(scale) + 1.0
};

struct YarnRopeSchedule {
    double scale = 1.0;
    double mscale = 1.0;
    double low_dim = 0.0;
    double high_dim = 0.0;
    std::vector<float> inv_freqs;    // size = dim / 2
    std::vector<float> ramp_weights; // size = dim / 2, in [0.0, 1.0]
};

inline double yarn_find_correction_dim(double num_rotations,
                                       uint32_t dim,
                                       double base,
                                       uint32_t max_position_embeddings) noexcept {
    if (dim == 0 || max_position_embeddings == 0 ||
        !std::isfinite(num_rotations) || num_rotations <= 0.0 ||
        !std::isfinite(base) || base <= 1.0) {
        return 0.0;
    }
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double ratio = static_cast<double>(max_position_embeddings) /
                         (num_rotations * kTwoPi);
    if (!std::isfinite(ratio) || ratio <= 0.0) {
        return 0.0;
    }
    const double denom = 2.0 * std::log(base);
    if (!std::isfinite(denom) || denom <= 0.0) {
        return 0.0;
    }
    const double val = (static_cast<double>(dim) * std::log(ratio)) / denom;
    return std::isfinite(val) ? val : 0.0;
}

inline YarnRopeSchedule compute_yarn_inv_freqs(const YarnRopeConfig& cfg) {
    if (cfg.dim == 0 || (cfg.dim % 2u) != 0u) {
        throw std::invalid_argument("YarnRopeConfig::dim must be a positive even integer");
    }
    if (cfg.orig_ctx == 0 || cfg.target_ctx == 0) {
        throw std::invalid_argument("YarnRopeConfig context lengths must be positive");
    }
    if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 1.0) {
        throw std::invalid_argument("YarnRopeConfig::rope_theta must be finite and > 1.0");
    }
    if (!std::isfinite(cfg.beta_fast) || cfg.beta_fast <= 0.0 ||
        !std::isfinite(cfg.beta_slow) || cfg.beta_slow <= 0.0) {
        throw std::invalid_argument("YarnRopeConfig beta_fast/beta_slow must be finite and > 0");
    }
    if (!std::isfinite(cfg.mscale_coeff)) {
        throw std::invalid_argument("YarnRopeConfig::mscale_coeff must be finite");
    }

    const uint32_t half_dim = cfg.dim / 2u;
    YarnRopeSchedule sched;
    sched.inv_freqs.resize(half_dim);
    sched.ramp_weights.resize(half_dim, 0.0f);

    if (cfg.target_ctx <= cfg.orig_ctx) {
        sched.scale = 1.0;
        sched.mscale = 1.0;
        sched.low_dim = 0.0;
        sched.high_dim = static_cast<double>(half_dim > 0 ? half_dim - 1u : 0u);
        for (uint32_t i = 0; i < half_dim; ++i) {
            const double exponent = (2.0 * static_cast<double>(i)) / static_cast<double>(cfg.dim);
            const double denom_pow = std::pow(cfg.rope_theta, exponent);
            const double inv_f = (denom_pow > 0.0 && std::isfinite(denom_pow)) ? (1.0 / denom_pow) : 0.0;
            sched.inv_freqs[i] = std::isfinite(inv_f) ? static_cast<float>(inv_f) : 0.0f;
            sched.ramp_weights[i] = 0.0f;
        }
        return sched;
    }

    sched.scale = static_cast<double>(cfg.target_ctx) / static_cast<double>(cfg.orig_ctx);
    const double raw_mscale = cfg.mscale_coeff * std::log(sched.scale) + 1.0;
    sched.mscale = std::isfinite(raw_mscale) ? raw_mscale : 1.0;

    const double raw_low =
        std::floor(yarn_find_correction_dim(cfg.beta_fast, cfg.dim, cfg.rope_theta, cfg.orig_ctx));
    const double raw_high =
        std::ceil(yarn_find_correction_dim(cfg.beta_slow, cfg.dim, cfg.rope_theta, cfg.orig_ctx));

    const double max_idx = static_cast<double>(half_dim > 0 ? half_dim - 1u : 0u);
    sched.low_dim = std::max(0.0, std::min(raw_low, max_idx));
    sched.high_dim = std::max(sched.low_dim, std::min(raw_high, max_idx));
    const double span = std::max(sched.high_dim - sched.low_dim, 1e-6);

    for (uint32_t i = 0; i < half_dim; ++i) {
        const double exponent = (2.0 * static_cast<double>(i)) / static_cast<double>(cfg.dim);
        const double denom_pow = std::pow(cfg.rope_theta, exponent);
        const double inv_freq_extrap = (denom_pow > 0.0 && std::isfinite(denom_pow)) ? (1.0 / denom_pow) : 0.0;
        const double inv_freq_interp = (sched.scale > 0.0 && std::isfinite(sched.scale))
                                           ? (inv_freq_extrap / sched.scale)
                                           : 0.0;

        const double linear =
            std::max(0.0, std::min(1.0, (static_cast<double>(i) - sched.low_dim) / span));
        // C1 smoothstep ramp in [0, 1]: 0 = full extrapolation (high freq), 1 = full interpolation (low freq)
        const double smooth_ramp = linear * linear * (3.0 - 2.0 * linear);

        const double inv_freq =
            inv_freq_extrap * (1.0 - smooth_ramp) + inv_freq_interp * smooth_ramp;
        sched.inv_freqs[i] = std::isfinite(inv_freq) ? static_cast<float>(inv_freq) : 0.0f;
        sched.ramp_weights[i] = std::isfinite(smooth_ramp) ? static_cast<float>(smooth_ramp) : 0.0f;
    }

    return sched;
}

inline void apply_yarn_rope_inplace(float* vec,
                                    uint32_t dim,
                                    uint32_t position,
                                    const YarnRopeSchedule& sched,
                                    bool apply_mscale = true) {
    if (dim == 0 || (dim % 2u) != 0u || dim != sched.inv_freqs.size() * 2u) {
        throw std::invalid_argument("apply_yarn_rope_inplace: invalid dim or mismatch with schedule");
    }
    if (vec == nullptr) {
        throw std::invalid_argument("apply_yarn_rope_inplace: null vector pointer");
    }
    const uint32_t half_dim = dim / 2u;
    const float ms = (apply_mscale && std::isfinite(sched.mscale))
                         ? static_cast<float>(sched.mscale)
                         : 1.0f;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const float raw_inv = sched.inv_freqs[i];
        const double angle = std::isfinite(raw_inv)
                                 ? (static_cast<double>(position) * static_cast<double>(raw_inv))
                                 : 0.0;
        const double safe_angle = std::isfinite(angle) ? angle : 0.0;
        const float c = static_cast<float>(std::cos(safe_angle)) * ms;
        const float s = static_cast<float>(std::sin(safe_angle)) * ms;
        const float x0 = std::isfinite(vec[2u * i]) ? vec[2u * i] : 0.0f;
        const float x1 = std::isfinite(vec[2u * i + 1u]) ? vec[2u * i + 1u] : 0.0f;
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        vec[2u * i] = std::isfinite(r0) ? r0 : 0.0f;
        vec[2u * i + 1u] = std::isfinite(r1) ? r1 : 0.0f;
    }
}

// =============================================================================
// (b) LeanSparseQuantizer: INT8 & 4-bit packed codec + fast dot product
//     for 1M ix_pooled (1,280 MiB -> ~170–320 MiB)
// =============================================================================
enum class LeanSparseMode : uint8_t {
    Int8Symmetric = 0,
    Int4PackedSymmetric = 1,
};

struct LeanSparseAccounting {
    size_t num_vectors = 0;
    size_t dim = 0;
    size_t group_size = 64;
    LeanSparseMode mode = LeanSparseMode::Int4PackedSymmetric;
    size_t raw_fp32_bytes = 0;
    size_t payload_bytes = 0;
    size_t scale_bytes = 0;

    size_t total_quantized_bytes() const noexcept { return payload_bytes + scale_bytes; }
    double raw_mib() const noexcept {
        return static_cast<double>(raw_fp32_bytes) / (1024.0 * 1024.0);
    }
    double quantized_mib() const noexcept {
        return static_cast<double>(total_quantized_bytes()) / (1024.0 * 1024.0);
    }
    double compression_ratio() const noexcept {
        const size_t qbytes = total_quantized_bytes();
        return qbytes > 0 ? static_cast<double>(raw_fp32_bytes) / static_cast<double>(qbytes) : 0.0;
    }
    double bits_per_element() const noexcept {
        const size_t total_elems = num_vectors * dim;
        return total_elems > 0
                   ? (static_cast<double>(total_quantized_bytes()) * 8.0) /
                         static_cast<double>(total_elems)
                   : 0.0;
    }
};

struct QuantizedInt8Vector {
    size_t dim = 0;
    size_t group_size = 64;
    std::vector<int8_t> data;      // length = dim
    std::vector<uint16_t> scales;  // FP16 scale per group

    size_t byte_size() const noexcept {
        return data.size() * sizeof(int8_t) + scales.size() * sizeof(uint16_t);
    }
};

struct QuantizedInt4Vector {
    size_t dim = 0;
    size_t group_size = 64;
    std::vector<uint8_t> packed;   // length = (dim + 1) / 2, two 4-bit signed values (offset +8) per byte
    std::vector<uint16_t> scales;  // FP16 scale per group

    size_t byte_size() const noexcept {
        return packed.size() * sizeof(uint8_t) + scales.size() * sizeof(uint16_t);
    }
};

class LeanSparseQuantizer {
public:
    static constexpr size_t kDefaultGroupSize = 64;

    static QuantizedInt8Vector quantize_int8(const float* src,
                                             size_t dim,
                                             size_t group_size = kDefaultGroupSize) {
        if (src == nullptr || dim == 0) {
            throw std::invalid_argument("quantize_int8: invalid input");
        }
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        const size_t num_groups = (dim + eff_group - 1u) / eff_group;

        QuantizedInt8Vector out;
        out.dim = dim;
        out.group_size = eff_group;
        out.data.resize(dim);
        out.scales.resize(num_groups);

        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            const size_t end = std::min(start + eff_group, dim);
            float max_abs = 0.0f;
            bool has_inf = false;
            for (size_t i = start; i < end; ++i) {
                if (std::isfinite(src[i])) {
                    max_abs = std::max(max_abs, std::fabs(src[i]));
                } else if (std::isinf(src[i])) {
                    has_inf = true;
                }
            }
            const float raw_scale = has_inf ? 65504.0f
                                            : ((max_abs > 0.0f) ? (max_abs / 127.0f) : 1.0f);
            const uint16_t h_scale = float_to_fp16(raw_scale);
            out.scales[g] = h_scale;
            const float scale = fp16_to_float(h_scale);
            const float raw_inv = (scale > 0.0f && std::isfinite(scale)) ? (1.0f / scale) : 0.0f;
            const float inv_scale = std::isfinite(raw_inv) ? raw_inv : 0.0f;

            for (size_t i = start; i < end; ++i) {
                const float v = src[i];
                int qi = 0;
                if (std::isnan(v)) {
                    qi = 0;
                } else if (std::isinf(v)) {
                    qi = (v > 0.0f) ? 127 : -127;
                } else {
                    const float scaled = v * inv_scale;
                    if (!std::isfinite(scaled)) {
                        qi = (v > 0.0f) ? 127 : ((v < 0.0f) ? -127 : 0);
                    } else {
                        const float clamped = std::max(-127.0f, std::min(127.0f, std::round(scaled)));
                        qi = static_cast<int>(clamped);
                    }
                }
                out.data[i] = static_cast<int8_t>(qi);
            }
        }
        return out;
    }

    static void dequantize_int8_into(const QuantizedInt8Vector& qvec, float* out) {
        if (qvec.dim == 0) {
            return;
        }
        if (out == nullptr) {
            throw std::invalid_argument("dequantize_int8_into: null output pointer");
        }
        if (qvec.data.size() < qvec.dim) {
            throw std::invalid_argument("dequantize_int8: data buffer smaller than dim");
        }
        std::fill_n(out, qvec.dim, 0.0f);
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const size_t num_groups = qvec.scales.size();
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) {
                break;
            }
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            for (size_t i = start; i < end; ++i) {
                const float v = static_cast<float>(qvec.data[i]) * scale;
                out[i] = std::isfinite(v) ? v : 0.0f;
            }
        }
    }

    static std::vector<float> dequantize_int8(const QuantizedInt8Vector& qvec) {
        if (qvec.dim == 0) {
            return {};
        }
        std::vector<float> out(qvec.dim, 0.0f);
        dequantize_int8_into(qvec, out.data());
        return out;
    }

    static float dot_int8(const float* query, const QuantizedInt8Vector& qvec) {
        if (qvec.dim == 0) {
            return 0.0f;
        }
        if (query == nullptr) {
            throw std::invalid_argument("dot_int8: null query pointer");
        }
        if (qvec.data.size() < qvec.dim) {
            throw std::invalid_argument("dot_int8: data buffer smaller than dim");
        }
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const size_t num_groups = qvec.scales.size();
        double total = 0.0;
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) {
                break;
            }
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            if (!std::isfinite(raw_scale) || raw_scale == 0.0f) {
                continue;
            }
            double group_acc = 0.0;
            for (size_t i = start; i < end; ++i) {
                const float q = query[i];
                if (std::isfinite(q)) {
                    group_acc += static_cast<double>(q) * static_cast<double>(qvec.data[i]);
                }
            }
            const double contrib = group_acc * static_cast<double>(raw_scale);
            if (std::isfinite(contrib)) {
                total += contrib;
            }
        }
        return std::isfinite(total) ? static_cast<float>(total) : 0.0f;
    }

    static QuantizedInt4Vector quantize_int4(const float* src,
                                             size_t dim,
                                             size_t group_size = kDefaultGroupSize) {
        if (src == nullptr || dim == 0) {
            throw std::invalid_argument("quantize_int4: invalid input");
        }
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        const size_t num_groups = (dim + eff_group - 1u) / eff_group;

        QuantizedInt4Vector out;
        out.dim = dim;
        out.group_size = eff_group;
        out.packed.assign((dim + 1u) / 2u, 0u);
        out.scales.resize(num_groups);

        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            const size_t end = std::min(start + eff_group, dim);
            float max_abs = 0.0f;
            bool has_inf = false;
            for (size_t i = start; i < end; ++i) {
                if (std::isfinite(src[i])) {
                    max_abs = std::max(max_abs, std::fabs(src[i]));
                } else if (std::isinf(src[i])) {
                    has_inf = true;
                }
            }
            // Symmetric 4-bit range [-7, 7], biased by +8 into [1, 15]
            const float raw_scale = has_inf ? 65504.0f
                                            : ((max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f);
            const uint16_t h_scale = float_to_fp16(raw_scale);
            out.scales[g] = h_scale;
            const float scale = fp16_to_float(h_scale);
            const float raw_inv = (scale > 0.0f && std::isfinite(scale)) ? (1.0f / scale) : 0.0f;
            const float inv_scale = std::isfinite(raw_inv) ? raw_inv : 0.0f;

            for (size_t i = start; i < end; ++i) {
                const float v = src[i];
                int qi = 0;
                if (std::isnan(v)) {
                    qi = 0;
                } else if (std::isinf(v)) {
                    qi = (v > 0.0f) ? 7 : -7;
                } else {
                    const float scaled = v * inv_scale;
                    if (!std::isfinite(scaled)) {
                        qi = (v > 0.0f) ? 7 : ((v < 0.0f) ? -7 : 0);
                    } else {
                        const float clamped = std::max(-7.0f, std::min(7.0f, std::round(scaled)));
                        qi = static_cast<int>(clamped);
                    }
                }
                const uint8_t nibble = static_cast<uint8_t>(qi + 8) & 0x0Fu;
                if ((i & 1u) == 0u) {
                    out.packed[i >> 1] = static_cast<uint8_t>((out.packed[i >> 1] & 0xF0u) | nibble);
                } else {
                    out.packed[i >> 1] =
                        static_cast<uint8_t>((out.packed[i >> 1] & 0x0Fu) | (nibble << 4));
                }
            }
        }
        return out;
    }

    static void dequantize_int4_into(const QuantizedInt4Vector& qvec, float* out) {
        if (qvec.dim == 0) {
            return;
        }
        if (out == nullptr) {
            throw std::invalid_argument("dequantize_int4_into: null output pointer");
        }
        if (qvec.packed.size() < (qvec.dim + 1u) / 2u) {
            throw std::invalid_argument("dequantize_int4: packed buffer smaller than dim");
        }
        std::fill_n(out, qvec.dim, 0.0f);
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const size_t num_groups = qvec.scales.size();
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) {
                break;
            }
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            for (size_t i = start; i < end; ++i) {
                const uint8_t byte_val = qvec.packed[i >> 1];
                const uint8_t nibble = (i & 1u) == 0u ? (byte_val & 0x0Fu) : ((byte_val >> 4) & 0x0Fu);
                const int qi = static_cast<int>(nibble) - 8;
                const float v = static_cast<float>(qi) * scale;
                out[i] = std::isfinite(v) ? v : 0.0f;
            }
        }
    }

    static std::vector<float> dequantize_int4(const QuantizedInt4Vector& qvec) {
        if (qvec.dim == 0) {
            return {};
        }
        std::vector<float> out(qvec.dim, 0.0f);
        dequantize_int4_into(qvec, out.data());
        return out;
    }

    static float dot_int4(const float* query, const QuantizedInt4Vector& qvec) {
        if (qvec.dim == 0) {
            return 0.0f;
        }
        if (query == nullptr) {
            throw std::invalid_argument("dot_int4: null query pointer");
        }
        if (qvec.packed.size() < (qvec.dim + 1u) / 2u) {
            throw std::invalid_argument("dot_int4: packed buffer smaller than dim");
        }
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const size_t num_groups = qvec.scales.size();
        double total = 0.0;
        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) {
                break;
            }
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            if (!std::isfinite(raw_scale) || raw_scale == 0.0f) {
                continue;
            }
            double group_acc = 0.0;
            size_t i = start;
            // Fast paired-nibble path when aligned on even index
            if ((i & 1u) != 0u && i < end) {
                const uint8_t hi = (qvec.packed[i >> 1] >> 4) & 0x0Fu;
                const float q = query[i];
                if (std::isfinite(q)) {
                    group_acc += static_cast<double>(q) * static_cast<double>(static_cast<int>(hi) - 8);
                }
                ++i;
            }
            for (; i + 1u < end; i += 2u) {
                const uint8_t byte_val = qvec.packed[i >> 1];
                const int q0 = static_cast<int>(byte_val & 0x0Fu) - 8;
                const int q1 = static_cast<int>((byte_val >> 4) & 0x0Fu) - 8;
                const float qf0 = query[i];
                const float qf1 = query[i + 1u];
                if (std::isfinite(qf0)) {
                    group_acc += static_cast<double>(qf0) * static_cast<double>(q0);
                }
                if (std::isfinite(qf1)) {
                    group_acc += static_cast<double>(qf1) * static_cast<double>(q1);
                }
            }
            if (i < end) {
                const uint8_t lo = qvec.packed[i >> 1] & 0x0Fu;
                const float q = query[i];
                if (std::isfinite(q)) {
                    group_acc += static_cast<double>(q) * static_cast<double>(static_cast<int>(lo) - 8);
                }
            }
            const double contrib = group_acc * static_cast<double>(raw_scale);
            if (std::isfinite(contrib)) {
                total += contrib;
            }
        }
        return std::isfinite(total) ? static_cast<float>(total) : 0.0f;
    }

    static LeanSparseAccounting compute_accounting(size_t num_vectors,
                                                   size_t dim,
                                                   LeanSparseMode mode,
                                                   size_t group_size = kDefaultGroupSize) noexcept {
        LeanSparseAccounting acc;
        acc.num_vectors = num_vectors;
        acc.dim = dim;
        acc.mode = mode;
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        acc.group_size = eff_group;
        acc.raw_fp32_bytes = num_vectors * dim * sizeof(float);
        const size_t num_groups =
            (dim > 0 && eff_group > 0) ? ((dim + eff_group - 1u) / eff_group) : 0u;
        const size_t per_vec_payload =
            (mode == LeanSparseMode::Int8Symmetric) ? dim : ((dim + 1u) / 2u);
        const size_t per_vec_scales = num_groups * sizeof(uint16_t);
        acc.payload_bytes = num_vectors * per_vec_payload;
        acc.scale_bytes = num_vectors * per_vec_scales;
        return acc;
    }
};

// =============================================================================
// (c) ColdRopeProtectedKvCodec:
//     Step 2 cold-tier-only KV compression:
//     - RoPE 64d protected at 5-bit symmetric (40 bytes packed)
//     - NoPE 192d via 3x64 normalized FWHT + 3-bit symmetric with norm-preserving scale (72 bytes packed)
//     - Total payload = 112 bytes / 256 dims = 3.5 bits/element, zero token eviction
// =============================================================================
enum class KvTier : uint8_t {
    Hot = 0,
    Cold = 1,
};

struct ColdKvCompressedVector {
    static constexpr size_t kRopeDim = 64;
    static constexpr size_t kNopeDim = 192;
    static constexpr size_t kTotalDim = kRopeDim + kNopeDim; // 256
    static constexpr size_t kNopeBlocks = 3;                 // 3 x 64
    static constexpr size_t kNopeBlockDim = 64;
    static constexpr size_t kRopePackedBytes = (kRopeDim * 5u) / 8u; // 40 bytes
    static constexpr size_t kNopePackedBytes = (kNopeDim * 3u) / 8u; // 72 bytes

    std::array<uint8_t, kRopePackedBytes> rope_packed{}; // 64 x 5-bit
    std::array<uint8_t, kNopePackedBytes> nope_packed{}; // 192 x 3-bit
    uint16_t rope_scale_fp16 = 0;
    std::array<uint16_t, kNopeBlocks> nope_norm_scales_fp16{}; // norm-preserving scale per 64d FWHT block

    static constexpr size_t payload_bytes() noexcept {
        return kRopePackedBytes + kNopePackedBytes; // 112 bytes => 3.50 bits/dim
    }
    static constexpr size_t total_bytes() noexcept {
        return payload_bytes() + sizeof(uint16_t) * (1u + kNopeBlocks); // 120 bytes => 3.75 bits/dim w/ scales
    }
    static constexpr double payload_bits_per_dim() noexcept {
        return (static_cast<double>(payload_bytes()) * 8.0) / static_cast<double>(kTotalDim);
    }
};

struct ColdKvCacheStats {
    size_t hot_tokens = 0;
    size_t cold_tokens = 0;
    size_t evicted_tokens = 0; // Always 0 (zero token eviction)
    size_t hot_bytes = 0;
    size_t cold_bytes = 0;
};

class ColdRopeProtectedKvCodec {
public:
    static constexpr size_t kRopeDim = ColdKvCompressedVector::kRopeDim;
    static constexpr size_t kNopeDim = ColdKvCompressedVector::kNopeDim;
    static constexpr size_t kTotalDim = ColdKvCompressedVector::kTotalDim;

    // Normalized in-place Fast Walsh-Hadamard Transform for N = 64 (orthogonal: H^T H = I)
    static void fwht64_inplace(float* x) noexcept {
        if (x == nullptr) {
            return;
        }
#if defined(__AVX512F__)
        // Zen 5 native 512-bit 4-ZMM butterfly (exact len=1,2,4,8,16,32 order -> bit-identical to scalar).
        __m512 v0 = _mm512_loadu_ps(x + 0);
        __m512 v1 = _mm512_loadu_ps(x + 16);
        __m512 v2 = _mm512_loadu_ps(x + 32);
        __m512 v3 = _mm512_loadu_ps(x + 48);
        auto bfly_in_zmm = [](__m512 v, const __m512i perm, const __m512 sgn) noexcept -> __m512 {
            const __m512 sw = _mm512_permutexvar_ps(perm, v);
            return _mm512_add_ps(_mm512_mul_ps(v, sgn), sw);
        };
        // Stage len = 1
        const __m512i p1 = _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
        const __m512  s1 = _mm512_setr_ps(1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f,
                                          1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
        v0 = bfly_in_zmm(v0, p1, s1); v1 = bfly_in_zmm(v1, p1, s1);
        v2 = bfly_in_zmm(v2, p1, s1); v3 = bfly_in_zmm(v3, p1, s1);
        // Stage len = 2
        const __m512i p2 = _mm512_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        const __m512  s2 = _mm512_setr_ps(1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f,
                                          1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
        v0 = bfly_in_zmm(v0, p2, s2); v1 = bfly_in_zmm(v1, p2, s2);
        v2 = bfly_in_zmm(v2, p2, s2); v3 = bfly_in_zmm(v3, p2, s2);
        // Stage len = 4
        const __m512i p4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
        const __m512  s4 = _mm512_setr_ps(1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f,
                                          1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f);
        v0 = bfly_in_zmm(v0, p4, s4); v1 = bfly_in_zmm(v1, p4, s4);
        v2 = bfly_in_zmm(v2, p4, s4); v3 = bfly_in_zmm(v3, p4, s4);
        // Stage len = 8
        const __m512i p8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
        const __m512  s8 = _mm512_setr_ps(1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
                                          -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f);
        v0 = bfly_in_zmm(v0, p8, s8); v1 = bfly_in_zmm(v1, p8, s8);
        v2 = bfly_in_zmm(v2, p8, s8); v3 = bfly_in_zmm(v3, p8, s8);
        // Stage len = 16
        __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
        __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
        // Stage len = 32 + normalize by 1 / sqrt(64) = 0.125f
        const __m512 sc = _mm512_set1_ps(0.125f);
        _mm512_storeu_ps(x + 0,  _mm512_mul_ps(_mm512_add_ps(t0, t2), sc));
        _mm512_storeu_ps(x + 16, _mm512_mul_ps(_mm512_add_ps(t1, t3), sc));
        _mm512_storeu_ps(x + 32, _mm512_mul_ps(_mm512_sub_ps(t0, t2), sc));
        _mm512_storeu_ps(x + 48, _mm512_mul_ps(_mm512_sub_ps(t1, t3), sc));
#else
        for (size_t len = 1; len < 64u; len <<= 1u) {
            for (size_t i = 0; i < 64u; i += (len << 1u)) {
                for (size_t j = 0; j < len; ++j) {
                    const float u = x[i + j];
                    const float v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        constexpr float kInvSqrt64 = 0.125f; // 1 / sqrt(64)
        for (size_t i = 0; i < 64u; ++i) {
            x[i] *= kInvSqrt64;
        }
#endif
    }

    static ColdKvCompressedVector encode_cold(const float* kv_256d) {
        if (kv_256d == nullptr) {
            throw std::invalid_argument("encode_cold: null input pointer");
        }

        ColdKvCompressedVector out;

        // 1. Protect RoPE 64d at 5-bit symmetric [-15, 15] -> biased [1, 31]
        float rope_max = 0.0f;
        bool rope_has_inf = false;
        for (size_t i = 0; i < kRopeDim; ++i) {
            if (std::isfinite(kv_256d[i])) {
                rope_max = std::max(rope_max, std::fabs(kv_256d[i]));
            } else if (std::isinf(kv_256d[i])) {
                rope_has_inf = true;
            }
        }
        const float rope_raw_scale = rope_has_inf ? 65504.0f
                                                  : ((rope_max > 0.0f) ? (rope_max / 15.0f) : 1.0f);
        out.rope_scale_fp16 = float_to_fp16(rope_raw_scale);
        const float rope_scale = fp16_to_float(out.rope_scale_fp16);
        const float raw_rope_inv = (rope_scale > 0.0f && std::isfinite(rope_scale)) ? (1.0f / rope_scale) : 0.0f;
        const float rope_inv_scale = std::isfinite(raw_rope_inv) ? raw_rope_inv : 0.0f;

        std::array<uint8_t, kRopeDim> rope_codes{};
        for (size_t i = 0; i < kRopeDim; ++i) {
            const float v = kv_256d[i];
            int qi = 0;
            if (std::isnan(v)) {
                qi = 0;
            } else if (std::isinf(v)) {
                qi = (v > 0.0f) ? 15 : -15;
            } else {
                const float scaled = v * rope_inv_scale;
                if (!std::isfinite(scaled)) {
                    qi = (v > 0.0f) ? 15 : ((v < 0.0f) ? -15 : 0);
                } else {
                    const float clamped = std::max(-15.0f, std::min(15.0f, std::round(scaled)));
                    qi = static_cast<int>(clamped);
                }
            }
            rope_codes[i] = static_cast<uint8_t>(qi + 16); // [1, 31] fits in 5 bits
        }
        pack_5bit_64(rope_codes.data(), out.rope_packed.data());

        // 2. Compress NoPE 192d via 3 x 64d FWHT + 3-bit symmetric [-3, 3] with norm-preserving scale
        std::array<uint8_t, kNopeDim> nope_codes{};
        for (size_t b = 0; b < ColdKvCompressedVector::kNopeBlocks; ++b) {
            std::array<float, 64> block{};
            const float* src_block = kv_256d + kRopeDim + b * 64u;
            double pre_max = 0.0;
            constexpr float kClampInf = 65504.0f;
            for (size_t i = 0; i < 64u; ++i) {
                float v = src_block[i];
                if (std::isnan(v)) {
                    v = 0.0f;
                } else if (std::isinf(v)) {
                    v = (v > 0.0f) ? kClampInf : -kClampInf;
                }
                block[i] = v;
                pre_max = std::max(pre_max, static_cast<double>(std::fabs(v)));
            }

            if (pre_max <= 1e-12 || !std::isfinite(pre_max)) {
                out.nope_norm_scales_fp16[b] = float_to_fp16(0.0f);
                for (size_t i = 0; i < 64u; ++i) {
                    nope_codes[b * 64u + i] = 0u;
                }
                continue;
            }

            // Pre-scale to [-1, 1] before FWHT so extreme finite outliers (e.g. FLT_MAX)
            // never overflow float additions inside fwht64_inplace.
            const double inv_pre_d = (pre_max > 0.0 && std::isfinite(pre_max)) ? (1.0 / pre_max) : 0.0;
            const float inv_pre = std::isfinite(inv_pre_d) ? static_cast<float>(inv_pre_d) : 0.0f;
            if (inv_pre == 0.0f || !std::isfinite(inv_pre)) {
                out.nope_norm_scales_fp16[b] = float_to_fp16(0.0f);
                for (size_t i = 0; i < 64u; ++i) {
                    nope_codes[b * 64u + i] = 0u;
                }
                continue;
            }
            for (size_t i = 0; i < 64u; ++i) {
                block[i] *= inv_pre;
            }

            fwht64_inplace(block.data());

            double energy = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < 64u; ++i) {
                energy += static_cast<double>(block[i]) * static_cast<double>(block[i]);
                max_abs = std::max(max_abs, std::fabs(block[i]));
            }
            const double norm_y_scaled = std::sqrt(energy);
            if (norm_y_scaled <= 1e-12 || !std::isfinite(norm_y_scaled)) {
                out.nope_norm_scales_fp16[b] = float_to_fp16(0.0f);
                for (size_t i = 0; i < 64u; ++i) {
                    nope_codes[b * 64u + i] = 0u;
                }
                continue;
            }

            const float rms = static_cast<float>(norm_y_scaled / 8.0); // sqrt(energy / 64)
            // Full 8-level symmetric 3-bit mid-riser levels: {-3.5, -2.5, -1.5, -0.5, +0.5, +1.5, +2.5, +3.5}
            const std::array<float, 5> step_candidates = {
                0.48f * rms,
                0.56f * rms,
                0.64f * rms,
                0.74f * rms,
                (max_abs > 0.0f) ? (max_abs / 3.5f) : rms,
            };

            double best_cos = -2.0;
            double best_norm_q = 1.0;
            bool found_candidate = false;
            std::array<uint8_t, 64> best_codes{};

            for (float step : step_candidates) {
                if (!std::isfinite(step) || step <= 1e-12f) {
                    continue;
                }
                const float inv_step = 1.0f / step;
                if (!std::isfinite(inv_step)) {
                    continue;
                }
                std::array<uint8_t, 64> cand_codes{};
                double dot_yq = 0.0;
                double norm_q2 = 0.0;
                for (size_t i = 0; i < 64u; ++i) {
                    const float raw_qpos = block[i] * inv_step + 4.0f;
                    const float qpos = std::isfinite(raw_qpos) ? std::floor(raw_qpos)
                                                               : ((block[i] >= 0.0f) ? 7.0f : 0.0f);
                    const float clamped = std::max(0.0f, std::min(7.0f, qpos));
                    const int idx = static_cast<int>(clamped);
                    const double qval = static_cast<double>(idx) - 3.5;
                    cand_codes[i] = static_cast<uint8_t>(idx);
                    dot_yq += static_cast<double>(block[i]) * qval;
                    norm_q2 += qval * qval;
                }
                if (norm_q2 > 0.0 && std::isfinite(norm_q2)) {
                    const double norm_q = std::sqrt(norm_q2);
                    const double denom = norm_y_scaled * norm_q;
                    const double cos_sim = (denom > 0.0 && std::isfinite(denom)) ? (dot_yq / denom) : -2.0;
                    if (std::isfinite(cos_sim) && (!found_candidate || cos_sim > best_cos)) {
                        found_candidate = true;
                        best_cos = cos_sim;
                        best_norm_q = norm_q;
                        best_codes = cand_codes;
                    }
                }
            }

            if (!found_candidate) {
                out.nope_norm_scales_fp16[b] = float_to_fp16(0.0f);
                for (size_t i = 0; i < 64u; ++i) {
                    nope_codes[b * 64u + i] = 0u;
                }
                continue;
            }

            // Norm-preserving dequantization scale: ||scale * q||_2 == ||y||_2
            const double norm_y = norm_y_scaled * pre_max;
            const double scale_d = (best_norm_q > 0.0 && std::isfinite(best_norm_q))
                                       ? (norm_y / best_norm_q)
                                       : 0.0;
            const float norm_preserving_scale =
                (std::isfinite(scale_d) && scale_d <= 65504.0)
                    ? static_cast<float>(scale_d)
                    : 65504.0f;
            out.nope_norm_scales_fp16[b] = float_to_fp16(norm_preserving_scale);

            for (size_t i = 0; i < 64u; ++i) {
                nope_codes[b * 64u + i] = best_codes[i]; // [0, 7] fits in 3 bits
            }
        }
        pack_3bit_192(nope_codes.data(), out.nope_packed.data());

        return out;
    }

    static std::array<float, kTotalDim> decode_cold(const ColdKvCompressedVector& enc) noexcept {
        std::array<float, kTotalDim> out{};

        // 1. Decode RoPE 64d
        std::array<uint8_t, kRopeDim> rope_codes{};
        unpack_5bit_64(enc.rope_packed.data(), rope_codes.data());
        const float raw_rope_scale = fp16_to_float(enc.rope_scale_fp16);
        const float rope_scale = std::isfinite(raw_rope_scale) ? raw_rope_scale : 0.0f;
        for (size_t i = 0; i < kRopeDim; ++i) {
            const float v = static_cast<float>(static_cast<int>(rope_codes[i]) - 16) * rope_scale;
            out[i] = std::isfinite(v) ? v : 0.0f;
        }

        // 2. Decode NoPE 192d + inverse FWHT (self-inverse orthogonal transform)
        std::array<uint8_t, kNopeDim> nope_codes{};
        unpack_3bit_192(enc.nope_packed.data(), nope_codes.data());
        for (size_t b = 0; b < ColdKvCompressedVector::kNopeBlocks; ++b) {
            std::array<float, 64> block{};
            const float raw_scale = fp16_to_float(enc.nope_norm_scales_fp16[b]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            for (size_t i = 0; i < 64u; ++i) {
                block[i] = (static_cast<float>(nope_codes[b * 64u + i]) - 3.5f) * scale;
            }
            fwht64_inplace(block.data());
            for (size_t i = 0; i < 64u; ++i) {
                out[kRopeDim + b * 64u + i] = std::isfinite(block[i]) ? block[i] : 0.0f;
            }
        }

        return out;
    }

    // Cold-tier-only KV store demonstrating zero token eviction
    struct TieredKvEntry {
        KvTier tier = KvTier::Hot;
        std::array<float, kTotalDim> hot_vec{};
        ColdKvCompressedVector cold_vec{};
    };

    static TieredKvEntry store_token(const float* kv_256d, KvTier tier) {
        if (kv_256d == nullptr) {
            throw std::invalid_argument("store_token: null input pointer");
        }
        TieredKvEntry entry;
        entry.tier = tier;
        if (tier == KvTier::Hot) {
            std::copy(kv_256d, kv_256d + kTotalDim, entry.hot_vec.begin());
        } else {
            entry.cold_vec = encode_cold(kv_256d);
        }
        return entry;
    }

    static std::array<float, kTotalDim> load_token(const TieredKvEntry& entry) noexcept {
        if (entry.tier == KvTier::Hot) {
            return entry.hot_vec;
        }
        return decode_cold(entry.cold_vec);
    }

    static ColdKvCacheStats summarize_cache(const std::vector<TieredKvEntry>& entries) noexcept {
        ColdKvCacheStats stats;
        stats.evicted_tokens = 0;
        for (const auto& e : entries) {
            if (e.tier == KvTier::Hot) {
                ++stats.hot_tokens;
                stats.hot_bytes += kTotalDim * sizeof(float);
            } else {
                ++stats.cold_tokens;
                stats.cold_bytes += ColdKvCompressedVector::total_bytes();
            }
        }
        return stats;
    }

private:
    // Pack 64 5-bit values (8 values -> 5 bytes, 8 groups = 40 bytes)
    static void pack_5bit_64(const uint8_t* codes64, uint8_t* dst40) noexcept {
        for (size_t g = 0; g < 8u; ++g) {
            const uint8_t* c = codes64 + g * 8u;
            uint64_t acc = 0;
            for (size_t k = 0; k < 8u; ++k) {
                acc |= (static_cast<uint64_t>(c[k] & 0x1Fu) << (5u * k));
            }
            for (size_t b = 0; b < 5u; ++b) {
                dst40[g * 5u + b] = static_cast<uint8_t>((acc >> (8u * b)) & 0xFFu);
            }
        }
    }

    static void unpack_5bit_64(const uint8_t* src40, uint8_t* codes64) noexcept {
        for (size_t g = 0; g < 8u; ++g) {
            uint64_t acc = 0;
            for (size_t b = 0; b < 5u; ++b) {
                acc |= (static_cast<uint64_t>(src40[g * 5u + b]) << (8u * b));
            }
            uint8_t* c = codes64 + g * 8u;
            for (size_t k = 0; k < 8u; ++k) {
                c[k] = static_cast<uint8_t>((acc >> (5u * k)) & 0x1Fu);
            }
        }
    }

    // Pack 192 3-bit values (8 values -> 3 bytes, 24 groups = 72 bytes)
    static void pack_3bit_192(const uint8_t* codes192, uint8_t* dst72) noexcept {
        for (size_t g = 0; g < 24u; ++g) {
            const uint8_t* c = codes192 + g * 8u;
            uint32_t acc = 0;
            for (size_t k = 0; k < 8u; ++k) {
                acc |= (static_cast<uint32_t>(c[k] & 0x07u) << (3u * k));
            }
            dst72[g * 3u + 0u] = static_cast<uint8_t>(acc & 0xFFu);
            dst72[g * 3u + 1u] = static_cast<uint8_t>((acc >> 8u) & 0xFFu);
            dst72[g * 3u + 2u] = static_cast<uint8_t>((acc >> 16u) & 0xFFu);
        }
    }

    static void unpack_3bit_192(const uint8_t* src72, uint8_t* codes192) noexcept {
        for (size_t g = 0; g < 24u; ++g) {
            const uint32_t acc = static_cast<uint32_t>(src72[g * 3u + 0u]) |
                                 (static_cast<uint32_t>(src72[g * 3u + 1u]) << 8u) |
                                 (static_cast<uint32_t>(src72[g * 3u + 2u]) << 16u);
            uint8_t* c = codes192 + g * 8u;
            for (size_t k = 0; k < 8u; ++k) {
                c[k] = static_cast<uint8_t>((acc >> (3u * k)) & 0x07u);
            }
        }
    }
};

} // namespace mix
} // namespace strata
