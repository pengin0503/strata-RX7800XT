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

inline uint16_t float_to_fp16(float value) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | (mant == 0 ? 0x7C00u : (0x7E00u | (mant >> 13))));
    }
    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t sub_mant = (mant | 0x800000u) >> static_cast<uint32_t>(1 - new_exp);
        return static_cast<uint16_t>(sign | ((sub_mant + 0x1000u) >> 13));
    }
    uint32_t rounded_mant = mant + 0x1000u;
    if (rounded_mant & 0x800000u) {
        rounded_mant = 0;
        if (++new_exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded_mant >> 13));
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
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

namespace longctx_detail {

inline float compute_sym_group_scale(const float* src, size_t len, float qmax, uint16_t& out_h_scale) noexcept {
    float max_abs = 0.0f;
    bool has_inf = false;
    for (size_t i = 0; i < len; ++i) {
        if (std::isfinite(src[i])) max_abs = std::max(max_abs, std::fabs(src[i]));
        else if (std::isinf(src[i])) has_inf = true;
    }
    const float raw_scale = has_inf ? 65504.0f : ((max_abs > 0.0f) ? (max_abs / qmax) : 1.0f);
    out_h_scale = float_to_fp16(raw_scale);
    const float scale = fp16_to_float(out_h_scale);
    const float raw_inv = (scale > 0.0f && std::isfinite(scale)) ? (1.0f / scale) : 0.0f;
    return std::isfinite(raw_inv) ? raw_inv : 0.0f;
}

inline int quantize_sym_elem(float v, float inv_scale, int qmax) noexcept {
    if (std::isnan(v)) return 0;
    if (std::isinf(v)) return (v > 0.0f) ? qmax : -qmax;
    const float scaled = v * inv_scale;
    if (!std::isfinite(scaled)) return (v > 0.0f) ? qmax : ((v < 0.0f) ? -qmax : 0);
    const float qf = static_cast<float>(qmax);
    return static_cast<int>(std::max(-qf, std::min(qf, std::round(scaled))));
}

template <unsigned Bits, size_t Groups>
inline void pack_bits_8(const uint8_t* codes, uint8_t* dst) noexcept {
    static_assert(Bits >= 1u && Bits <= 7u);
    constexpr uint64_t kMask = (uint64_t{1} << Bits) - 1u;
    for (size_t g = 0; g < Groups; ++g) {
        const uint8_t* c = codes + g * 8u;
        uint64_t acc = 0;
        for (size_t k = 0; k < 8u; ++k) acc |= (static_cast<uint64_t>(c[k]) & kMask) << (Bits * k);
        for (size_t b = 0; b < Bits; ++b) dst[g * Bits + b] = static_cast<uint8_t>((acc >> (8u * b)) & 0xFFu);
    }
}

template <unsigned Bits, size_t Groups>
inline void unpack_bits_8(const uint8_t* src, uint8_t* codes) noexcept {
    static_assert(Bits >= 1u && Bits <= 7u);
    constexpr uint64_t kMask = (uint64_t{1} << Bits) - 1u;
    for (size_t g = 0; g < Groups; ++g) {
        uint64_t acc = 0;
        for (size_t b = 0; b < Bits; ++b) acc |= static_cast<uint64_t>(src[g * Bits + b]) << (8u * b);
        uint8_t* c = codes + g * 8u;
        for (size_t k = 0; k < 8u; ++k) c[k] = static_cast<uint8_t>((acc >> (Bits * k)) & kMask);
    }
}

}  // namespace longctx_detail

// =============================================================================
// (a) Track 4 YaRN RoPE (--yarn-orig-ctx 262144)
// =============================================================================
struct YarnRopeConfig {
    uint32_t dim = 64;
    double rope_theta = 1000000.0;
    uint32_t orig_ctx = 262144;
    uint32_t target_ctx = 524288;
    double beta_fast = 32.0;
    double beta_slow = 1.0;
    double mscale_coeff = 0.1;
};

struct YarnRopeSchedule {
    double scale = 1.0;
    double mscale = 1.0;
    double low_dim = 0.0;
    double high_dim = 0.0;
    std::vector<float> inv_freqs;
    std::vector<float> ramp_weights;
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
    const double ratio = static_cast<double>(max_position_embeddings) / (num_rotations * kTwoPi);
    const double denom = 2.0 * std::log(base);
    if (!std::isfinite(ratio) || ratio <= 0.0 || !std::isfinite(denom) || denom <= 0.0) return 0.0;
    const double val = (static_cast<double>(dim) * std::log(ratio)) / denom;
    return std::isfinite(val) ? val : 0.0;
}

inline void compute_yarn_inv_freqs_into(const YarnRopeConfig& cfg, YarnRopeSchedule& sched) {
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
    const double max_idx = static_cast<double>(half_dim > 0 ? half_dim - 1u : 0u);
    const double log_step = -2.0 * std::log(cfg.rope_theta) / static_cast<double>(cfg.dim);
    const bool extended = (cfg.target_ctx > cfg.orig_ctx);

    sched.scale = 1.0;
    sched.mscale = 1.0;
    sched.low_dim = 0.0;
    sched.high_dim = 0.0;
    sched.inv_freqs.resize(half_dim);
    sched.ramp_weights.resize(half_dim);

    double span = 1.0;
    if (extended) {
        sched.scale = static_cast<double>(cfg.target_ctx) / static_cast<double>(cfg.orig_ctx);
        const double raw_mscale = cfg.mscale_coeff * std::log(sched.scale) + 1.0;
        sched.mscale = std::isfinite(raw_mscale) ? raw_mscale : 1.0;
        const double raw_low = std::floor(yarn_find_correction_dim(cfg.beta_fast, cfg.dim, cfg.rope_theta, cfg.orig_ctx));
        const double raw_high = std::ceil(yarn_find_correction_dim(cfg.beta_slow, cfg.dim, cfg.rope_theta, cfg.orig_ctx));
        sched.low_dim = std::max(0.0, std::min(raw_low, max_idx));
        sched.high_dim = std::max(sched.low_dim, std::min(raw_high, max_idx));
        span = std::max(sched.high_dim - sched.low_dim, 1e-6);
    } else {
        sched.high_dim = max_idx;
        std::fill(sched.ramp_weights.begin(), sched.ramp_weights.end(), 0.0f);
    }

    float* inv_freqs = sched.inv_freqs.data();
    float* ramp_weights = sched.ramp_weights.data();
    const double inv_scale = (sched.scale > 0.0 && std::isfinite(sched.scale)) ? (1.0 / sched.scale) : 0.0;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const double raw_extrap = std::exp(static_cast<double>(i) * log_step);
        const double inv_freq_extrap = (raw_extrap > 0.0 && std::isfinite(raw_extrap)) ? raw_extrap : 0.0;
        if (!extended) {
            inv_freqs[i] = static_cast<float>(inv_freq_extrap);
            continue;
        }
        const double linear = std::clamp((static_cast<double>(i) - sched.low_dim) / span, 0.0, 1.0);
        const double smooth_ramp = linear * linear * (3.0 - 2.0 * linear);
        const double inv_freq = inv_freq_extrap * ((1.0 - smooth_ramp) + inv_scale * smooth_ramp);
        inv_freqs[i] = std::isfinite(inv_freq) ? static_cast<float>(inv_freq) : 0.0f;
        ramp_weights[i] = std::isfinite(smooth_ramp) ? static_cast<float>(smooth_ramp) : 0.0f;
    }
}

inline YarnRopeSchedule compute_yarn_inv_freqs(const YarnRopeConfig& cfg) {
    YarnRopeSchedule sched;
    compute_yarn_inv_freqs_into(cfg, sched);
    return sched;
}

inline void precompute_yarn_cos_sin(uint32_t position,
                                    const YarnRopeSchedule& sched,
                                    float* cos_out,
                                    float* sin_out,
                                    bool apply_mscale = true) {
    if (cos_out == nullptr || sin_out == nullptr) {
        throw std::invalid_argument("precompute_yarn_cos_sin: null output pointer");
    }
    const size_t half_dim = sched.inv_freqs.size();
    const float* inv_freqs = sched.inv_freqs.data();
    const double pos_d = static_cast<double>(position);
    const float ms = (apply_mscale && std::isfinite(sched.mscale)) ? static_cast<float>(sched.mscale) : 1.0f;
    for (size_t i = 0; i < half_dim; ++i) {
        const float raw_inv = inv_freqs[i];
        const double angle = std::isfinite(raw_inv) ? (pos_d * static_cast<double>(raw_inv)) : 0.0;
        const double safe_angle = std::isfinite(angle) ? angle : 0.0;
        cos_out[i] = static_cast<float>(std::cos(safe_angle)) * ms;
        sin_out[i] = static_cast<float>(std::sin(safe_angle)) * ms;
    }
}

inline void apply_yarn_rope_precomputed_inplace(float* vec,
                                                uint32_t dim,
                                                const float* cos_tab,
                                                const float* sin_tab) {
    if (dim == 0 || (dim % 2u) != 0u) {
        throw std::invalid_argument("apply_yarn_rope_precomputed_inplace: invalid dim");
    }
    if (vec == nullptr || cos_tab == nullptr || sin_tab == nullptr) {
        throw std::invalid_argument("apply_yarn_rope_precomputed_inplace: null pointer");
    }
    const uint32_t half_dim = dim / 2u;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const float c = cos_tab[i];
        const float s = sin_tab[i];
        const float x0 = std::isfinite(vec[2u * i]) ? vec[2u * i] : 0.0f;
        const float x1 = std::isfinite(vec[2u * i + 1u]) ? vec[2u * i + 1u] : 0.0f;
        const float r0 = x0 * c - x1 * s;
        const float r1 = x0 * s + x1 * c;
        vec[2u * i] = std::isfinite(r0) ? r0 : 0.0f;
        vec[2u * i + 1u] = std::isfinite(r1) ? r1 : 0.0f;
    }
}

inline void apply_yarn_rope_inplace(float* vec,
                                    uint32_t dim,
                                    uint32_t position,
                                    const YarnRopeSchedule& sched,
                                    bool apply_mscale = true) {
    if (dim == 0 || (dim % 2u) != 0u || dim != sched.inv_freqs.size() * 2u) {
        throw std::invalid_argument("apply_yarn_rope_inplace: invalid dim or mismatch with schedule");
    }
    if (vec == nullptr) throw std::invalid_argument("apply_yarn_rope_inplace: null vector pointer");

    const uint32_t half_dim = dim / 2u;
    const float* inv_freqs = sched.inv_freqs.data();
    const double pos_d = static_cast<double>(position);
    const float ms = (apply_mscale && std::isfinite(sched.mscale)) ? static_cast<float>(sched.mscale) : 1.0f;
    for (uint32_t i = 0; i < half_dim; ++i) {
        const float raw_inv = inv_freqs[i];
        const double angle = std::isfinite(raw_inv) ? (pos_d * static_cast<double>(raw_inv)) : 0.0;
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
    double raw_mib() const noexcept { return static_cast<double>(raw_fp32_bytes) / (1024.0 * 1024.0); }
    double quantized_mib() const noexcept { return static_cast<double>(total_quantized_bytes()) / (1024.0 * 1024.0); }
    double compression_ratio() const noexcept {
        const size_t qbytes = total_quantized_bytes();
        return qbytes > 0 ? static_cast<double>(raw_fp32_bytes) / static_cast<double>(qbytes) : 0.0;
    }
    double bits_per_element() const noexcept {
        const size_t total_elems = num_vectors * dim;
        return total_elems > 0
                   ? (static_cast<double>(total_quantized_bytes()) * 8.0) / static_cast<double>(total_elems)
                   : 0.0;
    }
};

struct QuantizedInt8Vector {
    size_t dim = 0;
    size_t group_size = 64;
    std::vector<int8_t> data;
    std::vector<uint16_t> scales;
    size_t byte_size() const noexcept { return data.size() * sizeof(int8_t) + scales.size() * sizeof(uint16_t); }
};

struct QuantizedInt4Vector {
    size_t dim = 0;
    size_t group_size = 64;
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scales;
    size_t byte_size() const noexcept { return packed.size() * sizeof(uint8_t) + scales.size() * sizeof(uint16_t); }
};

class LeanSparseQuantizer {
public:
    static constexpr size_t kDefaultGroupSize = 64;

    static void quantize_int8_into(const float* src, size_t dim, QuantizedInt8Vector& out,
                                   size_t group_size = kDefaultGroupSize) {
        if (src == nullptr || dim == 0) throw std::invalid_argument("quantize_int8: invalid input");
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        const size_t num_groups = (dim + eff_group - 1u) / eff_group;

        out.dim = dim;
        out.group_size = eff_group;
        out.data.resize(dim);
        out.scales.resize(num_groups);
        int8_t* dst = out.data.data();
        uint16_t* scales = out.scales.data();

        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            const size_t end = std::min(start + eff_group, dim);
            const float inv_scale = longctx_detail::compute_sym_group_scale(src + start, end - start, 127.0f, scales[g]);
            for (size_t i = start; i < end; ++i) {
                dst[i] = static_cast<int8_t>(longctx_detail::quantize_sym_elem(src[i], inv_scale, 127));
            }
        }
    }

    static QuantizedInt8Vector quantize_int8(const float* src, size_t dim, size_t group_size = kDefaultGroupSize) {
        QuantizedInt8Vector out;
        quantize_int8_into(src, dim, out, group_size);
        return out;
    }

    static void dequantize_int8_into(const QuantizedInt8Vector& qvec, float* out) {
        if (qvec.dim == 0) return;
        if (out == nullptr) throw std::invalid_argument("dequantize_int8_into: null output pointer");
        if (qvec.data.size() < qvec.dim) throw std::invalid_argument("dequantize_int8: data buffer smaller than dim");
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const int8_t* data = qvec.data.data();
        size_t covered = 0;
        for (size_t g = 0; g < qvec.scales.size(); ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) break;
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            for (size_t i = start; i < end; ++i) {
                const float v = static_cast<float>(data[i]) * scale;
                out[i] = std::isfinite(v) ? v : 0.0f;
            }
            covered = end;
        }
        if (covered < qvec.dim) {
            std::fill_n(out + covered, qvec.dim - covered, 0.0f);
        }
    }

    static std::vector<float> dequantize_int8(const QuantizedInt8Vector& qvec) {
        if (qvec.dim == 0) return {};
        std::vector<float> out(qvec.dim);
        dequantize_int8_into(qvec, out.data());
        return out;
    }

    static float dot_int8(const float* query, const QuantizedInt8Vector& qvec) {
        if (qvec.dim == 0) return 0.0f;
        if (query == nullptr) throw std::invalid_argument("dot_int8: null query pointer");
        if (qvec.data.size() < qvec.dim) throw std::invalid_argument("dot_int8: data buffer smaller than dim");
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const int8_t* data = qvec.data.data();
        double total = 0.0;
        for (size_t g = 0; g < qvec.scales.size(); ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) break;
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            if (!std::isfinite(raw_scale) || raw_scale == 0.0f) continue;
            double group_acc = 0.0;
            for (size_t i = start; i < end; ++i) {
                if (std::isfinite(query[i])) group_acc += static_cast<double>(query[i]) * static_cast<double>(data[i]);
            }
            const double contrib = group_acc * static_cast<double>(raw_scale);
            if (std::isfinite(contrib)) total += contrib;
        }
        return std::isfinite(total) ? static_cast<float>(total) : 0.0f;
    }

    static void quantize_int4_into(const float* src, size_t dim, QuantizedInt4Vector& out,
                                   size_t group_size = kDefaultGroupSize) {
        if (src == nullptr || dim == 0) throw std::invalid_argument("quantize_int4: invalid input");
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        const size_t num_groups = (dim + eff_group - 1u) / eff_group;

        out.dim = dim;
        out.group_size = eff_group;
        out.packed.resize((dim + 1u) / 2u);
        out.scales.resize(num_groups);
        uint8_t* packed = out.packed.data();
        uint16_t* scales = out.scales.data();

        for (size_t g = 0; g < num_groups; ++g) {
            const size_t start = g * eff_group;
            const size_t end = std::min(start + eff_group, dim);
            const float inv_scale = longctx_detail::compute_sym_group_scale(src + start, end - start, 7.0f, scales[g]);
            size_t i = start;
            if ((i & 1u) != 0u && i < end) {
                const uint8_t hi = static_cast<uint8_t>(longctx_detail::quantize_sym_elem(src[i], inv_scale, 7) + 8) & 0x0Fu;
                packed[i >> 1] = static_cast<uint8_t>((packed[i >> 1] & 0x0Fu) | (hi << 4));
                ++i;
            }
            for (; i + 1u < end; i += 2u) {
                const uint8_t lo = static_cast<uint8_t>(longctx_detail::quantize_sym_elem(src[i], inv_scale, 7) + 8) & 0x0Fu;
                const uint8_t hi = static_cast<uint8_t>(longctx_detail::quantize_sym_elem(src[i + 1u], inv_scale, 7) + 8) & 0x0Fu;
                packed[i >> 1] = static_cast<uint8_t>(lo | (hi << 4));
            }
            if (i < end) {
                const uint8_t lo = static_cast<uint8_t>(longctx_detail::quantize_sym_elem(src[i], inv_scale, 7) + 8) & 0x0Fu;
                packed[i >> 1] = lo;
            }
        }
    }

    static QuantizedInt4Vector quantize_int4(const float* src, size_t dim, size_t group_size = kDefaultGroupSize) {
        QuantizedInt4Vector out;
        quantize_int4_into(src, dim, out, group_size);
        return out;
    }

    static void dequantize_int4_into(const QuantizedInt4Vector& qvec, float* out) {
        if (qvec.dim == 0) return;
        if (out == nullptr) throw std::invalid_argument("dequantize_int4_into: null output pointer");
        if (qvec.packed.size() < (qvec.dim + 1u) / 2u) {
            throw std::invalid_argument("dequantize_int4: packed buffer smaller than dim");
        }
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        const uint8_t* packed = qvec.packed.data();
        size_t covered = 0;
        for (size_t g = 0; g < qvec.scales.size(); ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) break;
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            size_t i = start;
            if ((i & 1u) != 0u && i < end) {
                const uint8_t hi = (packed[i >> 1] >> 4) & 0x0Fu;
                const float v = static_cast<float>(static_cast<int>(hi) - 8) * scale;
                out[i] = std::isfinite(v) ? v : 0.0f;
                ++i;
            }
            for (; i + 1u < end; i += 2u) {
                const uint8_t b = packed[i >> 1];
                const float v0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8) * scale;
                const float v1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8) * scale;
                out[i] = std::isfinite(v0) ? v0 : 0.0f;
                out[i + 1u] = std::isfinite(v1) ? v1 : 0.0f;
            }
            if (i < end) {
                const uint8_t lo = packed[i >> 1] & 0x0Fu;
                const float v = static_cast<float>(static_cast<int>(lo) - 8) * scale;
                out[i] = std::isfinite(v) ? v : 0.0f;
            }
            covered = end;
        }
        if (covered < qvec.dim) {
            std::fill_n(out + covered, qvec.dim - covered, 0.0f);
        }
    }

    static std::vector<float> dequantize_int4(const QuantizedInt4Vector& qvec) {
        if (qvec.dim == 0) return {};
        std::vector<float> out(qvec.dim);
        dequantize_int4_into(qvec, out.data());
        return out;
    }

    static float dot_int4(const float* query, const QuantizedInt4Vector& qvec) {
        if (qvec.dim == 0) return 0.0f;
        if (query == nullptr) throw std::invalid_argument("dot_int4: null query pointer");
        if (qvec.packed.size() < (qvec.dim + 1u) / 2u) {
            throw std::invalid_argument("dot_int4: packed buffer smaller than dim");
        }
        const size_t eff_group = qvec.group_size > 0 ? qvec.group_size : qvec.dim;
        double total = 0.0;
        for (size_t g = 0; g < qvec.scales.size(); ++g) {
            const size_t start = g * eff_group;
            if (start >= qvec.dim) break;
            const size_t end = std::min(start + eff_group, qvec.dim);
            const float raw_scale = fp16_to_float(qvec.scales[g]);
            if (!std::isfinite(raw_scale) || raw_scale == 0.0f) continue;
            double group_acc = 0.0;
            size_t i = start;
            if ((i & 1u) != 0u && i < end) {
                const uint8_t hi = (qvec.packed[i >> 1] >> 4) & 0x0Fu;
                if (std::isfinite(query[i])) group_acc += static_cast<double>(query[i]) * static_cast<double>(static_cast<int>(hi) - 8);
                ++i;
            }
            for (; i + 1u < end; i += 2u) {
                const uint8_t b = qvec.packed[i >> 1];
                if (std::isfinite(query[i])) group_acc += static_cast<double>(query[i]) * static_cast<double>(static_cast<int>(b & 0x0Fu) - 8);
                if (std::isfinite(query[i + 1u])) group_acc += static_cast<double>(query[i + 1u]) * static_cast<double>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
            }
            if (i < end) {
                const uint8_t lo = qvec.packed[i >> 1] & 0x0Fu;
                if (std::isfinite(query[i])) group_acc += static_cast<double>(query[i]) * static_cast<double>(static_cast<int>(lo) - 8);
            }
            const double contrib = group_acc * static_cast<double>(raw_scale);
            if (std::isfinite(contrib)) total += contrib;
        }
        return std::isfinite(total) ? static_cast<float>(total) : 0.0f;
    }

    static LeanSparseAccounting compute_accounting(size_t num_vectors, size_t dim,
                                                   LeanSparseMode mode, size_t group_size = kDefaultGroupSize) noexcept {
        LeanSparseAccounting acc;
        acc.num_vectors = num_vectors;
        acc.dim = dim;
        acc.mode = mode;
        const size_t eff_group = (group_size == 0 || group_size > dim) ? dim : group_size;
        acc.group_size = eff_group;
        acc.raw_fp32_bytes = num_vectors * dim * sizeof(float);
        const size_t num_groups = (dim > 0 && eff_group > 0) ? ((dim + eff_group - 1u) / eff_group) : 0u;
        const size_t per_vec_payload = (mode == LeanSparseMode::Int8Symmetric) ? dim : ((dim + 1u) / 2u);
        acc.payload_bytes = num_vectors * per_vec_payload;
        acc.scale_bytes = num_vectors * num_groups * sizeof(uint16_t);
        return acc;
    }
};

// =============================================================================
// (c) ColdRopeProtectedKvCodec (RoPE 64d @ 5-bit + NoPE 192d FWHT @ 3-bit)
// =============================================================================
enum class KvTier : uint8_t { Hot = 0, Cold = 1 };

struct ColdKvCompressedVector {
    static constexpr size_t kRopeDim = 64;
    static constexpr size_t kNopeDim = 192;
    static constexpr size_t kTotalDim = kRopeDim + kNopeDim;
    static constexpr size_t kNopeBlocks = 3;
    static constexpr size_t kNopeBlockDim = 64;
    static constexpr size_t kRopePackedBytes = (kRopeDim * 5u) / 8u;
    static constexpr size_t kNopePackedBytes = (kNopeDim * 3u) / 8u;

    std::array<uint8_t, kRopePackedBytes> rope_packed{};
    std::array<uint8_t, kNopePackedBytes> nope_packed{};
    uint16_t rope_scale_fp16 = 0;
    std::array<uint16_t, kNopeBlocks> nope_norm_scales_fp16{};

    static constexpr size_t payload_bytes() noexcept { return kRopePackedBytes + kNopePackedBytes; }
    static constexpr size_t total_bytes() noexcept { return payload_bytes() + sizeof(uint16_t) * (1u + kNopeBlocks); }
    static constexpr double payload_bits_per_dim() noexcept {
        return (static_cast<double>(payload_bytes()) * 8.0) / static_cast<double>(kTotalDim);
    }
};

struct ColdKvCacheStats {
    size_t hot_tokens = 0;
    size_t cold_tokens = 0;
    size_t evicted_tokens = 0;
    size_t hot_bytes = 0;
    size_t cold_bytes = 0;
};

class ColdRopeProtectedKvCodec {
public:
    static constexpr size_t kRopeDim = ColdKvCompressedVector::kRopeDim;
    static constexpr size_t kNopeDim = ColdKvCompressedVector::kNopeDim;
    static constexpr size_t kTotalDim = ColdKvCompressedVector::kTotalDim;

    static void fwht64_inplace(float* x) noexcept {
        if (x == nullptr) return;
#if defined(__AVX512F__)
        __m512 v0 = _mm512_loadu_ps(x + 0), v1 = _mm512_loadu_ps(x + 16);
        __m512 v2 = _mm512_loadu_ps(x + 32), v3 = _mm512_loadu_ps(x + 48);
        auto bfly = [](__m512 v, const __m512i perm, const __m512 sgn) noexcept -> __m512 {
            return _mm512_add_ps(_mm512_mul_ps(v, sgn), _mm512_permutexvar_ps(perm, v));
        };
        const __m512i p1 = _mm512_setr_epi32(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
        const __m512  s1 = _mm512_setr_ps(1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f,
                                          1.f, -1.f, 1.f, -1.f, 1.f, -1.f, 1.f, -1.f);
        v0 = bfly(v0, p1, s1); v1 = bfly(v1, p1, s1); v2 = bfly(v2, p1, s1); v3 = bfly(v3, p1, s1);
        const __m512i p2 = _mm512_setr_epi32(2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13);
        const __m512  s2 = _mm512_setr_ps(1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f,
                                          1.f, 1.f, -1.f, -1.f, 1.f, 1.f, -1.f, -1.f);
        v0 = bfly(v0, p2, s2); v1 = bfly(v1, p2, s2); v2 = bfly(v2, p2, s2); v3 = bfly(v3, p2, s2);
        const __m512i p4 = _mm512_setr_epi32(4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11);
        const __m512  s4 = _mm512_setr_ps(1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f,
                                          1.f, 1.f, 1.f, 1.f, -1.f, -1.f, -1.f, -1.f);
        v0 = bfly(v0, p4, s4); v1 = bfly(v1, p4, s4); v2 = bfly(v2, p4, s4); v3 = bfly(v3, p4, s4);
        const __m512i p8 = _mm512_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
        const __m512  s8 = _mm512_setr_ps(1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f,
                                          -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f, -1.f);
        v0 = bfly(v0, p8, s8); v1 = bfly(v1, p8, s8); v2 = bfly(v2, p8, s8); v3 = bfly(v3, p8, s8);
        __m512 t0 = _mm512_add_ps(v0, v1), t1 = _mm512_sub_ps(v0, v1);
        __m512 t2 = _mm512_add_ps(v2, v3), t3 = _mm512_sub_ps(v2, v3);
        const __m512 sc = _mm512_set1_ps(0.125f);
        _mm512_storeu_ps(x + 0,  _mm512_mul_ps(_mm512_add_ps(t0, t2), sc));
        _mm512_storeu_ps(x + 16, _mm512_mul_ps(_mm512_add_ps(t1, t3), sc));
        _mm512_storeu_ps(x + 32, _mm512_mul_ps(_mm512_sub_ps(t0, t2), sc));
        _mm512_storeu_ps(x + 48, _mm512_mul_ps(_mm512_sub_ps(t1, t3), sc));
#else
        for (size_t len = 1; len < 64u; len <<= 1u) {
            for (size_t i = 0; i < 64u; i += (len << 1u)) {
                for (size_t j = 0; j < len; ++j) {
                    const float u = x[i + j], v = x[i + j + len];
                    x[i + j] = u + v;
                    x[i + j + len] = u - v;
                }
            }
        }
        for (size_t i = 0; i < 64u; ++i) x[i] *= 0.125f;
#endif
    }

    static void encode_cold_into(const float* kv_256d, ColdKvCompressedVector& out) {
        if (kv_256d == nullptr) throw std::invalid_argument("encode_cold: null input pointer");

        // 1. Protect RoPE 64d at 5-bit symmetric [-15, 15] -> biased [1, 31]
        const float rope_inv_scale = longctx_detail::compute_sym_group_scale(kv_256d, kRopeDim, 15.0f, out.rope_scale_fp16);
        uint8_t rope_codes[kRopeDim];
        for (size_t i = 0; i < kRopeDim; ++i) {
            rope_codes[i] = static_cast<uint8_t>(longctx_detail::quantize_sym_elem(kv_256d[i], rope_inv_scale, 15) + 16);
        }
        longctx_detail::pack_bits_8<5, 8>(rope_codes, out.rope_packed.data());

        // 2. Compress NoPE 192d via 3 x 64d FWHT + 3-bit symmetric [-3.5, +3.5] with norm-preserving scale
        uint8_t nope_codes[kNopeDim];
        auto zero_nope_block = [&](size_t b) {
            out.nope_norm_scales_fp16[b] = float_to_fp16(0.0f);
            std::fill_n(nope_codes + b * 64u, 64u, uint8_t{0});
        };

        float block[64];
        uint8_t cand_buf_a[64];
        uint8_t cand_buf_b[64];
        for (size_t b = 0; b < ColdKvCompressedVector::kNopeBlocks; ++b) {
            const float* src_block = kv_256d + kRopeDim + b * 64u;
            double pre_max = 0.0;
            for (size_t i = 0; i < 64u; ++i) {
                float v = src_block[i];
                if (std::isnan(v)) v = 0.0f;
                else if (std::isinf(v)) v = (v > 0.0f) ? 65504.0f : -65504.0f;
                block[i] = v;
                pre_max = std::max(pre_max, static_cast<double>(std::fabs(v)));
            }
            if (pre_max <= 1e-12 || !std::isfinite(pre_max)) { zero_nope_block(b); continue; }

            const float inv_pre = static_cast<float>(1.0 / pre_max);
            if (inv_pre == 0.0f || !std::isfinite(inv_pre)) { zero_nope_block(b); continue; }
            for (size_t i = 0; i < 64u; ++i) block[i] *= inv_pre;
            fwht64_inplace(block);

            double energy = 0.0;
            float max_abs = 0.0f;
            for (size_t i = 0; i < 64u; ++i) {
                const float v = block[i];
                energy += static_cast<double>(v) * static_cast<double>(v);
                max_abs = std::max(max_abs, std::fabs(v));
            }
            const double norm_y_scaled = std::sqrt(energy);
            if (norm_y_scaled <= 1e-12 || !std::isfinite(norm_y_scaled)) { zero_nope_block(b); continue; }

            const float rms = static_cast<float>(norm_y_scaled / 8.0);
            const std::array<float, 5> step_candidates = {
                0.48f * rms, 0.56f * rms, 0.64f * rms, 0.74f * rms,
                (max_abs > 0.0f) ? (max_abs / 3.5f) : rms,
            };

            double best_cos = -2.0, best_norm_q = 1.0;
            bool found_candidate = false;
            uint8_t* best_ptr = cand_buf_a;
            uint8_t* work_ptr = cand_buf_b;

            for (float step : step_candidates) {
                if (!std::isfinite(step) || step <= 1e-12f) continue;
                const float inv_step = 1.0f / step;
                if (!std::isfinite(inv_step)) continue;
                double dot_yq = 0.0, norm_q2 = 0.0;
                for (size_t i = 0; i < 64u; ++i) {
                    const float raw_qpos = block[i] * inv_step + 4.0f;
                    const float qpos = std::isfinite(raw_qpos) ? std::floor(raw_qpos)
                                                               : ((block[i] >= 0.0f) ? 7.0f : 0.0f);
                    const int idx = static_cast<int>(std::clamp(qpos, 0.0f, 7.0f));
                    const double qval = static_cast<double>(idx) - 3.5;
                    work_ptr[i] = static_cast<uint8_t>(idx);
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
                        std::swap(best_ptr, work_ptr);
                    }
                }
            }
            if (!found_candidate) { zero_nope_block(b); continue; }

            const double scale_d = (best_norm_q > 0.0 && std::isfinite(best_norm_q))
                                       ? ((norm_y_scaled * pre_max) / best_norm_q) : 0.0;
            const float norm_scale = (std::isfinite(scale_d) && scale_d <= 65504.0)
                                         ? static_cast<float>(scale_d) : 65504.0f;
            out.nope_norm_scales_fp16[b] = float_to_fp16(norm_scale);
            std::memcpy(nope_codes + b * 64u, best_ptr, 64u);
        }
        longctx_detail::pack_bits_8<3, 24>(nope_codes, out.nope_packed.data());
    }

    static ColdKvCompressedVector encode_cold(const float* kv_256d) {
        ColdKvCompressedVector out;
        encode_cold_into(kv_256d, out);
        return out;
    }

    static void decode_cold_into(const ColdKvCompressedVector& enc, float* out) noexcept {
        if (out == nullptr) return;
        uint8_t rope_codes[kRopeDim];
        longctx_detail::unpack_bits_8<5, 8>(enc.rope_packed.data(), rope_codes);
        const float raw_rope_scale = fp16_to_float(enc.rope_scale_fp16);
        const float rope_scale = std::isfinite(raw_rope_scale) ? raw_rope_scale : 0.0f;
        for (size_t i = 0; i < kRopeDim; ++i) {
            const float v = static_cast<float>(static_cast<int>(rope_codes[i]) - 16) * rope_scale;
            out[i] = std::isfinite(v) ? v : 0.0f;
        }

        uint8_t nope_codes[kNopeDim];
        longctx_detail::unpack_bits_8<3, 24>(enc.nope_packed.data(), nope_codes);
        float block[64];
        for (size_t b = 0; b < ColdKvCompressedVector::kNopeBlocks; ++b) {
            const float raw_scale = fp16_to_float(enc.nope_norm_scales_fp16[b]);
            const float scale = std::isfinite(raw_scale) ? raw_scale : 0.0f;
            const uint8_t* nb = nope_codes + b * 64u;
            for (size_t i = 0; i < 64u; ++i) {
                block[i] = (static_cast<float>(nb[i]) - 3.5f) * scale;
            }
            fwht64_inplace(block);
            float* dst = out + kRopeDim + b * 64u;
            for (size_t i = 0; i < 64u; ++i) {
                dst[i] = std::isfinite(block[i]) ? block[i] : 0.0f;
            }
        }
    }

    static std::array<float, kTotalDim> decode_cold(const ColdKvCompressedVector& enc) noexcept {
        std::array<float, kTotalDim> out;
        decode_cold_into(enc, out.data());
        return out;
    }

    struct TieredKvEntry {
        KvTier tier = KvTier::Hot;
        std::array<float, kTotalDim> hot_vec{};
        ColdKvCompressedVector cold_vec{};
    };

    static TieredKvEntry store_token(const float* kv_256d, KvTier tier) {
        if (kv_256d == nullptr) throw std::invalid_argument("store_token: null input pointer");
        TieredKvEntry entry;
        entry.tier = tier;
        if (tier == KvTier::Hot) std::copy(kv_256d, kv_256d + kTotalDim, entry.hot_vec.begin());
        else entry.cold_vec = encode_cold(kv_256d);
        return entry;
    }

    static std::array<float, kTotalDim> load_token(const TieredKvEntry& entry) noexcept {
        return (entry.tier == KvTier::Hot) ? entry.hot_vec : decode_cold(entry.cold_vec);
    }

    static ColdKvCacheStats summarize_cache(const std::vector<TieredKvEntry>& entries) noexcept {
        ColdKvCacheStats stats;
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
};

}  // namespace mix
}  // namespace strata
