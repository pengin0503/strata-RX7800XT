#pragma once
// ExLlamaV3 / QuIP# / QTip Hadamard incoherence-rotated 2/3/4-bit block dequantization
// planner & host-verifiable FWHT codec (gfx1101 Wave32, sm_86 Warp32, Zen 5 AVX-512 VBMI2).
// Hard invariants: STRATA_KV_FP8=0 (FP8 rejected), dynamic default-OFF STRATA_INCOHERENCE_DEQUANT.

#include "sota_common_primitives.hpp"
#include "strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kEnvIncoherenceDequant = "STRATA_INCOHERENCE_DEQUANT";
inline constexpr const char* kEnvIncoherenceKvFp8 = "STRATA_KV_FP8";
inline constexpr std::uint64_t kIncoherenceDefaultSignSeed = 0x494E434F48455231ULL;
inline constexpr float kIncoherenceZeroNormEps = 1e-12f;
inline constexpr std::uint32_t kIncoherenceMinPlanBlockSize = 16u;
inline constexpr std::uint32_t kIncoherenceMaxPlanBlockSize = 64u;
inline constexpr std::uint32_t kIncoherenceMaxCodecBlockSize = 1024u;

namespace incoherence_dequant_detail {

inline constexpr bool is_power_of_two(std::size_t n) noexcept {
    return n > 0u && (n & (n - 1u)) == 0u;
}

inline constexpr std::uint32_t log2_pow2(std::uint32_t n) noexcept {
    std::uint32_t shift = 0u;
    while (n > 1u) { n >>= 1u; ++shift; }
    return shift;
}

inline constexpr std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}

inline float rademacher_sign(std::uint64_t seed, std::size_t index) noexcept {
    std::uint64_t st = seed ^ (static_cast<std::uint64_t>(index) * 0xD6E8FEB86659FD93ULL + 0xA0761D6478BD642FULL);
    return (splitmix64_next(st) & 1ULL) ? -1.0f : 1.0f;
}

inline constexpr std::array<float, 4> kUniformLut2Bit = {
    -1.0f, -1.0f / 3.0f, 1.0f / 3.0f, 1.0f
};
inline constexpr std::array<float, 8> kUniformLut3Bit = {
    -7.0f / 7.0f, -5.0f / 7.0f, -3.0f / 7.0f, -1.0f / 7.0f,
     1.0f / 7.0f,  3.0f / 7.0f,  5.0f / 7.0f,  7.0f / 7.0f
};
inline constexpr std::array<float, 16> kUniformLut4Bit = {
    -15.0f / 15.0f, -13.0f / 15.0f, -11.0f / 15.0f, -9.0f / 15.0f,
     -7.0f / 15.0f,  -5.0f / 15.0f,  -3.0f / 15.0f, -1.0f / 15.0f,
      1.0f / 15.0f,   3.0f / 15.0f,   5.0f / 15.0f,  7.0f / 15.0f,
      9.0f / 15.0f,  11.0f / 15.0f,  13.0f / 15.0f, 15.0f / 15.0f
};

// Standard normal N(0, 1) Lloyd-Max optimal centroids (Max 1960 / QuIP# / QTip).
inline constexpr std::array<float, 4> kGaussianLut2Bit = {
    -1.5104176f, -0.4527800f, 0.4527800f, 1.5104176f
};
inline constexpr std::array<float, 8> kGaussianLut3Bit = {
    -2.1519457f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519457f
};
inline constexpr std::array<float, 16> kGaussianLut4Bit = {
    -2.7325930f, -2.0690160f, -1.6180490f, -1.2561710f,
    -0.9423430f, -0.6567560f, -0.3880440f, -0.1283970f,
     0.1283970f,  0.3880440f,  0.6567560f,  0.9423430f,
     1.2561710f,  1.6180490f,  2.0690160f,  2.7325930f
};

inline const float* select_lut(std::uint8_t bits, bool gaussian_codebook, std::size_t& out_size) noexcept {
    if (bits == 2u) { out_size = 4u;  return gaussian_codebook ? kGaussianLut2Bit.data() : kUniformLut2Bit.data(); }
    if (bits == 3u) { out_size = 8u;  return gaussian_codebook ? kGaussianLut3Bit.data() : kUniformLut3Bit.data(); }
    if (bits == 4u) { out_size = 16u; return gaussian_codebook ? kGaussianLut4Bit.data() : kUniformLut4Bit.data(); }
    out_size = 0u;
    return nullptr;
}

inline std::uint8_t nearest_code_index(float normalized_val, const float* lut, std::size_t lut_size) noexcept {
    if (lut == nullptr || lut_size == 0u || !std::isfinite(normalized_val)) return 0u;
    std::size_t best_idx = 0u;
    float best_dist = std::fabs(normalized_val - lut[0]);
    for (std::size_t i = 1u; i < lut_size; ++i) {
        const float dist = std::fabs(normalized_val - lut[i]);
        if (dist < best_dist) { best_dist = dist; best_idx = i; }
    }
    return static_cast<std::uint8_t>(best_idx);
}

inline constexpr std::size_t packed_payload_bytes(std::size_t count, std::uint8_t bits) noexcept {
    if (count == 0u || bits == 0u) return 0u;
    const std::size_t b = static_cast<std::size_t>(bits);
    if (count > (std::numeric_limits<std::size_t>::max() - 7u) / b) return 0u;
    return (count * b + 7u) / 8u;
}

inline void pack_code_at(std::uint8_t* out_packed,
                         std::size_t out_bytes,
                         std::size_t bit_pos,
                         std::uint8_t bits,
                         std::uint32_t code) noexcept {
    const std::size_t byte_idx = bit_pos >> 3u;
    if (out_packed == nullptr || byte_idx >= out_bytes) return;
    const std::size_t bit_off = bit_pos & 7u;
    out_packed[byte_idx] = static_cast<std::uint8_t>(
        out_packed[byte_idx] | static_cast<std::uint8_t>((code << bit_off) & 0xFFu));
    if (bit_off + bits > 8u && (byte_idx + 1u) < out_bytes) {
        out_packed[byte_idx + 1u] = static_cast<std::uint8_t>(
            out_packed[byte_idx + 1u] | static_cast<std::uint8_t>((code >> (8u - bit_off)) & 0xFFu));
    }
}

inline std::uint8_t unpack_code_at(const std::uint8_t* packed,
                                   std::size_t in_bytes,
                                   std::size_t bit_pos,
                                   std::uint8_t bits,
                                   std::uint32_t mask) noexcept {
    const std::size_t byte_idx = bit_pos >> 3u;
    if (packed == nullptr || byte_idx >= in_bytes) return 0u;
    const std::size_t bit_off = bit_pos & 7u;
    std::uint32_t val = static_cast<std::uint32_t>(packed[byte_idx]) >> bit_off;
    if (bit_off + bits > 8u && (byte_idx + 1u) < in_bytes) {
        val |= static_cast<std::uint32_t>(packed[byte_idx + 1u]) << (8u - bit_off);
    }
    return static_cast<std::uint8_t>(val & mask);
}

}  // namespace incoherence_dequant_detail

inline bool incoherence_dequant_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    const char* raw = ::strata::core::opt::detail::read_env_cstr(kEnvIncoherenceDequant);
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
#endif
}

inline bool incoherence_fp8_env_requested() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    const char* raw = ::strata::core::opt::detail::read_env_cstr(kEnvIncoherenceKvFp8);
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string_view sv(raw);
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    if (sv.empty()) return false;
    return !(sv == "0" ||
             sota_common::ascii_iequals(sv, "false") ||
             sota_common::ascii_iequals(sv, "off") ||
             sota_common::ascii_iequals(sv, "no"));
#endif
}

inline bool incoherence_fp8_invariant_ok() noexcept {
    return !incoherence_fp8_env_requested();
}

enum class IncoherenceTargetArch : std::uint8_t {
    Gfx1101Rdna3Wave32 = 0,
    Sm86AmpereWarp32 = 1,
    Zen5Avx512Vbmi2 = 2,
    GenericScalar = 3
};

enum class IncoherenceLutStorage : std::uint8_t {
    VgprWave32Lut = 0,
    Warp32PrmtLut = 1,
    Avx512VpermbLut = 2,
    ScalarTableFallback = 3
};

enum class IncoherenceQuantMode : std::uint8_t {
    UniformSymmetric = 0,
    GaussianLloydMaxCodebook = 1
};

enum class IncoherenceNumericFormat : std::uint8_t {
    AutoFromBits = 0,
    Int2Incoherence = 1,
    Int3Incoherence = 2,
    Int4Incoherence = 3,
    Fp8E4M3 = 4,
    Fp8E5M2 = 5
};

enum class IncoherenceStatus : std::uint8_t {
    Ok = 0,
    Fp8Rejected = 1,
    InvalidBlockSize = 2,
    NonPowerOfTwoBlockSize = 3,
    UnsupportedBitWidth = 4,
    NaNDetected = 5,
    InfDetected = 6,
    CorruptedBlock = 7,
    InvalidInput = 8
};

inline constexpr bool incoherence_is_fp8_format(IncoherenceNumericFormat fmt) noexcept {
    return fmt == IncoherenceNumericFormat::Fp8E4M3 || fmt == IncoherenceNumericFormat::Fp8E5M2;
}

inline constexpr bool incoherence_is_valid_arch(IncoherenceTargetArch arch) noexcept {
    return static_cast<std::uint8_t>(arch) <= static_cast<std::uint8_t>(IncoherenceTargetArch::GenericScalar);
}

inline constexpr bool incoherence_is_valid_quant_mode(IncoherenceQuantMode mode) noexcept {
    return mode == IncoherenceQuantMode::UniformSymmetric ||
           mode == IncoherenceQuantMode::GaussianLloydMaxCodebook;
}

inline constexpr bool incoherence_is_valid_numeric_format(IncoherenceNumericFormat fmt) noexcept {
    return static_cast<std::uint8_t>(fmt) <= static_cast<std::uint8_t>(IncoherenceNumericFormat::Fp8E5M2);
}

inline const char* incoherence_arch_name(IncoherenceTargetArch arch) noexcept {
    switch (arch) {
        case IncoherenceTargetArch::Gfx1101Rdna3Wave32: return "gfx1101_rdna3_wave32";
        case IncoherenceTargetArch::Sm86AmpereWarp32:   return "sm_86_ampere_warp32";
        case IncoherenceTargetArch::Zen5Avx512Vbmi2:    return "zen5_avx512_vbmi2";
        case IncoherenceTargetArch::GenericScalar:      return "generic_scalar";
    }
    return "unknown";
}

inline const char* incoherence_lut_storage_name(IncoherenceLutStorage storage) noexcept {
    switch (storage) {
        case IncoherenceLutStorage::VgprWave32Lut:       return "VgprWave32Lut";
        case IncoherenceLutStorage::Warp32PrmtLut:       return "Warp32PrmtLut";
        case IncoherenceLutStorage::Avx512VpermbLut:     return "Avx512VpermbLut";
        case IncoherenceLutStorage::ScalarTableFallback: return "ScalarTableFallback";
    }
    return "unknown";
}

inline const char* incoherence_status_name(IncoherenceStatus status) noexcept {
    switch (status) {
        case IncoherenceStatus::Ok:                     return "Ok";
        case IncoherenceStatus::Fp8Rejected:            return "Fp8Rejected";
        case IncoherenceStatus::InvalidBlockSize:       return "InvalidBlockSize";
        case IncoherenceStatus::NonPowerOfTwoBlockSize: return "NonPowerOfTwoBlockSize";
        case IncoherenceStatus::UnsupportedBitWidth:    return "UnsupportedBitWidth";
        case IncoherenceStatus::NaNDetected:            return "NaNDetected";
        case IncoherenceStatus::InfDetected:            return "InfDetected";
        case IncoherenceStatus::CorruptedBlock:         return "CorruptedBlock";
        case IncoherenceStatus::InvalidInput:           return "InvalidInput";
    }
    return "unknown";
}

namespace incoherence_dequant_detail {

inline constexpr bool bits_match_format(std::uint8_t bits, IncoherenceNumericFormat fmt) noexcept {
    if (bits != 2u && bits != 3u && bits != 4u) return false;
    if (fmt == IncoherenceNumericFormat::Int2Incoherence && bits != 2u) return false;
    if (fmt == IncoherenceNumericFormat::Int3Incoherence && bits != 3u) return false;
    if (fmt == IncoherenceNumericFormat::Int4Incoherence && bits != 4u) return false;
    return true;
}

}  // namespace incoherence_dequant_detail

struct IncoherencePlanRequest {
    IncoherenceTargetArch target_arch = IncoherenceTargetArch::Gfx1101Rdna3Wave32;
    std::uint32_t block_size = 32u;
    std::uint8_t bits = 3u;
    IncoherenceQuantMode quant_mode = IncoherenceQuantMode::GaussianLloydMaxCodebook;
    IncoherenceNumericFormat requested_format = IncoherenceNumericFormat::AutoFromBits;
    bool fp16_scale = true;
    bool use_rademacher_signs = true;
    bool reject_on_fp8_env = true;
};

struct IncoherenceBlockPlan {
    bool valid = false;
    IncoherenceStatus status = IncoherenceStatus::InvalidInput;
    IncoherenceTargetArch target_arch = IncoherenceTargetArch::Gfx1101Rdna3Wave32;
    IncoherenceLutStorage lut_storage = IncoherenceLutStorage::ScalarTableFallback;
    IncoherenceQuantMode quant_mode = IncoherenceQuantMode::GaussianLloydMaxCodebook;

    std::uint32_t block_size = 0u;
    std::uint8_t bits = 0u;
    std::uint32_t lut_entries = 0u;
    std::uint32_t fwht_stages = 0u;

    std::uint32_t payload_bytes = 0u;
    std::uint32_t scale_bytes = 0u;
    std::uint32_t total_block_bytes = 0u;
    std::uint32_t fp16_block_bytes = 0u;
    double effective_bits_per_weight = 0.0;
    double compression_ratio_vs_fp16 = 0.0;

    std::uint32_t lanes_per_exec_unit = 1u;
    std::uint32_t vgpr_count = 0u;
    std::uint32_t zmm_register_count = 0u;
    std::uint32_t lds_bytes = 0u;
    bool zero_lds_lut = false;
    bool use_rademacher_signs = true;

    const char* arch_name = "";
    const char* lut_storage_name = "";
    const char* isa_lut_instruction = "";
    const char* isa_fwht_instruction = "";
};

inline IncoherenceBlockPlan plan_incoherence_block_dequant(const IncoherencePlanRequest& req) noexcept {
    IncoherenceBlockPlan plan{};
    plan.target_arch = req.target_arch;
    plan.quant_mode = req.quant_mode;
    plan.use_rademacher_signs = req.use_rademacher_signs;
    plan.arch_name = incoherence_arch_name(req.target_arch);

    if (incoherence_is_fp8_format(req.requested_format) ||
        (req.reject_on_fp8_env && incoherence_fp8_env_requested())) {
        plan.status = IncoherenceStatus::Fp8Rejected;
        return plan;
    }
    if (!incoherence_is_valid_arch(req.target_arch) ||
        !incoherence_is_valid_quant_mode(req.quant_mode) ||
        !incoherence_is_valid_numeric_format(req.requested_format)) {
        plan.status = IncoherenceStatus::InvalidInput;
        return plan;
    }
    if (req.block_size == 0u) {
        plan.status = IncoherenceStatus::InvalidBlockSize;
        return plan;
    }
    if (!incoherence_dequant_detail::is_power_of_two(req.block_size)) {
        plan.status = IncoherenceStatus::NonPowerOfTwoBlockSize;
        return plan;
    }
    if (req.block_size != 16u && req.block_size != 32u && req.block_size != 64u) {
        plan.status = IncoherenceStatus::InvalidBlockSize;
        return plan;
    }
    if (!incoherence_dequant_detail::bits_match_format(req.bits, req.requested_format)) {
        plan.status = IncoherenceStatus::UnsupportedBitWidth;
        return plan;
    }

    plan.block_size = req.block_size;
    plan.bits = req.bits;
    plan.lut_entries = 1u << req.bits;
    plan.fwht_stages = incoherence_dequant_detail::log2_pow2(req.block_size);

    plan.payload_bytes = static_cast<std::uint32_t>(
        incoherence_dequant_detail::packed_payload_bytes(req.block_size, req.bits));
    plan.scale_bytes = req.fp16_scale ? 2u : 4u;
    plan.total_block_bytes = plan.payload_bytes + plan.scale_bytes;
    plan.fp16_block_bytes = req.block_size * 2u;
    plan.effective_bits_per_weight =
        (8.0 * static_cast<double>(plan.total_block_bytes)) / static_cast<double>(req.block_size);
    plan.compression_ratio_vs_fp16 =
        static_cast<double>(plan.fp16_block_bytes) / static_cast<double>(plan.total_block_bytes);

    const std::uint32_t elems_per_gpu_lane = (req.block_size == 64u) ? 2u : 1u;
    const std::uint32_t packed_regs = (plan.payload_bytes > 16u) ? 2u : 1u;
    plan.zero_lds_lut = true;

    switch (req.target_arch) {
        case IncoherenceTargetArch::Gfx1101Rdna3Wave32:
            plan.lut_storage = IncoherenceLutStorage::VgprWave32Lut;
            plan.lanes_per_exec_unit = sota_common::kRx7800XtWaveSize;
            plan.vgpr_count = packed_regs + 1u + (elems_per_gpu_lane * 2u) + 2u;
            plan.isa_lut_instruction = "v_perm_b32 + ds_bpermute_b32 (Wave32 VGPR LUT)";
            plan.isa_fwht_instruction = "v_add_f32/v_sub_f32 + DPP16/ds_bpermute_b32";
            break;
        case IncoherenceTargetArch::Sm86AmpereWarp32:
            plan.lut_storage = IncoherenceLutStorage::Warp32PrmtLut;
            plan.lanes_per_exec_unit = sota_common::kRtx3060WarpSize;
            plan.vgpr_count = packed_regs + 1u + (elems_per_gpu_lane * 2u) + 2u;
            plan.isa_lut_instruction = "prmt.b32 + __shfl_sync (Warp32 register LUT)";
            plan.isa_fwht_instruction = "fma.rn.f32 + __shfl_xor_sync butterfly";
            break;
        case IncoherenceTargetArch::Zen5Avx512Vbmi2:
            plan.lut_storage = IncoherenceLutStorage::Avx512VpermbLut;
            plan.lanes_per_exec_unit = 16u;
            plan.zmm_register_count = 1u + (req.block_size / 16u) + 2u;
            plan.isa_lut_instruction = "vpermb (AVX-512 VBMI2 ZMM byte-permute LUT)";
            plan.isa_fwht_instruction = "vaddps/vsubps + vpermd/vshuff32x4 FWHT";
            break;
        case IncoherenceTargetArch::GenericScalar:
            plan.lut_storage = IncoherenceLutStorage::ScalarTableFallback;
            plan.lanes_per_exec_unit = 1u;
            plan.isa_lut_instruction = "scalar_lut_index";
            plan.isa_fwht_instruction = "scalar_fwht_butterfly";
            break;
    }

    plan.lut_storage_name = incoherence_lut_storage_name(plan.lut_storage);
    plan.valid = true;
    plan.status = IncoherenceStatus::Ok;
    return plan;
}

// In-place orthonormal Fast Walsh-Hadamard Transform: y = (1 / sqrt(n)) * H_n * x.
inline IncoherenceStatus fwht_orthonormal_inplace_f32(float* data, std::size_t n) noexcept {
    if (data == nullptr || n == 0u) return IncoherenceStatus::InvalidBlockSize;
    if (!incoherence_dequant_detail::is_power_of_two(n)) return IncoherenceStatus::NonPowerOfTwoBlockSize;
    if (n > kIncoherenceMaxCodecBlockSize) return IncoherenceStatus::InvalidBlockSize;

    std::array<double, kIncoherenceMaxCodecBlockSize> tmp;
    for (std::size_t i = 0u; i < n; ++i) {
        if (std::isnan(data[i])) return IncoherenceStatus::NaNDetected;
        if (std::isinf(data[i])) return IncoherenceStatus::InfDetected;
        tmp[i] = static_cast<double>(data[i]);
    }

    for (std::size_t stride = 1u; stride < n; stride <<= 1u) {
        const std::size_t step = stride << 1u;
        for (std::size_t base = 0u; base < n; base += step) {
            for (std::size_t j = 0u; j < stride; ++j) {
                const double u = tmp[base + j];
                const double v = tmp[base + j + stride];
                tmp[base + j] = u + v;
                tmp[base + j + stride] = u - v;
            }
        }
    }

    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n));
    std::array<float, kIncoherenceMaxCodecBlockSize> out_f32;
    for (std::size_t i = 0u; i < n; ++i) {
        const float val = static_cast<float>(tmp[i] * inv_sqrt_n);
        if (std::isnan(val)) return IncoherenceStatus::NaNDetected;
        if (std::isinf(val)) return IncoherenceStatus::InfDetected;
        out_f32[i] = val;
    }
    for (std::size_t i = 0u; i < n; ++i) data[i] = out_f32[i];
    return IncoherenceStatus::Ok;
}

struct IncoherenceCodecConfig {
    std::uint8_t bits = 3u;
    IncoherenceQuantMode quant_mode = IncoherenceQuantMode::GaussianLloydMaxCodebook;
    IncoherenceNumericFormat format = IncoherenceNumericFormat::AutoFromBits;
    bool use_rademacher_signs = true;
    std::uint64_t sign_seed = kIncoherenceDefaultSignSeed;
    bool reject_on_fp8_env = true;
};

struct IncoherenceEncodedBlock {
    IncoherenceStatus status = IncoherenceStatus::InvalidInput;
    std::uint32_t block_size = 0u;
    std::uint8_t bits = 0u;
    IncoherenceQuantMode quant_mode = IncoherenceQuantMode::GaussianLloydMaxCodebook;
    bool use_rademacher_signs = true;
    std::uint64_t sign_seed = 0u;
    float scale = 0.0f;
    bool is_zero_block = false;
    std::vector<std::uint8_t> packed_codes;

    bool ok() const noexcept { return status == IncoherenceStatus::Ok; }
};

struct IncoherenceDecodedBlock {
    IncoherenceStatus status = IncoherenceStatus::InvalidInput;
    std::vector<float> weights;

    bool ok() const noexcept { return status == IncoherenceStatus::Ok; }
};

inline IncoherenceEncodedBlock encode_incoherence_block_f32(
    const float* weights,
    std::size_t count,
    const IncoherenceCodecConfig& cfg = {}) {
    IncoherenceEncodedBlock out{};
    out.bits = cfg.bits;
    out.quant_mode = cfg.quant_mode;
    out.use_rademacher_signs = cfg.use_rademacher_signs;
    out.sign_seed = cfg.sign_seed;

    if (incoherence_is_fp8_format(cfg.format) ||
        (cfg.reject_on_fp8_env && incoherence_fp8_env_requested())) {
        out.status = IncoherenceStatus::Fp8Rejected;
        return out;
    }
    if (!incoherence_is_valid_quant_mode(cfg.quant_mode) ||
        !incoherence_is_valid_numeric_format(cfg.format)) {
        out.status = IncoherenceStatus::InvalidInput;
        return out;
    }
    if (weights == nullptr || count == 0u) {
        out.status = IncoherenceStatus::InvalidBlockSize;
        return out;
    }
    if (!incoherence_dequant_detail::is_power_of_two(count)) {
        out.status = IncoherenceStatus::NonPowerOfTwoBlockSize;
        return out;
    }
    if (count < 2u || count > kIncoherenceMaxCodecBlockSize) {
        out.status = IncoherenceStatus::InvalidBlockSize;
        return out;
    }
    if (!incoherence_dequant_detail::bits_match_format(cfg.bits, cfg.format)) {
        out.status = IncoherenceStatus::UnsupportedBitWidth;
        return out;
    }

    auto make_zero_block = [&]() -> IncoherenceEncodedBlock& {
        out.scale = 0.0f;
        out.is_zero_block = true;
        out.packed_codes.assign(incoherence_dequant_detail::packed_payload_bytes(count, cfg.bits), 0u);
        out.status = IncoherenceStatus::Ok;
        return out;
    };

    std::array<float, kIncoherenceMaxCodecBlockSize> rotated;
    double sum_sq = 0.0;
    float max_abs_in = 0.0f;
    for (std::size_t i = 0u; i < count; ++i) {
        const float w = weights[i];
        if (std::isnan(w)) { out.status = IncoherenceStatus::NaNDetected; return out; }
        if (std::isinf(w)) { out.status = IncoherenceStatus::InfDetected; return out; }
        rotated[i] = cfg.use_rademacher_signs
                         ? (w * incoherence_dequant_detail::rademacher_sign(cfg.sign_seed, i))
                         : w;
        sum_sq += static_cast<double>(w) * static_cast<double>(w);
        max_abs_in = std::max(max_abs_in, std::fabs(w));
    }

    out.block_size = static_cast<std::uint32_t>(count);
    if (max_abs_in <= kIncoherenceZeroNormEps || sum_sq <= 0.0) {
        return make_zero_block();
    }

    const IncoherenceStatus fwht_st = fwht_orthonormal_inplace_f32(rotated.data(), count);
    if (fwht_st != IncoherenceStatus::Ok) { out.status = fwht_st; return out; }

    const bool use_gaussian = (cfg.quant_mode == IncoherenceQuantMode::GaussianLloydMaxCodebook);
    std::size_t lut_size = 0u;
    const float* lut = incoherence_dequant_detail::select_lut(cfg.bits, use_gaussian, lut_size);
    if (lut == nullptr || lut_size == 0u) {
        out.status = IncoherenceStatus::UnsupportedBitWidth;
        return out;
    }

    float scale = 0.0f;
    if (use_gaussian) {
        double rot_sum_sq = 0.0;
        for (std::size_t i = 0u; i < count; ++i)
            rot_sum_sq += static_cast<double>(rotated[i]) * static_cast<double>(rotated[i]);
        scale = static_cast<float>(std::sqrt(rot_sum_sq / static_cast<double>(count)));
    } else {
        for (std::size_t i = 0u; i < count; ++i) scale = std::max(scale, std::fabs(rotated[i]));
    }

    if (!std::isfinite(scale) || scale <= kIncoherenceZeroNormEps) {
        return make_zero_block();
    }

    const float inv_scale = 1.0f / scale;
    const bool use_inv_scale = std::isnormal(inv_scale);
    const std::size_t out_bytes = incoherence_dequant_detail::packed_payload_bytes(count, cfg.bits);
    const std::uint32_t mask = (1u << cfg.bits) - 1u;
    out.packed_codes.assign(out_bytes, 0u);
    std::size_t bit_pos = 0u;
    for (std::size_t i = 0u; i < count; ++i) {
        const float norm_y = use_inv_scale ? (rotated[i] * inv_scale) : (rotated[i] / scale);
        const std::uint32_t code =
            static_cast<std::uint32_t>(incoherence_dequant_detail::nearest_code_index(norm_y, lut, lut_size)) & mask;
        incoherence_dequant_detail::pack_code_at(out.packed_codes.data(), out_bytes, bit_pos, cfg.bits, code);
        bit_pos += cfg.bits;
    }

    out.scale = scale;
    out.is_zero_block = false;
    out.status = IncoherenceStatus::Ok;
    return out;
}

inline IncoherenceEncodedBlock encode_incoherence_block_f32(
    const std::vector<float>& weights,
    const IncoherenceCodecConfig& cfg = {}) {
    return encode_incoherence_block_f32(weights.data(), weights.size(), cfg);
}

inline IncoherenceDecodedBlock decode_incoherence_block_f32(
    const IncoherenceEncodedBlock& encoded,
    bool reject_on_fp8_env = true) {
    IncoherenceDecodedBlock out{};

    if (reject_on_fp8_env && incoherence_fp8_env_requested()) {
        out.status = IncoherenceStatus::Fp8Rejected;
        return out;
    }
    if (encoded.status != IncoherenceStatus::Ok) { out.status = encoded.status; return out; }
    if (!incoherence_is_valid_quant_mode(encoded.quant_mode)) {
        out.status = IncoherenceStatus::InvalidInput;
        return out;
    }
    if (encoded.block_size == 0u || encoded.block_size > kIncoherenceMaxCodecBlockSize) {
        out.status = IncoherenceStatus::InvalidBlockSize;
        return out;
    }
    if (!incoherence_dequant_detail::is_power_of_two(encoded.block_size)) {
        out.status = IncoherenceStatus::NonPowerOfTwoBlockSize;
        return out;
    }
    if (encoded.block_size < 2u) { out.status = IncoherenceStatus::InvalidBlockSize; return out; }
    if (encoded.bits != 2u && encoded.bits != 3u && encoded.bits != 4u) {
        out.status = IncoherenceStatus::UnsupportedBitWidth;
        return out;
    }
    if (std::isnan(encoded.scale)) { out.status = IncoherenceStatus::NaNDetected; return out; }
    if (std::isinf(encoded.scale)) { out.status = IncoherenceStatus::InfDetected; return out; }
    if (encoded.scale < 0.0f) { out.status = IncoherenceStatus::CorruptedBlock; return out; }

    const std::size_t n = encoded.block_size;
    if (encoded.packed_codes.size() != incoherence_dequant_detail::packed_payload_bytes(n, encoded.bits)) {
        out.status = IncoherenceStatus::CorruptedBlock;
        return out;
    }
    if (encoded.is_zero_block && encoded.scale > kIncoherenceZeroNormEps) {
        out.status = IncoherenceStatus::CorruptedBlock;
        return out;
    }
    if (encoded.is_zero_block || encoded.scale <= kIncoherenceZeroNormEps) {
        out.weights.assign(n, 0.0f);
        out.status = IncoherenceStatus::Ok;
        return out;
    }

    const bool use_gaussian = (encoded.quant_mode == IncoherenceQuantMode::GaussianLloydMaxCodebook);
    std::size_t lut_size = 0u;
    const float* lut = incoherence_dequant_detail::select_lut(encoded.bits, use_gaussian, lut_size);
    if (lut == nullptr || lut_size == 0u) {
        out.status = IncoherenceStatus::UnsupportedBitWidth;
        return out;
    }

    const std::uint32_t mask = (1u << encoded.bits) - 1u;
    const std::uint8_t* packed_ptr = encoded.packed_codes.data();
    out.weights.resize(n);
    std::size_t bit_pos = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        const std::size_t idx =
            incoherence_dequant_detail::unpack_code_at(packed_ptr, encoded.packed_codes.size(), bit_pos, encoded.bits, mask);
        if (idx >= lut_size) {
            out.weights.clear();
            out.status = IncoherenceStatus::CorruptedBlock;
            return out;
        }
        out.weights[i] = lut[idx] * encoded.scale;
        bit_pos += encoded.bits;
    }

    const IncoherenceStatus fwht_st = fwht_orthonormal_inplace_f32(out.weights.data(), n);
    if (fwht_st != IncoherenceStatus::Ok) {
        out.weights.clear();
        out.status = fwht_st;
        return out;
    }
    if (encoded.use_rademacher_signs) {
        for (std::size_t i = 0u; i < n; ++i) {
            out.weights[i] *= incoherence_dequant_detail::rademacher_sign(encoded.sign_seed, i);
        }
    }

    out.status = IncoherenceStatus::Ok;
    return out;
}

inline IncoherenceDecodedBlock quantize_unrotated_block_f32(
    const float* weights,
    std::size_t count,
    std::uint8_t bits,
    IncoherenceQuantMode quant_mode = IncoherenceQuantMode::UniformSymmetric,
    bool reject_on_fp8_env = true) {
    IncoherenceDecodedBlock out{};
    if (reject_on_fp8_env && incoherence_fp8_env_requested()) {
        out.status = IncoherenceStatus::Fp8Rejected;
        return out;
    }
    if (!incoherence_is_valid_quant_mode(quant_mode)) {
        out.status = IncoherenceStatus::InvalidInput;
        return out;
    }
    if (weights == nullptr || count == 0u) {
        out.status = IncoherenceStatus::InvalidBlockSize;
        return out;
    }
    if (bits != 2u && bits != 3u && bits != 4u) {
        out.status = IncoherenceStatus::UnsupportedBitWidth;
        return out;
    }

    double sum_sq = 0.0;
    float max_abs = 0.0f;
    for (std::size_t i = 0u; i < count; ++i) {
        if (std::isnan(weights[i])) { out.status = IncoherenceStatus::NaNDetected; return out; }
        if (std::isinf(weights[i])) { out.status = IncoherenceStatus::InfDetected; return out; }
        max_abs = std::max(max_abs, std::fabs(weights[i]));
        sum_sq += static_cast<double>(weights[i]) * static_cast<double>(weights[i]);
    }
    if (max_abs <= kIncoherenceZeroNormEps || sum_sq <= 0.0) {
        out.weights.assign(count, 0.0f);
        out.status = IncoherenceStatus::Ok;
        return out;
    }

    const bool use_gaussian = (quant_mode == IncoherenceQuantMode::GaussianLloydMaxCodebook);
    std::size_t lut_size = 0u;
    const float* lut = incoherence_dequant_detail::select_lut(bits, use_gaussian, lut_size);
    const float scale = use_gaussian
                            ? static_cast<float>(std::sqrt(sum_sq / static_cast<double>(count)))
                            : max_abs;
    if (!std::isfinite(scale) || scale <= kIncoherenceZeroNormEps) {
        out.weights.assign(count, 0.0f);
        out.status = IncoherenceStatus::Ok;
        return out;
    }

    const float inv_scale = 1.0f / scale;
    const bool use_inv_scale = std::isnormal(inv_scale);
    out.weights.resize(count);
    for (std::size_t i = 0u; i < count; ++i) {
        const float norm_w = use_inv_scale ? (weights[i] * inv_scale) : (weights[i] / scale);
        const float deq = lut[incoherence_dequant_detail::nearest_code_index(norm_w, lut, lut_size)] * scale;
        if (!std::isfinite(deq)) {
            out.weights.clear();
            out.status = IncoherenceStatus::InfDetected;
            return out;
        }
        out.weights[i] = deq;
    }
    out.status = IncoherenceStatus::Ok;
    return out;
}

inline double compute_incoherence_mse_f32(const float* a, const float* b, std::size_t count) noexcept {
    if (a == nullptr || b == nullptr || count == 0u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double acc = 0.0;
    for (std::size_t i = 0u; i < count; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return acc / static_cast<double>(count);
}


// Wave s11p76: ExLlamaV3 trellis codebooks, funnel-shift & LMQ cubic companding adapters.
using IncoherenceTrellisLaneMeta = ::strata::gfx1101::ext_wave5::TrellisLaneMeta3Dword;
inline constexpr float kIncoherenceInvSqrt32 = ::strata::gfx1101::ext_wave5::kInvSqrt32;
inline constexpr float kIncoherenceLmqDefaultA = ::strata::gfx1101::ext_wave5::kLmqDefaultA;

[[nodiscard]] constexpr std::uint32_t incoherence_exl3_cb0_bits_w5(std::uint32_t idx) noexcept {
    return ::strata::gfx1101::ext_wave5::exl3_cb0_3inst_bits(idx);
}

[[nodiscard]] constexpr std::uint32_t incoherence_exl3_cb1_mcg_bits_w5(std::uint32_t idx) noexcept {
    return ::strata::gfx1101::ext_wave5::exl3_cb1_mcg_bits(idx);
}

[[nodiscard]] constexpr std::uint32_t incoherence_exl3_cb2_byte_sum_w5(std::uint32_t idx) noexcept {
    return ::strata::gfx1101::ext_wave5::exl3_cb2_mul1_byte_sum(idx);
}

[[nodiscard]] constexpr std::uint32_t incoherence_trellis_funnel_shift_r_w5(
    std::uint32_t lo,
    std::uint32_t hi,
    int shift) noexcept {
    return ::strata::gfx1101::ext_wave5::funnel_shift_r(lo, hi, shift);
}

template <int Bits>
[[nodiscard]] inline int incoherence_lmq_cubic_encode_w5(
    float x_norm,
    float a = kIncoherenceLmqDefaultA) noexcept {
    const ::strata::gfx1101::ext_wave5::LmqCubic<Bits> codec(a);
    return codec.encode(x_norm);
}

template <int Bits>
[[nodiscard]] constexpr float incoherence_lmq_cubic_decode_w5(
    int q,
    float a = kIncoherenceLmqDefaultA) noexcept {
    const ::strata::gfx1101::ext_wave5::LmqCubic<Bits> codec(a);
    return codec.decode(q);
}

}  // namespace strata::core
