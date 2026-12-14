// SPDX-License-Identifier: MIT
// TurboQuant (ICLR 2026) + UltraQuant + StreamingLLM Attention-Sink Asymmetric Hadamard KV Codec.
// STRATA_KV_FP8=0 invariant; dynamic env toggle STRATA_TURBOQUANT_KV (default OFF).
#pragma once

#include "sota_common_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::core {

inline constexpr const char* kTurboQuantKvEnvVar = "STRATA_TURBOQUANT_KV";
inline constexpr const char* kKvRotatedQ4EnvVar = "STRATA_KV_ROTATED_Q4";
inline constexpr const char* kKvFp8EnvVar = "STRATA_KV_FP8";
inline constexpr uint64_t kDefaultRademacherSeed = 0x545552424F515631ULL;
inline constexpr float kZeroNormEpsilon = 1e-12f;

inline bool parse_env_flag_true(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return false;
  const std::string_view sv(raw);
  return sv == "1" || sota_common::ascii_iequals(sv, "true") ||
         sota_common::ascii_iequals(sv, "on") || sota_common::ascii_iequals(sv, "yes");
}

inline bool parse_env_flag_explicit_false(const char* raw) noexcept {
  if (!raw || raw[0] == '\0') return true;
  const std::string_view sv(raw);
  return sv == "0" || sota_common::ascii_iequals(sv, "false") ||
         sota_common::ascii_iequals(sv, "off") || sota_common::ascii_iequals(sv, "no");
}

inline bool turboquant_kv_enabled() noexcept {
  return sota_common::env_flag_enabled(kTurboQuantKvEnvVar);
}

inline bool kv_rotated_q4_enabled() noexcept {
  return !sota_common::runtime_invariants_violated() &&
         sota_common::env_flag_enabled(kKvRotatedQ4EnvVar);
}

inline bool kv_fp8_env_requested() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return false;
#else
  return !parse_env_flag_explicit_false(std::getenv(kKvFp8EnvVar));
#endif
}

enum class KvQuantFormat : uint8_t {
  FP16 = 0,
  FP32 = 1,
  Q8_0 = 2,
  LLOYD_MAX_3BIT = 3,
  LLOYD_MAX_4BIT = 4,
  FP8_E4M3_FORBIDDEN = 5,
  FP8_E5M2_FORBIDDEN = 6,
};

constexpr bool is_fp8_format(KvQuantFormat fmt) noexcept {
  return fmt == KvQuantFormat::FP8_E4M3_FORBIDDEN || fmt == KvQuantFormat::FP8_E5M2_FORBIDDEN;
}

constexpr bool is_allowed_kv_format(KvQuantFormat fmt) noexcept {
  return !is_fp8_format(fmt) &&
         (fmt == KvQuantFormat::FP16 || fmt == KvQuantFormat::FP32 ||
          fmt == KvQuantFormat::Q8_0 || fmt == KvQuantFormat::LLOYD_MAX_3BIT ||
          fmt == KvQuantFormat::LLOYD_MAX_4BIT);
}

inline bool validate_no_fp8(KvQuantFormat fmt, bool check_env = true) noexcept {
  return is_allowed_kv_format(fmt) && !(check_env && kv_fp8_env_requested());
}

inline uint16_t float_to_fp16(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 128) return static_cast<uint16_t>(sign | (mant == 0 ? 0x7C00u : (0x7E00u | (mant >> 13))));
  if (exp > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp < -14) {
    if (exp < -24) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    return static_cast<uint16_t>(sign | ((mant + (1u << (shift - 1u))) >> shift));
  }

  const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  const uint32_t h_mant = (mant + 0xFFFu + ((mant >> 13) & 1u)) >> 13;
  if (h_mant == 0x400u) return static_cast<uint16_t>(sign | (exp == 15 ? 0x7BFFu : (h_exp + 0x400u)));
  return static_cast<uint16_t>(sign | h_exp | (h_mant & 0x3FFu));
}

inline float fp16_to_float(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;

  if (exp == 0) {
    if (mant == 0) return std::bit_cast<float>(sign);
    int32_t e = -14;
    while ((mant & 0x400u) == 0) { mant <<= 1; --e; }
    return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x3FFu) << 13));
  }
  if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
  return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

constexpr bool is_power_of_two(int n) noexcept { return n > 0 && (n & (n - 1)) == 0; }
constexpr bool is_supported_head_dim(int dim) noexcept { return dim == 64 || dim == 128 || dim == 256; }

constexpr float rademacher_sign(int index, uint64_t seed = kDefaultRademacherSeed) noexcept {
  uint64_t z = seed + (static_cast<uint64_t>(static_cast<uint32_t>(index)) + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z ^= (z >> 31);
  return (z & 1ULL) == 0ULL ? 1.0f : -1.0f;
}

inline bool apply_rademacher_inplace(float* x, int dim, uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!x || !is_power_of_two(dim)) return false;
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) return false;
  }
  for (int i = 0; i < dim; ++i) x[i] *= rademacher_sign(i, seed);
  return true;
}

inline bool fwht_inplace(float* x, int dim) noexcept {
  if (!x || dim < 2 || !is_power_of_two(dim)) return false;
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) return false;
  }
  const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
  if (dim == 2) {
    const float u = x[0], v = x[1];
    x[0] = (u + v) * inv_sqrt_dim;
    x[1] = (u - v) * inv_sqrt_dim;
    return std::isfinite(x[0]) && std::isfinite(x[1]);
  }
  // Fused radix-4 stages (len = 1 and len = 2) for head_dim = 64, 128, 256.
  for (int i = 0; i < dim; i += 4) {
    const float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
    const float a0 = x0 + x1, a1 = x0 - x1;
    const float a2 = x2 + x3, a3 = x2 - x3;
    x[i + 0] = a0 + a2;
    x[i + 1] = a1 + a3;
    x[i + 2] = a0 - a2;
    x[i + 3] = a1 - a3;
  }
  for (int len = 4; len < dim; len <<= 1) {
    const int step = len << 1;
    const bool is_last = (step == dim);
    for (int i = 0; i < dim; i += step) {
      float* a = x + i;
      float* b = a + len;
      if (is_last) {
        for (int j = 0; j < len; j += 4) {
          const float u0 = a[j + 0], v0 = b[j + 0];
          const float u1 = a[j + 1], v1 = b[j + 1];
          const float u2 = a[j + 2], v2 = b[j + 2];
          const float u3 = a[j + 3], v3 = b[j + 3];
          a[j + 0] = (u0 + v0) * inv_sqrt_dim;
          b[j + 0] = (u0 - v0) * inv_sqrt_dim;
          a[j + 1] = (u1 + v1) * inv_sqrt_dim;
          b[j + 1] = (u1 - v1) * inv_sqrt_dim;
          a[j + 2] = (u2 + v2) * inv_sqrt_dim;
          b[j + 2] = (u2 - v2) * inv_sqrt_dim;
          a[j + 3] = (u3 + v3) * inv_sqrt_dim;
          b[j + 3] = (u3 - v3) * inv_sqrt_dim;
        }
      } else {
        for (int j = 0; j < len; j += 4) {
          const float u0 = a[j + 0], v0 = b[j + 0];
          const float u1 = a[j + 1], v1 = b[j + 1];
          const float u2 = a[j + 2], v2 = b[j + 2];
          const float u3 = a[j + 3], v3 = b[j + 3];
          a[j + 0] = u0 + v0;
          b[j + 0] = u0 - v0;
          a[j + 1] = u1 + v1;
          b[j + 1] = u1 - v1;
          a[j + 2] = u2 + v2;
          b[j + 2] = u2 - v2;
          a[j + 3] = u3 + v3;
          b[j + 3] = u3 - v3;
        }
      }
    }
  }
  if (dim == 4) {
    for (int i = 0; i < 4; ++i) x[i] *= inv_sqrt_dim;
  }
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) return false;
  }
  return true;
}

inline bool rht_forward_inplace(float* x, int dim, uint64_t seed = kDefaultRademacherSeed) noexcept {
  return apply_rademacher_inplace(x, dim, seed) && fwht_inplace(x, dim);
}

inline bool rht_inverse_inplace(float* x, int dim, uint64_t seed = kDefaultRademacherSeed) noexcept {
  return fwht_inplace(x, dim) && apply_rademacher_inplace(x, dim, seed);
}

inline constexpr std::array<float, 8> kLloydMax3BitCentroids = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f,
};

inline constexpr std::array<float, 7> kLloydMax3BitThresholds = {
    -1.747928f, -1.049957f, -0.500550f, 0.0f,
     0.500550f,  1.049957f,  1.747928f,
};

inline constexpr std::array<float, 16> kLloydMax4BitCentroids = {
    -2.732593f, -2.069017f, -1.618049f, -1.256225f,
    -0.942343f, -0.656757f, -0.388051f, -0.128399f,
     0.128399f,  0.388051f,  0.656757f,  0.942343f,
     1.256225f,  1.618049f,  2.069017f,  2.732593f,
};

inline constexpr std::array<float, 15> kLloydMax4BitThresholds = {
    -2.400805f, -1.843533f, -1.437137f, -1.099284f,
    -0.799550f, -0.522404f, -0.258225f,  0.0f,
     0.258225f,  0.522404f,  0.799550f,  1.099284f,
     1.437137f,  1.843533f,  2.400805f,
};

constexpr uint8_t quantize_scalar_lloyd_3bit(float z) noexcept {
  uint8_t idx = 0;
  for (std::size_t i = 0; i < kLloydMax3BitThresholds.size() && z >= kLloydMax3BitThresholds[i]; ++i) {
    idx = static_cast<uint8_t>(i + 1);
  }
  return idx;
}

constexpr uint8_t quantize_scalar_lloyd_4bit(float z) noexcept {
  // Exact 4-step binary search over 15 monotonically increasing Lloyd-Max thresholds.
  std::size_t lo = 0;
  std::size_t hi = kLloydMax4BitThresholds.size();
  while (lo < hi) {
    const std::size_t mid = lo + ((hi - lo) >> 1u);
    if (z >= kLloydMax4BitThresholds[mid]) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint8_t>(lo);
}

constexpr std::size_t packed_v_payload_bytes(int dim, int bits) noexcept {
  if (dim <= 0) return 0;
  if (bits == 3) return (static_cast<std::size_t>(dim) / 8u) * 3u;
  if (bits == 4) return static_cast<std::size_t>(dim) / 2u;
  return 0;
}

inline void pack_8x3bit(const uint8_t in[8], uint8_t out[3]) noexcept {
  uint32_t w = 0u;
  for (int i = 0; i < 8; ++i) w |= (static_cast<uint32_t>(in[i] & 0x7u) << (i * 3));
  out[0] = static_cast<uint8_t>(w & 0xFFu);
  out[1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
  out[2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
}

inline void unpack_8x3bit(const uint8_t in[3], uint8_t out[8]) noexcept {
  const uint32_t w = static_cast<uint32_t>(in[0]) | (static_cast<uint32_t>(in[1]) << 8) |
                     (static_cast<uint32_t>(in[2]) << 16);
  for (int i = 0; i < 8; ++i) out[i] = static_cast<uint8_t>((w >> (i * 3)) & 0x7u);
}

constexpr uint8_t pack_2x4bit(uint8_t lo, uint8_t hi) noexcept {
  return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

constexpr void unpack_2x4bit(uint8_t packed, uint8_t& lo, uint8_t& hi) noexcept {
  lo = static_cast<uint8_t>(packed & 0x0Fu);
  hi = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}

struct QuantizedKeyQ8 {
  int dim = 0;
  float scale_f32 = 0.0f;
  uint16_t scale_f16 = 0;
  std::vector<int8_t> data;

  std::size_t storage_bytes(bool use_fp16_scale = true) const noexcept {
    return data.size() * sizeof(int8_t) + (use_fp16_scale ? sizeof(uint16_t) : sizeof(float));
  }
};

inline bool quantize_k_rotated_q8(const float* k_in, int dim,
                                  int8_t* out_q8, float* out_scale_f32,
                                  uint16_t* out_scale_f16 = nullptr,
                                  uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!k_in || !out_q8 || !out_scale_f32 || !is_power_of_two(dim) || dim < 2) return false;

  std::vector<float> rot(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(k_in[i])) return false;
    rot[static_cast<std::size_t>(i)] = k_in[i];
  }
  if (!rht_forward_inplace(rot.data(), dim, seed)) return false;

  float max_abs = 0.0f;
  for (float v : rot) max_abs = std::max(max_abs, std::fabs(v));

  if (!std::isfinite(max_abs) || max_abs <= kZeroNormEpsilon) {
    *out_scale_f32 = 0.0f;
    if (out_scale_f16) *out_scale_f16 = 0;
    std::memset(out_q8, 0, static_cast<std::size_t>(dim));
    return true;
  }

  const float scale = max_abs / 127.0f;
  const float inv_scale = 127.0f / max_abs;
  *out_scale_f32 = scale;
  if (out_scale_f16) *out_scale_f16 = float_to_fp16(scale);
  for (int i = 0; i < dim; ++i) {
    out_q8[i] = static_cast<int8_t>(std::clamp(static_cast<int>(std::lround(rot[static_cast<std::size_t>(i)] * inv_scale)), -127, 127));
  }
  return true;
}

inline bool quantize_k_rotated_q8(const float* k_in, int dim,
                                  QuantizedKeyQ8& out,
                                  uint64_t seed = kDefaultRademacherSeed) {
  if (!is_power_of_two(dim) || dim < 2) return false;
  out.dim = dim;
  out.data.resize(static_cast<std::size_t>(dim));
  return quantize_k_rotated_q8(k_in, dim, out.data.data(), &out.scale_f32, &out.scale_f16, seed);
}

inline bool dequantize_k_rotated_q8(const int8_t* k_q8, float scale, int dim,
                                    float* out_k, bool inverse_rotate = true,
                                    uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!k_q8 || !out_k || !is_power_of_two(dim) || dim < 2 || !std::isfinite(scale) || scale < 0.0f) return false;
  if (scale <= kZeroNormEpsilon) {
    std::fill(out_k, out_k + dim, 0.0f);
    return true;
  }
  for (int i = 0; i < dim; ++i) {
    const float v = static_cast<float>(k_q8[i]) * scale;
    if (!std::isfinite(v)) return false;
    out_k[i] = v;
  }
  return inverse_rotate ? rht_inverse_inplace(out_k, dim, seed) : true;
}

inline bool dot_rotated_q8_f32_checked(const float* q_rotated, const int8_t* k_rot_q8,
                                       float k_scale, int dim, float& out_dot) noexcept {
  out_dot = 0.0f;
  if (!q_rotated || !k_rot_q8 || dim <= 0 || !std::isfinite(k_scale) || k_scale < 0.0f) return false;
  if (k_scale <= kZeroNormEpsilon) {
    for (int i = 0; i < dim; ++i) {
      if (!std::isfinite(q_rotated[i])) return false;
    }
    return true;
  }
  double acc = 0.0;
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(q_rotated[i])) return false;
    acc += static_cast<double>(q_rotated[i]) * static_cast<double>(k_rot_q8[i]);
  }
  const float result = static_cast<float>(acc * static_cast<double>(k_scale));
  if (!std::isfinite(result)) return false;
  out_dot = result;
  return true;
}

inline float dot_rotated_q8_f32(const float* q_rotated, const int8_t* k_rot_q8,
                                float k_scale, int dim) noexcept {
  float out = 0.0f;
  return dot_rotated_q8_f32_checked(q_rotated, k_rot_q8, k_scale, dim, out) ? out : 0.0f;
}

struct QuantizedValuePacked {
  int dim = 0;
  int bits = 3;
  int group_size = 0;
  std::vector<float> group_scales_f32;
  std::vector<uint16_t> group_scales_f16;
  std::vector<uint8_t> packed;

  std::size_t storage_bytes(bool use_fp16_scale = true) const noexcept {
    return packed.size() +
           (use_fp16_scale ? (group_scales_f16.size() * sizeof(uint16_t))
                           : (group_scales_f32.size() * sizeof(float)));
  }
};

inline bool quantize_v_rotated_lloyd(const float* v_in, int dim, int bits,
                                     int group_size, QuantizedValuePacked& out,
                                     uint64_t seed = kDefaultRademacherSeed) {
  if (!v_in || !is_power_of_two(dim) || dim < 8 || (bits != 3 && bits != 4)) return false;
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) return false;

  std::vector<float> rot(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(v_in[i])) return false;
    rot[static_cast<std::size_t>(i)] = v_in[i];
  }
  if (!rht_forward_inplace(rot.data(), dim, seed)) return false;

  const int num_groups = dim / eff_group;
  out.dim = dim;
  out.bits = bits;
  out.group_size = eff_group;
  out.group_scales_f32.assign(static_cast<std::size_t>(num_groups), 0.0f);
  out.group_scales_f16.assign(static_cast<std::size_t>(num_groups), 0);
  out.packed.assign(packed_v_payload_bytes(dim, bits), 0);
  std::vector<uint8_t> indices(static_cast<std::size_t>(dim), 0);

  for (int g = 0; g < num_groups; ++g) {
    const int base = g * eff_group;
    double sum_sq = 0.0;
    for (int i = 0; i < eff_group; ++i) {
      const double val = static_cast<double>(rot[static_cast<std::size_t>(base + i)]);
      sum_sq += val * val;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(eff_group)));
    if (!std::isfinite(rms) || rms <= kZeroNormEpsilon) continue;

    out.group_scales_f32[static_cast<std::size_t>(g)] = rms;
    out.group_scales_f16[static_cast<std::size_t>(g)] = float_to_fp16(rms);
    const float inv_rms = 1.0f / rms;
    for (int i = 0; i < eff_group; ++i) {
      const float z = rot[static_cast<std::size_t>(base + i)] * inv_rms;
      indices[static_cast<std::size_t>(base + i)] =
          (bits == 3) ? quantize_scalar_lloyd_3bit(z) : quantize_scalar_lloyd_4bit(z);
    }
  }

  std::size_t byte_pos = 0;
  if (bits == 3) {
    for (int i = 0; i < dim; i += 8, byte_pos += 3) {
      pack_8x3bit(&indices[static_cast<std::size_t>(i)], &out.packed[byte_pos]);
    }
  } else {
    for (int i = 0; i < dim; i += 2) {
      out.packed[byte_pos++] = pack_2x4bit(indices[static_cast<std::size_t>(i)],
                                           indices[static_cast<std::size_t>(i + 1)]);
    }
  }
  return true;
}

inline bool dequant_v_packed(const uint8_t* packed, const float* group_scales,
                             int dim, int bits, int group_size, float* out_v,
                             bool inverse_rotate = true,
                             uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!packed || !group_scales || !out_v || !is_power_of_two(dim) || dim < 8 || (bits != 3 && bits != 4)) return false;
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) return false;
  const int num_groups = dim / eff_group;
  for (int g = 0; g < num_groups; ++g) {
    if (!std::isfinite(group_scales[g]) || group_scales[g] < 0.0f) return false;
  }

  std::size_t byte_pos = 0;
  if (bits == 3) {
    uint8_t idx[8];
    for (int i = 0; i < dim; i += 8, byte_pos += 3) {
      unpack_8x3bit(&packed[byte_pos], idx);
      for (int k = 0; k < 8; ++k) {
        const float scale = group_scales[(i + k) / eff_group];
        const float v = (scale <= kZeroNormEpsilon) ? 0.0f : (kLloydMax3BitCentroids[idx[k]] * scale);
        if (!std::isfinite(v)) return false;
        out_v[i + k] = v;
      }
    }
  } else {
    for (int i = 0; i < dim; i += 2) {
      uint8_t lo = 0, hi = 0;
      unpack_2x4bit(packed[byte_pos++], lo, hi);
      const float s0 = group_scales[i / eff_group], s1 = group_scales[(i + 1) / eff_group];
      const float v0 = (s0 <= kZeroNormEpsilon) ? 0.0f : (kLloydMax4BitCentroids[lo] * s0);
      const float v1 = (s1 <= kZeroNormEpsilon) ? 0.0f : (kLloydMax4BitCentroids[hi] * s1);
      if (!std::isfinite(v0) || !std::isfinite(v1)) return false;
      out_v[i] = v0;
      out_v[i + 1] = v1;
    }
  }
  return inverse_rotate ? rht_inverse_inplace(out_v, dim, seed) : true;
}

inline bool dequant_v_packed_f16(const uint8_t* packed, const uint16_t* group_scales_f16,
                                 int dim, int bits, int group_size, float* out_v,
                                 bool inverse_rotate = true,
                                 uint64_t seed = kDefaultRademacherSeed) {
  if (!group_scales_f16 || !is_power_of_two(dim) || dim < 8) return false;
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) return false;
  const int num_groups = dim / eff_group;
  std::vector<float> scales_f32(static_cast<std::size_t>(num_groups));
  for (int g = 0; g < num_groups; ++g) scales_f32[static_cast<std::size_t>(g)] = fp16_to_float(group_scales_f16[g]);
  return dequant_v_packed(packed, scales_f32.data(), dim, bits, eff_group, out_v, inverse_rotate, seed);
}

inline bool dequant_v_packed(const QuantizedValuePacked& qv, float* out_v,
                             bool use_fp16_scales = false,
                             bool inverse_rotate = true,
                             uint64_t seed = kDefaultRademacherSeed) {
  if (!is_power_of_two(qv.dim) || qv.dim < 8 || (qv.bits != 3 && qv.bits != 4)) return false;
  const int eff_group = (qv.group_size <= 0) ? qv.dim : qv.group_size;
  if (eff_group < 8 || (qv.dim % eff_group) != 0) return false;
  const std::size_t expected_groups = static_cast<std::size_t>(qv.dim / eff_group);
  if (qv.packed.size() < packed_v_payload_bytes(qv.dim, qv.bits)) return false;
  if (use_fp16_scales) {
    return qv.group_scales_f16.size() >= expected_groups &&
           dequant_v_packed_f16(qv.packed.data(), qv.group_scales_f16.data(), qv.dim, qv.bits, eff_group, out_v, inverse_rotate, seed);
  }
  return qv.group_scales_f32.size() >= expected_groups &&
         dequant_v_packed(qv.packed.data(), qv.group_scales_f32.data(), qv.dim, qv.bits, eff_group, out_v, inverse_rotate, seed);
}

enum class KvTokenTier : uint8_t {
  SINK_UNCOMPRESSED = 0,
  MIDDLE_TURBOQUANT = 1,
  RECENT_UNCOMPRESSED = 2,
};

struct KvMemoryCompressionStats {
  uint64_t fp16_baseline_bytes = 0;
  uint64_t turboquant_total_bytes = 0;
  uint32_t sink_token_count = 0;
  uint32_t middle_compressed_count = 0;
  uint32_t recent_token_count = 0;
  double compression_ratio = 1.0;
  double byte_reduction_fraction = 0.0;
};

struct TurboQuantTierPolicy {
  uint32_t sink_tokens = 8;
  uint32_t recent_window = 128;
  KvQuantFormat uncompressed_format = KvQuantFormat::FP16;
  KvQuantFormat key_format = KvQuantFormat::Q8_0;
  KvQuantFormat value_format = KvQuantFormat::LLOYD_MAX_3BIT;
  uint32_t v_group_size = 0;
  bool use_fp16_scales = true;

  bool is_valid(bool check_fp8_env = true) const noexcept {
    return validate_no_fp8(uncompressed_format, check_fp8_env) &&
           validate_no_fp8(key_format, check_fp8_env) &&
           validate_no_fp8(value_format, check_fp8_env) &&
           (uncompressed_format == KvQuantFormat::FP16 || uncompressed_format == KvQuantFormat::FP32) &&
           key_format == KvQuantFormat::Q8_0 &&
           (value_format == KvQuantFormat::LLOYD_MAX_3BIT || value_format == KvQuantFormat::LLOYD_MAX_4BIT);
  }

  KvTokenTier classify_token(uint32_t token_pos, uint32_t total_tokens) const noexcept {
    if (token_pos < sink_tokens) return KvTokenTier::SINK_UNCOMPRESSED;
    if (total_tokens <= recent_window || token_pos >= (total_tokens - recent_window)) {
      return KvTokenTier::RECENT_UNCOMPRESSED;
    }
    return KvTokenTier::MIDDLE_TURBOQUANT;
  }

  bool should_compress(uint32_t token_pos, uint32_t total_tokens) const noexcept {
    return classify_token(token_pos, total_tokens) == KvTokenTier::MIDDLE_TURBOQUANT;
  }

  uint64_t uncompressed_kv_bytes_per_head(uint32_t head_dim) const noexcept {
    return 2ULL * static_cast<uint64_t>(head_dim) * (uncompressed_format == KvQuantFormat::FP32 ? 4ULL : 2ULL);
  }

  uint64_t compressed_kv_bytes_per_head(uint32_t head_dim) const noexcept {
    if (head_dim == 0) return 0ULL;
    const uint64_t scale_bytes = use_fp16_scales ? 2ULL : 4ULL;
    const int v_bits = (value_format == KvQuantFormat::LLOYD_MAX_3BIT) ? 3 : 4;
    const uint32_t eff_group = (v_group_size == 0 || v_group_size > head_dim || (head_dim % v_group_size) != 0)
                                   ? head_dim : v_group_size;
    return static_cast<uint64_t>(head_dim) + scale_bytes +
           static_cast<uint64_t>(packed_v_payload_bytes(static_cast<int>(head_dim), v_bits)) +
           static_cast<uint64_t>(head_dim / eff_group) * scale_bytes;
  }

  KvMemoryCompressionStats compute_memory_stats(uint32_t total_tokens, uint32_t head_dim,
                                                uint32_t num_kv_heads = 1,
                                                uint32_t num_layers = 1) const noexcept {
    KvMemoryCompressionStats stats{};
    if (total_tokens == 0 || head_dim == 0 || num_kv_heads == 0 || num_layers == 0 || !is_valid(false)) return stats;

    const uint32_t actual_sink = std::min(sink_tokens, total_tokens);
    const uint32_t remaining = total_tokens - actual_sink;
    const uint32_t actual_recent = std::min(recent_window, remaining);
    const uint32_t actual_middle = remaining - actual_recent;

    stats.sink_token_count = actual_sink;
    stats.recent_token_count = actual_recent;
    stats.middle_compressed_count = actual_middle;

    const uint64_t heads_total = static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(num_layers);
    stats.fp16_baseline_bytes = static_cast<uint64_t>(total_tokens) * (4ULL * static_cast<uint64_t>(head_dim)) * heads_total;
    stats.turboquant_total_bytes =
        (static_cast<uint64_t>(actual_sink + actual_recent) * uncompressed_kv_bytes_per_head(head_dim) +
         static_cast<uint64_t>(actual_middle) * compressed_kv_bytes_per_head(head_dim)) * heads_total;

    if (stats.turboquant_total_bytes > 0) {
      stats.compression_ratio = static_cast<double>(stats.fp16_baseline_bytes) /
                                static_cast<double>(stats.turboquant_total_bytes);
      stats.byte_reduction_fraction = 1.0 - (static_cast<double>(stats.turboquant_total_bytes) /
                                             static_cast<double>(stats.fp16_baseline_bytes));
    }
    return stats;
  }
};


// ============================================================================
// Rotated Q4 KV Quantization (STRATA_KV_ROTATED_Q4, head_dim = 64, 128, 256)
// ============================================================================

struct QuantizedKvRotatedQ4 {
  int dim = 0;
  int group_size = 32;
  uint64_t seed = kDefaultRademacherSeed;
  std::vector<float> group_scales_f32;
  std::vector<uint16_t> group_scales_f16;
  std::vector<uint8_t> packed;  // dim / 2 bytes (2x4-bit nibbles per byte)

  std::size_t storage_bytes(bool use_fp16_scales = true) const noexcept {
    return packed.size() +
           (use_fp16_scales ? (group_scales_f16.size() * sizeof(uint16_t))
                            : (group_scales_f32.size() * sizeof(float)));
  }
};

struct RotatedQ4ErrorBounds {
  double nmse = 0.0;
  double cosine_similarity = 1.0;
  double max_abs_error = 0.0;
  double estimated_kld_upper_bound = 0.0;
  bool within_kld_budget = true;  // KLD <= 0.006 & cosine >= 0.992
};

inline bool quantize_rotated_q4(const float* in, int dim, int group_size,
                                QuantizedKvRotatedQ4& out,
                                uint64_t seed = kDefaultRademacherSeed,
                                bool enforce_no_fp8_env = true) {
  if (enforce_no_fp8_env && kv_fp8_env_requested()) return false;
  if (!in || !is_supported_head_dim(dim)) return false;
  const int eff_group = (group_size <= 0) ? ((dim >= 64) ? 32 : dim) : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) return false;

  std::array<float, 256> rot{};
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(in[i])) return false;
    rot[static_cast<std::size_t>(i)] = in[i];
  }
  if (!rht_forward_inplace(rot.data(), dim, seed)) return false;

  const int num_groups = dim / eff_group;
  out.dim = dim;
  out.group_size = eff_group;
  out.seed = seed;
  out.group_scales_f32.assign(static_cast<std::size_t>(num_groups), 0.0f);
  out.group_scales_f16.assign(static_cast<std::size_t>(num_groups), 0);
  out.packed.assign(static_cast<std::size_t>(dim / 2), 0u);

  for (int g = 0; g < num_groups; ++g) {
    const int base = g * eff_group;
    double sum_sq = 0.0;
    for (int i = 0; i < eff_group; ++i) {
      const double v = static_cast<double>(rot[static_cast<std::size_t>(base + i)]);
      sum_sq += v * v;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(eff_group)));
    if (!std::isfinite(rms) || rms <= kZeroNormEpsilon) continue;

    out.group_scales_f32[static_cast<std::size_t>(g)] = rms;
    out.group_scales_f16[static_cast<std::size_t>(g)] = float_to_fp16(rms);
    const float inv_rms = 1.0f / rms;
    for (int i = 0; i < eff_group; i += 2) {
      const uint8_t lo = quantize_scalar_lloyd_4bit(rot[static_cast<std::size_t>(base + i)] * inv_rms);
      const uint8_t hi = quantize_scalar_lloyd_4bit(rot[static_cast<std::size_t>(base + i + 1)] * inv_rms);
      out.packed[static_cast<std::size_t>((base + i) >> 1)] = pack_2x4bit(lo, hi);
    }
  }
  return true;
}

inline bool dequantize_rotated_q4(const QuantizedKvRotatedQ4& q, float* out,
                                  bool use_fp16_scales = true,
                                  bool inverse_rotate = true) noexcept {
  if (!out || !is_supported_head_dim(q.dim)) return false;
  const int eff_group = (q.group_size <= 0) ? q.dim : q.group_size;
  if (eff_group < 8 || (q.dim % eff_group) != 0) return false;
  const std::size_t num_groups = static_cast<std::size_t>(q.dim / eff_group);
  if (q.packed.size() < static_cast<std::size_t>(q.dim / 2)) return false;
  if (use_fp16_scales ? (q.group_scales_f16.size() < num_groups)
                      : (q.group_scales_f32.size() < num_groups)) {
    return false;
  }

  for (std::size_t g = 0; g < num_groups; ++g) {
    const float scale = use_fp16_scales ? fp16_to_float(q.group_scales_f16[g]) : q.group_scales_f32[g];
    if (!std::isfinite(scale) || scale < 0.0f) return false;
    const int base = static_cast<int>(g) * eff_group;
    if (scale <= kZeroNormEpsilon) {
      for (int i = 0; i < eff_group; ++i) out[base + i] = 0.0f;
      continue;
    }
    for (int i = 0; i < eff_group; i += 2) {
      uint8_t lo = 0, hi = 0;
      unpack_2x4bit(q.packed[static_cast<std::size_t>((base + i) >> 1)], lo, hi);
      const float v0 = kLloydMax4BitCentroids[lo] * scale;
      const float v1 = kLloydMax4BitCentroids[hi] * scale;
      if (!std::isfinite(v0) || !std::isfinite(v1)) return false;
      out[base + i] = v0;
      out[base + i + 1] = v1;
    }
  }
  return inverse_rotate ? rht_inverse_inplace(out, q.dim, q.seed) : true;
}

inline bool dot_rotated_q4_f32_checked(const float* q_rotated,
                                       const QuantizedKvRotatedQ4& k_rot_q4,
                                       float& out_dot,
                                       bool use_fp16_scales = true) noexcept {
  out_dot = 0.0f;
  if (!q_rotated || !is_supported_head_dim(k_rot_q4.dim)) return false;
  const int eff_group = (k_rot_q4.group_size <= 0) ? k_rot_q4.dim : k_rot_q4.group_size;
  if (eff_group < 8 || (k_rot_q4.dim % eff_group) != 0) return false;
  const std::size_t num_groups = static_cast<std::size_t>(k_rot_q4.dim / eff_group);
  if (k_rot_q4.packed.size() < static_cast<std::size_t>(k_rot_q4.dim / 2)) return false;
  if (use_fp16_scales ? (k_rot_q4.group_scales_f16.size() < num_groups)
                      : (k_rot_q4.group_scales_f32.size() < num_groups)) {
    return false;
  }

  double total = 0.0;
  for (std::size_t g = 0; g < num_groups; ++g) {
    const float scale = use_fp16_scales ? fp16_to_float(k_rot_q4.group_scales_f16[g])
                                        : k_rot_q4.group_scales_f32[g];
    if (!std::isfinite(scale) || scale < 0.0f) return false;
    const int base = static_cast<int>(g) * eff_group;
    double gacc = 0.0;
    for (int i = 0; i < eff_group; i += 2) {
      const float q0 = q_rotated[base + i];
      const float q1 = q_rotated[base + i + 1];
      if (!std::isfinite(q0) || !std::isfinite(q1)) return false;
      if (scale <= kZeroNormEpsilon) continue;
      uint8_t lo = 0, hi = 0;
      unpack_2x4bit(k_rot_q4.packed[static_cast<std::size_t>((base + i) >> 1)], lo, hi);
      gacc += static_cast<double>(q0) * static_cast<double>(kLloydMax4BitCentroids[lo]) +
              static_cast<double>(q1) * static_cast<double>(kLloydMax4BitCentroids[hi]);
    }
    total += gacc * static_cast<double>(scale);
  }
  const float result = static_cast<float>(total);
  if (!std::isfinite(result)) return false;
  out_dot = result;
  return true;
}

inline RotatedQ4ErrorBounds evaluate_rotated_q4_roundtrip(const float* ref,
                                                          const float* approx,
                                                          int dim) noexcept {
  RotatedQ4ErrorBounds b{};
  if (!ref || !approx || dim <= 0) {
    b.within_kld_budget = false;
    return b;
  }
  double err_sq = 0.0, ref_sq = 0.0, app_sq = 0.0, dot = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double a = static_cast<double>(approx[i]);
    if (!std::isfinite(r) || !std::isfinite(a)) {
      b.nmse = std::numeric_limits<double>::infinity();
      b.cosine_similarity = 0.0;
      b.max_abs_error = std::numeric_limits<double>::infinity();
      b.estimated_kld_upper_bound = std::numeric_limits<double>::infinity();
      b.within_kld_budget = false;
      return b;
    }
    const double d = r - a;
    b.max_abs_error = std::max(b.max_abs_error, std::fabs(d));
    err_sq += d * d;
    ref_sq += r * r;
    app_sq += a * a;
    dot += r * a;
  }
  b.nmse = (ref_sq > 1e-12) ? (err_sq / ref_sq) : err_sq;
  const double denom = std::sqrt(ref_sq) * std::sqrt(app_sq);
  b.cosine_similarity = (denom > 1e-12) ? (dot / denom) : 1.0;
  // For unit-scaled attention logits z = (q . k) / sqrt(d), E[(delta z)^2] = NMSE / 2 -> KLD <= 0.5 * NMSE.
  b.estimated_kld_upper_bound = 0.5 * b.nmse;
  b.within_kld_budget = (b.nmse <= 0.012 && b.cosine_similarity >= 0.992 &&
                         b.estimated_kld_upper_bound <= 0.006);
  return b;
}

}  // namespace strata::core
