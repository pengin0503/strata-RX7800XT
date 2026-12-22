#pragma once
// engine/include/strata/core/wave32_warp_fused_norm_quant.hpp
//
// Pack 27 Lane 9 — Wave 9 Novel Hybrid #19 (100% Model-Agnostic & Future-Proof):
// Hardware-specialized fused RMSNorm + per-group activation quantization
// (Q8_1 / symmetric int8 activation ONLY; NEVER STRATA_HC_Q8, NEVER STRATA_KV_FP8)
// tile & DPP/warp-shuffle reduction planner + host reference row kernel.
//
// Targets:
//   1. AMD RX 7800 XT (gfx1101): Wave32 DPP row-shfl, 64 KiB LDS, 60 CUs.
//   2. NVIDIA RTX 3060 (sm_86):  Warp32 __shfl_xor_sync, 48 KiB SMEM, 28 SMs.
//   3. Ryzen 7 9700X (Zen 5):    AVX-512 fallback, 64B cache line, 8 cores.
//
// Invariants:
//   - Dynamic env toggle STRATA_WAVE32_FUSED_NORM_QUANT (default OFF, NEVER cached).
//   - Fail-closed guards: STRATA_HC_Q8=0, STRATA_KV_FP8=0, 0-SSD PASS.
//   - Unique symbol prefix: Wave32FusedNormQuant* (zero ODR collisions).

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#endif

namespace strata::core {

inline constexpr const char* kWave32FusedNormQuantEnvVar = "STRATA_WAVE32_FUSED_NORM_QUANT";
inline constexpr std::uint32_t kWave32FusedNormQuantMetaBytes = 4u;  // Q8_1 (f16 d + f16 s) or SymInt8 (f32 d)
inline constexpr std::uint32_t kWave32FusedNormQuantRx7800XtSoftLds = 48u * 1024u;
inline constexpr std::uint32_t kWave32FusedNormQuantRtx3060SoftSmem = 32u * 1024u;
inline constexpr std::uint32_t kWave32FusedNormQuantZen5Avx512Lanes = 16u;

// Dynamic runtime env toggle (default OFF; NEVER static-const cached).
// Fails closed if any global Strata invariant (HC_Q8=0, KV_FP8=0, 0-SSD PASS) is violated.
inline bool wave32_fused_norm_quant_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return false;
#else
  if (sota_common::runtime_invariants_violated()) return false;
  return sota_common::env_flag_enabled(kWave32FusedNormQuantEnvVar);
#endif
}

enum class Wave32FusedNormQuantTarget : std::uint8_t {
  Rx7800XtGfx1101 = 0,  // AMD RX 7800 XT (gfx1101, Wave32 DPP, 64 KiB LDS, 60 CUs)
  Rtx3060Sm86 = 1,      // NVIDIA RTX 3060 (sm_86, Warp32 __shfl_xor_sync, 48 KiB SMEM, 28 SMs)
  Zen5Avx512 = 2        // Ryzen 7 9700X (Zen 5 AVX-512, 64B cache line, 8 cores)
};

enum class Wave32FusedNormQuantInputDtype : std::uint8_t { Fp16 = 0, Bf16 = 1, Fp32 = 2 };

// Activation quantization format ONLY (never HC_Q8 hyper-connections, never KV FP8).
enum class Wave32FusedNormQuantFormat : std::uint8_t {
  Q8_1 = 0,           // Symmetric int8 [-127, 127] + fp16 scale d + fp16 sum s
  SymmetricInt8 = 1   // Symmetric int8 [-127, 127] + fp32 scale d (zero-point = 0)
};

enum class Wave32FusedNormQuantReduceKind : std::uint8_t {
  ScalarFallback = 0,
  Rdna3DppRowShfl = 1,      // Wave32 DPP row_shr:1/2/4/8 + permlanex16 (5 steps)
  CudaWarpShflXor = 2,      // Warp32 __shfl_xor_sync(0xffffffff, v, 16..1) (5 steps)
  Zen5Avx512Horizontal = 3  // AVX-512 16-lane FP32 SIMD horizontal reduce (4 steps)
};

enum class Wave32FusedNormQuantFallbackReason : std::uint8_t {
  None = 0,
  EnvDisabled = 1,
  InvariantViolation = 2,
  InvalidDimensions = 3,
  UnsupportedGroupSize = 4,
  HiddenDimNotDivisibleByGroup = 5,
  MisalignedBuffer = 6,
  DisallowedQuantFormat = 7,
  ArithmeticOverflow = 8
};

struct Wave32FusedNormQuantHwSpec {
  Wave32FusedNormQuantTarget target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
  std::uint32_t lane_width = sota_common::kRx7800XtWaveSize;
  std::uint32_t compute_units = sota_common::kRx7800XtComputeUnits;
  std::uint32_t shared_mem_cap_bytes = sota_common::kRx7800XtLdsBytes;
  std::uint32_t shared_mem_soft_stage_bytes = kWave32FusedNormQuantRx7800XtSoftLds;
  std::uint32_t max_threads_per_block = 1024u;
  std::uint32_t cache_line_bytes = 128u;
};

inline Wave32FusedNormQuantHwSpec Wave32FusedNormQuantGetHwSpec(
    Wave32FusedNormQuantTarget target) noexcept {
  switch (target) {
    case Wave32FusedNormQuantTarget::Rx7800XtGfx1101:
      return {target, sota_common::kRx7800XtWaveSize, sota_common::kRx7800XtComputeUnits,
              sota_common::kRx7800XtLdsBytes, kWave32FusedNormQuantRx7800XtSoftLds, 1024u, 128u};
    case Wave32FusedNormQuantTarget::Rtx3060Sm86:
      return {target, sota_common::kRtx3060WarpSize, sota_common::kRtx3060SmCount,
              sota_common::kRtx3060SmemBytes, kWave32FusedNormQuantRtx3060SoftSmem, 1024u, 128u};
    case Wave32FusedNormQuantTarget::Zen5Avx512:
    default:
      return {Wave32FusedNormQuantTarget::Zen5Avx512, kWave32FusedNormQuantZen5Avx512Lanes,
              sota_common::kZen5PhysicalCores, 0u, 0u, kWave32FusedNormQuantZen5Avx512Lanes,
              sota_common::kZen5CacheLineBytes};
  }
}

struct Wave32FusedNormQuantRequest {
  Wave32FusedNormQuantTarget target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
  std::uint32_t hidden_dim = 4096u;
  std::uint32_t group_size = 32u;
  std::uint32_t batch_tokens = 1u;
  Wave32FusedNormQuantInputDtype input_dtype = Wave32FusedNormQuantInputDtype::Fp16;
  Wave32FusedNormQuantFormat quant_format = Wave32FusedNormQuantFormat::Q8_1;
  std::uint32_t input_align_bytes = 16u;
  std::uint32_t output_align_bytes = 16u;
  bool require_env_enabled = true;
};

struct Wave32FusedNormQuantPlan {
  bool can_fuse = false;
  Wave32FusedNormQuantFallbackReason fallback_reason = Wave32FusedNormQuantFallbackReason::None;
  Wave32FusedNormQuantTarget target = Wave32FusedNormQuantTarget::Rx7800XtGfx1101;
  Wave32FusedNormQuantReduceKind reduce_kind = Wave32FusedNormQuantReduceKind::ScalarFallback;
  Wave32FusedNormQuantFormat quant_format = Wave32FusedNormQuantFormat::Q8_1;
  std::uint32_t lanes_per_wave = 32u;
  std::uint32_t waves_per_block = 0u;
  std::uint32_t threads_per_block = 0u;
  std::uint32_t grid_blocks = 0u;
  std::uint32_t vec_width_elems = 1u;
  std::uint32_t groups_per_row = 0u;
  std::uint32_t shared_mem_bytes = 0u;
  std::uint32_t inter_wave_scratch_bytes = 0u;
  bool stages_norm_in_shared = false;
  bool uses_zero_lds_intra_wave = false;
  std::uint32_t dpp_or_shfl_steps = 0u;
  std::uint64_t unfused_vram_bytes = 0u;
  std::uint64_t fused_vram_bytes = 0u;
  std::uint64_t saved_vram_bytes = 0u;
  double bandwidth_reduction_ratio = 1.0;
};

namespace detail {

inline bool wave32_fnq_valid_group_size(std::uint32_t gs) noexcept {
  return gs == 32u || gs == 64u || gs == 128u;
}

inline std::uint32_t wave32_fnq_dtype_bytes(Wave32FusedNormQuantInputDtype dt) noexcept {
  return (dt == Wave32FusedNormQuantInputDtype::Fp32) ? 4u : 2u;
}

inline bool wave32_fnq_valid_target(Wave32FusedNormQuantTarget t) noexcept {
  return t == Wave32FusedNormQuantTarget::Rx7800XtGfx1101 ||
         t == Wave32FusedNormQuantTarget::Rtx3060Sm86 ||
         t == Wave32FusedNormQuantTarget::Zen5Avx512;
}

inline bool wave32_fnq_valid_input_dtype(Wave32FusedNormQuantInputDtype dt) noexcept {
  return dt == Wave32FusedNormQuantInputDtype::Fp16 ||
         dt == Wave32FusedNormQuantInputDtype::Bf16 ||
         dt == Wave32FusedNormQuantInputDtype::Fp32;
}

inline bool wave32_fnq_valid_format(Wave32FusedNormQuantFormat fmt) noexcept {
  return fmt == Wave32FusedNormQuantFormat::Q8_1 ||
         fmt == Wave32FusedNormQuantFormat::SymmetricInt8;
}

inline std::uint32_t wave32_fnq_align_up(std::uint32_t val, std::uint32_t align) noexcept {
  if (align <= 1u || (align & (align - 1u)) != 0u) return val;
  if (val > (std::numeric_limits<std::uint32_t>::max)() - (align - 1u)) return val;
  return (val + align - 1u) & ~(align - 1u);
}

inline std::uint32_t wave32_fnq_pick_vec_width(
    Wave32FusedNormQuantTarget target, std::uint32_t elem_bytes,
    std::uint32_t hidden_dim, std::uint32_t group_size, std::uint32_t align_bytes) noexcept {
  if (elem_bytes == 0u) return 1u;
  const std::uint32_t max_bytes =
      (target == Wave32FusedNormQuantTarget::Zen5Avx512) ? sota_common::kZen5CacheLineBytes : 16u;
  for (std::uint32_t w = max_bytes / elem_bytes; w >= 1u; w >>= 1u) {
    const std::uint32_t req_align = w * elem_bytes;
    if (align_bytes >= req_align && (align_bytes % req_align == 0u) &&
        (hidden_dim % w == 0u) && (group_size % w == 0u)) {
      return w;
    }
    if (w == 1u) break;
  }
  return 1u;
}

inline Wave32FusedNormQuantPlan wave32_fnq_make_fallback(
    const Wave32FusedNormQuantRequest& req, Wave32FusedNormQuantFallbackReason reason) noexcept {
  Wave32FusedNormQuantPlan plan{};
  plan.can_fuse = false;
  plan.fallback_reason = reason;
  plan.target = req.target;
  plan.reduce_kind = Wave32FusedNormQuantReduceKind::ScalarFallback;
  plan.quant_format = req.quant_format;
  plan.lanes_per_wave = wave32_fnq_valid_target(req.target) ? Wave32FusedNormQuantGetHwSpec(req.target).lane_width : 0u;
  plan.vec_width_elems = 1u;
  plan.bandwidth_reduction_ratio = 1.0;
  return plan;
}

}  // namespace detail

// Plans an optimal fused RMSNorm + Q8_1 / SymmetricInt8 activation tile schedule.
// Model-agnostic: works on any transformer layer with arbitrary hidden_dim,
// group_size (32/64/128), and batch_tokens.
inline Wave32FusedNormQuantPlan Wave32FusedNormQuantBuildPlan(
    const Wave32FusedNormQuantRequest& req) noexcept {
  using Reason = Wave32FusedNormQuantFallbackReason;
  if (sota_common::runtime_invariants_violated()) {
    return detail::wave32_fnq_make_fallback(req, Reason::InvariantViolation);
  }
  if (req.require_env_enabled && !wave32_fused_norm_quant_enabled()) {
    return detail::wave32_fnq_make_fallback(req, Reason::EnvDisabled);
  }
  if (!detail::wave32_fnq_valid_target(req.target)) {
    return detail::wave32_fnq_make_fallback(req, Reason::InvalidDimensions);
  }
  if (!detail::wave32_fnq_valid_format(req.quant_format) ||
      !detail::wave32_fnq_valid_input_dtype(req.input_dtype)) {
    return detail::wave32_fnq_make_fallback(req, Reason::DisallowedQuantFormat);
  }
  if (req.hidden_dim == 0u || req.batch_tokens == 0u) {
    return detail::wave32_fnq_make_fallback(req, Reason::InvalidDimensions);
  }
  if (!detail::wave32_fnq_valid_group_size(req.group_size)) {
    return detail::wave32_fnq_make_fallback(req, Reason::UnsupportedGroupSize);
  }
  if ((req.hidden_dim % req.group_size) != 0u) {
    return detail::wave32_fnq_make_fallback(req, Reason::HiddenDimNotDivisibleByGroup);
  }

  const std::uint32_t elem_bytes = detail::wave32_fnq_dtype_bytes(req.input_dtype);
  if (req.input_align_bytes < elem_bytes || (req.input_align_bytes % elem_bytes) != 0u ||
      req.output_align_bytes < 4u || (req.output_align_bytes % 4u) != 0u) {
    return detail::wave32_fnq_make_fallback(req, Reason::MisalignedBuffer);
  }

  const Wave32FusedNormQuantHwSpec hw = Wave32FusedNormQuantGetHwSpec(req.target);
  const std::uint32_t groups_per_row = req.hidden_dim / req.group_size;

  std::uint64_t row_in = 0u, tot_in = 0u, row_meta = 0u, row_q = 0u, tot_q = 0u;
  std::uint64_t rt_bytes = 0u, fused_bytes = 0u, unfused_bytes = 0u;
  const bool math_ok =
      sota_common::checked_mul_u64(req.hidden_dim, elem_bytes, row_in) &&
      sota_common::checked_mul_u64(req.batch_tokens, row_in, tot_in) &&
      sota_common::checked_mul_u64(groups_per_row, kWave32FusedNormQuantMetaBytes, row_meta) &&
      sota_common::checked_add_u64(req.hidden_dim, row_meta, row_q) &&
      sota_common::checked_mul_u64(req.batch_tokens, row_q, tot_q) &&
      sota_common::checked_mul_u64(tot_in, 2u, rt_bytes) &&
      sota_common::checked_add_u64(tot_in, row_in, fused_bytes) &&
      sota_common::checked_add_u64(fused_bytes, tot_q, fused_bytes) &&
      sota_common::checked_add_u64(fused_bytes, rt_bytes, unfused_bytes);
  if (!math_ok || fused_bytes == 0u) {
    return detail::wave32_fnq_make_fallback(req, Reason::ArithmeticOverflow);
  }

  Wave32FusedNormQuantPlan plan{};
  plan.can_fuse = true;
  plan.target = req.target;
  plan.quant_format = req.quant_format;
  plan.lanes_per_wave = hw.lane_width;
  plan.groups_per_row = groups_per_row;
  plan.vec_width_elems = detail::wave32_fnq_pick_vec_width(
      req.target, elem_bytes, req.hidden_dim, req.group_size, req.input_align_bytes);
  plan.uses_zero_lds_intra_wave = true;
  plan.unfused_vram_bytes = unfused_bytes;
  plan.fused_vram_bytes = fused_bytes;
  plan.saved_vram_bytes = rt_bytes;
  plan.bandwidth_reduction_ratio =
      static_cast<double>(unfused_bytes) / static_cast<double>(fused_bytes);

  if (req.target == Wave32FusedNormQuantTarget::Zen5Avx512) {
    plan.reduce_kind = Wave32FusedNormQuantReduceKind::Zen5Avx512Horizontal;
    plan.waves_per_block = 1u;
    plan.threads_per_block = 1u;
    plan.grid_blocks = (std::min)(req.batch_tokens, hw.compute_units);
    plan.dpp_or_shfl_steps = 4u;  // 16 -> 8 -> 4 -> 2 -> 1
    return plan;
  }

  plan.reduce_kind = (req.target == Wave32FusedNormQuantTarget::Rx7800XtGfx1101)
                         ? Wave32FusedNormQuantReduceKind::Rdna3DppRowShfl
                         : Wave32FusedNormQuantReduceKind::CudaWarpShflXor;
  plan.dpp_or_shfl_steps = 5u;  // 32-lane butterfly (16, 8, 4, 2, 1)

  const std::uint32_t vec_packets = req.hidden_dim / plan.vec_width_elems;
  const std::uint32_t raw_waves =
      (vec_packets / hw.lane_width) + ((vec_packets % hw.lane_width) != 0u ? 1u : 0u);
  const std::uint32_t wave_cap = (req.batch_tokens <= 4u && req.hidden_dim >= 8192u) ? 16u : 8u;
  const std::uint32_t target_waves =
      (std::min)({raw_waves, wave_cap, hw.max_threads_per_block / hw.lane_width});

  std::uint32_t waves = 1u;
  while ((waves << 1u) <= target_waves) waves <<= 1u;
  plan.waves_per_block = waves;
  plan.threads_per_block = waves * hw.lane_width;
  plan.grid_blocks = req.batch_tokens;
  plan.inter_wave_scratch_bytes = (waves > 1u) ? detail::wave32_fnq_align_up(waves * 4u, 16u) : 0u;

  std::uint64_t norm_stage_u64 = 0u;
  if (sota_common::checked_mul_u64(req.hidden_dim, sizeof(float), norm_stage_u64) &&
      norm_stage_u64 <= hw.shared_mem_soft_stage_bytes &&
      (norm_stage_u64 + plan.inter_wave_scratch_bytes) <= hw.shared_mem_soft_stage_bytes) {
    plan.stages_norm_in_shared = true;
    plan.shared_mem_bytes =
        plan.inter_wave_scratch_bytes + static_cast<std::uint32_t>(norm_stage_u64);
  } else {
    plan.stages_norm_in_shared = false;
    plan.shared_mem_bytes = plan.inter_wave_scratch_bytes;
  }
  return plan;
}

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

struct Wave32FusedNormQuantRowResult {
  bool ok = false;
  bool had_non_finite = false;
  Wave32FusedNormQuantFallbackReason fallback_reason = Wave32FusedNormQuantFallbackReason::None;
  float rms_inv = 0.0f;
  std::uint32_t group_size = 0u;
  Wave32FusedNormQuantFormat quant_format = Wave32FusedNormQuantFormat::Q8_1;
  std::vector<std::int8_t> quants;
  std::vector<float> group_scales;
  std::vector<float> group_sums;  // Populated for Q8_1 (d * sum(q_i)); 0 for SymmetricInt8
};

// Reference host-side fused RMSNorm + per-group Q8_1 / SymmetricInt8 row kernel.
// Fail-closed if global Strata invariants are violated or dimensions are invalid.
inline Wave32FusedNormQuantRowResult Wave32FusedNormQuantExecuteHostRow(
    const float* input, const float* weight, std::size_t hidden_dim, std::uint32_t group_size,
    float eps = 1e-5f, Wave32FusedNormQuantFormat format = Wave32FusedNormQuantFormat::Q8_1) {
  using Reason = Wave32FusedNormQuantFallbackReason;
  Wave32FusedNormQuantRowResult res{};
  res.group_size = group_size;
  res.quant_format = format;

  if (sota_common::runtime_invariants_violated()) {
    res.fallback_reason = Reason::InvariantViolation;
    return res;
  }
  if (!detail::wave32_fnq_valid_format(format)) {
    res.fallback_reason = Reason::DisallowedQuantFormat;
    return res;
  }
  if (!input || hidden_dim == 0u) {
    res.fallback_reason = Reason::InvalidDimensions;
    return res;
  }
  if (!detail::wave32_fnq_valid_group_size(group_size)) {
    res.fallback_reason = Reason::UnsupportedGroupSize;
    return res;
  }
  if ((hidden_dim % group_size) != 0u) {
    res.fallback_reason = Reason::HiddenDimNotDivisibleByGroup;
    return res;
  }

  if (!std::isfinite(eps)) res.had_non_finite = true;
  const float safe_eps =
      (std::isfinite(eps) && std::fpclassify(eps) != FP_SUBNORMAL && eps > 0.0f) ? eps : 1e-5f;
  double sum_sq = 0.0;
  for (std::size_t i = 0; i < hidden_dim; ++i) {
    if (!std::isfinite(input[i])) res.had_non_finite = true;
    const double x = static_cast<double>(sota_common::sanitize_finite_f32(input[i], 0.0f));
    sum_sq += x * x;
  }
  const double rms_inv_d =
      1.0 / std::sqrt((sum_sq / static_cast<double>(hidden_dim)) + static_cast<double>(safe_eps));
  res.rms_inv = sota_common::sanitize_finite_f32(static_cast<float>(rms_inv_d), 0.0f);

  const std::size_t num_groups = hidden_dim / group_size;
  res.quants.assign(hidden_dim, 0);
  res.group_scales.assign(num_groups, 0.0f);
  res.group_sums.assign(num_groups, 0.0f);

  std::vector<float> norm_buf(group_size, 0.0f);
  for (std::size_t g = 0; g < num_groups; ++g) {
    const std::size_t base = g * group_size;
    float absmax = 0.0f;
    for (std::uint32_t j = 0; j < group_size; ++j) {
      const float x = sota_common::sanitize_finite_f32(input[base + j], 0.0f);
      float w = 1.0f;
      if (weight != nullptr) {
        if (!std::isfinite(weight[base + j])) res.had_non_finite = true;
        w = sota_common::sanitize_finite_f32(weight[base + j], 0.0f);
      }
      const float y = sota_common::sanitize_finite_f32(
          static_cast<float>(static_cast<double>(x) * rms_inv_d * static_cast<double>(w)), 0.0f);
      norm_buf[j] = y;
      if (std::fabs(y) > absmax) absmax = std::fabs(y);
    }

    const float scale =
        sota_common::sanitize_finite_f32((absmax > 0.0f) ? (absmax / 127.0f) : 0.0f, 0.0f);
    const double inv_scale_d = (scale > 0.0f) ? (1.0 / static_cast<double>(scale)) : 0.0;
    const bool valid_inv = (scale > 0.0f) && std::isfinite(inv_scale_d) && inv_scale_d > 0.0;
    res.group_scales[g] = scale;

    std::int32_t q_sum = 0;
    for (std::uint32_t j = 0; j < group_size; ++j) {
      int q = 0;
      if (valid_inv) {
        const double scaled = std::clamp(
            sota_common::sanitize_finite_f64(static_cast<double>(norm_buf[j]) * inv_scale_d, 0.0),
            -127.0, 127.0);
        q = static_cast<int>(std::lround(scaled));
      }
      res.quants[base + j] = static_cast<std::int8_t>(q);
      q_sum += q;
    }
    if (format == Wave32FusedNormQuantFormat::Q8_1) {
      res.group_sums[g] =
          sota_common::sanitize_finite_f32(scale * static_cast<float>(q_sum), 0.0f);
    }
  }

  res.ok = true;
  return res;
}

// Reconstructs FP32 activations from a Wave32FusedNormQuantRowResult for numerical verification.
inline std::vector<float> Wave32FusedNormQuantDequantizeHostRow(
    const Wave32FusedNormQuantRowResult& res) {
  std::vector<float> out;
  if (!res.ok || res.group_size == 0u || res.quants.empty() ||
      (res.quants.size() % res.group_size) != 0u ||
      res.group_scales.size() < (res.quants.size() / res.group_size)) {
    return out;
  }
  out.resize(res.quants.size(), 0.0f);
  for (std::size_t i = 0; i < res.quants.size(); ++i) {
    out[i] = sota_common::sanitize_finite_f32(
        static_cast<float>(res.quants[i]) *
            sota_common::sanitize_finite_f32(res.group_scales[i / res.group_size], 0.0f),
        0.0f);
  }
  return out;
}


// Wave s11p76: gfx1101 Wave32 fused norm/SwiGLU kernel plan & CU-mode occupancy hints.
[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::FusedNormKernelPlan
Wave32FusedNormQuantWave5Gfx1101Hint(std::uint32_t hidden_size) noexcept {
    return ::strata::gfx1101::ext_wave5::plan_fused_norm_or_swiglu_w32(hidden_size);
}

[[nodiscard]] constexpr std::uint32_t Wave32FusedNormQuantWave5Gfx1101Occupancy(
    std::uint32_t vgprs_per_thread,
    std::uint32_t lds_bytes_per_wg,
    std::uint32_t waves_per_wg = 4u) noexcept {
    return ::strata::gfx1101::ext_wave5::estimated_waves_per_simd_cu_mode(
        waves_per_wg * ::strata::gfx1101::ext_wave5::kWaveSize,
        vgprs_per_thread,
        lds_bytes_per_wg);
}

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

}  // namespace strata::core
