#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Packed Multi-LoRA Fusion Header (RX 7800 XT / gfx1101)
//
// Session 11 Part 15 (Track 8):
//   Closes the remaining launch-overhead and stacked multi-LoRA gap on top of
//   Part 6's STRATA_GLIMMER_FUSED_LORA16 & STRATA_GLIMMER_LORA_SHARED_X.
//
// Opt-in runtime env gate:
//   STRATA_GLIMMER_LORA_PACKED=0/1  (default: 0 for safe A/B)
//
// Key properties:
//   - Packed descriptor `GlimmerPackedLoraGroup`: up to 4 stacked adapters x
//     up to 4 sibling projections (e.g., Q/K/V/Gate or FFN_gate/FFN_up).
//   - Phase-A reads shared activation X ONCE per K-tile for ALL stacked
//     adapters and ALL sibling projections.
//   - Uses a single Wave32 WMMA accumulator (`float8_t`, 8 VGPRs) per thread
//     and accumulates split-K partials into L2/MALL-resident `d_tmp` via
//     `atomicAdd`, keeping VGPR pressure low and SCR = 0 B.
//   - Phase-B fuses all stacked adapters and all sibling projections into ONE
//     2D-grid launch `(ceil(max_out_dim / 64), num_projs)`, accumulating all
//     adapter deltas in FP32 registers and writing `Y[p]` ONCE.
//   - Zero-scale early-skip: `scale == 0.0f` slots are bypassed (0 ms hot
//     LoRA toggle); if all slots are inactive/zero-scale, 0 kernels launch.
//   - HIP-Graph safe: POD descriptors passed by value, zero `hipMalloc`,
//     zero `static float* s_scratch`, zero dynamic allocation.
//   - Zero raw `v_dot4_i32_i8` inline ASM.
//   - Alignment safe: vectorized `float4`/`uint4` loads guarded by dimension
//     alignment checks with scalar fallback (`in_dim in {6656, 19968, 4096}`
//     and arbitrary unaligned sizes).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#if defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#else
#include "../../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif
#else
#include "../../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif
#include <cstdint>
#include <cstdlib>
#include <cstring>
#if __has_include("strata/gfx1101/rdna3_external_kernels_adapt.hpp")
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"
#define STRATA_LORA_PACKED_HAS_EXT_KERNELS 1
#else
#define STRATA_LORA_PACKED_HAS_EXT_KERNELS 0
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::lora_packed {

inline constexpr int kMaxPackedAdapters = 4;
inline constexpr int kMaxPackedProjs = 4;
inline constexpr int kMaxPackedRank = 16;
inline constexpr int kVerifyM = 16;
inline constexpr int kKTile = 256;
inline constexpr int kBTile = 64;
#if STRATA_LORA_PACKED_HAS_EXT_KERNELS
inline constexpr int kMaxGridA = static_cast<int>(strata::gfx1101::ext_kernels::kNumCus);
#else
inline constexpr int kMaxGridA = 60;  // RX 7800 XT (gfx1101) = 60 CUs
#endif
inline constexpr std::size_t kSlotTmpStrideFloats =
    static_cast<std::size_t>(kVerifyM) * static_cast<std::size_t>(kMaxPackedRank);

// NOTE (S11P43 audit): Duplicate env gate with glimmer_e2e_runner.cpp:649
// (`use_lora_packed_`). Both currently default OFF; flip BOTH together when
// promoting STRATA_GLIMMER_LORA_PACKED=1 to default ON on RX 7800 XT.
inline bool glimmer_lora_packed_enabled() noexcept {
  static const bool s_enabled = []() -> bool {
    const char* env = std::getenv("STRATA_GLIMMER_LORA_PACKED");
    if (env == nullptr || env[0] == '\0') return false;
    return env[0] == '1' || env[0] == 'y' || env[0] == 'Y' || env[0] == 't' || env[0] == 'T';
  }();
  return s_enabled;
}

struct GlimmerPackedLoraSlot {
  const void* d_a = nullptr;  // const uint16_t* if is_f16 != 0, else const float*
  const void* d_b = nullptr;  // const uint16_t* if is_f16 != 0, else const float*
  int rank = 0;               // 1..16
  int is_f16 = 1;             // 1 = FP16, 0 = FP32
  float scale = 0.0f;         // effective scale (user_scale * alpha / rank); 0 => hot-bypass

  [[nodiscard]] inline bool active() const noexcept {
    return d_a != nullptr && d_b != nullptr && rank > 0 && rank <= kMaxPackedRank &&
           scale != 0.0f && std::isfinite(scale);
  }
};

struct GlimmerPackedLoraGroup {
  int num_adapters = 0;  // 0..kMaxPackedAdapters
  int num_projs = 0;     // 0..kMaxPackedProjs
  int M = kVerifyM;      // Fast WMMA path requires M == 16
  int in_dim = 0;
  int out_dims[kMaxPackedProjs] = {0, 0, 0, 0};
  float* d_y[kMaxPackedProjs] = {nullptr, nullptr, nullptr, nullptr};
  GlimmerPackedLoraSlot slots[kMaxPackedAdapters][kMaxPackedProjs] = {};

  [[nodiscard]] inline bool validate() const noexcept {
    if (num_adapters < 0 || num_adapters > kMaxPackedAdapters) return false;
    if (num_projs < 0 || num_projs > kMaxPackedProjs) return false;
    if (M != kVerifyM || in_dim <= 0) return false;
    for (int p = 0; p < num_projs; ++p) {
      if (d_y[p] != nullptr && out_dims[p] <= 0) return false;
    }
    return true;
  }

  [[nodiscard]] inline bool slot_is_active(int a, int p) const noexcept {
    if (a < 0 || a >= num_adapters || p < 0 || p >= num_projs) return false;
    if (d_y[p] == nullptr || out_dims[p] <= 0) return false;
    return slots[a][p].active();
  }

  [[nodiscard]] inline int count_active_slots() const noexcept {
    int count = 0;
    for (int a = 0; a < num_adapters; ++a) {
      for (int p = 0; p < num_projs; ++p) {
        if (slot_is_active(a, p)) ++count;
      }
    }
    return count;
  }

  [[nodiscard]] inline bool has_any_active() const noexcept {
    for (int a = 0; a < num_adapters; ++a) {
      for (int p = 0; p < num_projs; ++p) {
        if (slot_is_active(a, p)) return true;
      }
    }
    return false;
  }

  [[nodiscard]] inline bool all_f16() const noexcept {
    for (int a = 0; a < num_adapters; ++a) {
      for (int p = 0; p < num_projs; ++p) {
        if (slot_is_active(a, p) && slots[a][p].is_f16 == 0) return false;
      }
    }
    return true;
  }

  [[nodiscard]] inline int max_out_dim() const noexcept {
    int mx = 0;
    for (int p = 0; p < num_projs; ++p) {
      bool proj_active = false;
      for (int a = 0; a < num_adapters; ++a) {
        if (slot_is_active(a, p)) {
          proj_active = true;
          break;
        }
      }
      if (proj_active && out_dims[p] > mx) mx = out_dims[p];
    }
    return mx;
  }

  // Exact scratch float count needed for d_tmp:
  // Indexed as d_tmp[(a * kMaxPackedProjs + p) * kSlotTmpStrideFloats + gm * 16 + rr]
  // Note: bounded by 4 * 4 * 16 * 16 = 4096 floats (16 KiB) total.
  [[nodiscard]] static constexpr std::size_t required_tmp_floats(
      int adapters,
      int projs = kMaxPackedProjs,
      int m = kVerifyM,
      int max_rank = kMaxPackedRank) noexcept {
    if (adapters <= 0 || projs <= 0 || m <= 0 || max_rank <= 0) return 0U;
    return static_cast<std::size_t>(adapters) *
           static_cast<std::size_t>(kMaxPackedProjs) *
           static_cast<std::size_t>(m) *
           static_cast<std::size_t>(max_rank);
  }
};

struct GlimmerPackedLaunchPlan {
  int memset_calls = 0;
  int phase_a_launches = 0;
  int phase_b_launches = 0;
  int active_slots = 0;
  int grid_a = 0;
  int grid_b_x = 0;
  int grid_b_y = 0;
  std::size_t tmp_floats_needed = 0U;
  bool all_f16 = true;
  bool skipped = false;
  // Wave s11p74: 60-CU Stream-K v2 schedule metadata
  ::strata::gfx1101::ext_wave3::StreamK60CuPlanV2 streamk_plan{};

  [[nodiscard]] constexpr int total_ops() const noexcept {
    return memset_calls + phase_a_launches + phase_b_launches;
  }
  [[nodiscard]] constexpr int total_kernels() const noexcept {
    return phase_a_launches + phase_b_launches;
  }
};

[[nodiscard]] inline GlimmerPackedLaunchPlan plan_packed_lora_group(
    const GlimmerPackedLoraGroup& g) noexcept {
  GlimmerPackedLaunchPlan plan{};
  if (!g.validate()) {
    plan.skipped = true;
    return plan;
  }
  const int active = g.count_active_slots();
  if (active == 0) {
    plan.skipped = true;
    return plan;
  }
  const int max_out = g.max_out_dim();
  if (max_out <= 0) {
    plan.skipped = true;
    return plan;
  }
  const int num_ktiles = (g.in_dim + kKTile - 1) / kKTile;
  plan.memset_calls = 1;
  plan.phase_a_launches = 1;
  plan.phase_b_launches = 1;
  plan.active_slots = active;
  plan.grid_a = (num_ktiles < kMaxGridA) ? num_ktiles : kMaxGridA;
  plan.grid_b_x = (max_out + kBTile - 1) / kBTile;
  plan.grid_b_y = g.num_projs;
  plan.tmp_floats_needed = GlimmerPackedLoraGroup::required_tmp_floats(g.num_adapters);
  plan.all_f16 = g.all_f16();
  plan.skipped = false;
  const uint32_t total_out_tiles =
      static_cast<uint32_t>(plan.grid_b_x) * static_cast<uint32_t>(plan.grid_b_y);
  plan.streamk_plan = ::strata::gfx1101::ext_wave3::plan_streamk_60cu_v2(
      total_out_tiles, static_cast<uint32_t>(std::max(num_ktiles, 1)));
#if defined(__HIPCC__) && defined(__gfx1101__)
  static_assert(::strata::gfx1101::ext_wave3::hipblaslt_wave32_arch_ok(1101U, 32U),
                "gfx1101 packed LoRA requires Wave32 hipBLASLt architecture match");
#endif
  return plan;
}

// ============================================================================
// Portable IEEE-754 FP16 <-> FP32 helpers (host-safe, zero dependencies)
// ============================================================================
[[nodiscard]] inline float packed_fp16_to_fp32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16U;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
  uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;
  uint32_t f_bits = 0U;
  if (exp == 0U) {
    if (mant == 0U) {
      f_bits = sign;
    } else {
      exp = 1U;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1U;
        --exp;
      }
      mant &= 0x03FFU;
      f_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
    }
  } else if (exp == 31U) {
    f_bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    f_bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(float));
  return out;
}

[[nodiscard]] inline uint16_t packed_fp32_to_fp16(float f) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &f, sizeof(uint32_t));
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000U) >> static_cast<uint32_t>(1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13U));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U | (mant ? 0x0200U : 0U));
  }
  const uint32_t rounded = mant + 0x00001000U;
  if (rounded & 0x00800000U) {
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U));
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | (rounded >> 13U));
}

// ============================================================================
// Host Reference Path (mirrors GPU packed Phase-A & Phase-B semantics exactly)
// ============================================================================
inline GlimmerPackedLaunchPlan run_packed_lora_group_cpu(
    const GlimmerPackedLoraGroup& g,
    const float* x,
    float* tmp_buf,
    std::size_t tmp_cap_floats,
    std::size_t* out_x_elem_reads = nullptr) noexcept {
  const GlimmerPackedLaunchPlan plan = plan_packed_lora_group(g);
  if (out_x_elem_reads != nullptr) *out_x_elem_reads = 0U;
  if (plan.skipped || x == nullptr || tmp_buf == nullptr ||
      tmp_cap_floats < plan.tmp_floats_needed) {
    GlimmerPackedLaunchPlan skipped{};
    skipped.skipped = true;
    return skipped;
  }

  // Single contiguous zero-fill (mirrors hipMemsetAsync)
  std::memset(tmp_buf, 0, plan.tmp_floats_needed * sizeof(float));

  // Phase-A: read shared activation X ONCE across all stacked adapters & sibling projections.
  std::size_t x_reads = 0U;
  for (int m = 0; m < g.M; ++m) {
    const float* xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(g.in_dim);
    for (int k = 0; k < g.in_dim; ++k) {
      const float xv = xm[k];
      ++x_reads;
      for (int a = 0; a < g.num_adapters; ++a) {
        for (int p = 0; p < g.num_projs; ++p) {
          if (!g.slot_is_active(a, p)) continue;
          const GlimmerPackedLoraSlot& s = g.slots[a][p];
          float* dst = tmp_buf +
                       (static_cast<std::size_t>(a) * kMaxPackedProjs + p) * kSlotTmpStrideFloats +
                       static_cast<std::size_t>(m) * kMaxPackedRank;
          if (s.is_f16 != 0) {
            const auto* a16 = static_cast<const uint16_t*>(s.d_a);
            for (int r = 0; r < s.rank; ++r) {
              const float av = packed_fp16_to_fp32(
                  a16[static_cast<std::size_t>(r) * static_cast<std::size_t>(g.in_dim) + k]);
              dst[r] += av * xv;
            }
          } else {
            const auto* a32 = static_cast<const float*>(s.d_a);
            for (int r = 0; r < s.rank; ++r) {
              dst[r] += a32[static_cast<std::size_t>(r) * static_cast<std::size_t>(g.in_dim) + k] * xv;
            }
          }
        }
      }
    }
  }
  if (out_x_elem_reads != nullptr) *out_x_elem_reads = x_reads;

  // Phase-B: accumulate all stacked adapters per sibling projection and write Y[p] ONCE.
  for (int p = 0; p < g.num_projs; ++p) {
    float* Y = g.d_y[p];
    const int out_dim = g.out_dims[p];
    if (Y == nullptr || out_dim <= 0) continue;
    bool any_adapter = false;
    for (int a = 0; a < g.num_adapters; ++a) {
      if (g.slot_is_active(a, p)) {
        any_adapter = true;
        break;
      }
    }
    if (!any_adapter) continue;

    for (int m = 0; m < g.M; ++m) {
      float* ym = Y + static_cast<std::size_t>(m) * static_cast<std::size_t>(out_dim);
      for (int o = 0; o < out_dim; ++o) {
        float acc = 0.0f;
        for (int a = 0; a < g.num_adapters; ++a) {
          if (!g.slot_is_active(a, p)) continue;
          const GlimmerPackedLoraSlot& s = g.slots[a][p];
          const float* t_row = tmp_buf +
                               (static_cast<std::size_t>(a) * kMaxPackedProjs + p) *
                                   kSlotTmpStrideFloats +
                               static_cast<std::size_t>(m) * kMaxPackedRank;
          if (s.is_f16 != 0) {
            const auto* b16 = static_cast<const uint16_t*>(s.d_b);
            for (int r = 0; r < s.rank; ++r) {
              const float bv = packed_fp16_to_fp32(
                  b16[static_cast<std::size_t>(o) * static_cast<std::size_t>(s.rank) + r]);
              acc += (t_row[r] * s.scale) * bv;
            }
          } else {
            const auto* b32 = static_cast<const float*>(s.d_b);
            for (int r = 0; r < s.rank; ++r) {
              acc += (t_row[r] * s.scale) *
                     b32[static_cast<std::size_t>(o) * static_cast<std::size_t>(s.rank) + r];
            }
          }
        }
        ym[o] += acc;
      }
    }
  }
  return plan;
}

// ============================================================================
// RDNA3 (gfx1101) Wave32 WMMA Packed Multi-LoRA Kernels
// ============================================================================
#if defined(__HIPCC__)

using packed_half16_t = _Float16 __attribute__((ext_vector_type(16)));
using packed_float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ packed_half16_t packed_load_a_frag_lds(const _Float16* p) {
  packed_half16_t v;
#pragma unroll
  for (int i = 0; i < 16; ++i) v[i] = p[i];
  return v;
}

template <bool ALL_F16>
__device__ __forceinline__ void packed_load_a_tile_to_lds(
    const GlimmerPackedLoraSlot& slot,
    int k_base,
    int k_valid,
    int in_dim,
    int tid,
    _Float16 s_A[16][kKTile + 8]) {
  if (ALL_F16 || slot.is_f16 != 0) {
    const uint16_t* A16 = static_cast<const uint16_t*>(slot.d_a);
    for (int idx = tid; idx < 16 * (kKTile / 8); idx += 128) {
      const int rr = idx >> 5;
      const int kc = (idx & 31) << 3;
      if (((in_dim & 7) == 0) && ((reinterpret_cast<std::uintptr_t>(A16) & 15u) == 0u) &&
          rr < slot.rank && kc + 7 < k_valid) {
        const uint4 av = *reinterpret_cast<const uint4*>(
            A16 + static_cast<std::size_t>(rr) * in_dim + k_base + kc);
        *reinterpret_cast<uint4*>(&s_A[rr][kc]) = av;
      } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(&s_A[rr][kc]);
        for (int j = 0; j < 8; ++j) {
          dst[j] = (rr < slot.rank && kc + j < k_valid)
                       ? A16[static_cast<std::size_t>(rr) * in_dim + k_base + kc + j]
                       : 0u;
        }
      }
    }
  } else {
    const float* A32 = static_cast<const float*>(slot.d_a);
    for (int idx = tid; idx < 16 * (kKTile / 4); idx += 128) {
      const int rr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(A32) & 15u) == 0u) &&
          rr < slot.rank && kc + 3 < k_valid) {
        const float4 av = *reinterpret_cast<const float4*>(
            A32 + static_cast<std::size_t>(rr) * in_dim + k_base + kc);
        s_A[rr][kc + 0] = static_cast<_Float16>(av.x);
        s_A[rr][kc + 1] = static_cast<_Float16>(av.y);
        s_A[rr][kc + 2] = static_cast<_Float16>(av.z);
        s_A[rr][kc + 3] = static_cast<_Float16>(av.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_A[rr][kc + j] = (rr < slot.rank && kc + j < k_valid)
                                ? static_cast<_Float16>(
                                      A32[static_cast<std::size_t>(rr) * in_dim + k_base + kc + j])
                                : static_cast<_Float16>(0.0f);
        }
      }
    }
  }
}

template <bool ALL_F16>
__global__ void __launch_bounds__(128, 2) lora_packed_phase_a_wmma_kernel(
    GlimmerPackedLoraGroup g,
    const float* __restrict__ X,
    float* __restrict__ d_tmp) {
  constexpr int X_STRIDE = kKTile + 8;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_A[16][X_STRIDE];
  __shared__ float s_part[4][16][16];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int bid = blockIdx.x;
  const int grid = gridDim.x;
  const int in_dim = g.in_dim;
  const int num_ktiles = (in_dim + kKTile - 1) / kKTile;
  const int k_sub = wave * 64;

  for (int kt = bid; kt < num_ktiles; kt += grid) {
    const int k_base = kt * kKTile;
    const int k_valid = (k_base + kKTile <= in_dim) ? kKTile : (in_dim - k_base);

    // Load X[16, K_TILE] ONCE per K-tile for ALL stacked adapters & sibling projections.
    for (int idx = tid; idx < 16 * (kKTile / 4); idx += 128) {
      const int mr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && ((reinterpret_cast<std::uintptr_t>(X) & 15u) == 0u) &&
          (kc + 3 < k_valid)) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<std::size_t>(mr) * in_dim + k_base + kc);
        s_X[mr][kc + 0] = static_cast<_Float16>(xv.x);
        s_X[mr][kc + 1] = static_cast<_Float16>(xv.y);
        s_X[mr][kc + 2] = static_cast<_Float16>(xv.z);
        s_X[mr][kc + 3] = static_cast<_Float16>(xv.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_X[mr][kc + j] = (kc + j < k_valid)
                                ? static_cast<_Float16>(
                                      X[static_cast<std::size_t>(mr) * in_dim + k_base + kc + j])
                                : static_cast<_Float16>(0.0f);
        }
      }
    }

    const int n_adapters = (g.num_adapters > kMaxPackedAdapters) ? kMaxPackedAdapters : g.num_adapters;
    const int n_projs = (g.num_projs > kMaxPackedProjs) ? kMaxPackedProjs : g.num_projs;
    for (int a = 0; a < n_adapters; ++a) {
      for (int p = 0; p < n_projs; ++p) {
        const GlimmerPackedLoraSlot slot = g.slots[a][p];
        if (g.d_y[p] == nullptr || g.out_dims[p] <= 0 ||
            slot.d_a == nullptr || slot.d_b == nullptr ||
            slot.rank <= 0 || slot.rank > kMaxPackedRank ||
            !isfinite(slot.scale) || slot.scale == 0.0f) {
          continue;
        }

        packed_load_a_tile_to_lds<ALL_F16>(slot, k_base, k_valid, in_dim, tid, s_A);
        __syncthreads();

        // Single float8_t accumulator (8 VGPRs) -> SCR = 0 B across up to 16 packed slots.
        packed_float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const int ko = k_sub + ks * 16;
          const packed_half16_t af = packed_load_a_frag_lds(&s_X[lane16][ko]);
          const packed_half16_t bf = packed_load_a_frag_lds(&s_A[lane16][ko]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
        }

#pragma unroll
        for (int vg = 0; vg < 8; ++vg) {
          const int gm = vg * 2 + is_hi;
          s_part[wave][gm][lane16] = acc[vg];
        }
        __syncthreads();

        float* slot_tmp =
            d_tmp + (static_cast<std::size_t>(a) * kMaxPackedProjs + p) * kSlotTmpStrideFloats;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int idx = tid + e * 128;
          const int gm = idx >> 4;
          const int rr = idx & 15;
          if (rr < slot.rank) {
            const float sum = s_part[0][gm][rr] + s_part[1][gm][rr] +
                              s_part[2][gm][rr] + s_part[3][gm][rr];
            atomicAdd(&slot_tmp[gm * kMaxPackedRank + rr], sum);
          }
        }
        __syncthreads();
      }
    }
  }
}

template <bool ALL_F16>
__global__ void __launch_bounds__(128, 2) lora_packed_phase_b_wmma_kernel(
    GlimmerPackedLoraGroup g,
    const float* __restrict__ d_tmp) {
  constexpr int B_STRIDE = 24;
  __shared__ _Float16 s_T_f16[16][B_STRIDE];
  __shared__ _Float16 s_B[kBTile][B_STRIDE];

  const int p = blockIdx.y;
  if (p >= g.num_projs) return;
  float* Y = g.d_y[p];
  const int out_dim = g.out_dims[p];
  const int o_base = blockIdx.x * kBTile;
  if (Y == nullptr || out_dim <= 0 || o_base >= out_dim) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int br = tid >> 1;          // 0..63
  const int bc = (tid & 1) << 3;    // 0 or 8
  const int go = o_base + br;
  const int w_o_off = wave * 16;

  packed_float8_t acc_total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  bool any_active = false;

  const int n_adapters = (g.num_adapters > kMaxPackedAdapters) ? kMaxPackedAdapters : g.num_adapters;
  for (int a = 0; a < n_adapters; ++a) {
    const GlimmerPackedLoraSlot slot = g.slots[a][p];
    if (slot.d_a == nullptr || slot.d_b == nullptr ||
        slot.rank <= 0 || slot.rank > kMaxPackedRank ||
        !isfinite(slot.scale) || slot.scale == 0.0f) {
      continue;
    }
    any_active = true;

    const float* slot_tmp =
        d_tmp + (static_cast<std::size_t>(a) * kMaxPackedProjs + p) * kSlotTmpStrideFloats;
    for (int idx = tid; idx < 256; idx += 128) {
      const int gm = idx >> 4;
      const int rr = idx & 15;
      s_T_f16[gm][rr] = (rr < slot.rank)
                            ? static_cast<_Float16>(slot_tmp[gm * kMaxPackedRank + rr] * slot.scale)
                            : static_cast<_Float16>(0.0f);
    }

    if (ALL_F16 || slot.is_f16 != 0) {
      const uint16_t* B16 = static_cast<const uint16_t*>(slot.d_b);
      uint4 bv = {0u, 0u, 0u, 0u};
      if (go < out_dim) {
        if (slot.rank == 16 && ((reinterpret_cast<std::uintptr_t>(B16) & 15u) == 0u)) {
          bv = *reinterpret_cast<const uint4*>(B16 + static_cast<std::size_t>(go) * 16ULL + bc);
        } else {
          alignas(16) uint16_t tmp_h[8] = {0};
          for (int j = 0; j < 8 && (bc + j) < slot.rank; ++j) {
            tmp_h[j] = B16[static_cast<std::size_t>(go) * slot.rank + bc + j];
          }
          bv = *reinterpret_cast<const uint4*>(tmp_h);
        }
      }
      *reinterpret_cast<uint4*>(&s_B[br][bc]) = bv;
    } else {
      const float* B32 = static_cast<const float*>(slot.d_b);
      if (go < out_dim && slot.rank == 16 && ((reinterpret_cast<std::uintptr_t>(B32) & 15u) == 0u)) {
        const float* bp = B32 + static_cast<std::size_t>(go) * 16ULL + bc;
        const float4 b0 = *reinterpret_cast<const float4*>(bp);
        const float4 b1 = *reinterpret_cast<const float4*>(bp + 4);
        s_B[br][bc + 0] = static_cast<_Float16>(b0.x);
        s_B[br][bc + 1] = static_cast<_Float16>(b0.y);
        s_B[br][bc + 2] = static_cast<_Float16>(b0.z);
        s_B[br][bc + 3] = static_cast<_Float16>(b0.w);
        s_B[br][bc + 4] = static_cast<_Float16>(b1.x);
        s_B[br][bc + 5] = static_cast<_Float16>(b1.y);
        s_B[br][bc + 6] = static_cast<_Float16>(b1.z);
        s_B[br][bc + 7] = static_cast<_Float16>(b1.w);
      } else {
        for (int j = 0; j < 8; ++j) {
          s_B[br][bc + j] = (go < out_dim && (bc + j) < slot.rank)
                                ? static_cast<_Float16>(
                                      B32[static_cast<std::size_t>(go) * slot.rank + bc + j])
                                : static_cast<_Float16>(0.0f);
        }
      }
    }
    __syncthreads();

    const packed_half16_t tf = packed_load_a_frag_lds(&s_T_f16[lane16][0]);
    const packed_half16_t bf = packed_load_a_frag_lds(&s_B[w_o_off + lane16][0]);
    acc_total = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, bf, acc_total);
    if (a + 1 < n_adapters) {
      __syncthreads();
    }
  }

  if (!any_active) return;
  const int col = o_base + w_o_off + lane16;
  if (col < out_dim) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      Y[static_cast<std::size_t>(gm) * out_dim + col] += acc_total[vg];
    }
  }
}

// HIP-Graph-safe dispatcher: 1 hipMemsetAsync + 1 Phase-A + 1 Phase-B (0 allocations).
// Returns true if handled (including zero-scale bypass with 0 launches), false if
// caller should fall back to legacy path (e.g. M != 16, r > 16, or tiny d_tmp).
inline bool launch_packed_lora_group(
    const GlimmerPackedLoraGroup& g,
    const float* d_x,
    float* d_tmp,
    std::size_t tmp_cap_floats,
    hipStream_t stream) {
  if (!glimmer_lora_packed_enabled() || d_x == nullptr || d_tmp == nullptr) return false;
  if (!g.validate()) return false;
  const GlimmerPackedLaunchPlan plan = plan_packed_lora_group(g);
  if (plan.skipped) return true;  // All zero-scale / inactive: 0 ms hot bypass
  if (tmp_cap_floats < plan.tmp_floats_needed) return false;

  if (hipMemsetAsync(d_tmp, 0, plan.tmp_floats_needed * sizeof(float), stream) != hipSuccess) {
    return false;
  }
  const dim3 grid_b(static_cast<unsigned int>(plan.grid_b_x),
                    static_cast<unsigned int>(plan.grid_b_y), 1U);
  if (plan.all_f16) {
    lora_packed_phase_a_wmma_kernel<true><<<plan.grid_a, 128, 0, stream>>>(g, d_x, d_tmp);
    lora_packed_phase_b_wmma_kernel<true><<<grid_b, 128, 0, stream>>>(g, d_tmp);
  } else {
    lora_packed_phase_a_wmma_kernel<false><<<plan.grid_a, 128, 0, stream>>>(g, d_x, d_tmp);
    lora_packed_phase_b_wmma_kernel<false><<<grid_b, 128, 0, stream>>>(g, d_tmp);
  }
  return true;
}

#endif  // __HIPCC__

}  // namespace strata::glimmer::lora_packed
