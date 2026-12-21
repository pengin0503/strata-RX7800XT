#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Fused Stacked Multi-LoRA W4 Header (RX 7800 XT / gfx1101)
//
// Session 11 Part 18 (10-Parallel Wave 4, Track 7):
//   Targets measured hotspot: Muse Glimmer 1.5-30B 256K + 2 LoRAs
//   (58.22 tok/s, verify=69.72 ms/r vs 52.74 ms/r 0-LoRA -> +16.98 ms/r = +32.2%).
//
// Opt-in runtime env gate:
//   STRATA_GLIMMER_MULTILORA_W4=0/1  (default: 0 for safe A/B)
//
// Key properties:
//   - Fuses stacked Multi-LoRA (1..4 adapters, heterogeneous rank r <= 64,
//     M <= 16) `A (down) + alpha/r scale + B (up)` into a single
//     tile-persistent kernel (`glimmer_fused_multilora_ab_w4_kernel`).
//   - Keeps the entire [M, r_sum] FP32 intermediate (<= 16 * 256 * 4 B = 16 KiB)
//     strictly in LDS/registers instead of writing/reading `d_blora_tmp_` in HBM
//     between A and B, eliminating 2x HBM round-trips and collapsing 2*N LoRA
//     kernel launches per projection into 1 launch.
//   - Zero raw `v_dot4_i32_i8` inline ASM.
//   - Zero `static float* s_scratch`, zero `hipMalloc` during HIP-Graph capture,
//     SCR = 0 B, POD descriptors passed by value.
//   - Exact FP32 host reference matching kernel accumulation order bit-for-bit.
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::multilora_w4 {

inline constexpr int kMaxAdapters = 4;
inline constexpr int kMaxRankPerAdapter = 64;
inline constexpr int kMaxRSum = kMaxAdapters * kMaxRankPerAdapter;  // 256
inline constexpr int kMaxM = 16;
inline constexpr std::size_t kLdsIntermMaxFloats =
    static_cast<std::size_t>(kMaxM) * static_cast<std::size_t>(kMaxRSum);  // 4096 floats
inline constexpr std::size_t kLdsIntermMaxBytes =
    kLdsIntermMaxFloats * sizeof(float);  // 16384 B = 16 KiB
inline constexpr int kWaveSize = 32;
inline constexpr int kNumCUs = 60;          // RX 7800 XT (gfx1101)
inline constexpr int kBlockThreads = 128;   // 4 waves of Wave32

static_assert(kLdsIntermMaxBytes == 16384U, "LDS intermediate budget must be 16 KiB");

[[nodiscard]] inline bool parse_multilora_w4_env(const char* env) noexcept {
  if (env == nullptr || env[0] == '\0') return false;
  return env[0] == '1' || env[0] == 'y' || env[0] == 'Y' || env[0] == 't' || env[0] == 'T';
}

[[nodiscard]] inline bool glimmer_multilora_w4_enabled() noexcept {
  static const bool s_enabled = parse_multilora_w4_env(std::getenv("STRATA_GLIMMER_MULTILORA_W4"));
  return s_enabled;
}

// ============================================================================
// Portable IEEE-754 FP16 <-> FP32 helpers (host-safe, zero dependencies)
// ============================================================================
[[nodiscard]] inline float w4_fp16_to_fp32(uint16_t h) noexcept {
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

[[nodiscard]] inline uint16_t w4_fp32_to_fp16(float f) noexcept {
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
// POD Descriptors (HIP-Graph safe, passed by value, SCR = 0 B)
// ============================================================================
struct MultiLoraAdapterDesc {
  const void* d_a = nullptr;  // [rank, in_dim] row-major (FP16 if is_f16 != 0, else FP32)
  const void* d_b = nullptr;  // [out_dim, rank] row-major (FP16 if is_f16 != 0, else FP32)
  int rank = 0;               // 1..64
  int is_f16 = 0;             // 0 = FP32, 1 = FP16
  float alpha = 1.0f;         // LoRA alpha
  float user_scale = 1.0f;    // optional runtime multiplier (0 => hot-bypass)

  [[nodiscard]] inline float effective_scale() const noexcept {
    if (rank <= 0) return 0.0f;
    return user_scale * (alpha / static_cast<float>(rank));
  }

  [[nodiscard]] inline bool active() const noexcept {
    if (d_a == nullptr || d_b == nullptr) return false;
    if (rank <= 0 || rank > kMaxRankPerAdapter) return false;
    const float s = effective_scale();
    return s != 0.0f && std::isfinite(s);
  }
};

struct MultiLoraStackedDesc {
  int num_adapters = 0;  // 0..kMaxAdapters
  int M = 0;             // 1..kMaxM
  int in_dim = 0;
  int out_dim = 0;
  MultiLoraAdapterDesc adapters[kMaxAdapters] = {};

  [[nodiscard]] inline int active_adapter_count() const noexcept {
    int count = 0;
    const int n = (num_adapters < kMaxAdapters) ? num_adapters : kMaxAdapters;
    for (int a = 0; a < n; ++a) {
      if (adapters[a].active()) ++count;
    }
    return count;
  }

  [[nodiscard]] inline int active_r_sum() const noexcept {
    int r_sum = 0;
    const int n = (num_adapters < kMaxAdapters) ? num_adapters : kMaxAdapters;
    for (int a = 0; a < n; ++a) {
      if (adapters[a].active()) r_sum += adapters[a].rank;
    }
    return r_sum;
  }

  [[nodiscard]] inline std::size_t interm_bytes() const noexcept {
    if (M <= 0) return 0U;
    return static_cast<std::size_t>(M) * static_cast<std::size_t>(active_r_sum()) * sizeof(float);
  }

  [[nodiscard]] inline bool fits_lds_budget() const noexcept {
    return interm_bytes() <= kLdsIntermMaxBytes;
  }

  [[nodiscard]] inline bool validate() const noexcept {
    if (num_adapters < 0 || num_adapters > kMaxAdapters) return false;
    if (M <= 0 || M > kMaxM) return false;
    if (in_dim <= 0 || out_dim <= 0) return false;
    if (active_r_sum() > kMaxRSum) return false;
    return fits_lds_budget();
  }
};

// ============================================================================
// Exact HBM Byte-Savings & Launch-Reduction Calculator
// ============================================================================
struct MultiLoraSavingsStats {
  int active_adapters = 0;
  int r_sum = 0;
  std::size_t lds_interm_bytes = 0U;
  std::size_t hbm_tmp_write_bytes_saved = 0U;
  std::size_t hbm_tmp_read_bytes_saved = 0U;
  std::size_t hbm_tmp_roundtrip_bytes_saved = 0U;
  int sequential_launches_per_proj = 0;  // 2 * active_adapters (A + B per adapter)
  int fused_launches_per_proj = 0;       // 1 if active_adapters > 0 else 0
  int launches_saved_per_proj = 0;
  double launch_reduction_ratio = 1.0;
  double launch_reduction_pct = 0.0;
  bool valid = false;

  [[nodiscard]] constexpr std::size_t total_hbm_bytes_saved(
      int num_layers,
      int projs_per_layer) const noexcept {
    if (num_layers <= 0 || projs_per_layer <= 0) return 0U;
    return hbm_tmp_roundtrip_bytes_saved *
           static_cast<std::size_t>(num_layers) *
           static_cast<std::size_t>(projs_per_layer);
  }

  [[nodiscard]] constexpr int total_launches_saved(
      int num_layers,
      int projs_per_layer) const noexcept {
    if (num_layers <= 0 || projs_per_layer <= 0) return 0;
    return launches_saved_per_proj * num_layers * projs_per_layer;
  }
};

[[nodiscard]] inline MultiLoraSavingsStats compute_multilora_savings_from_dims(
    int M,
    int active_adapters,
    int r_sum) noexcept {
  MultiLoraSavingsStats st{};
  if (M <= 0 || M > kMaxM || active_adapters < 0 || active_adapters > kMaxAdapters ||
      r_sum < 0 || r_sum > kMaxRSum) {
    return st;
  }
  st.valid = true;
  st.active_adapters = active_adapters;
  st.r_sum = r_sum;
  st.lds_interm_bytes =
      static_cast<std::size_t>(M) * static_cast<std::size_t>(r_sum) * sizeof(float);
  st.hbm_tmp_write_bytes_saved = st.lds_interm_bytes;
  st.hbm_tmp_read_bytes_saved = st.lds_interm_bytes;
  st.hbm_tmp_roundtrip_bytes_saved = 2U * st.lds_interm_bytes;
  st.sequential_launches_per_proj = 2 * active_adapters;
  st.fused_launches_per_proj = (active_adapters > 0) ? 1 : 0;
  st.launches_saved_per_proj = st.sequential_launches_per_proj - st.fused_launches_per_proj;
  if (st.sequential_launches_per_proj > 0 && st.fused_launches_per_proj > 0) {
    st.launch_reduction_ratio =
        static_cast<double>(st.sequential_launches_per_proj) /
        static_cast<double>(st.fused_launches_per_proj);
    st.launch_reduction_pct =
        100.0 * static_cast<double>(st.launches_saved_per_proj) /
        static_cast<double>(st.sequential_launches_per_proj);
  }
  return st;
}

[[nodiscard]] inline MultiLoraSavingsStats compute_multilora_savings(
    const MultiLoraStackedDesc& desc) noexcept {
  if (!desc.validate()) return MultiLoraSavingsStats{};
  return compute_multilora_savings_from_dims(
      desc.M, desc.active_adapter_count(), desc.active_r_sum());
}

// ============================================================================
// Bit-Exact FP32 Parity Checker
// ============================================================================
struct ParityReport {
  std::size_t count = 0U;
  std::size_t mismatch_count = 0U;
  std::size_t first_mismatch_idx = 0U;
  float max_abs_err = 0.0f;
  float max_rel_err = 0.0f;
  bool bit_exact = true;
};

[[nodiscard]] inline ParityReport compare_fp32_bit_exact(
    const float* ref,
    const float* got,
    std::size_t n) noexcept {
  ParityReport rep{};
  rep.count = n;
  if (n == 0U || ref == nullptr || got == nullptr) {
    rep.bit_exact = (n == 0U);
    return rep;
  }
  for (std::size_t i = 0U; i < n; ++i) {
    uint32_t rb = 0U;
    uint32_t gb = 0U;
    std::memcpy(&rb, &ref[i], sizeof(uint32_t));
    std::memcpy(&gb, &got[i], sizeof(uint32_t));
    if (rb != gb) {
      if (rep.mismatch_count == 0U) {
        rep.first_mismatch_idx = i;
      }
      ++rep.mismatch_count;
      rep.bit_exact = false;
    }
    const float abs_err = std::fabs(ref[i] - got[i]);
    if (abs_err > rep.max_abs_err) rep.max_abs_err = abs_err;
    const float denom = std::max(1.0e-12f, std::fabs(ref[i]));
    const float rel_err = abs_err / denom;
    if (rel_err > rep.max_rel_err) rep.max_rel_err = rel_err;
  }
  return rep;
}

// ============================================================================
// Host Reference Implementations (Sequential baseline & Fused LDS-resident W4)
// ============================================================================
[[nodiscard]] inline float w4_load_elem_cpu(
    const void* ptr,
    std::size_t idx,
    int is_f16) noexcept {
  if (is_f16 != 0) {
    return w4_fp16_to_fp32(static_cast<const uint16_t*>(ptr)[idx]);
  }
  return static_cast<const float*>(ptr)[idx];
}

// Sequential baseline: per-adapter `lora_a -> write tmp -> read tmp -> scale -> lora_b -> Y += delta`
inline bool run_sequential_multilora_ref_cpu(
    const MultiLoraStackedDesc& desc,
    const float* x,
    float* y,
    std::size_t* out_hbm_tmp_bytes = nullptr) noexcept {
  if (out_hbm_tmp_bytes != nullptr) *out_hbm_tmp_bytes = 0U;
  if (!desc.validate() || x == nullptr || y == nullptr) return false;

  float tmp_hbm[kMaxM * kMaxRankPerAdapter];
  std::size_t total_tmp_bytes = 0U;

  for (int a = 0; a < desc.num_adapters; ++a) {
    const MultiLoraAdapterDesc& ad = desc.adapters[a];
    if (!ad.active()) continue;
    const float scale = ad.effective_scale();
    const std::size_t ad_tmp_bytes =
        static_cast<std::size_t>(desc.M) * static_cast<std::size_t>(ad.rank) * sizeof(float);

    // Phase A: X [M, in_dim] * A^T [in_dim, rank] -> write d_blora_tmp_
    for (int m = 0; m < desc.M; ++m) {
      const float* xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.in_dim);
      for (int r = 0; r < ad.rank; ++r) {
        const std::size_t a_row = static_cast<std::size_t>(r) * static_cast<std::size_t>(desc.in_dim);
        float acc = 0.0f;
        for (int k = 0; k < desc.in_dim; ++k) {
          acc += xm[k] * w4_load_elem_cpu(ad.d_a, a_row + static_cast<std::size_t>(k), ad.is_f16);
        }
        tmp_hbm[static_cast<std::size_t>(m) * static_cast<std::size_t>(ad.rank) +
                static_cast<std::size_t>(r)] = acc * scale;
      }
    }
    total_tmp_bytes += ad_tmp_bytes;  // HBM write

    // Phase B: read d_blora_tmp_ * B^T [rank, out_dim] -> Y[m, o] += delta
    for (int m = 0; m < desc.M; ++m) {
      float* ym = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.out_dim);
      const float* tm = tmp_hbm + static_cast<std::size_t>(m) * static_cast<std::size_t>(ad.rank);
      for (int o = 0; o < desc.out_dim; ++o) {
        const std::size_t b_row = static_cast<std::size_t>(o) * static_cast<std::size_t>(ad.rank);
        float acc = 0.0f;
        for (int r = 0; r < ad.rank; ++r) {
          acc += tm[r] * w4_load_elem_cpu(ad.d_b, b_row + static_cast<std::size_t>(r), ad.is_f16);
        }
        ym[o] += acc;
      }
    }
    total_tmp_bytes += ad_tmp_bytes;  // HBM read
  }

  if (out_hbm_tmp_bytes != nullptr) *out_hbm_tmp_bytes = total_tmp_bytes;
  return true;
}

// Fused LDS-resident host reference: mirrors `glimmer_fused_multilora_ab_w4_kernel`
// accumulation order bit-for-bit using a stack-local <=16 KiB intermediate buffer.
inline bool run_fused_multilora_ab_w4_cpu(
    const MultiLoraStackedDesc& desc,
    const float* x,
    float* y,
    std::size_t* out_lds_bytes = nullptr) noexcept {
  if (out_lds_bytes != nullptr) *out_lds_bytes = 0U;
  if (!desc.validate() || x == nullptr || y == nullptr) return false;

  const int r_sum = desc.active_r_sum();
  if (r_sum == 0) return true;  // All inactive / zero-scale hot bypass

  float lds_interm[kLdsIntermMaxFloats];  // <= 16 KiB, zero heap/HBM intermediate

  // Phase 1: Down-projection A + alpha/r scale into LDS [M, r_sum]
  int r_off = 0;
  for (int a = 0; a < desc.num_adapters; ++a) {
    const MultiLoraAdapterDesc& ad = desc.adapters[a];
    if (!ad.active()) continue;
    const float scale = ad.effective_scale();
    for (int m = 0; m < desc.M; ++m) {
      const float* xm = x + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.in_dim);
      float* dst = lds_interm + static_cast<std::size_t>(m) * static_cast<std::size_t>(r_sum) +
                   static_cast<std::size_t>(r_off);
      for (int r = 0; r < ad.rank; ++r) {
        const std::size_t a_row = static_cast<std::size_t>(r) * static_cast<std::size_t>(desc.in_dim);
        float acc = 0.0f;
        for (int k = 0; k < desc.in_dim; ++k) {
          acc += xm[k] * w4_load_elem_cpu(ad.d_a, a_row + static_cast<std::size_t>(k), ad.is_f16);
        }
        dst[r] = acc * scale;
      }
    }
    r_off += ad.rank;
  }

  // Phase 2: Up-projection B from LDS [M, r_sum], accumulating all adapters before writing Y
  // Match sequential adapter-by-adapter addition to Y for bit-exact FP32 parity.
  for (int m = 0; m < desc.M; ++m) {
    float* ym = y + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.out_dim);
    const float* tm_base =
        lds_interm + static_cast<std::size_t>(m) * static_cast<std::size_t>(r_sum);
    for (int o = 0; o < desc.out_dim; ++o) {
      float y_val = ym[o];
      int cur_off = 0;
      for (int a = 0; a < desc.num_adapters; ++a) {
        const MultiLoraAdapterDesc& ad = desc.adapters[a];
        if (!ad.active()) continue;
        const std::size_t b_row = static_cast<std::size_t>(o) * static_cast<std::size_t>(ad.rank);
        const float* tm = tm_base + static_cast<std::size_t>(cur_off);
        float acc = 0.0f;
        for (int r = 0; r < ad.rank; ++r) {
          acc += tm[r] * w4_load_elem_cpu(ad.d_b, b_row + static_cast<std::size_t>(r), ad.is_f16);
        }
        y_val += acc;
        cur_off += ad.rank;
      }
      ym[o] = y_val;
    }
  }

  if (out_lds_bytes != nullptr) {
    *out_lds_bytes = static_cast<std::size_t>(desc.M) * static_cast<std::size_t>(r_sum) * sizeof(float);
  }
  return true;
}

// ============================================================================
// RDNA3 (gfx1101) Wave32 Tile-Persistent Fused Stacked Multi-LoRA Kernel
// ============================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ float w4_load_elem_gpu(
    const void* ptr,
    std::size_t idx,
    int is_f16) {
  if (is_f16 != 0) {
    return __half2float(static_cast<const __half*>(ptr)[idx]);
  }
  return static_cast<const float*>(ptr)[idx];
}

// Single-launch fused stacked Multi-LoRA kernel:
//   - Keeps [M, r_sum] (<= 16 * 256 * 4 B = 16 KiB) strictly in LDS (`s_interm`).
//   - Eliminates `d_blora_tmp_` HBM write & read round-trips.
//   - Persistent across output column tiles on RX 7800 XT (60 CUs, Wave32).
//   - Bit-exact FP32 accumulation matching `run_sequential_multilora_ref_cpu`.
//   - Zero raw v_dot4_i32_i8 ASM, zero static scratch, zero hipMalloc, SCR = 0 B.
__global__ void __launch_bounds__(kBlockThreads, 2) glimmer_fused_multilora_ab_w4_kernel(
    MultiLoraStackedDesc desc,
    const float* __restrict__ X,
    float* __restrict__ Y) {
  __shared__ float s_interm[kLdsIntermMaxFloats];  // Exactly 16 KiB

  const int r_sum = desc.active_r_sum();
  if (r_sum == 0 || desc.M <= 0 || desc.in_dim <= 0 || desc.out_dim <= 0) return;

  const int tid = threadIdx.x;
  const int bdim = blockDim.x;

  // Phase 1: Down-projection A + alpha/r scale -> LDS s_interm[M, r_sum]
  int r_off = 0;
  for (int a = 0; a < desc.num_adapters; ++a) {
    const MultiLoraAdapterDesc ad = desc.adapters[a];
    if (!ad.active()) continue;
    const float scale = ad.effective_scale();
    const int total_mr = desc.M * ad.rank;
    for (int idx = tid; idx < total_mr; idx += bdim) {
      const int m = idx / ad.rank;
      const int r = idx - m * ad.rank;
      const float* xm = X + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.in_dim);
      const std::size_t a_row =
          static_cast<std::size_t>(r) * static_cast<std::size_t>(desc.in_dim);
      float acc = 0.0f;
      for (int k = 0; k < desc.in_dim; ++k) {
        acc += xm[k] * w4_load_elem_gpu(ad.d_a, a_row + static_cast<std::size_t>(k), ad.is_f16);
      }
      s_interm[static_cast<std::size_t>(m) * static_cast<std::size_t>(r_sum) +
               static_cast<std::size_t>(r_off + r)] = acc * scale;
    }
    r_off += ad.rank;
  }
  __syncthreads();

  // Phase 2: Tile-persistent up-projection B directly from LDS s_interm -> Y[M, out_dim]
  const int o_start = blockIdx.x * bdim + tid;
  const int o_stride = gridDim.x * bdim;
  for (int o = o_start; o < desc.out_dim; o += o_stride) {
    for (int m = 0; m < desc.M; ++m) {
      float* y_ptr = Y + static_cast<std::size_t>(m) * static_cast<std::size_t>(desc.out_dim) +
                     static_cast<std::size_t>(o);
      float y_val = *y_ptr;
      const float* tm_base =
          s_interm + static_cast<std::size_t>(m) * static_cast<std::size_t>(r_sum);
      int cur_off = 0;
      for (int a = 0; a < desc.num_adapters; ++a) {
        const MultiLoraAdapterDesc ad = desc.adapters[a];
        if (!ad.active()) continue;
        const std::size_t b_row =
            static_cast<std::size_t>(o) * static_cast<std::size_t>(ad.rank);
        const float* tm = tm_base + static_cast<std::size_t>(cur_off);
        float acc = 0.0f;
        for (int r = 0; r < ad.rank; ++r) {
          acc += tm[r] * w4_load_elem_gpu(ad.d_b, b_row + static_cast<std::size_t>(r), ad.is_f16);
        }
        y_val += acc;
        cur_off += ad.rank;
      }
      *y_ptr = y_val;
    }
  }
}

// HIP-Graph-safe dispatcher: 1 kernel launch, 0 hipMalloc, 0 d_blora_tmp_.
inline bool launch_fused_multilora_ab_w4(
    const MultiLoraStackedDesc& desc,
    const float* d_x,
    float* d_y,
    hipStream_t stream) {
  if (!glimmer_multilora_w4_enabled() || d_x == nullptr || d_y == nullptr) return false;
  if (!desc.validate()) return false;
  if (desc.active_adapter_count() == 0) return true;  // Hot bypass: 0 launches

  const int needed_blocks = (desc.out_dim + kBlockThreads - 1) / kBlockThreads;
  const int grid_x = (needed_blocks < kNumCUs) ? needed_blocks : kNumCUs;
  glimmer_fused_multilora_ab_w4_kernel<<<
      static_cast<unsigned int>(grid_x),
      static_cast<unsigned int>(kBlockThreads),
      0U,
      stream>>>(desc, d_x, d_y);
  return true;
}

#endif  // __HIPCC__

}  // namespace strata::glimmer::multilora_w4
