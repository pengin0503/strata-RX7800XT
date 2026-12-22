#pragma once
// ============================================================================
// Muse Glimmer 1.5-30B — Track 6 Global Q8_0 Split-K=16 Workspace Expansion &
// 2-Stage Wave32 Online LSE Merge (gfx1101, Session 11 Part 18, Wave 4)
//
// Opt-in switch: STRATA_GLIMMER_GLOBAL_Q8_W4=0|1 (default 0 for safe A/B)
//
// Builds on Part 17 Track 7 (glimmer_global_q8_w3_gfx1101.hpp) and closes
// its workspace clamp caveat where the legacy 66,560 B (16,640 float) buffer
// clamped adaptive Split-K to SK=4 even at 32K..256K context:
//   - Target hotspot: 256K Q8_0 Global Attention (verify = 52.74 ms/r 0-LoRA,
//     69.72 ms/r +2 LoRAs on RX 7800 XT gfx1101, 60 CUs, Wave32, ROCm 10.2).
//   - Legacy workspace: 4 * 16 * 260 = 16,640 floats (66,560 B, max SK=4).
//   - Wave-4 workspace: 16 * 16 * 260 = 66,560 floats (266,240 B, max SK=16).
//     Note: 16 * 260 = 4,160 floats/split matches W3's exact per-split layout
//     of 32 Q heads * (128 head_dim + 2 meta [part_m, part_l]) = 4,160 floats.
//
// Constraints honored:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B (0 B LDS shared memory in all kernels)
//   - STRATA_KV_FP8 = 0 (exact Q8_0 136 B/head)
//   - Opt-in default = 0
// ============================================================================

#include "glimmer_global_q8_w3_gfx1101.hpp"
#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::glimmer::df2_hip::global_sk16_w4 {

// --- Wave-4 Pre-Capture Split-K Workspace Sizing Constants ------------------
inline constexpr int kQ8SplitKMaxSplitsW4 = 16;
inline constexpr int kQ8SplitKLegacySplits = 4;
inline constexpr int kQ8SplitKRowsPerSplitW4 = 16;       // M=16 tile rows
inline constexpr int kQ8SplitKRowStrideFloatsW4 = 260;  // 256 head_dim + 4 meta/pad
inline constexpr std::size_t kQ8SplitKFloatsPerSplitW4 =
    static_cast<std::size_t>(kQ8SplitKRowsPerSplitW4) *
    static_cast<std::size_t>(kQ8SplitKRowStrideFloatsW4);  // 4,160 floats/split

inline constexpr std::size_t kQ8SplitKWsFloatsLegacy =
    static_cast<std::size_t>(kQ8SplitKLegacySplits) * kQ8SplitKFloatsPerSplitW4;  // 16,640 floats
inline constexpr std::size_t kQ8SplitKWsBytesLegacy =
    kQ8SplitKWsFloatsLegacy * sizeof(float);  // 66,560 B

inline constexpr std::size_t kQ8SplitKWsFloatsW4 =
    static_cast<std::size_t>(kQ8SplitKMaxSplitsW4) * kQ8SplitKFloatsPerSplitW4;  // 66,560 floats
inline constexpr std::size_t kQ8SplitKWsBytesW4 =
    kQ8SplitKWsFloatsW4 * sizeof(float);  // 266,240 B

inline constexpr int kQ8SplitKScratchBytesW4 = 0;  // SCR = 0 B invariant
inline constexpr int kQ8SplitKLdsBytesW4 = 0;      // 0 B LDS invariant
inline constexpr int kQ8SplitKKvFp8W4 = 0;        // STRATA_KV_FP8 = 0 invariant
inline constexpr float kLog2E = 1.44269504088896340736f;

// Compile-time invariants locking exact workspace sizing & W3 layout parity.
static_assert(kQ8SplitKFloatsPerSplitW4 == 4160ULL, "Per-split stride must be 16*260 = 4,160 floats");
static_assert(kQ8SplitKWsFloatsLegacy == 16640ULL, "Legacy workspace must be 16,640 floats");
static_assert(kQ8SplitKWsBytesLegacy == 66560ULL, "Legacy workspace must be 66,560 B");
static_assert(kQ8SplitKWsFloatsW4 == 66560ULL, "W4 workspace must be 66,560 floats");
static_assert(kQ8SplitKWsBytesW4 == 266240ULL, "W4 workspace must be 266,240 B");
static_assert(kQ8SplitKWsFloatsLegacy == global_q8_w3::q8_splitk_ws_floats(4),
              "Legacy W4 constant must match Part 17 Track 7 S=4 workspace");
static_assert(kQ8SplitKWsFloatsW4 == global_q8_w3::q8_splitk_ws_floats(16),
              "W4 workspace constant must match Part 17 Track 7 S=16 workspace");
static_assert(kQ8SplitKScratchBytesW4 == 0, "SCR must remain 0 B");
static_assert(kQ8SplitKLdsBytesW4 == 0, "LDS must remain 0 B");
static_assert(kQ8SplitKKvFp8W4 == 0, "STRATA_KV_FP8 must remain 0");

// --- Opt-in Runtime Flag (default 0) ----------------------------------------
inline bool is_global_q8_w4_enabled() {
  return strata::rdna3::env_enabled("STRATA_GLIMMER_GLOBAL_Q8_W4", false);
}

// --- Adaptive Split-K Selector (SK in {1, 4, 8, 16}, zero hipMalloc) --------
//   <=  2K (2048)  -> 1
//   <= 16K (16384) -> 4
//   <= 64K (65536) -> 8
//   >  64K         -> 16
// Automatically clamped to floor(ws_floats / (16 * 260)) and snapped down to
// the largest supported tier in {1, 4, 8, 16} for 100% backward safety.
inline constexpr int select_global_q8_splitk_w4(int kv_len, std::size_t ws_floats) {
  const std::size_t max_splits_raw = ws_floats / kQ8SplitKFloatsPerSplitW4;
  if (kv_len <= 2048 || max_splits_raw < 4ULL) {
    return 1;
  }

  int ideal = 4;
  if (kv_len > 65536) {
    ideal = 16;
  } else if (kv_len > 16384) {
    ideal = 8;
  } else {
    ideal = 4;
  }

  int cap = 4;
  if (max_splits_raw >= 16ULL) {
    cap = 16;
  } else if (max_splits_raw >= 8ULL) {
    cap = 8;
  } else {
    cap = 4;
  }

  return (ideal < cap) ? ideal : cap;
}

inline constexpr std::size_t q8_splitk_ws_floats_w4(int splits) {
  return (splits > 0) ? (static_cast<std::size_t>(splits) * kQ8SplitKFloatsPerSplitW4) : 0ULL;
}

inline constexpr std::size_t q8_splitk_ws_bytes_w4(int splits) {
  return q8_splitk_ws_floats_w4(splits) * sizeof(float);
}

// --- Workspace Sizing Metadata Struct (zero allocation) ---------------------
struct Q8SplitKWorkspaceSpecW4 {
  int max_splits;
  std::size_t floats_per_split;
  std::size_t total_floats;
  std::size_t total_bytes;
  int scratch_bytes;
  int lds_bytes;
};

inline constexpr Q8SplitKWorkspaceSpecW4 get_w4_workspace_spec() {
  return Q8SplitKWorkspaceSpecW4{
      kQ8SplitKMaxSplitsW4,
      kQ8SplitKFloatsPerSplitW4,
      kQ8SplitKWsFloatsW4,
      kQ8SplitKWsBytesW4,
      kQ8SplitKScratchBytesW4,
      kQ8SplitKLdsBytesW4,
  };
}

// --- Host-Testable 2-Stage Online Log-Sum-Exp Split-K Merge (0 B LDS) -------
// Merges `splits` partial attention states (m_s, l_s, o_s[0..dim-1]) using:
//   Stage 1: global_max = max_{s: l_s > 0} m_s
//   Stage 2: w_s = exp(m_s - global_max)   [or exp2((m_s - global_max) * log2(e))]
//            global_l = sum_s l_s * w_s
//            out[d]   = (sum_s o_s[d] * w_s) / global_l
// Optional `out_lse` receives global_max + log(global_l).
// Safe for extreme logit ranges (e.g. [-80, +80] or beyond) and empty splits.
inline void merge_q8_splitk_lse_w4(
    const float* part_m,     // [splits] (strided by ml_stride)
    const float* part_l,     // [splits] (strided by ml_stride)
    const float* part_o,     // [splits, dim] (split s starts at s * o_stride)
    float* out_o,            // [dim]
    float* out_lse,          // optional single float output
    int splits,
    int dim,
    std::size_t ml_stride = 1ULL,
    std::size_t o_stride = 0ULL,
    bool use_exp2 = false) {
  if (!out_o || dim <= 0) {
    if (out_lse) *out_lse = -std::numeric_limits<float>::infinity();
    return;
  }
  if (!part_m || !part_l || !part_o || splits <= 0) {
    for (int d = 0; d < dim; ++d) out_o[d] = 0.0f;
    if (out_lse) *out_lse = -std::numeric_limits<float>::infinity();
    return;
  }
  const std::size_t eff_o_stride = (o_stride > 0ULL) ? o_stride : static_cast<std::size_t>(dim);

  // Stage 1: max shift across active splits (l > 0 and finite m)
  float global_max = -std::numeric_limits<float>::infinity();
  bool any_active = false;
  for (int s = 0; s < splits; ++s) {
    const std::size_t ml_idx = static_cast<std::size_t>(s) * ml_stride;
    const float l = part_l[ml_idx];
    const float m = part_m[ml_idx];
    if (l > 0.0f && std::isfinite(m)) {
      if (!any_active || m > global_max) {
        global_max = m;
        any_active = true;
      }
    }
  }

  if (!any_active) {
    for (int d = 0; d < dim; ++d) out_o[d] = 0.0f;
    if (out_lse) *out_lse = -std::numeric_limits<float>::infinity();
    return;
  }

  // Stage 2: numerically stable weighted accumulation (0 B LDS)
  for (int d = 0; d < dim; ++d) out_o[d] = 0.0f;
  float global_l = 0.0f;
  for (int s = 0; s < splits; ++s) {
    const std::size_t ml_idx = static_cast<std::size_t>(s) * ml_stride;
    const float l = part_l[ml_idx];
    const float m = part_m[ml_idx];
    if (!(l > 0.0f) || !std::isfinite(m)) continue;
    const float diff = m - global_max;
    const float w = use_exp2 ? std::exp2(diff * kLog2E) : std::exp(diff);
    global_l += l * w;
    const float* o_ptr = part_o + static_cast<std::size_t>(s) * eff_o_stride;
    for (int d = 0; d < dim; ++d) {
      out_o[d] = std::fma(o_ptr[d], w, out_o[d]);
    }
  }

  const float inv_l = (global_l > 0.0f && std::isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
  for (int d = 0; d < dim; ++d) {
    out_o[d] *= inv_l;
  }
  if (out_lse) {
    *out_lse = (global_l > 0.0f) ? (global_max + std::log(global_l))
                                 : -std::numeric_limits<float>::infinity();
  }
}

#if defined(__HIPCC__)
// --- gfx1101 Wave32 2-Stage Online LSE Merge Kernel (0 B LDS, SCR = 0 B) ----
// Each Wave32 block merges kSplits partial states for one Q head (dim = 128,
// 4 elements/lane across 32 lanes). Uses register-only reductions and zero
// shared memory (0 B LDS).
template <int kSplits, bool kUseExp2 = false>
__global__ void __launch_bounds__(32) merge_q8_splitk_lse_w4_kernel(
    const float* __restrict__ Gate,     // optional [32, 128]; nullptr skips gate
    const float* __restrict__ part_m,   // [kSplits, 32]
    const float* __restrict__ part_l,   // [kSplits, 32]
    const float* __restrict__ part_o,   // [kSplits, 32, 128]
    float* __restrict__ out_f32,        // optional [32, 128]
    uint16_t* __restrict__ out_f16,     // optional [32, 128]
    float* __restrict__ out_lse) {      // optional [32]
  const int qh = blockIdx.x;    // 0..31
  const int lane = threadIdx.x; // 0..31

  // Stage 1: max shift across active splits
  float global_max = -1.0e38f;
  bool any_active = false;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float l = part_l[ml_idx];
    const float m = part_m[ml_idx];
    if (l > 0.0f && isfinite(m)) {
      if (!any_active || m > global_max) {
        global_max = m;
        any_active = true;
      }
    }
  }

  float global_l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Stage 2: shifted expf/exp2f weighted sum
  if (any_active) {
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
      const float l = part_l[ml_idx];
      const float m = part_m[ml_idx];
      if (!(l > 0.0f) || !isfinite(m)) continue;
      const float diff = m - global_max;
      const float d2 = diff * kLog2E; const float w = (isfinite(d2) && d2 > -126.9f) ? exp2f(d2) : 0.0f;
      global_l += l * w;
      const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
      o0 = fmaf(part_o[po_off + 0], w, o0);
      o1 = fmaf(part_o[po_off + 1], w, o1);
      o2 = fmaf(part_o[po_off + 2], w, o2);
      o3 = fmaf(part_o[po_off + 3], w, o3);
    }
  }

  const float inv_l = (global_l > 0.0f && isfinite(global_l)) ? (1.0f / global_l) : 0.0f;
  if (out_lse && lane == 0) {
    out_lse[qh] = (any_active && global_l > 0.0f && isfinite(global_l))
                      ? (global_max + logf(global_l))
                      : -INFINITY;
  }

  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float y = vals[j];
    if (Gate) {
      const float g = Gate[q_off + j];
      if (isfinite(g)) {
        const float sig = (g < -88.0f) ? 0.0f : ((g > 88.0f) ? 1.0f : (1.0f / (1.0f + exp2f(-g * kLog2E))));
        y *= sig;
      } else {
        y = 0.0f;
      }
    }
    if (!isfinite(y)) y = 0.0f;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

template <int kSplits>
inline void launch_gqa16_global_q8_sk16_w4_impl(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_splitk_ws,
    float* d_out_f32, uint16_t* d_out_f16, float* d_out_lse,
    int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  const std::size_t ml_floats = global_q8_w3::q8_splitk_ml_floats(kSplits);
  float* d_part_m = d_splitk_ws;
  float* d_part_l = d_splitk_ws + ml_floats;
  float* d_part_o = d_splitk_ws + 2ULL * ml_floats;
  dim3 grid_p1(global_q8_w3::kNumQHeads, kSplits);
  global_q8_w3::gqa16_global_q8_adaptive_vec4_kernel<kSplits>
      <<<grid_p1, global_q8_w3::kWave32, 0, stream>>>(
          d_q, d_k_cache_q8, d_v_cache_q8, d_part_m, d_part_l, d_part_o,
          start_pos, kv_cap, d_pos_ptr);
  merge_q8_splitk_lse_w4_kernel<kSplits, true>
      <<<global_q8_w3::kNumQHeads, global_q8_w3::kWave32, 0, stream>>>(
          d_gate, d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16, d_out_lse);
}

// Adaptive Wave-4 entry point: returns false if SK == 1 (caller falls through
// to single-pass kernel) or if workspace is null/insufficient. Zero hipMalloc.
inline bool launch_gqa16_global_q8_sk16_w4(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_splitk_ws, std::size_t ws_floats,
    float* d_out_f32, uint16_t* d_out_f16, float* d_out_lse,
    int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  if (!d_splitk_ws || !d_q || !d_k_cache_q8 || !d_v_cache_q8 ||
      (!d_out_f32 && !d_out_f16) || kv_cap <= 0) {
    return false;
  }
  const int clamped_pos = (start_pos >= kv_cap) ? (kv_cap - 1) : start_pos;
  const int ctx_len = d_pos_ptr ? kv_cap : ((clamped_pos >= 0) ? (clamped_pos + 1) : 0);
  const int sk = select_global_q8_splitk_w4(ctx_len, ws_floats);
  if (sk == 16) {
    launch_gqa16_global_q8_sk16_w4_impl<16>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, d_out_lse, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  if (sk == 8) {
    launch_gqa16_global_q8_sk16_w4_impl<8>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, d_out_lse, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  if (sk == 4) {
    launch_gqa16_global_q8_sk16_w4_impl<4>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_splitk_ws,
        d_out_f32, d_out_f16, d_out_lse, start_pos, kv_cap, stream, d_pos_ptr);
    return true;
  }
  return false;
}
#endif

}  // namespace strata::glimmer::df2_hip::global_sk16_w4
