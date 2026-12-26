#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 7 Wave-2 Runner Wiring Helpers (Pure C++20)
//
// Connects Part 15 kernels to `glimmer_e2e_runner.cpp` with zero HIP
// dependency so the builder and eligibility logic can be unit-tested on host
// with `-std=c++20 -O2 -Wall -Wextra -Werror`.
//
//   1. `GlimmerPackedLoraGroup` builder for Q/K/V/Gate (slots 0..3) and
//      FFN_gate/FFN_up (slots 5..6), bounded by `M * 256 = 4,096` floats
//      (16 KiB) pre-allocated scratch (up to 4 stacked adapters, SCR = 0 B).
//   2. `df2_conv_s1_res_rmsnorm` fusion eligibility predicate for the 5-layer
//      DFlash-2 drafter (`STRATA_GLIMMER_DF2_DRAFT_FUSE=0/1`).
// ============================================================================

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "hip/glimmer_lora_packed_gfx1101.hpp"

namespace strata::glimmer::runner_w2 {

// Host-side mirror of df2_hip::verify_w2::verify_w2_enabled() (device header is
// not host-includable). Opt-in STRATA_GLIMMER_VERIFY_W2, default off.
inline bool verify_w2_enabled_host() noexcept {
  static const bool cached = []() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_VERIFY_W2");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
           std::strcmp(v, "on") == 0;
  }();
  return cached;
}

// Pre-allocated `d_blora_tmp_` sizing: M * 256 floats = 4,096 floats (16 KiB) at M=16.
// Supports up to 4 stacked adapters x 4 sibling projections x M=16 x rank=16.
inline constexpr std::size_t kBloraTmpFloatsPerM = 256ULL;
inline constexpr std::size_t kBloraTmpMaxFloats16 =
    static_cast<std::size_t>(lora_packed::kVerifyM) * kBloraTmpFloatsPerM;
inline constexpr std::size_t kBloraTmpMaxBytes16 = kBloraTmpMaxFloats16 * sizeof(float);

static_assert(kBloraTmpMaxFloats16 ==
                  lora_packed::GlimmerPackedLoraGroup::required_tmp_floats(
                      lora_packed::kMaxPackedAdapters),
              "d_blora_tmp_ M*256 sizing must cover 4 stacked adapters x 4 projs x 16 x 16");
static_assert(kBloraTmpMaxBytes16 == 16384ULL,
              "d_blora_tmp_ at M=16 must be exactly 16 KiB");

struct PackedLoraAdapterView {
  const void* d_a = nullptr;
  const void* d_b = nullptr;
  int rank = 0;
  bool is_f16 = false;
  float scale = 0.0f;
};

enum class PackedLoraBuildStatus : uint8_t {
  kPacked = 0,         // Valid non-empty packed group; caller launches packed kernels.
  kNoActiveSlots = 1,  // All slots absent or zero-scale; caller skips (0 launches).
  kFallback = 2,       // Outside packed constraints (M!=16, >4 adapters, r>16, tiny tmp).
};

struct PackedLoraBuildResult {
  PackedLoraBuildStatus status = PackedLoraBuildStatus::kFallback;
  lora_packed::GlimmerPackedLoraGroup group{};
};

// Generic builder for a packed LoRA group across `num_adapters` stacked
// adapters and `num_projs` (1..4) sibling projections.
// `get_slot(adapter_idx, proj_idx)` returns a `PackedLoraAdapterView`.
template <typename SlotGetter>
[[nodiscard]] inline PackedLoraBuildResult build_packed_lora_group(
    std::size_t num_adapters,
    SlotGetter&& get_slot,
    int num_projs,
    int M,
    int in_dim,
    const int* out_dims,
    float* const* d_ys,
    std::size_t tmp_cap_floats) noexcept {
  PackedLoraBuildResult res{};
  if (M != lora_packed::kVerifyM || in_dim <= 0 ||
      num_projs <= 0 || num_projs > lora_packed::kMaxPackedProjs ||
      out_dims == nullptr || d_ys == nullptr) {
    res.status = PackedLoraBuildStatus::kFallback;
    return res;
  }
  if (num_adapters == 0U) {
    res.status = PackedLoraBuildStatus::kNoActiveSlots;
    return res;
  }
  if (num_adapters > static_cast<std::size_t>(lora_packed::kMaxPackedAdapters)) {
    res.status = PackedLoraBuildStatus::kFallback;
    return res;
  }

  auto& g = res.group;
  g.num_adapters = static_cast<int>(num_adapters);
  g.num_projs = num_projs;
  g.M = M;
  g.in_dim = in_dim;
  for (int p = 0; p < num_projs; ++p) {
    g.out_dims[p] = out_dims[p];
    g.d_y[p] = d_ys[p];
  }

  for (std::size_t a = 0; a < num_adapters; ++a) {
    for (int p = 0; p < num_projs; ++p) {
      if (d_ys[p] == nullptr || out_dims[p] <= 0) continue;
      const PackedLoraAdapterView v = get_slot(a, p);
      if (v.d_a == nullptr || v.d_b == nullptr) continue;
      // Zero-scale hot-bypass: skip inactive slot cleanly without failing pack.
      if (v.scale == 0.0f || !std::isfinite(v.scale)) continue;
      if (v.rank <= 0 || v.rank > lora_packed::kMaxPackedRank) {
        res.status = PackedLoraBuildStatus::kFallback;
        return res;
      }
      g.slots[a][p].d_a = v.d_a;
      g.slots[a][p].d_b = v.d_b;
      g.slots[a][p].rank = v.rank;
      g.slots[a][p].is_f16 = v.is_f16 ? 1 : 0;
      g.slots[a][p].scale = v.scale;
    }
  }

  if (!g.validate()) {
    res.status = PackedLoraBuildStatus::kFallback;
    return res;
  }
  if (!g.has_any_active()) {
    res.status = PackedLoraBuildStatus::kNoActiveSlots;
    return res;
  }
  const std::size_t needed =
      lora_packed::GlimmerPackedLoraGroup::required_tmp_floats(g.num_adapters);
  if (tmp_cap_floats < needed) {
    res.status = PackedLoraBuildStatus::kFallback;
    return res;
  }
  res.status = PackedLoraBuildStatus::kPacked;
  return res;
}

// Convenience builder for Q/K/V/Gate (slots 0, 1, 2, 3).
template <typename SlotGetter>
[[nodiscard]] inline PackedLoraBuildResult build_packed_lora_qkvg(
    std::size_t num_adapters,
    SlotGetter&& get_slot,
    int M,
    int H,
    int Q,
    int KV,
    float* d_q,
    float* d_k,
    float* d_v,
    float* d_gate,
    std::size_t tmp_cap_floats) noexcept {
  const int out_dims[4] = {Q, KV, KV, Q};
  float* const d_ys[4] = {d_q, d_k, d_v, d_gate};
  return build_packed_lora_group(
      num_adapters, get_slot, 4, M, H, out_dims, d_ys, tmp_cap_floats);
}

// Convenience builder for FFN_gate / FFN_up (slots 5, 6).
template <typename SlotGetter>
[[nodiscard]] inline PackedLoraBuildResult build_packed_lora_ffn_gu(
    std::size_t num_adapters,
    SlotGetter&& get_slot,
    int M,
    int H,
    int I,
    float* d_ffn_gate,
    float* d_ffn_up,
    std::size_t tmp_cap_floats) noexcept {
  const int out_dims[2] = {I, I};
  float* const d_ys[2] = {d_ffn_gate, d_ffn_up};
  return build_packed_lora_group(
      num_adapters, get_slot, 2, M, H, out_dims, d_ys, tmp_cap_floats);
}

// Eligibility check for fused DFlash-2 drafter `conv(side=1) + res + rmsnorm`.
[[nodiscard]] inline constexpr bool can_fuse_df2_conv_s1_res_rmsnorm(
    bool fuse_enabled,
    int M,
    int H,
    const void* d_x,
    const void* d_dyn,
    const void* d_base,
    const void* d_res_f32,
    const void* d_w_next,
    const void* d_out_f32,
    const void* d_out_f16) noexcept {
  return fuse_enabled &&
         M > 0 && H > 0 && (H % 16 == 0) &&
         d_x != nullptr && d_dyn != nullptr && d_base != nullptr &&
         d_res_f32 != nullptr && d_w_next != nullptr &&
         (d_out_f32 != nullptr || d_out_f16 != nullptr);
}

}  // namespace strata::glimmer::runner_w2
