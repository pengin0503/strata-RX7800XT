#pragma once
// RDNA3 (gfx1101) IQ3_S / IQ3_XXS zero-LUT signed-INT8 repack & FFN-priority VRAM budgeter.
// Ported and adapted from upstream Niko1221/Strata v0.2.38 (commit 7fe4f2f0) for single RX 7800 XT (16 GiB VRAM).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::glimmer::hip_repack {

// Repacked quant type IDs matching upstream v0.2.38 Glimmer HIP conventions.
inline constexpr uint32_t kQtRpQ2 = 50U;        // IQ1/IQ2 2-bit repacked signed-INT8 SWAR
inline constexpr uint32_t kQtRpQ3 = 51U;        // IQ2/IQ3 3-bit repacked signed-INT8 SWAR
inline constexpr uint32_t kQtRpQ4Iq3s = 52U;    // 110 B -> 136 B (+23.6% VRAM), zero-LUT signed-INT8 unpack
inline constexpr uint32_t kQtRpQ4Iq3xxs = 53U;  //  98 B -> 136 B (+38.8% VRAM), v_perm_b32 16-entry LUT

// FFN-priority repack weights: FFN (gate/up/down) consumes ~80% of decode bandwidth on 30B dense/MoE models.
inline constexpr int kRepackPriorityFfn = 1000;
inline constexpr int kRepackPriorityAttn = 200;
inline constexpr int kRepackPriorityOutput = 100;

inline constexpr uint64_t kRepackReserveFloorBytes = 768ULL * 1024ULL * 1024ULL;  // max(768 MiB, total/16) = 1024 MiB on 16 GiB

/// Byte-wise signed-INT8 unpack from 4x packed 4-bit nibbles (0..15 -> -15, -13, ..., +15).
/// Eliminates the 2 KiB iq3s_grid LDS LUT and FP16 bias drift on RDNA3 Wave32.
/// Mathematical identity: ((nibble << 1) - 15) per byte, implemented carry-free across 4 lanes.
#if defined(__HIPCC__)
__device__ __host__
#endif
inline uint32_t q4_to_s8_packed4(uint32_t u) noexcept {
  const uint32_t doubled = (u & 0x0F0F0F0Fu) << 1;
  // Each byte of `doubled` is in [0, 30]; subtracting 15 yields signed int8 in [-15, +15].
  uint32_t out = 0u;
  for (int b = 0; b < 4; ++b) {
    const int32_t lane = static_cast<int32_t>((doubled >> (b * 8)) & 0xFFu) - 15;
    out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lane))) << (b * 8));
  }
  return out;
}

/// Exact 16-entry signed-INT8 codebook for IQ3_XXS packed as four 32-bit words (for RDNA3 v_perm_b32 LUT16).
inline constexpr uint32_t kIq3xxsLutWord0 = 0x0E0A0602u;  // +2, +6, +10, +14
inline constexpr uint32_t kIq3xxsLutWord1 = 0x1F1A1612u;  // +18, +22, +26, +31
inline constexpr uint32_t kIq3xxsLutWord2 = 0xF2F6FAFEu;  // -2, -6, -10, -14
inline constexpr uint32_t kIq3xxsLutWord3 = 0xE1E6EAEEu;  // -18, -22, -26, -31

#if defined(__HIPCC__)
__device__ __host__
#endif
inline int8_t iq3xxs_lut16_lookup(uint32_t idx4) noexcept {
  const uint32_t words[4] = {kIq3xxsLutWord0, kIq3xxsLutWord1, kIq3xxsLutWord2, kIq3xxsLutWord3};
  const uint32_t w = words[(idx4 >> 2) & 3u];
  return static_cast<int8_t>((w >> ((idx4 & 3u) * 8u)) & 0xFFu);
}

inline uint64_t repack_reserve_bytes(uint64_t total_vram_bytes) noexcept {
  return std::max<uint64_t>(kRepackReserveFloorBytes, total_vram_bytes / 16ULL);
}

/// Returns false when GLIMMER_IQ_REPACK=0 disables repacking.
inline bool iq_repack_enabled_from_env(const char* env_val = nullptr) noexcept {
  if (env_val == nullptr) {
    static const bool s_env_default = []() noexcept {
      const char* v = std::getenv("GLIMMER_IQ_REPACK");
      if (v == nullptr || v[0] == '\0') return true;
      return !(v[0] == '0' && v[1] == '\0');
    }();
    return s_env_default;
  }
  if (env_val[0] == '\0') return true;
  return !(env_val[0] == '0' && env_val[1] == '\0');
}

struct RepackCandidate {
  uint32_t tensor_id = 0;
  int priority = 0;
  uint64_t extra_vram_bytes = 0;
};

/// Select highest-priority tensors (FFN > attn > output) that fit within free_vram - max(768 MiB, total/16).
inline std::vector<uint32_t> plan_ffn_priority_repack(
    std::vector<RepackCandidate> candidates,
    uint64_t free_vram_bytes,
    uint64_t total_vram_bytes) {
  std::vector<uint32_t> selected;
  const uint64_t reserve = repack_reserve_bytes(total_vram_bytes);
  if (free_vram_bytes <= reserve) return selected;
  uint64_t budget = free_vram_bytes - reserve;
  std::stable_sort(candidates.begin(), candidates.end(), [](const RepackCandidate& a, const RepackCandidate& b) {
    if (a.priority != b.priority) return a.priority > b.priority;
    return a.extra_vram_bytes < b.extra_vram_bytes;
  });
  for (const auto& c : candidates) {
    if (c.extra_vram_bytes <= budget) {
      budget -= c.extra_vram_bytes;
      selected.push_back(c.tensor_id);
    }
  }
  return selected;
}

// RDNA3 Wave32 Q6_K WMMA zero-spill tiling constants (adapted from upstream v0.2.38 7fe4f2f0).
inline constexpr int kQ6kWmmaTileM = 16;
inline constexpr int kQ6kWmmaTileN = 16;
inline constexpr int kQ6kWmmaTileK = 16;
inline constexpr int kQ6kWmmaZeroSpillNt = 1;  // NT=1 avoids VGPR spills on 60-CU RDNA3 Wave32

/// Zero-LUT 2-bit signed-INT8 unpack for RP_Q2: 4x 2-bit lanes (0..3 -> -3, -1, +1, +3).
#if defined(__HIPCC__)
__device__ __host__
#endif
inline uint32_t q2_to_s8_packed4(uint32_t u) noexcept {
  const uint32_t doubled = (u & 0x03030303u) << 1;
  uint32_t out = 0u;
  for (int b = 0; b < 4; ++b) {
    const int32_t lane = static_cast<int32_t>((doubled >> (b * 8)) & 0xFFu) - 3;
    out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lane))) << (b * 8));
  }
  return out;
}

/// Zero-LUT 3-bit signed-INT8 unpack for RP_Q3: 4x 3-bit lanes (0..7 -> -7, -5, ..., +7).
#if defined(__HIPCC__)
__device__ __host__
#endif
inline uint32_t q3_to_s8_packed4(uint32_t u) noexcept {
  const uint32_t doubled = (u & 0x07070707u) << 1;
  uint32_t out = 0u;
  for (int b = 0; b < 4; ++b) {
    const int32_t lane = static_cast<int32_t>((doubled >> (b * 8)) & 0xFFu) - 7;
    out |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(lane))) << (b * 8));
  }
  return out;
}

/// Dynamic repack eviction planner: evicts lowest-priority (output -> attn -> FFN) repacked tensors
/// back to raw GGUF bytes until at least `need_vram_bytes` are reclaimed.
inline std::vector<uint32_t> select_repack_evictions_for_vram_pressure(
    std::vector<RepackCandidate> resident_repacked,
    uint64_t need_vram_bytes) {
  std::vector<uint32_t> evict_ids;
  if (need_vram_bytes == 0ULL) return evict_ids;
  std::stable_sort(resident_repacked.begin(), resident_repacked.end(),
                   [](const RepackCandidate& a, const RepackCandidate& b) {
                     if (a.priority != b.priority) return a.priority < b.priority;
                     return a.extra_vram_bytes > b.extra_vram_bytes;
                   });
  uint64_t reclaimed = 0ULL;
  for (const auto& c : resident_repacked) {
    evict_ids.push_back(c.tensor_id);
    reclaimed += c.extra_vram_bytes;
    if (reclaimed >= need_vram_bytes) break;
  }
  return evict_ids;
}


// --- Track 3: SYCL SOA-16 lossless IQ qtype IDs (60..65, zero collision with RP_* 50..53) ---
constexpr int kFastQtIq2Xxs  = 60;
constexpr int kFastQtIq2S16  = 61;
constexpr int kFastQtIq3Xxs  = 62;
constexpr int kFastQtIq3S    = 63;
constexpr int kFastQtIq1S    = 64;
constexpr int kFastQtIq1M    = 65;

constexpr int kWide64MaxKvSplits = 16;
constexpr int kWide64MaxSoloVerify = 64;
constexpr std::size_t kTileQ816BytesPerTile = 1280ULL;  // 16 rows x 64 cols (10 bpw effective)

constexpr int soa16_bytes_per_superblock(int fast_qt) noexcept {
  switch (fast_qt) {
    case kFastQtIq2Xxs: return 102;
    case kFastQtIq2S16: return 106;
    case kFastQtIq3Xxs: return 134;
    case kFastQtIq3S:   return 134;
    case kFastQtIq1S:   return 70;
    case kFastQtIq1M:   return 104;
    default: return 0;
  }
}

/// Deterministic Split-K WMMA heuristic tuned for RX 7800 XT (60 CUs, 64 MiB Infinity Cache).
constexpr int select_wmma_splitk_n_splits(int T, int N, int n_kt, std::size_t splitk_max_floats) noexcept {
  int sp = 1;
  if (T <= 16) {
    sp = (N <= 1024) ? 8 : ((N <= 4096) ? 4 : ((N <= 16384) ? 2 : 1));
  } else if (T <= 32) {
    sp = (N <= 1024) ? 4 : ((N <= 4096) ? 2 : 1);
  } else {
    sp = (N <= 1024) ? 2 : 1;
  }
  while (sp > 1 && (n_kt < sp * 4 || static_cast<std::size_t>(sp) * static_cast<std::size_t>(T) * static_cast<std::size_t>(N) > splitk_max_floats)) {
    sp /= 2;
  }
  return sp;
}

}  // namespace strata::glimmer::hip_repack
