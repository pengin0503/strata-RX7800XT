#pragma once

#include "glimmer_config.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::vision {

// ============================================================================
// Perception Encoder (ViT-G/14) & Odd-Frame-Safe Video Packer
// Fixes llama.cpp PR #35170 (odd frame count skipped with temporal_patch=2)
// Enforces use_ij_pos_encoding=true (rejects incompatible Glimmer 1.0 mmproj)
// ============================================================================
inline constexpr uint32_t kVitLayers = 50;
inline constexpr uint32_t kVitHidden = 1536;
inline constexpr uint32_t kVitHeads = 16;   // head_dim = 96
inline constexpr uint32_t kVitFfn = 8960;
inline constexpr uint32_t kPatchSize = 14;
inline constexpr uint32_t kTemporalPatchSize = 2;
inline constexpr uint32_t kSpatialMergeSize = 2; // 2x2 pixel-shuffle
inline constexpr uint32_t kMaxImageTokens = 4096;
inline constexpr uint32_t kMaxVideoFrames = 600;
inline constexpr uint64_t kOfficialMmprojQ4Bytes = 1664299827ULL; // 1.55 GiB Q4_K_M
// Wave s11p62: mmproj Q4_K_M (1.55 GiB) + 512 MiB activation/guardband (~2.05 GiB) so valid
// full-GPU GSQ-RCO plans with ~1-2 GiB margin after mmproj are not spuriously downgraded to CPU.
inline constexpr uint64_t kMinFreeVramForGpuVision = kOfficialMmprojQ4Bytes + 512ULL * 1024ULL * 1024ULL;

enum class VisionMode : uint8_t {
  kDisabled = 0,   // --vision off / --no-vision: zero VRAM/RAM cost
  kCpuOffload = 1, // --vision cpu / --no-mmproj-offload: PE runs in DDR5
  kGpu = 2,        // --vision gpu: Full VRAM residency (falls back to CPU if insufficient VRAM)
  kAuto = 3,       // --vision auto: GPU VRAM if >= mmproj + safety_floor free, else Pinned DDR5 CPU
};

[[nodiscard]] inline bool parse_vision_mode(std::string_view s, VisionMode& out) noexcept {
  if (s == "off" || s == "disabled" || s == "none") { out = VisionMode::kDisabled; return true; }
  if (s == "cpu") { out = VisionMode::kCpuOffload; return true; }
  if (s == "gpu") { out = VisionMode::kGpu; return true; }
  if (s == "auto") { out = VisionMode::kAuto; return true; }
  return false;
}

[[nodiscard]] constexpr std::string_view vision_mode_name(VisionMode m) noexcept {
  switch (m) {
    case VisionMode::kDisabled:   return "off";
    case VisionMode::kCpuOffload: return "cpu";
    case VisionMode::kGpu:        return "gpu";
    case VisionMode::kAuto:       return "auto";
  }
  return "off";
}

enum class PerceptionStatus : uint8_t {
  kOk = 0,
  kDisabled,
  kIncompatiblePosEncoding, // Glimmer 1.0 mmproj (use_ij_pos_encoding == false)
  kInvalidFrameGeometry,
  kExceedsFrameLimit,
};

struct PerceptionConfig {
  uint32_t num_layers = kVitLayers;
  uint32_t hidden_size = kVitHidden;
  uint32_t num_heads = kVitHeads;
  uint32_t intermediate_size = kVitFfn;
  uint32_t patch_size = kPatchSize;
  uint32_t temporal_patch_size = kTemporalPatchSize;
  uint32_t merge_size = kSpatialMergeSize;
  uint32_t projector_in_dim = kVitHidden * kSpatialMergeSize * kSpatialMergeSize; // 6144
  uint32_t projector_hidden_dim = 4096;
  uint32_t projector_out_dim = GlimmerConfig::kHiddenSize; // 6656
  bool use_ij_pos_encoding = true; // Mandatory for Glimmer 1.5
  VisionMode mode = VisionMode::kDisabled;
  uint64_t mmproj_weight_bytes = kOfficialMmprojQ4Bytes;
  uint64_t min_free_vram_for_gpu = kMinFreeVramForGpuVision;
};

[[nodiscard]] inline VisionMode resolve_vision_mode(VisionMode requested,
                                                    uint64_t free_vram_bytes,
                                                    const PerceptionConfig& cfg,
                                                    uint64_t safety_floor_bytes = 768ULL * 1024ULL * 1024ULL) noexcept {
  if (requested == VisionMode::kDisabled) return VisionMode::kDisabled;
  if (requested == VisionMode::kAuto || requested == VisionMode::kGpu) {
    // v0.2.47 elastic vision reserve: subtraction avoids overflow and
    // respects the actual projector, not just a fixed model-size estimate.
    if (free_vram_bytes < cfg.mmproj_weight_bytes ||
        free_vram_bytes - cfg.mmproj_weight_bytes < safety_floor_bytes)
      return VisionMode::kCpuOffload;
    if (requested == VisionMode::kAuto) return VisionMode::kGpu;
  }
  if (requested == VisionMode::kGpu && free_vram_bytes < cfg.min_free_vram_for_gpu) {
    return VisionMode::kCpuOffload; // Guardrail prevents OOM on 12/16 GiB GPUs
  }
  return requested;
}

[[nodiscard]] inline PerceptionStatus validate_mmproj_compatibility(
    bool mmproj_has_ij_pos_encoding) noexcept {
  return mmproj_has_ij_pos_encoding ? PerceptionStatus::kOk
                                    : PerceptionStatus::kIncompatiblePosEncoding;
}

struct FrameRGB {
  uint32_t width = 0;
  uint32_t height = 0;
  std::span<const float> chw_rgb; // [3, height, width]
};

struct PackedTemporalBatch {
  uint32_t valid_frames = 0;
  uint32_t padded_frames = 0;
  uint32_t temporal_pairs = 0;
  uint32_t pad_tail_count = 0;
  std::vector<uint32_t> source_frame_indices; // len == padded_frames; replicates F_{N-1}
};

// Ceiling-aligned temporal packing prevents llama.cpp #35170's silent drop of the last
// frame when frame count N is odd (e.g. N=1 image or N=5 video frames -> replicates F_{N-1}).
[[nodiscard]] inline PerceptionStatus pack_video_frames(
    std::span<const FrameRGB> frames,
    PackedTemporalBatch& out,
    uint32_t temporal_patch_size = kTemporalPatchSize,
    uint32_t max_frames = kMaxVideoFrames) {
  out = PackedTemporalBatch{};
  if (frames.empty() || temporal_patch_size == 0) {
    return PerceptionStatus::kInvalidFrameGeometry;
  }
  if (frames.size() > max_frames) {
    return PerceptionStatus::kExceedsFrameLimit;
  }
  const uint32_t w0 = frames.front().width;
  const uint32_t h0 = frames.front().height;
  if (w0 == 0 || h0 == 0) {
    return PerceptionStatus::kInvalidFrameGeometry;
  }
  // Checked 64-bit multiplication for 3 * w0 * h0.
  const uint64_t wh = static_cast<uint64_t>(w0) * static_cast<uint64_t>(h0);
  if (wh > (std::numeric_limits<uint64_t>::max() / 3ULL)) {
    return PerceptionStatus::kInvalidFrameGeometry;
  }
  const uint64_t expected_elems = 3ULL * wh;
  for (const auto& f : frames) {
    if (f.width != w0 || f.height != h0 || f.chw_rgb.size() != expected_elems) {
      return PerceptionStatus::kInvalidFrameGeometry;
    }
  }

  const uint64_t n64 = static_cast<uint64_t>(frames.size());
  const uint64_t tp64 = static_cast<uint64_t>(temporal_patch_size);
  const uint64_t pairs64 = (n64 + tp64 - 1ULL) / tp64;
  if (pairs64 > (std::numeric_limits<uint32_t>::max() / tp64)) {
    return PerceptionStatus::kInvalidFrameGeometry;
  }
  const uint32_t n = static_cast<uint32_t>(n64);
  const uint32_t pairs = static_cast<uint32_t>(pairs64);
  const uint32_t padded = static_cast<uint32_t>(pairs64 * tp64);

  out.valid_frames = n;
  out.padded_frames = padded;
  out.temporal_pairs = pairs;
  out.pad_tail_count = padded - n;
  out.source_frame_indices.reserve(padded);
  for (uint32_t i = 0; i < padded; ++i) {
    out.source_frame_indices.push_back(std::min(i, n - 1U));
  }
  return PerceptionStatus::kOk;
}

struct PatchGridCoord {
  uint32_t i = 0;
  uint32_t j = 0;
};

[[nodiscard]] inline std::vector<PatchGridCoord> build_ij_coords(uint32_t grid_h,
                                                                 uint32_t grid_w) {
  std::vector<PatchGridCoord> coords;
  const uint64_t total = static_cast<uint64_t>(grid_h) * static_cast<uint64_t>(grid_w);
  if (total == 0 || total > static_cast<uint64_t>(kMaxImageTokens) * 16ULL) {
    return coords;
  }
  coords.reserve(static_cast<size_t>(total));
  for (uint32_t i = 0; i < grid_h; ++i) {
    for (uint32_t j = 0; j < grid_w; ++j) {
      coords.push_back(PatchGridCoord{i, j});
    }
  }
  return coords;
}

}  // namespace strata::glimmer::vision
