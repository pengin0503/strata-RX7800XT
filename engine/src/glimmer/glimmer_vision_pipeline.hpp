#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Track 7: Vision Pipeline & vision_preprocess.hpp Bridge
//
// Strictly read-only reuse of engine/include/strata/core/vision_preprocess.hpp:
//   - strata::core::VisionOut
//   - strata::core::vision_prep::Size
//   - strata::core::vision_prep::reader_size
//   - strata::core::vision_prep::pillow_resize_bicubic_rgba8
//   - strata::core::vision_prep::picture_planes
//   - strata::core::vision_prep::write_sve1_file / read_sve1_file
//
// Wires --vision auto|gpu|cpu|off with mem::ResidencyPlan::resolved_vision
// and guard::audit_glimmer_runtime(), enforces pixel/tile/VRAM safety caps,
// runs synthetic CPU reference PE+mmproj or GPU VRAM / async-H2D contract,
// and expands <|image|> (GlimmerConfig::kImageTokenId = 200092) placeholders
// into soft vision token embeddings.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_memory_planner.hpp"
#include "glimmer_perception_encoder.hpp"
#include "glimmer_rx7800xt_guard.hpp"

#include "strata/common/checked_io.hpp"
#include <cstdlib>
#include "strata/core/vision_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <new>
#include <stdexcept>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer::vision_pipeline {

enum class VisionPipelineStatus : uint8_t {
  kOk = 0,
  kDisabled,
  kIncompatibleMmproj,      // use_ij_pos_encoding == false (Glimmer 1.0)
  kInvalidImageInput,       // zero dims, unsupported channels, size mismatch, overflow
  kExceedsPixelLimit,       // raw width/height or total pixels exceed safety cap
  kExceedsTileLimit,        // dynamic tile grid or merged token count exceeds cap
  kInsufficientVram,        // explicit VRAM cap / guard check failed without fallback
  kPlaceholderMismatch,     // image count != <|image|> placeholder count
  kDispatchFailed,          // encoder / async H2D backend returned false
  kIoError,                 // SVE1 read/write failure
  kHostAllocationFailed,
};

[[nodiscard]] constexpr std::string_view status_name(VisionPipelineStatus s) noexcept {
  switch (s) {
    case VisionPipelineStatus::kOk:                  return "ok";
    case VisionPipelineStatus::kDisabled:            return "disabled";
    case VisionPipelineStatus::kIncompatibleMmproj:  return "incompatible_mmproj";
    case VisionPipelineStatus::kInvalidImageInput:   return "invalid_image_input";
    case VisionPipelineStatus::kExceedsPixelLimit:   return "exceeds_pixel_limit";
    case VisionPipelineStatus::kExceedsTileLimit:    return "exceeds_tile_limit";
    case VisionPipelineStatus::kInsufficientVram:    return "insufficient_vram";
    case VisionPipelineStatus::kPlaceholderMismatch: return "placeholder_mismatch";
    case VisionPipelineStatus::kDispatchFailed:      return "dispatch_failed";
    case VisionPipelineStatus::kHostAllocationFailed: return "host_allocation_failed";
    case VisionPipelineStatus::kIoError:             return "io_error";
  }
  return "unknown";
}

struct VisionSafetyLimits {
  uint32_t max_input_width = 8192U;
  uint32_t max_input_height = 8192U;
  uint64_t max_input_pixels = 33554432ULL;   // 32 MP hard cap (before RGBA8 alloc)
  uint32_t tile_size = 448U;                 // 448 = 16 * 28 (exact multiple of patch*merge)
  uint32_t min_tiles = 1U;
  uint32_t max_tiles = 12U;                  // up to 12 dynamic high-res tiles + 1 thumbnail
  uint32_t min_image_tokens = 64U;
  uint32_t max_image_tokens = vision::kMaxImageTokens;  // 4096
  uint64_t vram_safety_floor_bytes = 768ULL * mem::kMiB;
  uint64_t max_h2d_staging_bytes = 256ULL * mem::kMiB;
};

struct RawImageInput {
  uint32_t width = 0U;
  uint32_t height = 0U;
  uint32_t channels = 3U;  // 3 = RGB8, 4 = RGBA8
  std::span<const uint8_t> pixels;
};

struct PreprocessedTile {
  uint32_t tile_x = 0U;
  uint32_t tile_y = 0U;
  bool is_thumbnail = false;
  strata::core::vision_prep::Size canvas_size{};
  uint32_t grid_h = 0U;
  uint32_t grid_w = 0U;
  std::vector<float> chw_rgb;  // [3, canvas_size.h, canvas_size.w] in [-1, 1]
};

struct PreprocessedImage {
  uint32_t src_width = 0U;
  uint32_t src_height = 0U;
  uint32_t align_px = 0U;
  uint32_t tiles_x = 1U;
  uint32_t tiles_y = 1U;
  uint32_t total_tokens = 0U;
  std::vector<PreprocessedTile> tiles;
};

[[nodiscard]] constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  return strata::common::checked_mul_u64(a, b, out);
}

[[nodiscard]] inline VisionPipelineStatus convert_to_rgba8(
    const RawImageInput& img,
    const VisionSafetyLimits& limits,
    std::vector<uint8_t>& out_rgba) {
  out_rgba.clear();
  if (img.width == 0U || img.height == 0U || (img.channels != 3U && img.channels != 4U)) {
    return VisionPipelineStatus::kInvalidImageInput;
  }
  if (img.width > limits.max_input_width || img.height > limits.max_input_height) {
    return VisionPipelineStatus::kExceedsPixelLimit;
  }
  uint64_t pixels = 0ULL;
  if (!checked_mul_u64(img.width, img.height, pixels)) {
    return VisionPipelineStatus::kInvalidImageInput;
  }
  if (pixels > limits.max_input_pixels) {
    return VisionPipelineStatus::kExceedsPixelLimit;
  }
  uint64_t expected_in = 0ULL;
  if (!checked_mul_u64(pixels, img.channels, expected_in) ||
      img.pixels.size() != static_cast<size_t>(expected_in)) {
    return VisionPipelineStatus::kInvalidImageInput;
  }
  uint64_t rgba_bytes = 0ULL;
  if (!checked_mul_u64(pixels, 4ULL, rgba_bytes)) {
    return VisionPipelineStatus::kInvalidImageInput;
  }
  out_rgba.resize(static_cast<size_t>(rgba_bytes));
  if (img.channels == 4U) {
    std::copy(img.pixels.begin(), img.pixels.end(), out_rgba.begin());
  } else {
    const size_t n = static_cast<size_t>(pixels);
    for (size_t i = 0; i < n; ++i) {
      out_rgba[i * 4U + 0U] = img.pixels[i * 3U + 0U];
      out_rgba[i * 4U + 1U] = img.pixels[i * 3U + 1U];
      out_rgba[i * 4U + 2U] = img.pixels[i * 3U + 2U];
      out_rgba[i * 4U + 3U] = 255U;
    }
  }
  return VisionPipelineStatus::kOk;
}

[[nodiscard]] inline std::pair<uint32_t, uint32_t> select_dynamic_tile_grid(
    uint32_t width,
    uint32_t height,
    uint32_t tile_size,
    uint32_t min_tiles,
    uint32_t max_tiles) noexcept {
  if (width == 0U || height == 0U || tile_size == 0U || max_tiles == 0U) {
    return {0U, 0U};
  }
  const uint32_t eff_min = std::max(1U, std::min(min_tiles, max_tiles));
  if (width <= tile_size && height <= tile_size && eff_min == 1U) {
    return {1U, 1U};
  }

  const double target_ratio = static_cast<double>(width) / static_cast<double>(height);
  const double image_area = static_cast<double>(width) * static_cast<double>(height);
  const double tile_area = static_cast<double>(tile_size) * static_cast<double>(tile_size);

  double best_diff = std::numeric_limits<double>::infinity();
  uint32_t best_x = 1U;
  uint32_t best_y = 1U;

  for (uint32_t total = eff_min; total <= max_tiles; ++total) {
    for (uint32_t tx = 1U; tx <= total; ++tx) {
      if ((total % tx) != 0U) continue;
      const uint32_t ty = total / tx;
      const double grid_ratio = static_cast<double>(tx) / static_cast<double>(ty);
      const double diff = std::abs(target_ratio - grid_ratio);
      if (diff < best_diff) {
        best_diff = diff;
        best_x = tx;
        best_y = ty;
      } else if (diff == best_diff) {
        if (image_area > 0.5 * tile_area * static_cast<double>(total)) {
          best_x = tx;
          best_y = ty;
        }
      }
    }
  }
  return {best_x, best_y};
}

enum class VisionBackendKind : uint8_t {
  kDisabled = 0,
  kCpuPinnedDdr5 = 1,
  kGpuVram = 2,
};

struct VisionDispatchStats {
  uint64_t images_encoded = 0ULL;
  uint64_t tiles_encoded = 0ULL;
  uint64_t tokens_produced = 0ULL;
  uint64_t h2d_bytes_staged = 0ULL;
  uint32_t h2d_async_transfers = 0U;
  uint32_t gpu_fallback_to_cpu_count = 0U;
};

class IVisionEncoderBackend {
 public:
  virtual ~IVisionEncoderBackend() = default;
  [[nodiscard]] virtual VisionBackendKind kind() const noexcept = 0;

  [[nodiscard]] virtual bool encode_and_project(
      const PreprocessedImage& img,
      const vision::PerceptionConfig& cfg,
      strata::core::VisionOut& out,
      VisionDispatchStats& stats,
      std::string* err = nullptr,
      const std::function<bool()>& should_cancel = nullptr) = 0;

  // Wave s11p39: Dynamic runtime Vision RAM offload hooks (RX 7800 XT 16 GB).
  // When text-only / idle, GPU-resident mmproj (~1.55 GiB Q4) can be evicted to host RAM
  // and reloaded on demand before the next image turn.
  [[nodiscard]] virtual bool is_gpu_resident() const noexcept { return false; }
  [[nodiscard]] virtual uint64_t resident_vram_bytes() const noexcept { return 0ULL; }
  [[nodiscard]] virtual bool evict_to_host_ram(std::string* /*err*/) noexcept { return false; }
  [[nodiscard]] virtual bool reload_to_device(std::string* /*err*/) noexcept { return false; }
};

[[nodiscard]] inline bool vision_dynamic_offload_enabled() noexcept {
  const bool enabled = []() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_VISION_DYNAMIC_OFFLOAD");
    return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y');
  }();
  return enabled;
}

class SyntheticCpuVisionBackend final : public IVisionEncoderBackend {
 public:
  [[nodiscard]] VisionBackendKind kind() const noexcept override {
    return VisionBackendKind::kCpuPinnedDdr5;
  }

  [[nodiscard]] bool encode_and_project(
      const PreprocessedImage& img,
      const vision::PerceptionConfig& cfg,
      strata::core::VisionOut& out,
      VisionDispatchStats& stats,
      std::string* err = nullptr,
      const std::function<bool()>& should_cancel = nullptr) override {
    if (should_cancel && should_cancel()) {
      if (err) *err = "cancelled";
      return false;
    }
    if (vision::validate_mmproj_compatibility(cfg.use_ij_pos_encoding) !=
        vision::PerceptionStatus::kOk) {
      if (err) *err = "incompatible mmproj (requires use_ij_pos_encoding=true)";
      return false;
    }
    if (img.tiles.empty() || img.total_tokens == 0U || cfg.projector_out_dim == 0U) {
      if (err) *err = "empty preprocessed image or zero projector_out_dim";
      return false;
    }

    uint64_t total_floats = 0ULL;
    if (!checked_mul_u64(img.total_tokens, cfg.projector_out_dim, total_floats)) {
      if (err) *err = "VisionOut buffer size overflow";
      return false;
    }

    out = strata::core::VisionOut{};
    out.rows = static_cast<int64_t>(img.total_tokens);
    out.dim = static_cast<int64_t>(cfg.projector_out_dim);
    out.grid_h = static_cast<int64_t>(img.tiles.front().grid_h);
    out.grid_w = static_cast<int64_t>(img.tiles.front().grid_w);
    out.main.assign(static_cast<size_t>(total_floats), 0.0f);

    const uint32_t out_dim = cfg.projector_out_dim;
    size_t tok_cursor = 0U;

    for (const auto& tile : img.tiles) {
      vision::FrameRGB frame{
          static_cast<uint32_t>(tile.canvas_size.w),
          static_cast<uint32_t>(tile.canvas_size.h),
          tile.chw_rgb,
      };
      vision::PackedTemporalBatch packed{};
      if (vision::pack_video_frames(
              std::span<const vision::FrameRGB>(&frame, 1U),
              packed,
              cfg.temporal_patch_size) != vision::PerceptionStatus::kOk) {
        if (err) *err = "pack_video_frames rejected tile geometry";
        return false;
      }

      const auto coords = vision::build_ij_coords(tile.grid_h, tile.grid_w);
      if (coords.size() != static_cast<size_t>(tile.grid_h) * tile.grid_w) {
        if (err) *err = "build_ij_coords returned mismatched coordinate count";
        return false;
      }

      const size_t plane = static_cast<size_t>(tile.canvas_size.w) *
                           static_cast<size_t>(tile.canvas_size.h);
      const size_t patch_px = static_cast<size_t>(img.align_px);

      if (coords.size() > static_cast<size_t>(img.total_tokens) - tok_cursor) {
        if (err) *err = "tile token count exceeds PreprocessedImage::total_tokens";
        return false;
      }
      for (size_t idx = 0; idx < coords.size(); ++idx) {
        const auto c = coords[idx];
        double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
        uint64_t count = 0ULL;
        const size_t y0 = static_cast<size_t>(c.i) * patch_px;
        const size_t x0 = static_cast<size_t>(c.j) * patch_px;
        const size_t w_px = static_cast<size_t>(tile.canvas_size.w);
        for (size_t dy = 0; dy < patch_px; ++dy) {
          const size_t row_off = (y0 + dy) * w_px + x0;
          for (size_t dx = 0; dx < patch_px; ++dx) {
            const float r = tile.chw_rgb[row_off + dx];
            const float g = tile.chw_rgb[plane + row_off + dx];
            const float b = tile.chw_rgb[2U * plane + row_off + dx];
            sum_r += std::isfinite(r) ? r : 0.0f;
            sum_g += std::isfinite(g) ? g : 0.0f;
            sum_b += std::isfinite(b) ? b : 0.0f;
            ++count;
          }
        }
        const float inv = (count > 0ULL) ? (1.0f / static_cast<float>(count)) : 0.0f;
        const float mr = static_cast<float>(sum_r) * inv;
        const float mg = static_cast<float>(sum_g) * inv;
        const float mb = static_cast<float>(sum_b) * inv;
        const float pos_i = static_cast<float>(c.i) / static_cast<float>(std::max(1U, tile.grid_h));
        const float pos_j = static_cast<float>(c.j) / static_cast<float>(std::max(1U, tile.grid_w));
        const float tile_tag = tile.is_thumbnail
                                   ? 0.0f
                                   : static_cast<float>(tile.tile_x + 1U + tile.tile_y * 4U) * 0.05f;

        float* dst = out.main.data() + tok_cursor * out_dim;
        for (uint32_t d = 0U; d < out_dim; ++d) {
          const float w = std::sin(static_cast<float>(d + 1U) * 0.13f + pos_i + pos_j + tile_tag);
          const float ch = (d % 3U == 0U) ? mr : ((d % 3U == 1U) ? mg : mb);
          const float val = (ch * 0.5f + 0.1f * (pos_i - pos_j)) * w;
          dst[d] = std::isfinite(val) ? val : 0.0f;
        }
        ++tok_cursor;
      }
    }

    const uint64_t embed_bytes = total_floats * sizeof(float);
    ++stats.images_encoded;
    stats.tiles_encoded += img.tiles.size();
    stats.tokens_produced += img.total_tokens;
    stats.h2d_bytes_staged += embed_bytes;
    ++stats.h2d_async_transfers;
    return true;
  }
};

struct MultimodalTokenOrEmbed {
  bool is_soft_embed = false;
  int32_t token_id = 0;
  uint32_t image_index = 0U;
  uint32_t embed_row = 0U;
};

struct ExpandedPrompt {
  std::vector<MultimodalTokenOrEmbed> sequence;
  uint32_t total_text_tokens = 0U;
  uint32_t total_vision_tokens = 0U;
};

[[nodiscard]] inline VisionPipelineStatus expand_image_placeholders(
    std::span<const int32_t> prompt_tokens,
    std::span<const strata::core::VisionOut> image_outputs,
    uint32_t expected_dim,
    ExpandedPrompt& out,
    int32_t image_token_id = GlimmerConfig::kImageTokenId) {
  out = ExpandedPrompt{};
  size_t placeholder_count = 0U;
  for (int32_t tok : prompt_tokens) {
    if (tok == image_token_id) ++placeholder_count;
  }
  if (placeholder_count != image_outputs.size()) {
    return VisionPipelineStatus::kPlaceholderMismatch;
  }

  const size_t text_count = prompt_tokens.size() - placeholder_count;
  if (text_count > UINT32_MAX || image_outputs.size() > UINT32_MAX)
    return VisionPipelineStatus::kExceedsTileLimit;
  uint64_t vision_count = 0;
  for (const auto& vo : image_outputs) {
    if (vo.rows <= 0 || vo.dim <= 0 || static_cast<uint64_t>(vo.dim) != expected_dim) {
      return VisionPipelineStatus::kInvalidImageInput;
    }
    if (static_cast<uint64_t>(vo.rows) > UINT32_MAX - vision_count)
      return VisionPipelineStatus::kExceedsTileLimit;
    vision_count += static_cast<uint64_t>(vo.rows);
    uint64_t need = 0ULL;
    if (!checked_mul_u64(static_cast<uint64_t>(vo.rows), static_cast<uint64_t>(vo.dim), need) ||
        vo.main.size() != static_cast<size_t>(need)) {
      return VisionPipelineStatus::kInvalidImageInput;
    }
  }

  if (vision_count > out.sequence.max_size() ||
      text_count > out.sequence.max_size() - vision_count)
    return VisionPipelineStatus::kExceedsTileLimit;
  try {
    out.sequence.reserve(static_cast<size_t>(vision_count) + text_count);
  } catch (const std::bad_alloc&) {
    return VisionPipelineStatus::kHostAllocationFailed;
  }
  uint32_t img_idx = 0U;
  for (int32_t tok : prompt_tokens) {
    if (tok == image_token_id) {
      const auto& vo = image_outputs[img_idx];
      for (int64_t r = 0; r < vo.rows; ++r) {
        out.sequence.push_back(MultimodalTokenOrEmbed{
            true,
            tok,
            img_idx,
            static_cast<uint32_t>(r),
        });
        ++out.total_vision_tokens;
      }
      ++img_idx;
    } else {
      out.sequence.push_back(MultimodalTokenOrEmbed{
          false,
          tok,
          0U,
          0U,
      });
      ++out.total_text_tokens;
    }
  }
  return VisionPipelineStatus::kOk;
}

struct VisionResolutionReport {
  vision::VisionMode requested_mode = vision::VisionMode::kDisabled;
  mem::Residency planner_resolved = mem::Residency::kDisabled;
  vision::VisionMode effective_mode = vision::VisionMode::kDisabled;
  bool vram_guard_ok = true;
  bool fell_back_to_cpu = false;
  uint64_t vram_margin_mib = 0ULL;
};

class GlimmerVisionPipeline {
 public:
  GlimmerVisionPipeline(vision::PerceptionConfig cfg = {},
                        VisionSafetyLimits limits = {})
      : cfg_(std::move(cfg)), limits_(limits) {}

  [[nodiscard]] VisionResolutionReport resolve_with_plan(
      vision::VisionMode cli_mode,
      const mem::ResidencyPlan& plan,
      const guard::GlimmerMall64MiBManager& mall,
      strata::common::PlatformKind platform = strata::common::detect_host_platform(),
      uint64_t vram_used_mib_override = 0ULL,
      uint64_t ram_used_mib_override = 0ULL,
      uint64_t swap_used_mib = 0ULL,
      std::string_view weight_quant = "Magnitude-IQ3_XXS") noexcept {
    VisionResolutionReport rep{};
    rep.requested_mode = cli_mode;
    rep.planner_resolved = plan.resolved_vision;
    rep.vram_margin_mib = plan.vram_margin / mem::kMiB;

    if (cli_mode == vision::VisionMode::kDisabled ||
        plan.resolved_vision == mem::Residency::kDisabled) {
      rep.effective_mode = vision::VisionMode::kDisabled;
      cfg_.mode = rep.effective_mode;
      active_mode_ = rep.effective_mode;
      return rep;
    }

    if (plan.resolved_vision == mem::Residency::kPinnedHostRam ||
        cli_mode == vision::VisionMode::kCpuOffload) {
      rep.effective_mode = vision::VisionMode::kCpuOffload;
      rep.fell_back_to_cpu = (cli_mode == vision::VisionMode::kGpu ||
                              cli_mode == vision::VisionMode::kAuto);
      cfg_.mode = rep.effective_mode;
      active_mode_ = rep.effective_mode;
      return rep;
    }

    guard::GlimmerRuntimeAuditInput ain{};
    ain.platform = platform;
    ain.vram_mib = (vram_used_mib_override > 0ULL) ? vram_used_mib_override
                                                    : (plan.vram_used / mem::kMiB);
    ain.ram_mib = (ram_used_mib_override > 0ULL) ? ram_used_mib_override
                                                  : (plan.ram_pinned / mem::kMiB);
    ain.swap_used_mib = swap_used_mib;
    ain.weight_quant = weight_quant;
    ain.mmproj_offloaded_to_gpu = true;
    ain.has_vram_margin_report = true;
    ain.vram_margin_after_mmproj_mib = rep.vram_margin_mib;
    ain.safety_floor_mib = std::max<uint64_t>(768ULL, limits_.vram_safety_floor_bytes / mem::kMiB);

    const auto audit = guard::audit_glimmer_runtime(ain, mall);
    rep.vram_guard_ok = audit.ok;
    // Wave s11p39: Only add mmproj_weight_bytes back when the planner actually charged it to GPU VRAM.
    const uint64_t pre_mmproj_margin =
        (plan.resolved_vision == mem::Residency::kGpuVram)
            ? (plan.vram_margin <= std::numeric_limits<uint64_t>::max() - cfg_.mmproj_weight_bytes
                   ? plan.vram_margin + cfg_.mmproj_weight_bytes
                   : std::numeric_limits<uint64_t>::max())
            : plan.vram_margin;
    const vision::VisionMode guard_mode = vision::resolve_vision_mode(
        cli_mode, pre_mmproj_margin, cfg_,
        limits_.vram_safety_floor_bytes);

    if (audit.ok && guard_mode == vision::VisionMode::kGpu) {
      rep.effective_mode = vision::VisionMode::kGpu;
    } else {
      rep.effective_mode = vision::VisionMode::kCpuOffload;
      rep.fell_back_to_cpu = true;
    }
    cfg_.mode = rep.effective_mode;
    active_mode_ = rep.effective_mode;
    return rep;
  }

  [[nodiscard]] VisionPipelineStatus preprocess(
      const RawImageInput& img,
      PreprocessedImage& out,
      bool enable_dynamic_tiling = true) const {
    out = PreprocessedImage{};
    if (active_mode_ == vision::VisionMode::kDisabled) {
      return VisionPipelineStatus::kDisabled;
    }
    if (!cfg_.merge_size || cfg_.patch_size > UINT32_MAX / cfg_.merge_size)
      return VisionPipelineStatus::kInvalidImageInput;
    const uint32_t align = cfg_.patch_size * cfg_.merge_size;
    if (align == 0U || limits_.tile_size == 0U || (limits_.tile_size % align) != 0U) {
      return VisionPipelineStatus::kInvalidImageInput;
    }

    std::vector<uint8_t> rgba;
    const auto conv = convert_to_rgba8(img, limits_, rgba);
    if (conv != VisionPipelineStatus::kOk) return conv;

    out.src_width = img.width;
    out.src_height = img.height;
    out.align_px = align;

    // 1. Global thumbnail via strata::core::vision_prep::reader_size + picture_planes
    const strata::core::vision_prep::Size thumb_size = strata::core::vision_prep::reader_size(
        static_cast<int64_t>(img.width),
        static_cast<int64_t>(img.height),
        static_cast<int64_t>(align),
        static_cast<int64_t>(limits_.min_image_tokens),
        static_cast<int64_t>(limits_.max_image_tokens));
    if (thumb_size.w <= 0 || thumb_size.h <= 0 ||
        (thumb_size.w % align) != 0 || (thumb_size.h % align) != 0) {
      return VisionPipelineStatus::kInvalidImageInput;
    }
    const uint64_t thumb_grid_w = static_cast<uint64_t>(thumb_size.w / align);
    const uint64_t thumb_grid_h = static_cast<uint64_t>(thumb_size.h / align);
    uint64_t thumb_tokens = 0ULL;
    if (!checked_mul_u64(thumb_grid_w, thumb_grid_h, thumb_tokens) ||
        thumb_tokens > limits_.max_image_tokens) {
      return VisionPipelineStatus::kExceedsTileLimit;
    }

    // Reject the whole expansion before allocating thumbnail or high-res planes.
    const bool tile = enable_dynamic_tiling &&
        (img.width > limits_.tile_size || img.height > limits_.tile_size);
    const auto [tx, ty] = tile ? select_dynamic_tile_grid(img.width, img.height,
        limits_.tile_size, limits_.min_tiles, limits_.max_tiles) : std::pair{1U, 1U};
    const uint32_t t_grid = limits_.tile_size / align;
    const uint64_t tile_toks = static_cast<uint64_t>(t_grid) * t_grid;
    const uint64_t n_tiles = static_cast<uint64_t>(tx) * ty;
    if (tile && (!n_tiles || n_tiles > limits_.max_tiles ||
        tile_toks > (limits_.max_image_tokens - thumb_tokens) / n_tiles))
      return VisionPipelineStatus::kExceedsTileLimit;
    out.tiles.reserve(1 + static_cast<size_t>(tile ? n_tiles : 0));

    PreprocessedTile thumb{};
    thumb.is_thumbnail = true;
    thumb.canvas_size = thumb_size;
    thumb.grid_w = static_cast<uint32_t>(thumb_grid_w);
    thumb.grid_h = static_cast<uint32_t>(thumb_grid_h);
    thumb.chw_rgb = strata::core::vision_prep::picture_planes(
        rgba, static_cast<int64_t>(img.width), static_cast<int64_t>(img.height), thumb_size);
    if (thumb.chw_rgb.empty()) return VisionPipelineStatus::kInvalidImageInput;

    out.tiles.push_back(std::move(thumb));
    uint64_t running_tokens = thumb_tokens;

    // 2. High-res dynamic tiling via pillow_resize_bicubic_rgba8 + picture_planes
    if (tile) {
      out.tiles_x = tx;
      out.tiles_y = ty;

      const int64_t grid_w_px = static_cast<int64_t>(tx) * limits_.tile_size;
      const int64_t grid_h_px = static_cast<int64_t>(ty) * limits_.tile_size;
      const std::vector<uint8_t> resized = strata::core::vision_prep::pillow_resize_bicubic_rgba8(
          rgba, static_cast<int64_t>(img.width), static_cast<int64_t>(img.height),
          grid_w_px, grid_h_px);
      if (resized.empty()) return VisionPipelineStatus::kInvalidImageInput;

      const strata::core::vision_prep::Size tile_canvas{
          static_cast<int64_t>(limits_.tile_size),
          static_cast<int64_t>(limits_.tile_size),
      };
      const size_t side = limits_.tile_size;
      const size_t plane = side * side;
      for (uint32_t y = 0U; y < ty; ++y) {
        for (uint32_t x = 0U; x < tx; ++x) {
          PreprocessedTile pt{};
          pt.tile_x = x;
          pt.tile_y = y;
          pt.is_thumbnail = false;
          pt.canvas_size = tile_canvas;
          pt.grid_w = t_grid;
          pt.grid_h = t_grid;
          // Crops already have exactly the output dimensions. Normalize
          // strided source rows directly instead of making three RGBA copies.
          pt.chw_rgb.resize(plane * 3);
          for (size_t r = 0; r < side; ++r) {
            const size_t row = ((size_t{y} * side + r) * size_t(grid_w_px) + size_t{x} * side) * 4;
            for (size_t c = 0; c < side; ++c) {
              const size_t index = r * side + c;
              for (size_t channel = 0; channel < 3; ++channel)
                pt.chw_rgb[channel * plane + index] =
                    static_cast<float>(resized[row + c * 4 + channel]) * (2.f / 255.f) - 1.f;
            }
          }
          out.tiles.push_back(std::move(pt));
          running_tokens += tile_toks;
        }
      }
    }

    out.total_tokens = static_cast<uint32_t>(running_tokens);
    return VisionPipelineStatus::kOk;
  }

  [[nodiscard]] VisionPipelineStatus encode_image(
      const RawImageInput& img,
      strata::core::VisionOut& out,
      IVisionEncoderBackend* preferred_gpu_backend = nullptr,
      bool enable_dynamic_tiling = true,
      std::string* err = nullptr) try {
    out = {};
    if (active_mode_ == vision::VisionMode::kDisabled) {
      if (err) *err = "vision pipeline is disabled (--vision off)";
      return VisionPipelineStatus::kDisabled;
    }
    if (vision::validate_mmproj_compatibility(cfg_.use_ij_pos_encoding) !=
        vision::PerceptionStatus::kOk) {
      if (err) *err = "incompatible mmproj (requires Glimmer 1.5 ij_pos_encoding)";
      return VisionPipelineStatus::kIncompatibleMmproj;
    }

    PreprocessedImage prep{};
    const auto st = preprocess(img, prep, enable_dynamic_tiling);
    if (st != VisionPipelineStatus::kOk) {
      if (err) *err = std::string(status_name(st));
      return st;
    }

    // Reserve the full projected payload before dispatch, not the raw RGB size.
    uint64_t embed_count = 0;
    if (!cfg_.projector_out_dim || !checked_mul_u64(prep.total_tokens, cfg_.projector_out_dim, embed_count) ||
        embed_count > limits_.max_h2d_staging_bytes / sizeof(float)) {
      if (err) *err = "vision embedding staging limit exceeded";
      return VisionPipelineStatus::kExceedsTileLimit;
    }
    if (active_mode_ == vision::VisionMode::kGpu) {
      if (!preferred_gpu_backend) {
        if (err) *err = "no GPU encoder";
        return VisionPipelineStatus::kDispatchFailed;
      }
      if (ensure_loaded_for_image_turn(preferred_gpu_backend, err) &&
          preferred_gpu_backend->encode_and_project(prep, cfg_, out, stats_, err)) {
        return VisionPipelineStatus::kOk;
      }
      // cpu_backend_ is a synthetic test projector, not the real model.
      // Never report a successful inference after a real GPU backend failed.
      out = {};
      return VisionPipelineStatus::kDispatchFailed;
    }

    if (!cpu_backend_.encode_and_project(prep, cfg_, out, stats_, err)) {
      out = {};
      return VisionPipelineStatus::kDispatchFailed;
    }
    return VisionPipelineStatus::kOk;
  } catch (const std::bad_alloc&) {
    out = {};
    if (err) *err = "out of memory";
    return VisionPipelineStatus::kHostAllocationFailed;
  } catch (const std::length_error&) {
    out = {};
    if (err) *err = "size overflow";
    return VisionPipelineStatus::kHostAllocationFailed;
  }

  // Wave s11p39: Evict idle GPU Vision weights to host RAM during text-only turns.
  [[nodiscard]] uint64_t evict_if_idle(IVisionEncoderBackend* gpu_backend,
                                       std::string* err = nullptr) noexcept {
    if (gpu_backend == nullptr || !vision_dynamic_offload_enabled()) return 0ULL;
    if (!gpu_backend->is_gpu_resident()) return 0ULL;
    const uint64_t freed = gpu_backend->resident_vram_bytes();
    if (gpu_backend->evict_to_host_ram(err)) {
      evicted_to_ram_ = true;
      evicted_bytes_last_ = freed;
      ++dynamic_evict_count_;
      return freed;
    }
    return 0ULL;
  }

  // Wave s11p64: W10 VRAM reserve curve threshold trigger for Vision RAM loan.
  // Reserve curve = clamp(total_vram / 16, 128 MiB, 512 MiB).
  [[nodiscard]] static constexpr uint64_t w10_vram_reserve_bytes(
      uint64_t total_vram_bytes) noexcept {
    constexpr uint64_t kMinReserve = 128ULL * 1024ULL * 1024ULL;
    constexpr uint64_t kMaxReserve = 512ULL * 1024ULL * 1024ULL;
    const uint64_t curve = total_vram_bytes / 16ULL;
    return (curve < kMinReserve) ? kMinReserve : ((curve > kMaxReserve) ? kMaxReserve : curve);
  }

  [[nodiscard]] uint64_t evict_if_idle_or_low_vram(IVisionEncoderBackend* gpu_backend,
                                                   uint64_t free_vram_bytes,
                                                   uint64_t total_vram_bytes,
                                                   std::string* err = nullptr) noexcept {
    if (gpu_backend == nullptr || !gpu_backend->is_gpu_resident()) return 0ULL;
    if (vision_dynamic_offload_enabled() ||
        free_vram_bytes < w10_vram_reserve_bytes(total_vram_bytes)) {
      const uint64_t freed = gpu_backend->resident_vram_bytes();
      if (gpu_backend->evict_to_host_ram(err)) {
        evicted_to_ram_ = true;
        evicted_bytes_last_ = freed;
        ++dynamic_evict_count_;
        return freed;
      }
    }
    return 0ULL;
  }

  // Wave s11p39: Reload evicted Vision weights back to GPU before an image turn.
  [[nodiscard]] bool ensure_loaded_for_image_turn(IVisionEncoderBackend* gpu_backend,
                                                  std::string* err = nullptr) noexcept {
    if (gpu_backend == nullptr || active_mode_ != vision::VisionMode::kGpu) return false;
    if (gpu_backend->is_gpu_resident()) {
      evicted_to_ram_ = false;
      return true;
    }
    if (!evicted_to_ram_) return true;
    if (gpu_backend->reload_to_device(err)) {
      evicted_to_ram_ = false;
      ++dynamic_reload_count_;
      return true;
    }
    return false;
  }

  [[nodiscard]] vision::VisionMode active_mode() const noexcept { return active_mode_; }
  [[nodiscard]] const vision::PerceptionConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] const VisionDispatchStats& stats() const noexcept { return stats_; }
  [[nodiscard]] bool is_evicted_to_ram() const noexcept { return evicted_to_ram_; }
  [[nodiscard]] uint64_t dynamic_evict_count() const noexcept { return dynamic_evict_count_; }
  [[nodiscard]] uint64_t dynamic_reload_count() const noexcept { return dynamic_reload_count_; }

 private:
  vision::PerceptionConfig cfg_{};
  VisionSafetyLimits limits_{};
  vision::VisionMode active_mode_ = vision::VisionMode::kCpuOffload;
  SyntheticCpuVisionBackend cpu_backend_{};
  VisionDispatchStats stats_{};
  bool evicted_to_ram_ = false;
  uint64_t evicted_bytes_last_ = 0ULL;
  uint64_t dynamic_evict_count_ = 0ULL;
  uint64_t dynamic_reload_count_ = 0ULL;
};

}  // namespace strata::glimmer::vision_pipeline
