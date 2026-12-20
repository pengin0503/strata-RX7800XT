#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — GGUF LoRA Adapter Runtime (RX 7800 XT / gfx1101)
//
// Targets:
//   - verycoololiver/Muse-Glimmer-1.5-30B-Fable-5.1-Coder-Distill-LoRA-GGUF
//     (832 tensors = 52 layers x 8 projections x {lora_a, lora_b}, r=16, alpha=32,
//      FP16 payload = 209,584,128 B = 199.88 MiB, Q8_0 payload = ~106.2 MiB,
//      including Glimmer's attn_gate!)
//
// Design invariants:
//   1. Zero-copy base-weight preservation: NEVER mutates quantized Q3_K / IQ3_S /
//      IQ3_XXS base weights so instant hot-toggle (scale=0.0 => bit-exact base output)
//      and multi-LoRA stacking work without reloading the 30B model.
//   2. Reuses strata/core/mall_kv_lora_fuser.hpp (128-B slab alignment, checked
//      arithmetic, kPerLayerL2Pinned MALL residency) and strata/common/gguf_wire.hpp.
//   3. Supports FP16, BF16, FP32, and Q8_0 (34 B / 32 elems, ~47% VRAM/MALL savings).
// ============================================================================

#include "glimmer_config.hpp"
#include "strata/common/gguf_wire.hpp"
#include "strata/core/mall_kv_lora_fuser.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::lora {

inline constexpr uint32_t kMaxActiveAdapters = 4U;
inline constexpr uint32_t kNumLoraProjsPerLayer = 8U;
inline constexpr uint64_t kSlabAlignBytes = strata::core::kMallSlabAlignmentBytes;  // 128 B
inline constexpr uint64_t kQ8_0BlockElems = 32ULL;
inline constexpr uint64_t kQ8_0BlockBytes = 34ULL;

enum class GlimmerLoraTarget : uint8_t {
  kAttnQ = 0,
  kAttnK = 1,
  kAttnV = 2,
  kAttnOutput = 3,
  kAttnGate = 4,  // Muse Glimmer gated attention: [4096, 6656]
  kFfnGate = 5,
  kFfnUp = 6,
  kFfnDown = 7,
  kCount = 8,
};

enum class LoraDtype : uint8_t {
  kFp16 = 0,
  kBf16 = 1,
  kFp32 = 2,
  kQ8_0 = 3,  // 34 B / 32 elems (~47% smaller than FP16 -> ~106.2 MiB for 52L r=16)
};

struct LoraGgufKeys {
  static constexpr std::string_view kGeneralArch = "general.architecture";
  static constexpr std::string_view kGeneralType = "general.type";         // "adapter"
  static constexpr std::string_view kAdapterType = "adapter.type";         // "lora"
  static constexpr std::string_view kLoraAlpha = "adapter.lora.alpha";     // float32
  static constexpr std::string_view kGeneralAlign = "general.alignment";   // uint32
};

struct LoraProjectionDims {
  uint32_t in_dim = 0;
  uint32_t out_dim = 0;
};

[[nodiscard]] constexpr LoraProjectionDims projection_dims(GlimmerLoraTarget t) noexcept {
  switch (t) {
    case GlimmerLoraTarget::kAttnQ:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kQDim};
    case GlimmerLoraTarget::kAttnK:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kKvDim};
    case GlimmerLoraTarget::kAttnV:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kKvDim};
    case GlimmerLoraTarget::kAttnOutput:
      return {GlimmerConfig::kQDim, GlimmerConfig::kHiddenSize};
    case GlimmerLoraTarget::kAttnGate:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kQDim};
    case GlimmerLoraTarget::kFfnGate:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kIntermediateSize};
    case GlimmerLoraTarget::kFfnUp:
      return {GlimmerConfig::kHiddenSize, GlimmerConfig::kIntermediateSize};
    case GlimmerLoraTarget::kFfnDown:
      return {GlimmerConfig::kIntermediateSize, GlimmerConfig::kHiddenSize};
    case GlimmerLoraTarget::kCount:
      break;
  }
  return {0U, 0U};
}

[[nodiscard]] constexpr uint64_t dtype_elem_bytes(LoraDtype dt) noexcept {
  if (dt == LoraDtype::kFp32) return 4ULL;
  if (dt == LoraDtype::kQ8_0) return 1ULL;  // Use tensor_payload_bytes() for exact Q8_0 sizing
  return 2ULL;
}

// Exact payload bytes for a matrix of `rows x cols` stored in `dt`.
// For kQ8_0, each row of `cols` elements is packed in ceil(cols/32) blocks of 34 B.
[[nodiscard]] constexpr uint64_t tensor_payload_bytes(uint64_t rows,
                                                      uint64_t cols,
                                                      LoraDtype dt) noexcept {
  if (rows == 0ULL || cols == 0ULL) return 0ULL;
  constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
  if (dt == LoraDtype::kQ8_0) {
    const uint64_t blocks_per_row = (cols + kQ8_0BlockElems - 1ULL) / kQ8_0BlockElems;
    if (blocks_per_row > kMax / kQ8_0BlockBytes) return 0ULL;
    const uint64_t row_b = blocks_per_row * kQ8_0BlockBytes;
    if (rows > kMax / row_b) return 0ULL;
    return rows * row_b;
  }
  const uint64_t eb = dtype_elem_bytes(dt);
  if (cols > kMax / eb) return 0ULL;
  const uint64_t row_b = cols * eb;
  if (rows > kMax / row_b) return 0ULL;
  return rows * row_b;
}

[[nodiscard]] constexpr uint64_t align_up_slab(uint64_t bytes) noexcept {
  const uint64_t rem = bytes % kSlabAlignBytes;
  if (rem == 0ULL) return bytes;
  const uint64_t pad = kSlabAlignBytes - rem;
  if (bytes > std::numeric_limits<uint64_t>::max() - pad) return 0ULL;
  return bytes + pad;
}

// Exact 128-B-aligned slab footprint for a 52-layer, 8-proj Glimmer LoRA.
// For r=16 FP16: per_layer = 4,030,464 B (3.8438 MiB), total = 209,584,128 B (199.88 MiB).
// For r=16 Q8_0: per_layer = 2,141,952 B (2.0427 MiB), total = 111,381,504 B (106.22 MiB).
[[nodiscard]] constexpr uint64_t compute_full_glimmer_lora_bytes(
    uint32_t rank,
    LoraDtype dt = LoraDtype::kFp16,
    uint32_t num_layers = GlimmerConfig::kNumLayers) noexcept {
  if (rank == 0U || rank > 1024U || num_layers == 0U || num_layers > 256U) return 0ULL;
  uint64_t per_layer = 0ULL;
  for (uint8_t p = 0; p < kNumLoraProjsPerLayer; ++p) {
    const auto d = projection_dims(static_cast<GlimmerLoraTarget>(p));
    // A is [rank, in_dim] row-major; B is [out_dim, rank] for FP16/BF16/FP32,
    // and transposed [rank, out_dim] for kQ8_0 so blocks of 32 pack along out_dim with zero waste.
    const uint64_t a_raw = tensor_payload_bytes(rank, d.in_dim, dt);
    const uint64_t b_raw = (dt == LoraDtype::kQ8_0)
                               ? tensor_payload_bytes(rank, d.out_dim, dt)
                               : tensor_payload_bytes(d.out_dim, rank, dt);
    if (a_raw == 0ULL || b_raw == 0ULL) return 0ULL;
    const uint64_t a_bytes = align_up_slab(a_raw);
    const uint64_t b_bytes = align_up_slab(b_raw);
    if (a_bytes == 0ULL || b_bytes == 0ULL) return 0ULL;
    per_layer += a_bytes + b_bytes;
  }
  return per_layer * num_layers;
}

static_assert(compute_full_glimmer_lora_bytes(16U, LoraDtype::kFp16, 1U) == 4030464ULL);
static_assert(compute_full_glimmer_lora_bytes(16U, LoraDtype::kFp16, 52U) == 209584128ULL);
static_assert(compute_full_glimmer_lora_bytes(16U, LoraDtype::kQ8_0, 52U) <
              110ULL * 1024ULL * 1024ULL);

struct LoraTensorSlice {
  GlimmerLoraTarget target = GlimmerLoraTarget::kAttnQ;
  uint32_t layer_idx = 0;
  uint32_t in_dim = 0;
  uint32_t out_dim = 0;
  uint32_t rank = 0;
  LoraDtype dtype = LoraDtype::kFp16;
  uint64_t slab_offset_a = 0;
  uint64_t slab_offset_b = 0;
  uint64_t bytes_a = 0;
  uint64_t bytes_b = 0;
};

struct LoraLayerDesc {
  uint32_t layer_idx = 0;
  uint64_t layer_slab_offset = 0;
  uint64_t layer_slab_bytes = 0;
  std::array<LoraTensorSlice, kNumLoraProjsPerLayer> projs{};
  uint8_t present_mask = 0;

  [[nodiscard]] constexpr bool has(GlimmerLoraTarget t) const noexcept {
    return (present_mask & static_cast<uint8_t>(1U << static_cast<uint8_t>(t))) != 0U;
  }
};

struct GlimmerLoraPlan {
  bool valid = false;
  strata::core::MallResidencyMode residency =
      strata::core::MallResidencyMode::kPerLayerL2Pinned;
  uint32_t rank = 0;
  float alpha = 0.0f;
  LoraDtype dtype = LoraDtype::kFp16;
  uint64_t per_layer_bytes = 0;
  uint64_t total_slab_bytes = 0;
  uint64_t mall_budget_bytes = 0;
  uint64_t ping_pong_mall_bytes = 0;
  uint32_t layers_fitting_in_mall = 0;
  uint64_t z_scratch_m1_bytes = 0;
  uint64_t z_scratch_m16_bytes = 0;
};

struct ParsedLoraTensorName {
  bool matched = false;
  uint32_t layer_idx = 0;
  GlimmerLoraTarget target = GlimmerLoraTarget::kAttnQ;
  bool is_b = false;  // false = lora_a, true = lora_b
};

[[nodiscard]] inline ParsedLoraTensorName parse_lora_tensor_name(std::string_view name) noexcept {
  ParsedLoraTensorName out{};
  if (!name.starts_with("blk.")) return out;
  std::string_view rest = name.substr(4U);
  const std::size_t dot = rest.find('.');
  if (dot == std::string_view::npos || dot == 0U || dot > 4U) return out;

  uint32_t layer = 0U;
  for (std::size_t i = 0; i < dot; ++i) {
    const char c = rest[i];
    if (c < '0' || c > '9') return out;
    layer = layer * 10U + static_cast<uint32_t>(c - '0');
  }
  if (layer >= GlimmerConfig::kNumLayers) return out;

  rest = rest.substr(dot + 1U);
  if (rest.ends_with(".weight.lora_a")) {
    out.is_b = false;
    rest.remove_suffix(14U);
  } else if (rest.ends_with(".weight.lora_b")) {
    out.is_b = true;
    rest.remove_suffix(14U);
  } else {
    return out;
  }

  if (rest == "attn_q") {
    out.target = GlimmerLoraTarget::kAttnQ;
  } else if (rest == "attn_k") {
    out.target = GlimmerLoraTarget::kAttnK;
  } else if (rest == "attn_v") {
    out.target = GlimmerLoraTarget::kAttnV;
  } else if (rest == "attn_output") {
    out.target = GlimmerLoraTarget::kAttnOutput;
  } else if (rest == "attn_gate") {
    out.target = GlimmerLoraTarget::kAttnGate;
  } else if (rest == "ffn_gate") {
    out.target = GlimmerLoraTarget::kFfnGate;
  } else if (rest == "ffn_up") {
    out.target = GlimmerLoraTarget::kFfnUp;
  } else if (rest == "ffn_down") {
    out.target = GlimmerLoraTarget::kFfnDown;
  } else {
    return out;
  }

  out.layer_idx = layer;
  out.matched = true;
  return out;
}

[[nodiscard]] inline float read_lora_elem(const uint8_t* base,
                                          std::size_t row,
                                          std::size_t col,
                                          std::size_t cols,
                                          LoraDtype dt) noexcept {
  if (dt == LoraDtype::kQ8_0) {
    const std::size_t blocks_per_row = (cols + kQ8_0BlockElems - 1U) / kQ8_0BlockElems;
    const std::size_t blk = col / kQ8_0BlockElems;
    const std::size_t lane = col % kQ8_0BlockElems;
    const uint8_t* bp = base + (row * blocks_per_row + blk) * kQ8_0BlockBytes;
    uint16_t d_bits = 0U;
    std::memcpy(&d_bits, bp, sizeof(uint16_t));
    const float d = strata::quant::fp16_to_fp32(d_bits);
    const int8_t q = static_cast<int8_t>(bp[2U + lane]);
    return static_cast<float>(q) * d;
  }
  const std::size_t idx = row * cols + col;
  if (dt == LoraDtype::kFp32) {
    float v = 0.0f;
    std::memcpy(&v, base + idx * sizeof(float), sizeof(float));
    return v;
  }
  uint16_t bits = 0U;
  std::memcpy(&bits, base + idx * sizeof(uint16_t), sizeof(uint16_t));
  if (dt == LoraDtype::kBf16) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16U;
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(float));
    return v;
  }
  return strata::quant::fp16_to_fp32(bits);
}

inline void quantize_row_q8_0(std::span<const float> src, uint8_t* dst) noexcept {
  const std::size_t nb = (src.size() + kQ8_0BlockElems - 1U) / kQ8_0BlockElems;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::size_t base = b * kQ8_0BlockElems;
    float amax = 0.0f;
    for (std::size_t j = 0; j < kQ8_0BlockElems && (base + j) < src.size(); ++j) {
      const float v = std::isfinite(src[base + j]) ? src[base + j] : 0.0f;
      amax = std::max(amax, std::fabs(v));
    }
    const float d = (amax > 0.0f) ? std::min(amax / 127.0f, 515.5f) : 0.0f;
    const uint16_t d_bits = strata::quant::fp32_to_fp16(d);
    const float d_eff = strata::quant::fp16_to_fp32(d_bits);
    const float inv_d = (d_eff > 0.0f && std::isfinite(1.0f / d_eff)) ? (1.0f / d_eff) : 0.0f;
    uint8_t* bp = dst + b * kQ8_0BlockBytes;
    std::memcpy(bp, &d_bits, sizeof(uint16_t));
    for (std::size_t j = 0; j < kQ8_0BlockElems; ++j) {
      float v = 0.0f;
      if ((base + j) < src.size() && std::isfinite(src[base + j])) {
        v = std::clamp(src[base + j] * inv_d, -127.0f, 127.0f);
      }
      bp[2U + j] = static_cast<uint8_t>(static_cast<int8_t>(std::lround(v)));
    }
  }
}

class GlimmerLoraAdapter {
 public:
  [[nodiscard]] bool init_synthetic(uint32_t rank,
                                    float alpha,
                                    LoraDtype dt,
                                    uint32_t num_layers,
                                    std::string& err) {
    if (rank == 0U || rank > 1024U || !std::isfinite(alpha) || num_layers == 0U ||
        num_layers > GlimmerConfig::kNumLayers) {
      err = "invalid synthetic LoRA parameters";
      return false;
    }
    const uint64_t total = compute_full_glimmer_lora_bytes(rank, dt, num_layers);
    if (total == 0ULL) {
      err = "LoRA slab size overflow";
      return false;
    }
    layers_.assign(num_layers, LoraLayerDesc{});
    host_slab_.assign(static_cast<std::size_t>(total), 0U);

    uint64_t off = 0ULL;
    for (uint32_t l = 0; l < num_layers; ++l) {
      auto& ld = layers_[l];
      ld.layer_idx = l;
      ld.layer_slab_offset = off;
      ld.present_mask = 0xFFU;
      for (uint8_t p = 0; p < kNumLoraProjsPerLayer; ++p) {
        const auto target = static_cast<GlimmerLoraTarget>(p);
        const auto d = projection_dims(target);
        const uint64_t ba = tensor_payload_bytes(rank, d.in_dim, dt);
        // Q8_0 B is stored transposed [rank, out_dim] so block-32 packs along out_dim.
        const uint64_t bb = (dt == LoraDtype::kQ8_0)
                                ? tensor_payload_bytes(rank, d.out_dim, dt)
                                : tensor_payload_bytes(d.out_dim, rank, dt);
        uint64_t ba_aligned = 0ULL;
        uint64_t bb_aligned = 0ULL;
        if (ba == 0ULL || bb == 0ULL ||
            !strata::core::mall_checked_align_up_u64(ba, kSlabAlignBytes, ba_aligned) ||
            !strata::core::mall_checked_align_up_u64(bb, kSlabAlignBytes, bb_aligned)) {
          err = "LoRA slab alignment overflow";
          loaded_ = false;
          return false;
        }
        if (off > total || ba_aligned > total - off || bb_aligned > total - off - ba_aligned) {
          err = "LoRA slab offset out of bounds";
          loaded_ = false;
          return false;
        }

        auto& sl = ld.projs[p];
        sl.target = target;
        sl.layer_idx = l;
        sl.in_dim = d.in_dim;
        sl.out_dim = d.out_dim;
        sl.rank = rank;
        sl.dtype = dt;
        sl.slab_offset_a = off;
        sl.bytes_a = ba;
        off += ba_aligned;
        sl.slab_offset_b = off;
        sl.bytes_b = bb;
        off += bb_aligned;
      }
      ld.layer_slab_bytes = off - ld.layer_slab_offset;
    }
    finalize_plan(rank, alpha, dt);
    loaded_ = true;
    return true;
  }

  [[nodiscard]] bool init_single_projection(uint32_t layer_idx,
                                            GlimmerLoraTarget target,
                                            uint32_t in_dim,
                                            uint32_t out_dim,
                                            uint32_t rank,
                                            float alpha,
                                            std::span<const float> a_row_major,
                                            std::span<const float> b_row_major,
                                            std::string& err,
                                            LoraDtype store_dtype = LoraDtype::kFp32) {
    if (layer_idx >= GlimmerConfig::kNumLayers || rank == 0U || in_dim == 0U || out_dim == 0U ||
        !std::isfinite(alpha)) {
      err = "invalid single-projection LoRA parameters";
      return false;
    }
    if (store_dtype != LoraDtype::kFp32 && store_dtype != LoraDtype::kQ8_0) {
      err = "init_single_projection supports kFp32 or kQ8_0";
      return false;
    }
    if (a_row_major.size() != static_cast<std::size_t>(rank) * in_dim ||
        b_row_major.size() != static_cast<std::size_t>(out_dim) * rank) {
      err = "LoRA A/B span size mismatch";
      return false;
    }
    const uint64_t ba = tensor_payload_bytes(rank, in_dim, store_dtype);
    const uint64_t bb = (store_dtype == LoraDtype::kQ8_0)
                            ? tensor_payload_bytes(rank, out_dim, store_dtype)
                            : tensor_payload_bytes(out_dim, rank, store_dtype);
    uint64_t ba_al = 0ULL;
    uint64_t bb_al = 0ULL;
    if (ba == 0ULL || bb == 0ULL ||
        !strata::core::mall_checked_align_up_u64(ba, kSlabAlignBytes, ba_al) ||
        !strata::core::mall_checked_align_up_u64(bb, kSlabAlignBytes, bb_al) ||
        ba_al > std::numeric_limits<uint64_t>::max() - bb_al) {
      err = "LoRA alignment overflow";
      return false;
    }
    const uint64_t total_slab = ba_al + bb_al;
    layers_.assign(GlimmerConfig::kNumLayers, LoraLayerDesc{});
    host_slab_.assign(static_cast<std::size_t>(total_slab), 0U);

    if (store_dtype == LoraDtype::kFp32) {
      std::memcpy(host_slab_.data(), a_row_major.data(), static_cast<std::size_t>(ba));
      std::memcpy(host_slab_.data() + ba_al, b_row_major.data(), static_cast<std::size_t>(bb));
    } else {
      const std::size_t a_row_b =
          static_cast<std::size_t>((in_dim + kQ8_0BlockElems - 1U) / kQ8_0BlockElems) * kQ8_0BlockBytes;
      for (uint32_t r = 0; r < rank; ++r) {
        quantize_row_q8_0(a_row_major.subspan(static_cast<std::size_t>(r) * in_dim, in_dim),
                          host_slab_.data() + static_cast<std::size_t>(r) * a_row_b);
      }
      const std::size_t b_row_b =
          static_cast<std::size_t>((out_dim + kQ8_0BlockElems - 1U) / kQ8_0BlockElems) * kQ8_0BlockBytes;
      std::vector<float> b_col(out_dim);
      for (uint32_t r = 0; r < rank; ++r) {
        for (uint32_t o = 0; o < out_dim; ++o) {
          b_col[o] = b_row_major[static_cast<std::size_t>(o) * rank + r];
        }
        quantize_row_q8_0(b_col,
                          host_slab_.data() + ba_al + static_cast<std::size_t>(r) * b_row_b);
      }
    }

    auto& ld = layers_[layer_idx];
    ld.layer_idx = layer_idx;
    ld.layer_slab_offset = 0ULL;
    ld.layer_slab_bytes = total_slab;
    ld.present_mask = static_cast<uint8_t>(1U << static_cast<uint8_t>(target));
    auto& sl = ld.projs[static_cast<std::size_t>(target)];
    sl.target = target;
    sl.layer_idx = layer_idx;
    sl.in_dim = in_dim;
    sl.out_dim = out_dim;
    sl.rank = rank;
    sl.dtype = store_dtype;
    sl.slab_offset_a = 0ULL;
    sl.slab_offset_b = ba_al;
    sl.bytes_a = ba;
    sl.bytes_b = bb;

    finalize_plan(rank, alpha, store_dtype);
    loaded_ = true;
    return true;
  }

  // Side-effect-free on failure (commits plan_.alpha only after full validation).
  [[nodiscard]] bool inspect_gguf_header(const std::string& path,
                                         std::string& err) {
    strata::common::RoFileDescriptor fd;
    if (!fd.open(path)) {
      err = "failed to open LoRA GGUF file: " + path;
      return false;
    }
    uint64_t fsize = 0ULL;
    if (!fd.file_size(fsize)) {
      err = "failed to stat LoRA GGUF file: " + path;
      return false;
    }
    struct FileCloser {
      void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
    };
    std::unique_ptr<std::FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
      err = "failed to open LoRA GGUF stream: " + path;
      return false;
    }
    strata::common::GgufCursor cur(fp.get(), fsize, strata::common::GgufCursorLimits{});
    strata::common::GgufHeader hdr{};
    if (!cur.read_header(hdr, &err)) {
      return false;
    }

    std::string arch;
    std::string gtype;
    std::string atype;
    float alpha = 0.0f;
    bool has_alpha = false;
    for (uint64_t i = 0; i < hdr.kv_count; ++i) {
      std::string key;
      if (!cur.read_string(key, true, &err)) return false;
      uint32_t raw_type = 0U;
      if (!cur.read_u32(raw_type, &err)) return false;
      if (!strata::common::is_valid_gguf_value_type(raw_type)) {
        err = "invalid GGUF value type in LoRA header";
        return false;
      }
      const auto vtype = static_cast<strata::common::GgufValueType>(raw_type);
      if (key == LoraGgufKeys::kGeneralArch && vtype == strata::common::GgufValueType::String) {
        if (!cur.read_string(arch, true, &err)) return false;
      } else if (key == LoraGgufKeys::kGeneralType && vtype == strata::common::GgufValueType::String) {
        if (!cur.read_string(gtype, true, &err)) return false;
      } else if (key == LoraGgufKeys::kAdapterType && vtype == strata::common::GgufValueType::String) {
        if (!cur.read_string(atype, true, &err)) return false;
      } else if (key == LoraGgufKeys::kLoraAlpha && vtype == strata::common::GgufValueType::Float32) {
        if (!cur.read_f32(alpha, &err)) return false;
        has_alpha = true;
      } else {
        if (!cur.skip_value(raw_type, 0U, &err)) return false;
      }
    }

    if (gtype != "adapter" || atype != "lora") {
      err = "GGUF file is not a LoRA adapter (general.type=" + gtype + ", adapter.type=" + atype + ")";
      return false;
    }
    if (!arch.empty() && arch != GlimmerConfig::kGgufArchitecture) {
      err = "LoRA architecture mismatch: expected muse-glimmer, got " + arch;
      return false;
    }
    if (!has_alpha || !std::isfinite(alpha)) {
      err = "missing or non-finite adapter.lora.alpha";
      return false;
    }
    plan_.alpha = alpha;
    return true;
  }

  [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
  [[nodiscard]] float alpha() const noexcept { return plan_.alpha; }
  [[nodiscard]] uint32_t rank() const noexcept { return plan_.rank; }
  [[nodiscard]] float effective_scale(float user_scale) const noexcept {
    if (!loaded_ || plan_.rank == 0U || !std::isfinite(user_scale) || user_scale == 0.0f ||
        !std::isfinite(plan_.alpha)) {
      return 0.0f;
    }
    const double eff_d = static_cast<double>(user_scale) *
                         (static_cast<double>(plan_.alpha) / static_cast<double>(plan_.rank));
    const float eff = static_cast<float>(eff_d);
    return std::isfinite(eff) ? eff : 0.0f;
  }
  [[nodiscard]] const GlimmerLoraPlan& plan() const noexcept { return plan_; }
  [[nodiscard]] const std::vector<LoraLayerDesc>& layers() const noexcept { return layers_; }
  [[nodiscard]] std::span<const uint8_t> host_slab() const noexcept { return host_slab_; }

  void apply_single_cpu(uint32_t layer_idx,
                        GlimmerLoraTarget target,
                        uint32_t m_tokens,
                        const float* x,
                        float* y,
                        float user_scale) const {
    const float eff = effective_scale(user_scale);
    if (eff == 0.0f || x == nullptr || y == nullptr || m_tokens == 0U) return;
    if (layer_idx >= layers_.size()) return;
    const auto& ld = layers_[layer_idx];
    if (!ld.has(target)) return;
    const auto& sl = ld.projs[static_cast<std::size_t>(target)];
    if (sl.rank == 0U || sl.in_dim == 0U || sl.out_dim == 0U) return;

    const uint64_t need_a = tensor_payload_bytes(sl.rank, sl.in_dim, sl.dtype);
    const uint64_t need_b = (sl.dtype == LoraDtype::kQ8_0)
                                ? tensor_payload_bytes(sl.rank, sl.out_dim, sl.dtype)
                                : tensor_payload_bytes(sl.out_dim, sl.rank, sl.dtype);
    const uint64_t slab_sz = static_cast<uint64_t>(host_slab_.size());
    if (need_a == 0ULL || need_b == 0ULL ||
        sl.bytes_a < need_a || sl.bytes_b < need_b ||
        sl.slab_offset_a > slab_sz || sl.bytes_a > slab_sz - sl.slab_offset_a ||
        sl.slab_offset_b > slab_sz || sl.bytes_b > slab_sz - sl.slab_offset_b) {
      return;
    }

    const uint8_t* a_ptr = host_slab_.data() + sl.slab_offset_a;
    const uint8_t* b_ptr = host_slab_.data() + sl.slab_offset_b;

    // Zero-truncation rank buffer: stack for <= 256, heap vector for rank > 256.
    std::array<float, 256> z_stack{};
    std::vector<float> z_heap;
    float* z_buf = z_stack.data();
    if (sl.rank > 256U) {
      z_heap.resize(sl.rank, 0.0f);
      z_buf = z_heap.data();
    }

    for (uint32_t t = 0; t < m_tokens; ++t) {
      const float* xt = x + static_cast<std::size_t>(t) * sl.in_dim;
      float* yt = y + static_cast<std::size_t>(t) * sl.out_dim;
      for (uint32_t r = 0; r < sl.rank; ++r) {
        float acc = 0.0f;
        for (uint32_t i = 0; i < sl.in_dim; ++i) {
          acc += read_lora_elem(a_ptr, r, i, sl.in_dim, sl.dtype) * xt[i];
        }
        z_buf[r] = acc;
      }
      for (uint32_t o = 0; o < sl.out_dim; ++o) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < sl.rank; ++r) {
          const float bv = (sl.dtype == LoraDtype::kQ8_0)
                               ? read_lora_elem(b_ptr, r, o, sl.out_dim, sl.dtype)
                               : read_lora_elem(b_ptr, o, r, sl.rank, sl.dtype);
          acc += bv * z_buf[r];
        }
        yt[o] += eff * acc;
      }
    }
  }

  void apply_qkv_gate_cpu(uint32_t layer_idx,
                          uint32_t m_tokens,
                          const float* x,
                          float* q,
                          float* k,
                          float* v,
                          float* gate,
                          float user_scale) const {
    apply_single_cpu(layer_idx, GlimmerLoraTarget::kAttnQ, m_tokens, x, q, user_scale);
    apply_single_cpu(layer_idx, GlimmerLoraTarget::kAttnK, m_tokens, x, k, user_scale);
    apply_single_cpu(layer_idx, GlimmerLoraTarget::kAttnV, m_tokens, x, v, user_scale);
    apply_single_cpu(layer_idx, GlimmerLoraTarget::kAttnGate, m_tokens, x, gate, user_scale);
  }

 private:
  void finalize_plan(uint32_t rank, float alpha, LoraDtype dt) noexcept {
    plan_.valid = true;
    plan_.rank = rank;
    plan_.alpha = alpha;
    plan_.dtype = dt;
    plan_.total_slab_bytes = host_slab_.size();
    plan_.per_layer_bytes = layers_.empty() ? 0ULL : layers_[0].layer_slab_bytes;
    plan_.mall_budget_bytes = static_cast<uint64_t>(
        static_cast<double>(strata::core::kRx7800XtMallBytes) *
        strata::core::kDefaultMallPinBudgetFrac);
    plan_.residency = (plan_.total_slab_bytes <= plan_.mall_budget_bytes)
                          ? strata::core::MallResidencyMode::kFullMallPinned
                          : strata::core::MallResidencyMode::kPerLayerL2Pinned;
    plan_.ping_pong_mall_bytes = plan_.per_layer_bytes * 2ULL;
    plan_.layers_fitting_in_mall =
        (plan_.per_layer_bytes > 0ULL)
            ? static_cast<uint32_t>(plan_.mall_budget_bytes / plan_.per_layer_bytes)
            : 0U;
    plan_.z_scratch_m1_bytes = 4ULL * rank * sizeof(float);
    plan_.z_scratch_m16_bytes = 16ULL * 4ULL * rank * sizeof(float);
  }

  bool loaded_ = false;
  GlimmerLoraPlan plan_{};
  std::vector<LoraLayerDesc> layers_;
  std::vector<uint8_t> host_slab_;
};

struct LoraSlot {
  const GlimmerLoraAdapter* adapter = nullptr;
  float scale = 1.0f;
};

struct LoraAdapterStack {
  std::array<LoraSlot, kMaxActiveAdapters> slots{};
  uint32_t count = 0;

  [[nodiscard]] bool push(const GlimmerLoraAdapter* adapter, float scale = 1.0f) noexcept {
    if (adapter == nullptr || !adapter->is_loaded() || count >= kMaxActiveAdapters ||
        !std::isfinite(scale)) {
      return false;
    }
    slots[count++] = LoraSlot{adapter, scale};
    return true;
  }

  void set_scale(uint32_t slot_idx, float new_scale) noexcept {
    if (slot_idx < count && std::isfinite(new_scale)) {
      slots[slot_idx].scale = new_scale;
    }
  }

  void apply_single_cpu(uint32_t layer_idx,
                        GlimmerLoraTarget target,
                        uint32_t m_tokens,
                        const float* x,
                        float* y) const {
    for (uint32_t i = 0; i < count; ++i) {
      if (slots[i].adapter != nullptr && slots[i].scale != 0.0f) {
        slots[i].adapter->apply_single_cpu(layer_idx, target, m_tokens, x, y, slots[i].scale);
      }
    }
  }
};

}  // namespace strata::glimmer::lora
