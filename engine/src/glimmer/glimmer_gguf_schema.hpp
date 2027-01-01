#pragma once

#include "glimmer_config.hpp"
#include "strata/quant/gguf_wire_layout.hpp"

#if defined(__has_include)
#if __has_include("strata/common/gguf_wire.hpp")
#include "strata/common/gguf_wire.hpp"
#else
#include "../../include/strata/common/gguf_wire.hpp"
#endif
#else
#include "../../include/strata/common/gguf_wire.hpp"
#endif

#if defined(__has_include)
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../include/strata/common/checked_io.hpp"
#endif
#else
#include "../../include/strata/common/checked_io.hpp"
#endif

#include <algorithm>
#include <array>
#include <unordered_set>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::glimmer {

// Default-OFF load-time optimization: skip short metadata string/numeric
// ranges through the buffered stdio stream instead of one lseek per item.
[[nodiscard]] inline bool gguf_fast_skip_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

// ============================================================================
// GGUF Metadata Key Constants (Verified against meta-models/Muse-Glimmer-1.5-30B-GGUF)
// ============================================================================
struct GgufKeys {
  static constexpr std::string_view kTokenizerPre = "tokenizer.ggml.pre";
  static constexpr std::string_view kGeneralArchitecture = "general.architecture";
  static constexpr std::string_view kGeneralAlignment = "general.alignment";
  static constexpr std::string_view kGeneralName = "general.name";
  static constexpr std::string_view kGeneralBaseModel0Name = "general.base_model.0.name";

  // Target model ("muse-glimmer", hyphenated!)
  static constexpr std::string_view kBlockCount = "muse-glimmer.block_count";
  static constexpr std::string_view kContextLength = "muse-glimmer.context_length";
  static constexpr std::string_view kEmbeddingLength = "muse-glimmer.embedding_length";
  static constexpr std::string_view kFeedForwardLength = "muse-glimmer.feed_forward_length";
  static constexpr std::string_view kAttnHeadCount = "muse-glimmer.attention.head_count";
  static constexpr std::string_view kAttnHeadCountKv = "muse-glimmer.attention.head_count_kv";
  static constexpr std::string_view kAttnKeyLength = "muse-glimmer.attention.key_length";
  static constexpr std::string_view kAttnRmsEps = "muse-glimmer.attention.layer_norm_rms_epsilon";
  static constexpr std::string_view kAttnSlidingWindow = "muse-glimmer.attention.sliding_window";
  static constexpr std::string_view kAttnSlidingPattern =
      "muse-glimmer.attention.sliding_window_pattern";
  static constexpr std::string_view kRopeFreqBase = "muse-glimmer.rope.freq_base";
  static constexpr std::string_view kFinalLogitSoftcap = "muse-glimmer.final_logit_softcapping";
  static constexpr std::string_view kLogitScale = "muse-glimmer.logit_scale";

  // DFlash-2 drafter ("dflash")
  static constexpr std::string_view kDFlashContextLength = "dflash.context_length";
  static constexpr std::string_view kDFlashBlockSize = "dflash.block_size";
  static constexpr std::string_view kDFlashConvKernelSize = "dflash.conv_kernel_size";
  static constexpr std::string_view kDFlashSelectorRank = "dflash.selector_rank";
  static constexpr std::string_view kDFlashSelectorTopK = "dflash.selector_top_k";
};

// ============================================================================
// Tensor Role Classification for Muse Glimmer 1.5 30B & DFlash-2
// ============================================================================
enum class GlimmerTensorRole : uint8_t {
  kUnknown = 0,
  kTokenEmbedding,
  kOutputNorm,
  kLmHead,
  kAttnNorm,
  kAttnQ,
  kAttnK,
  kAttnV,
  kAttnO,
  kAttnGate,        // blk.{i}.attn_gate.weight ([4096, 6656])
  kPostAttnNorm,    // blk.{i}.post_attention_norm.weight (eps=1e-8)
  kFfnNorm,
  kFfnGate,
  kFfnUp,
  kFfnDown,
  kPostFfnNorm,     // blk.{i}.post_ffw_norm.weight (eps=1e-8)
  kDFlashProjection,
  kDFlashConv,
  kDFlashSelector,
  kVisionEncoder,
};

struct ClassifiedTensor {
  std::string name;
  GlimmerTensorRole role = GlimmerTensorRole::kUnknown;
  int32_t layer_idx = -1;
  bool is_global_layer = false;
  uint32_t ggml_type = 0;
  std::vector<uint64_t> dims;
  uint64_t data_offset = 0;
};

[[nodiscard]] inline ClassifiedTensor classify_glimmer_tensor_owned(
    std::string owned_name, uint32_t ggml_type,
    std::vector<uint64_t> dims, uint64_t offset) {
  ClassifiedTensor t;
  t.name = std::move(owned_name);
  const std::string_view name(t.name);
  t.ggml_type = ggml_type;
  t.dims = std::move(dims);
  t.data_offset = offset;

  if (name == "token_embd.weight" || name == "model.embed_tokens.weight") {
    t.role = GlimmerTensorRole::kTokenEmbedding;
    return t;
  }
  if (name == "output_norm.weight" || name == "model.norm.weight") {
    t.role = GlimmerTensorRole::kOutputNorm;
    return t;
  }
  if (name == "output.weight" || name == "lm_head.weight") {
    t.role = GlimmerTensorRole::kLmHead;
    return t;
  }
  if (name.starts_with("v.") || name.starts_with("mm.") ||
      name.starts_with("vision_tower.") || name.starts_with("multi_modal_projector.")) {
    t.role = GlimmerTensorRole::kVisionEncoder;
    return t;
  }
  if (name.find("dflash") != std::string_view::npos ||
      name.find("fc_proj") != std::string_view::npos) {
    if (name.find("conv") != std::string_view::npos) {
      t.role = GlimmerTensorRole::kDFlashConv;
    } else if (name.find("selector") != std::string_view::npos) {
      t.role = GlimmerTensorRole::kDFlashSelector;
    } else {
      t.role = GlimmerTensorRole::kDFlashProjection;
    }
    return t;
  }

  if (name.starts_with("blk.")) {
    const size_t dot2 = name.find('.', 4);
    if (dot2 != std::string_view::npos && dot2 > 4) {
      uint32_t idx = 0;
      bool valid = true;
      for (size_t i = 4; i < dot2; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') {
          valid = false;
          break;
        }
        const uint32_t digit=static_cast<uint32_t>(c-'0');
        if (idx > (static_cast<uint32_t>(INT32_MAX)-digit)/10u) {
          valid = false;
          break;
        }
        idx=idx*10u+digit;
      }
      if (valid) {
        t.layer_idx = static_cast<int32_t>(idx);
        t.is_global_layer = GlimmerConfig::is_global_layer(idx);
        const std::string_view suffix = name.substr(dot2 + 1);
        if (suffix == "attn_norm.weight") t.role = GlimmerTensorRole::kAttnNorm;
        else if (suffix == "attn_q.weight") t.role = GlimmerTensorRole::kAttnQ;
        else if (suffix == "attn_k.weight") t.role = GlimmerTensorRole::kAttnK;
        else if (suffix == "attn_v.weight") t.role = GlimmerTensorRole::kAttnV;
        else if (suffix == "attn_output.weight") t.role = GlimmerTensorRole::kAttnO;
        else if (suffix == "attn_gate.weight") t.role = GlimmerTensorRole::kAttnGate;
        else if (suffix == "post_attention_norm.weight") t.role = GlimmerTensorRole::kPostAttnNorm;
        else if (suffix == "ffn_norm.weight") t.role = GlimmerTensorRole::kFfnNorm;
        else if (suffix == "ffn_gate.weight") t.role = GlimmerTensorRole::kFfnGate;
        else if (suffix == "ffn_up.weight") t.role = GlimmerTensorRole::kFfnUp;
        else if (suffix == "ffn_down.weight") t.role = GlimmerTensorRole::kFfnDown;
        else if (suffix == "post_ffw_norm.weight") t.role = GlimmerTensorRole::kPostFfnNorm;
      }
    }
  }
  return t;
}

[[nodiscard]] inline ClassifiedTensor classify_glimmer_tensor(
    std::string_view name, uint32_t ggml_type = 0,
    std::vector<uint64_t> dims = {}, uint64_t offset = 0) {
  return classify_glimmer_tensor_owned(std::string(name),ggml_type,std::move(dims),offset);
}

// ============================================================================
// GGUF v2/v3 File Inspector (Reuses strata::common::GgufCursor & RoFileDescriptor)
// ============================================================================
struct GlimmerGgufSummary {
  uint32_t version = 0;
  uint64_t tensor_count = 0;
  uint64_t kv_count = 0;
  uint64_t alignment = strata::common::kGgufDefaultAlignment;
  uint64_t tensor_data_offset = 0;
  std::string architecture;
  std::string model_name;
  std::string base_model_name;
  std::string tokenizer_pre;
  uint64_t tokenizer_token_count = 0ULL;
  uint32_t dflash_context_length = 0;
  bool is_muse_glimmer = false;
  bool is_dflash_drafter = false;
  GlimmerConfig parsed_config{};
  DFlash2Config parsed_dflash{};
  std::vector<ClassifiedTensor> tensors;
};

[[nodiscard]] inline bool inspect_glimmer_gguf_cursor(
    strata::common::GgufCursor& cursor,
    uint64_t file_size,
    GlimmerGgufSummary& out,
    std::string& err) {
  static constexpr uint64_t kMaxTensorReserve = 65536ULL;

  strata::common::GgufHeader hdr;
  if (!cursor.read_header(hdr, &err)) {
    return false;
  }

  out = GlimmerGgufSummary{};
  out.version = hdr.version;
  out.tensor_count = hdr.tensor_count;
  out.kv_count = hdr.kv_count;

  auto read_finite_f32 = [&](float& dst, std::string_view key) -> bool {
    float v = 0.0f;
    if (!cursor.read_f32(v, &err)) return false;
    if (!std::isfinite(v)) {
      err = "non-finite float32 for GGUF key: " + std::string(key);
      return false;
    }
    dst = v;
    return true;
  };

  // Header metadata is unique. Use one set owning bytes only once per
  // key; failed parses are not published by the public wrappers below.
  std::unordered_set<std::string> keys;
  std::string key;
  for (uint64_t i = 0; i < hdr.kv_count; ++i) {
    if (!cursor.read_string(key, true, &err)) {
      return false;
    }
    if (!keys.emplace(key).second) {
      err = "duplicate GGUF metadata key: " + key; return false;
    }
    uint32_t raw_type = 0;
    if (!cursor.read_u32(raw_type, &err)) {
      return false;
    }
    if (!strata::common::is_valid_gguf_value_type(raw_type)) {
      err = "invalid GGUF value type for key: " + key;
      return false;
    }
    const auto vtype = static_cast<strata::common::GgufValueType>(raw_type);

    auto read_u32_or_u64 = [&](uint32_t& dst) -> bool {
      if (vtype == strata::common::GgufValueType::Uint32) {
        return cursor.read_u32(dst, &err);
      }
      if (vtype == strata::common::GgufValueType::Int32) {
        int32_t v = 0;
        if (!cursor.read_i32(v, &err) || v < 0) {
          err = "negative int32 for unsigned key: " + key;
          return false;
        }
        dst = static_cast<uint32_t>(v);
        return true;
      }
      if (vtype == strata::common::GgufValueType::Uint64) {
        uint64_t v = 0;
        if (!cursor.read_u64(v, &err) || v > 0xFFFFFFFFULL) {
          err = "uint64 out of uint32 range for key: " + key;
          return false;
        }
        dst = static_cast<uint32_t>(v);
        return true;
      }
      err = "invalid integer type for GGUF key: " + key;
      return false;
    };

    if (key == GgufKeys::kGeneralArchitecture) {
      if (vtype != strata::common::GgufValueType::String) {err="invalid GGUF field type: "+key;return false;}
      if (!cursor.read_string(out.architecture, true, &err)) return false;
      out.is_muse_glimmer = (out.architecture == GlimmerConfig::kGgufArchitecture);
      out.is_dflash_drafter = (out.architecture == GlimmerConfig::kDFlashArchitecture);
    } else if (key == GgufKeys::kGeneralName) {
      if (vtype != strata::common::GgufValueType::String) {err="invalid GGUF field type: "+key;return false;}
      if (!cursor.read_string(out.model_name, true, &err)) return false;
    } else if (key == GgufKeys::kGeneralBaseModel0Name) {
      if (vtype != strata::common::GgufValueType::String) {err="invalid GGUF field type: "+key;return false;}
      if (!cursor.read_string(out.base_model_name, true, &err)) return false;
    } else if (key == GgufKeys::kTokenizerPre) {
      if (vtype != strata::common::GgufValueType::String) {err="invalid GGUF field type: "+key;return false;}
      if (!cursor.read_string(out.tokenizer_pre, true, &err)) return false;
    } else if (key == "tokenizer.ggml.tokens") {
      if (vtype != strata::common::GgufValueType::Array) {err="invalid tokenizer token type";return false;}
      uint32_t elem_type = 0U;
      uint64_t count = 0ULL;
      if (!cursor.read_array_header(elem_type, count, &err)) return false;
      if (elem_type != static_cast<uint32_t>(strata::common::GgufValueType::String)) {
        err="GGUF tokenizer tokens must be strings";return false;
      }
      out.tokenizer_token_count = count;
      if (!cursor.skip_array_elements(elem_type, count, 0U, &err)) return false;
    } else if (key == GgufKeys::kDFlashContextLength) {
      if (!read_u32_or_u64(out.dflash_context_length)) return false;
    } else if (key == GgufKeys::kGeneralAlignment) {
      if (vtype != strata::common::GgufValueType::Uint32) {err="invalid GGUF field type: "+key;return false;}
      uint32_t align = 0;
      if (!cursor.read_u32(align, &err)) return false;
      if (!strata::common::is_power_of_two_u64(align) ||
          align > strata::common::kGgufMaxAlignment) {
        err = "invalid general.alignment in GGUF";
        return false;
      }
      out.alignment = align;
    } else if (key == GgufKeys::kBlockCount) {
      if (!read_u32_or_u64(out.parsed_config.num_layers)) return false;
    } else if (key == GgufKeys::kContextLength) {
      if (!read_u32_or_u64(out.parsed_config.max_context)) return false;
      if (out.parsed_config.max_context > GlimmerConfig::kMaxContext) {
        out.parsed_config.max_context = GlimmerConfig::kMaxContext;
      }
    } else if (key == GgufKeys::kEmbeddingLength) {
      if (!read_u32_or_u64(out.parsed_config.hidden_size)) return false;
    } else if (key == GgufKeys::kFeedForwardLength) {
      if (!read_u32_or_u64(out.parsed_config.intermediate_size)) return false;
    } else if (key == GgufKeys::kAttnHeadCount) {
      if (!read_u32_or_u64(out.parsed_config.num_q_heads)) return false;
    } else if (key == GgufKeys::kAttnHeadCountKv) {
      if (!read_u32_or_u64(out.parsed_config.num_kv_heads)) return false;
    } else if (key == GgufKeys::kAttnKeyLength) {
      if (!read_u32_or_u64(out.parsed_config.head_dim)) return false;
    } else if (key == GgufKeys::kAttnSlidingWindow) {
      if (!read_u32_or_u64(out.parsed_config.swa_window)) return false;
    } else if (key == GgufKeys::kAttnSlidingPattern) {
      if (vtype == strata::common::GgufValueType::Array) {
        uint32_t elem_type = 0U;
        uint64_t count = 0ULL;
        if (!cursor.read_array_header(elem_type, count, &err)) return false;
        if (elem_type != static_cast<uint32_t>(strata::common::GgufValueType::Bool)) {
          err = "invalid element type for GGUF key: " + key;
          return false;
        }
        if (count > cursor.remaining()) {
          err = "GGUF bool array exceeds remaining file bytes for key: " + key;
          return false;
        }
        std::vector<uint8_t> pattern;
        pattern.reserve(static_cast<size_t>(count));
        for (uint64_t i = 0ULL; i < count; ++i) {
          bool value = false;
          if (!cursor.read_bool(value, &err)) return false;
          pattern.push_back(value ? 1U : 0U);
        }
        out.parsed_config.has_swa_pattern = true;
        out.parsed_config.swa_pattern = std::move(pattern);
      } else if (!read_u32_or_u64(out.parsed_config.global_period)) {
        return false;
      }
    } else if (key == GgufKeys::kAttnRmsEps) {
      if (vtype != strata::common::GgufValueType::Float32) {err="invalid GGUF field type: "+key;return false;}
      if (!read_finite_f32(out.parsed_config.pre_norm_eps, key)) return false;
    } else if (key == GgufKeys::kRopeFreqBase) {
      if (vtype != strata::common::GgufValueType::Float32) {err="invalid GGUF field type: "+key;return false;}
      if (!read_finite_f32(out.parsed_config.rope_theta_local, key)) return false;
    } else if (key == GgufKeys::kFinalLogitSoftcap) {
      if (vtype != strata::common::GgufValueType::Float32) {err="invalid GGUF field type: "+key;return false;}
      if (!read_finite_f32(out.parsed_config.final_logit_softcap, key)) return false;
    } else if (key == GgufKeys::kLogitScale) {
      if (vtype != strata::common::GgufValueType::Float32) {err="invalid GGUF field type: "+key;return false;}
      if (!read_finite_f32(out.parsed_config.output_multiplier, key)) return false;
    } else if (key == GgufKeys::kDFlashBlockSize) {
      if (!read_u32_or_u64(out.parsed_dflash.block_size)) return false;
    } else if (key == GgufKeys::kDFlashConvKernelSize) {
      if (!read_u32_or_u64(out.parsed_dflash.conv_kernel_size)) return false;
    } else if (key == GgufKeys::kDFlashSelectorRank) {
      if (!read_u32_or_u64(out.parsed_dflash.selector_rank)) return false;
    } else if (key == GgufKeys::kDFlashSelectorTopK) {
      if (!read_u32_or_u64(out.parsed_dflash.selector_top_k)) return false;
    } else {
      if (!cursor.skip_value(raw_type, 0, &err)) return false;
    }
  }

  if (hdr.tensor_count > cursor.remaining()/32) {
    err="GGUF tensor count exceeds remaining header";return false;
  }
  out.tensors.reserve(static_cast<size_t>(std::min(hdr.tensor_count, kMaxTensorReserve)));
  for (uint64_t t = 0; t < hdr.tensor_count; ++t) {
    std::string tname;
    if (!cursor.read_string(tname, false, &err)) return false;
    uint32_t ndims = 0;
    if (!cursor.read_u32(ndims, &err)) return false;
    if (ndims == 0 || ndims > strata::common::kGgufMaxTensorDims) {
      err = "tensor ndims exceeds limit for tensor: " + tname;
      return false;
    }
    std::vector<uint64_t> dims(ndims);
    if (!cursor.read_le_integral_array(dims.data(),dims.size(),&err)) return false;
    uint64_t elements=1;
    for (uint64_t dim : dims) {
      if (!dim || !strata::common::checked_mul_u64(elements,dim,elements)) {
        err="invalid or overflowing GGUF tensor dimensions: "+tname; return false;
      }
    }
    // Ported from upstream v0.2.38 (cfa9ebd3): trim trailing singleton dims (e.g. 4D GGUF [K,N,1,1] -> [K,N]).
    while (dims.size() > 1 && dims.back() == 1ULL) {
      dims.pop_back();
    }
    uint32_t ggml_type = 0;
    uint64_t rel_offset = 0;
    if (!cursor.read_u32(ggml_type, &err)) return false;
    if (!cursor.read_u64(rel_offset, &err)) return false;
    out.tensors.push_back(classify_glimmer_tensor_owned(std::move(tname), ggml_type, std::move(dims), rel_offset));
  }

  uint64_t aligned_data_off = 0;
  if (!strata::common::align_up_u64_checked(cursor.pos(), out.alignment, aligned_data_off)) {
    err = "overflow aligning GGUF tensor data offset";
    return false;
  }
  if (aligned_data_off > file_size) {
    err = "GGUF tensor data offset exceeds file size";
    return false;
  }
  const uint64_t avail_payload = file_size - aligned_data_off;
  for (const auto& t : out.tensors) {
    if (t.data_offset > avail_payload) {
      err = "GGUF tensor offset exceeds file size: " + t.name;
      return false;
    }
    // Inspect every recognized *physical* wire format, including formats
    // that this backend does not yet admit for execution.
    if (t.data_offset % out.alignment != 0) {
      err="GGUF tensor offset is not aligned: "+t.name;
      return false;
    }
    if (const auto* layout=strata::quant::gguf_wire_layout(t.ggml_type)) {
      uint64_t elements=1;
      for (auto dim:t.dims)
        if (!strata::common::checked_mul_u64(elements,dim,elements)) {
          err="GGUF tensor element count overflow: "+t.name;return false;
        }
      const auto bytes=strata::quant::fixed_block_wire_bytes(layout->elements,layout->bytes,elements,t.dims[0]);
      if (!bytes || *bytes > avail_payload-t.data_offset) {
        err="GGUF tensor payload exceeds file size or invalid wire shape: "+t.name;
        return false;
      }
    }
  }
  out.tensor_data_offset = aligned_data_off;

  if (out.is_muse_glimmer && !out.parsed_config.validate(&err)) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool inspect_glimmer_gguf(const std::string& path,
                                               GlimmerGgufSummary& out,
                                               std::string& err) {
  strata::common::RoFileDescriptor fd;
  if (!fd.open(path)) {
    err = "failed to open GGUF file: " + path;
    return false;
  }

  uint64_t file_size = 0;
  if (!fd.file_size(file_size)) {
    err = "failed to stat GGUF file: " + path;
    return false;
  }

  struct FileCloser {
    void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
  };
#if !defined(_WIN32)
  const int opened=fd.release();
  std::unique_ptr<std::FILE, FileCloser> fp(::fdopen(opened,"rb"));
  if (!fp) ::close(opened);
#else
  std::unique_ptr<std::FILE, FileCloser> fp(nullptr);
#endif
  if (!fp) {
    err = "failed to open buffered GGUF stream: " + path;
    return false;
  }

  strata::common::GgufCursorLimits limits;
  strata::common::GgufCursor cursor(fp.get(), file_size, limits);
  cursor.set_buffered_read(true);
  cursor.set_buffered_skip(gguf_fast_skip_enabled(std::getenv("STRATA_KFD_GGUF_FAST_SKIP")));
  GlimmerGgufSummary staged;
  if (!inspect_glimmer_gguf_cursor(cursor,file_size,staged,err)) return false;
  out=std::move(staged);
  return true;
}

[[nodiscard]] inline bool inspect_glimmer_gguf_bytes(std::span<const uint8_t> bytes,
                                                     GlimmerGgufSummary& out,
                                                     std::string& err) {
  if (bytes.size() > 0U && bytes.data() == nullptr) {
    err = "GGUF byte span has null data";
    return false;
  }
  strata::common::GgufCursorLimits limits;
  strata::common::GgufCursor cursor(bytes.data(), static_cast<uint64_t>(bytes.size()), limits);
  GlimmerGgufSummary staged;
  if (!inspect_glimmer_gguf_cursor(cursor,static_cast<uint64_t>(bytes.size()),staged,err)) return false;
  out=std::move(staged);
  return true;
}

}  // namespace strata::glimmer
