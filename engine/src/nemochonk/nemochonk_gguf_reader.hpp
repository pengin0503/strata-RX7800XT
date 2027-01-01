#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "../../include/strata/artifact/gguf_split_tensors.hpp"
#include "nemochonk_quant_codec.hpp"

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
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// GGUF v2/v3 Binary Constants & Safety Limits
// ============================================================================

using strata::common::kGgufDefaultAlignment;
using strata::common::kGgufMaxAlignment;
using strata::common::kGgufMaxTensorDims;
using strata::common::kGgufMaxArrayDepth;

struct GgufReaderLimits {
  uint64_t max_kv_entries = std::numeric_limits<uint64_t>::max();
  // Unfused experts can exceed 65,536 descriptors on an otherwise
  // compatible checkpoint. Counts remain bounded by the actual file and
  // the shared structural memory budget below; callers can lower this.
  uint64_t max_tensors = std::numeric_limits<uint64_t>::max();
  uint64_t max_string_bytes = 4ULL * 1024ULL * 1024ULL;
  uint64_t max_array_elements = std::numeric_limits<uint64_t>::max();
  // Includes in-memory GgufValue objects for 1.3M Nano tokenizer entries.
  uint64_t max_total_kv_bytes = 128ULL * 1024ULL * 1024ULL;
  uint32_t max_array_depth = kGgufMaxArrayDepth;
  bool strict_tensor_bounds = true;
  bool strict_tensor_alignment = true;
  bool allow_unknown_ggml_types = false;
};

// ============================================================================
// GGUF Typed Metadata Values (All Standard GGUF v2/v3 Types)
// ============================================================================

using strata::common::GgufValueType;
using strata::common::is_valid_gguf_value_type;

struct GgufValue;

struct GgufArray {
  GgufValueType elem_type = GgufValueType::Uint8;
  std::vector<GgufValue> elements;
};

struct GgufValue {
  using Variant = std::variant<uint8_t,
                               int8_t,
                               uint16_t,
                               int16_t,
                               uint32_t,
                               int32_t,
                               float,
                               bool,
                               std::string,
                               GgufArray,
                               uint64_t,
                               int64_t,
                               double>;

  GgufValueType type = GgufValueType::Uint8;
  Variant data = uint8_t{0};

  std::optional<uint8_t> as_u8() const noexcept {
    if (const auto* p = std::get_if<uint8_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<int8_t> as_i8() const noexcept {
    if (const auto* p = std::get_if<int8_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<uint16_t> as_u16() const noexcept {
    if (const auto* p = std::get_if<uint16_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<int16_t> as_i16() const noexcept {
    if (const auto* p = std::get_if<int16_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<uint32_t> as_u32() const noexcept {
    if (const auto* p = std::get_if<uint32_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<int32_t> as_i32() const noexcept {
    if (const auto* p = std::get_if<int32_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<uint64_t> as_u64() const noexcept {
    if (const auto* p = std::get_if<uint64_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<int64_t> as_i64() const noexcept {
    if (const auto* p = std::get_if<int64_t>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<float> as_f32() const noexcept {
    if (const auto* p = std::get_if<float>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<double> as_f64() const noexcept {
    if (const auto* p = std::get_if<double>(&data)) return *p;
    return std::nullopt;
  }
  std::optional<bool> as_bool() const noexcept {
    if (const auto* p = std::get_if<bool>(&data)) return *p;
    return std::nullopt;
  }
  const std::string* as_string() const noexcept {
    return std::get_if<std::string>(&data);
  }
  const GgufArray* as_array() const noexcept {
    return std::get_if<GgufArray>(&data);
  }

  // Widening unsigned integer accessor for metadata keys that may use u8/u16/u32/u64.
  std::optional<uint64_t> as_u64_widening() const noexcept {
    if (const auto* p = std::get_if<uint64_t>(&data)) return *p;
    if (const auto* p = std::get_if<uint32_t>(&data)) return static_cast<uint64_t>(*p);
    if (const auto* p = std::get_if<uint16_t>(&data)) return static_cast<uint64_t>(*p);
    if (const auto* p = std::get_if<uint8_t>(&data)) return static_cast<uint64_t>(*p);
    return std::nullopt;
  }
};

// ============================================================================
// 0-SSD Tensor Placement Classifier (RX 7800 XT 16GB VRAM + 32GB DDR5 RAM)
// ============================================================================

enum class GgufTensorTier : uint8_t {
  // Embeddings, LM head, norms, GDP linear attention, DSA sparse attention + indexer,
  // dense FFN, MoE routers/gates, shared experts, and MTP speculative drafter.
  VramResident = 0,
  // All 28 MoE routed-expert tensor groups (.exps. / _exps.) across all 72 sublayers:
  // primary residency in DDR5 RAM with hot expert slots cached in VRAM.
  Ddr5RamHotVramCache = 1,
};

inline std::string_view gguf_tensor_tier_name(GgufTensorTier tier) noexcept {
  switch (tier) {
    case GgufTensorTier::VramResident:
      return "VRAM_RESIDENT";
    case GgufTensorTier::Ddr5RamHotVramCache:
      return "DDR5_RAM_HOT_VRAM_CACHE";
  }
  return "VRAM_RESIDENT";
}

// Extracts sublayer index from standard GGUF ("blk.<N>....") or HF/Mistral ("layers.<N>....")
// tensor names using strict integer parsing (zero raw atoi).
inline std::optional<uint32_t> extract_gguf_sublayer_index(std::string_view name) noexcept {
  auto parse_after_prefix = [&](std::string_view prefix) -> std::optional<uint32_t> {
    if (name.size() <= prefix.size() || name.substr(0, prefix.size()) != prefix) {
      return std::nullopt;
    }
    const size_t start = prefix.size();
    const size_t dot = name.find('.', start);
    if (dot == std::string_view::npos || dot == start) {
      return std::nullopt;
    }
    uint32_t idx = 0;
    if (!parse_u32_strict(name.substr(start, dot - start), idx)) {
      return std::nullopt;
    }
    return idx;
  };

  if (auto idx = parse_after_prefix("blk.")) return idx;
  if (auto idx = parse_after_prefix("layers.")) return idx;
  if (auto idx = parse_after_prefix("model.layers.")) return idx;
  return std::nullopt;
}

// Automatic 0-SSD tensor placement classifier:
// - Keeps trunk, embeddings, lm_head, norms, GDP, DSA, dense FFN, routers, shared experts,
//   and MTP speculative drafter tensors in VRAM.
// - Routes ALL MoE routed-expert tensors (`.exps.` or `_exps.` across all 72 sublayers,
//   covering all 28 MoE sublayers including late layers 60, 62, 65, 67) to DDR5 RAM / Hot-VRAM cache.
inline GgufTensorTier classify_gguf_tensor_tier(std::string_view name) noexcept {
  if (name.empty()) {
    return GgufTensorTier::VramResident;
  }

  // 1. MTP speculative drafter stays in VRAM.
  if (name.rfind("mtp.", 0) == 0 || name.rfind("mtp_", 0) == 0 ||
      name.find(".mtp.") != std::string_view::npos) {
    return GgufTensorTier::VramResident;
  }

  // 2. Shared experts stay in VRAM (never offloaded with routed experts).
  if (name.find("shexp") != std::string_view::npos ||
      name.find("shared_exp") != std::string_view::npos ||
      name.find("shared_expert") != std::string_view::npos) {
    return GgufTensorTier::VramResident;
  }

  // 3. Routed MoE expert tensors (`.exps.` or `_exps.`) across ALL 72 sublayers
  //    route to DDR5 RAM / Hot-VRAM cache.
  const bool has_dot_exps = (name.find(".exps.") != std::string_view::npos) ||
                            (name.size() >= 5 && name.substr(name.size() - 5) == ".exps");
  const bool has_under_exps = (name.find("_exps.") != std::string_view::npos) ||
                              (name.size() >= 5 && name.substr(name.size() - 5) == "_exps");
  const bool unfused = [&] {
    // Unfused HF and Mistral paths identify a *specific* expert by ordinal.
    // Routers/shared experts which merely mention "experts" stay resident.
    constexpr std::string_view key=".experts.";
    const auto at=name.find(key);
    if(at==std::string_view::npos)return false;
    const auto suffix=name.substr(at+key.size());const auto dot=suffix.find('.');
    uint32_t expert=0;
    return dot!=std::string_view::npos && dot+1<suffix.size() &&
           parse_u32_strict(suffix.substr(0,dot),expert);
  }();
  if (has_dot_exps || has_under_exps || unfused) {
    return GgufTensorTier::Ddr5RamHotVramCache;
  }

  // 4. Trunk, GDP, DSA, Dense FFN, routers, embeddings, output/lm_head stay in VRAM.
  return GgufTensorTier::VramResident;
}

// ============================================================================
// Parsed GGUF Tensor Descriptor & Placement Summary
// ============================================================================

struct GgufParsedTensor {
  uint32_t shard_index = 0; // offsets are relative to this file, never a virtual concatenation
  std::string name;
  std::vector<uint64_t> dims;
  uint64_t num_elements = 0;
  uint32_t ggml_type_id = 0;
  std::string codec_name;
  uint64_t relative_offset = 0;
  uint64_t absolute_offset = 0;
  uint64_t byte_size = 0;
  GgufTensorTier tier = GgufTensorTier::VramResident;
  std::optional<uint32_t> sublayer_index;
  bool reasoning_quality_warning = false;
};

struct GgufPlacementSummary {
  uint64_t vram_tensor_count = 0;
  uint64_t ram_cache_tensor_count = 0;
  uint64_t vram_bytes = 0;
  uint64_t ram_cache_bytes = 0;
  std::vector<uint32_t> moe_sublayers_routed_to_ram_cache;
  std::vector<uint32_t> missing_moe_sublayers;
  bool all_28_moe_sublayers_routed = false;
};

// ============================================================================
// Bounded Binary Reader Helper (Overflow & File-Size Checked on Every Read)
// ============================================================================

namespace detail {

using strata::common::is_power_of_two_u64;
using strata::common::align_up_u64_checked;

using strata::common::min_bytes_for_gguf_value_type;

class BoundedFileCursor {
 public:
  BoundedFileCursor(const ScopedFile& file,
                    uint64_t file_size,
                    const GgufReaderLimits& limits) noexcept
      : cursor_(file.get(),
                file_size,
                strata::common::GgufCursorLimits{
                    limits.max_string_bytes,
                    limits.max_array_elements,
                    limits.max_total_kv_bytes,
                    limits.max_array_depth}),
        limits_(limits) {}

  uint64_t pos() const noexcept { return cursor_.pos(); }
  uint64_t file_size() const noexcept { return cursor_.file_size(); }
  uint64_t remaining() const noexcept { return cursor_.remaining(); }

  bool charge_kv_bytes(uint64_t n, std::string* err) {
    return cursor_.charge_kv_bytes(n, err);
  }

  bool read_bytes(void* dst, size_t n, std::string* err) {
    return cursor_.read_bytes(dst, n, err);
  }

  bool read_u8(uint8_t& out, std::string* err) { return cursor_.read_u8(out, err); }
  bool read_i8(int8_t& out, std::string* err) { return cursor_.read_i8(out, err); }
  bool read_u16(uint16_t& out, std::string* err) { return cursor_.read_u16(out, err); }
  bool read_i16(int16_t& out, std::string* err) { return cursor_.read_i16(out, err); }
  bool read_u64_array(uint64_t* out,size_t count,std::string* err) {
    return cursor_.read_le_integral_array(out,count,err);
  }
  bool read_u32(uint32_t& out, std::string* err) { return cursor_.read_u32(out, err); }
  bool read_i32(int32_t& out, std::string* err) { return cursor_.read_i32(out, err); }
  bool read_u64(uint64_t& out, std::string* err) { return cursor_.read_u64(out, err); }
  bool read_i64(int64_t& out, std::string* err) { return cursor_.read_i64(out, err); }
  bool read_f32(float& out, std::string* err) { return cursor_.read_f32(out, err); }
  bool read_f64(double& out, std::string* err) { return cursor_.read_f64(out, err); }
  bool read_bool(bool& out, std::string* err) { return cursor_.read_bool(out, err); }

  bool read_string(std::string& out, bool charge_kv_budget, std::string* err) {
    return cursor_.read_string(out, charge_kv_budget, err);
  }

  bool skip_value(uint32_t t, std::string* err) { return cursor_.skip_value(t,0,err); }

  bool read_value(GgufValueType vtype, GgufValue& out, uint32_t depth, std::string* err) {
    if (depth >= limits_.max_array_depth) {
      if (err) *err = "GGUF array nesting depth exceeds safety limit";
      return false;
    }
    out.type = vtype;
    switch (vtype) {
      case GgufValueType::Uint8: {
        uint8_t v = 0;
        if (!read_u8(v, err) || !charge_kv_bytes(1ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Int8: {
        int8_t v = 0;
        if (!read_i8(v, err) || !charge_kv_bytes(1ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Uint16: {
        uint16_t v = 0;
        if (!read_u16(v, err) || !charge_kv_bytes(2ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Int16: {
        int16_t v = 0;
        if (!read_i16(v, err) || !charge_kv_bytes(2ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Uint32: {
        uint32_t v = 0;
        if (!read_u32(v, err) || !charge_kv_bytes(4ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Int32: {
        int32_t v = 0;
        if (!read_i32(v, err) || !charge_kv_bytes(4ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Float32: {
        float v = 0.0f;
        if (!read_f32(v, err) || !charge_kv_bytes(4ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Bool: {
        bool v = false;
        if (!read_bool(v, err) || !charge_kv_bytes(1ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::String: {
        std::string s;
        if (!read_string(s, /*charge_kv_budget=*/true, err)) return false;
        out.data = std::move(s);
        return true;
      }
      case GgufValueType::Uint64: {
        uint64_t v = 0;
        if (!read_u64(v, err) || !charge_kv_bytes(8ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Int64: {
        int64_t v = 0;
        if (!read_i64(v, err) || !charge_kv_bytes(8ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Float64: {
        double v = 0.0;
        if (!read_f64(v, err) || !charge_kv_bytes(8ULL, err)) return false;
        out.data = v;
        return true;
      }
      case GgufValueType::Array: {
        uint32_t raw_elem_type = 0;
        uint64_t count = 0;
        if (!read_u32(raw_elem_type, err) || !read_u64(count, err)) return false;
        if (!is_valid_gguf_value_type(raw_elem_type)) {
          if (err) *err = "unknown GGUF array element value type";
          return false;
        }
        if (count > limits_.max_array_elements) {
          if (err) *err = "GGUF array element count exceeds safety bound";
          return false;
        }
        const auto elem_type = static_cast<GgufValueType>(raw_elem_type);
        const uint64_t min_elem_bytes = min_bytes_for_gguf_value_type(elem_type);
        bool ovf = false;
        const uint64_t min_total = checked_mul_u64(count, min_elem_bytes, &ovf);
        if (ovf || min_total > remaining()) {
          if (err) *err = "GGUF array payload exceeds remaining file bytes";
          return false;
        }
        if (count > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
          if (err) *err = "GGUF array count exceeds addressable size_t";
          return false;
        }
        // Charge structural overhead per array element to prevent empty-string array OOM.
        const uint64_t structural_bytes = checked_mul_u64(count, static_cast<uint64_t>(sizeof(GgufValue)), &ovf);
        if (ovf || !charge_kv_bytes(structural_bytes, err)) {
          return false;
        }

        GgufArray arr{};
        arr.elem_type = elem_type;
        arr.elements.reserve(static_cast<size_t>(count));
        // Numeric metadata arrays (notably tokenizer token_type and
        // scores) need one bounded read/charge per tile, not per element.
        if (elem_type == GgufValueType::Uint32 || elem_type == GgufValueType::Int32 ||
            elem_type == GgufValueType::Float32) {
          if ((count && depth + 1U >= limits_.max_array_depth) ||
              !charge_kv_bytes(min_total, err)) return false;
          std::array<uint32_t, 1024> words{};
          for (uint64_t done=0; done<count;) {
            const size_t n=static_cast<size_t>(std::min<uint64_t>(words.size(),count-done));
            if (!cursor_.read_le_integral_array(words.data(),n,err)) return false;
            for (size_t j=0;j<n;++j) {
              GgufValue elem{};
              elem.type=elem_type;
              if (elem_type==GgufValueType::Uint32) elem.data=words[j];
              else if (elem_type==GgufValueType::Int32) {
                int32_t v; std::memcpy(&v,&words[j],sizeof(v)); elem.data=v;
              } else {
                float v; std::memcpy(&v,&words[j],sizeof(v)); elem.data=v;
              }
              arr.elements.push_back(std::move(elem));
            }
            done+=n;
          }
          out.data=std::move(arr);
          return true;
        }
        for (uint64_t i = 0; i < count; ++i) {
          GgufValue elem{};
          if (!read_value(elem_type, elem, depth + 1U, err)) return false;
          arr.elements.push_back(std::move(elem));
        }
        out.data = std::move(arr);
        return true;
      }
    }
    if (err) *err = "unhandled GGUF value type";
    return false;
  }

 private:
  strata::common::GgufCursor cursor_;
  GgufReaderLimits limits_;
};

} // namespace detail

// ============================================================================
// Binary GGUF v2/v3 Reader with Future-Quantization Extensibility
// ============================================================================

class GgufReader {
 public:
  GgufReader() = default;

  // Runtime registration of future or custom GGML type IDs -> QuantCodecRegistry codec name.
  bool register_ggml_type_mapping(uint32_t type_id, std::string codec_name) {
    return ggml_type_map_.register_type_id(type_id, std::move(codec_name));
  }

  // Convenience helper to register both a new QuantFormatSpec and its GGML type ID mapping.
  bool register_future_quant_codec(uint32_t type_id, const QuantFormatSpec& spec) {
    if (const auto* known = ggml_block_layout(type_id); known && spec.name != known->name) return false;
    if (!codec_registry_.register_codec(spec)) return false;
    return register_ggml_type_mapping(type_id, spec.name);
  }

  std::optional<std::string> resolve_ggml_type_name(uint32_t type_id) const {
    return ggml_type_map_.resolve(type_id);
  }

  std::optional<QuantFormatSpec> resolve_quant_codec(uint32_t type_id) const {
    auto name = resolve_ggml_type_name(type_id);
    if (!name) return std::nullopt;
    if (*name == "F16") {
      return codec_registry_.find("FP16");
    }
    return codec_registry_.find(*name);
  }

  QuantCodecRegistry& codec_registry() noexcept { return codec_registry_; }
  const QuantCodecRegistry& codec_registry() const noexcept { return codec_registry_; }

  // Opens and parses a binary GGUF v2/v3 file with strict integer-overflow and
  // file-size bounds validation on every read.
  bool open_and_parse(const std::string& path,
                      std::string* err = nullptr,
                      const GgufReaderLimits& limits = GgufReaderLimits{}) {
    if (open_and_parse_impl(path,err,limits,true)) return true;
    reset_parsed_state();  // no partially valid directory on failed parse
    return false;
  }

 private:
  bool open_and_parse_impl(const std::string& path, std::string* err,
                           const GgufReaderLimits& limits, bool retain_metadata) {
    reset_parsed_state();

    ScopedFile f = ScopedFile::open_read(path, err);
    if (!f.is_open()) return false;

    uint64_t total_file_size = 0;
    if (!f.file_size(total_file_size)) {
      if (err) *err = "failed to determine GGUF file size";
      return false;
    }
    if (total_file_size < 24ULL) {
      if (err) *err = "GGUF file too small (< 24-byte header)";
      return false;
    }

    detail::BoundedFileCursor cursor(f, total_file_size, limits);

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    if (!cursor.read_u32(magic, err)) return false;
    if (magic != kGgufMagic) {
      if (err) *err = "invalid GGUF magic (expected 'GGUF')";
      return false;
    }
    if (!cursor.read_u32(version, err)) return false;
    if (version < kGgufMinSupportedVersion || version > kGgufMaxSupportedVersion) {
      if (err) *err = "unsupported GGUF version (expected v2 or v3)";
      return false;
    }
    if (!cursor.read_u64(tensor_count, err) || !cursor.read_u64(kv_count, err)) {
      return false;
    }

    if (kv_count > limits.max_kv_entries) {
      if (err) *err = "GGUF metadata_kv_count exceeds safety bound";
      return false;
    }
    if (tensor_count > limits.max_tensors) {
      if (err) *err = "GGUF tensor_count exceeds safety bound";
      return false;
    }

    // Minimum structural size check before allocating anything:
    // Each KV entry is at least 12 bytes (8B key_len + 4B vtype).
    // Each tensor descriptor is at least 24 bytes (8B name_len + 4B n_dims + 4B type + 8B offset).
    bool ovf = false;
    const uint64_t min_kv_bytes = checked_mul_u64(kv_count, 12ULL, &ovf);
    const uint64_t min_tensor_bytes = checked_mul_u64(tensor_count, 24ULL, &ovf);
    const uint64_t min_header_payload = checked_add_u64(min_kv_bytes, min_tensor_bytes, &ovf);
    if (ovf || min_header_payload > cursor.remaining()) {
      if (err) *err = "GGUF header counts exceed remaining file size";
      return false;
    }

    // Charge descriptor structures before reserve. A physical tensor count
    // cannot force unbounded allocations even on a sparse malformed file.
    const uint64_t descriptor_bytes = checked_mul_u64(tensor_count,
        sizeof(GgufParsedTensor) + sizeof(std::pair<const std::string,size_t>), &ovf);
    if (ovf || tensor_count > tensors_.max_size() ||
        !cursor.charge_kv_bytes(descriptor_bytes, err)) return false;
    const uint64_t kv_structural = checked_mul_u64(kv_count,
        sizeof(GgufValue)+sizeof(std::string)*2, &ovf);
    if (ovf || kv_count > kv_order_.max_size() ||
        !cursor.charge_kv_bytes(kv_structural, err)) return false;
    // Parse all typed metadata KV entries.
    kv_map_.reserve(static_cast<size_t>(kv_count));
    if (retain_metadata) kv_order_.reserve(static_cast<size_t>(kv_count));
    for (uint64_t i = 0; i < kv_count; ++i) {
      std::string key;
      if (!cursor.read_string(key, /*charge_kv_budget=*/true, err)) return false;
      if (key.empty()) {
        if (err) *err = "GGUF metadata contains empty key";
        return false;
      }
      uint32_t raw_vtype = 0;
      if (!cursor.read_u32(raw_vtype, err)) return false;
      if (!is_valid_gguf_value_type(raw_vtype)) {
        if (err) *err = "unknown GGUF metadata value type for key: " + key;
        return false;
      }
      GgufValue val{};
      if (kv_map_.find(key) != kv_map_.end()) {
        if (err) *err = "duplicate GGUF metadata key: " + key;
        return false;
      }
      if (retain_metadata || key=="general.alignment" || key=="split.count" ||
          key=="split.no" || key=="split.tensors.count") {
        if (!cursor.read_value(static_cast<GgufValueType>(raw_vtype), val, 0U, err)) return false;
      } else if (!cursor.skip_value(raw_vtype,err)) return false;
      // For sibling shards retain only keys for duplicate detection and
      // the fields needed for directory geometry. Values are never exposed.
      if (retain_metadata) kv_order_.push_back(key);
      kv_map_.emplace(std::move(key), std::move(val));
    }

    // Determine alignment (default 32 bytes; overridden by valid general.alignment).
    uint64_t alignment = kGgufDefaultAlignment;
    if (const GgufValue* align_kv = get_kv("general.alignment")) {
      auto a = align_kv->as_u64_widening();
      if (!a || *a < 8U || *a % 8U || *a > std::numeric_limits<uint32_t>::max()) {
        if (err) *err = "invalid general.alignment value in GGUF metadata";
        return false;
      }
      alignment = *a;
    }

    // Parse all tensor descriptors.
    tensors_.reserve(static_cast<size_t>(tensor_count));
    tensor_index_.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
      GgufParsedTensor t{};
      if (!cursor.read_string(t.name, /*charge_kv_budget=*/true, err)) return false;
      if (t.name.empty()) {
        if (err) *err = "GGUF tensor descriptor has empty name";
        return false;
      }
      if (tensor_index_.find(t.name) != tensor_index_.end()) {
        if (err) *err = "duplicate GGUF tensor name: " + t.name;
        return false;
      }

      uint32_t n_dims = 0;
      if (!cursor.read_u32(n_dims, err)) return false;
      if (n_dims == 0U || n_dims > kGgufMaxTensorDims) {
        if (err) *err = "invalid GGUF tensor n_dims for: " + t.name;
        return false;
      }
      const uint64_t dims_bytes = static_cast<uint64_t>(n_dims) * 8ULL;
      if (dims_bytes > cursor.remaining()) {
        if (err) *err = "truncated GGUF tensor dimensions for: " + t.name;
        return false;
      }

      t.dims.resize(n_dims);
      if (!cursor.read_u64_array(t.dims.data(),t.dims.size(),err)) return false;
      uint64_t num_elems = 1ULL;
      bool elem_ovf = false;
      for (uint32_t d = 0; d < n_dims; ++d) {
        if (t.dims[d] == 0ULL) {
          if (err) *err = "zero-sized dimension in GGUF tensor: " + t.name;
          return false;
        }
        num_elems = checked_mul_u64(num_elems, t.dims[d], &elem_ovf);
        if (elem_ovf) {
          if (err) *err = "tensor element count overflow for: " + t.name;
          return false;
        }
      }
      t.num_elements = num_elems;

      if (!cursor.read_u32(t.ggml_type_id, err) ||
          !cursor.read_u64(t.relative_offset, err)) {
        return false;
      }

      // Resolve GGML type ID -> codec and compute packed byte size.
      const auto* known = ggml_block_layout(t.ggml_type_id);
      auto mapped_codec = known ? std::optional<std::string>(known->name)
                                : resolve_ggml_type_name(t.ggml_type_id);
      if (!mapped_codec) {
        if (!limits.allow_unknown_ggml_types) {
          if (err) {
            *err = "unregistered GGUF ggml_type_id " + std::to_string(t.ggml_type_id) +
                   " for tensor: " + t.name;
          }
          return false;
        }
        t.codec_name = "UNKNOWN_" + std::to_string(t.ggml_type_id);
        t.byte_size = 0ULL;
      } else {
        t.codec_name = std::move(*mapped_codec);
        if (known) {
          const auto bytes = fixed_block_wire_bytes(known->elements, known->bytes, t.num_elements, t.dims.front());
          if (!bytes) {
            if (err) *err = "invalid GGML row width or byte count for " + t.name;
            return false;
          }
          t.byte_size = *bytes;
          const auto* spec = codec_registry_.find_spec(t.codec_name);
          t.reasoning_quality_warning = spec && !spec->reasoning_quality_safe;
        } else {
          const TensorExtent extent{t.name, t.codec_name, t.dims};
          const auto validated = detail::validate_tensor_extent_impl(
              extent, codec_registry_, 0, /*check_payload_bounds=*/false, /*gguf=*/true);
          if (!validated.valid) {
            if (err) *err = validated.error;
            return false;
          }
          t.byte_size = validated.expected_min_bytes;
          t.reasoning_quality_warning = validated.reasoning_quality_warning;
        }
      }

      t.tier = classify_gguf_tensor_tier(t.name);
      t.sublayer_index = extract_gguf_sublayer_index(t.name);

      tensor_index_.emplace(t.name, tensors_.size());
      tensors_.push_back(std::move(t));
    }

    const uint64_t header_end = cursor.pos();
    uint64_t data_offset = 0ULL;
    if (!detail::align_up_u64_checked(header_end, alignment, data_offset)) {
      if (err) *err = "GGUF tensor_data_offset alignment overflow";
      return false;
    }
    if (tensor_count == 0ULL && data_offset > total_file_size) {
      // Allow header-only GGUF files with zero tensors to end at header_end.
      data_offset = header_end;
    } else if (data_offset > total_file_size) {
      if (err) *err = "GGUF aligned tensor data offset exceeds file size";
      return false;
    }

    // Validate every tensor's alignment, absolute offset, and file bounds.
    for (auto& t : tensors_) {
      if (limits.strict_tensor_alignment && (t.relative_offset % alignment) != 0ULL) {
        if (err) {
          *err = "GGUF tensor offset not aligned to " + std::to_string(alignment) +
                 " bytes for: " + t.name;
        }
        return false;
      }
      bool off_ovf = false;
      t.absolute_offset = checked_add_u64(data_offset, t.relative_offset, &off_ovf);
      const uint64_t end_offset = checked_add_u64(t.absolute_offset, t.byte_size, &off_ovf);
      if (off_ovf) {
        if (err) *err = "GGUF tensor offset + size overflow for: " + t.name;
        return false;
      }
      if (limits.strict_tensor_bounds && end_offset > total_file_size) {
        if (err) *err = "GGUF tensor data extends past end of file for: " + t.name;
        return false;
      }
    }

    if (limits.strict_tensor_bounds && tensors_.size() > 1U) {
      bool ordered = true;
      bool have_previous = false;
      uint64_t previous_start = 0, previous_end = 0;
      for (const auto& t : tensors_) {
        if (!t.byte_size) continue;
        if (have_previous && t.absolute_offset < previous_start) {
          ordered = false;
          break;
        }
        if (have_previous && t.absolute_offset < previous_end) {
          if (err) *err = "GGUF tensor byte ranges overlap";
          return false;
        }
        previous_start = t.absolute_offset;
        previous_end = t.absolute_offset + t.byte_size;
        have_previous = true;
      }
      // GGUF often stores directory entries in physical offset order. They
      // require no temporary vector or O(N log N) sort. Retain the general
      // bracket validation when the directory is genuinely out of order.
      if (!ordered) {
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        spans.reserve(tensors_.size());
        for (const auto& t : tensors_) {
          if (t.byte_size > 0ULL) {
            spans.emplace_back(t.absolute_offset, t.absolute_offset + t.byte_size);
          }
        }
        std::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i) {
          if (spans[i].first < spans[i - 1].second) {
            if (err) *err = "GGUF tensor byte ranges overlap";
            return false;
          }
        }
      }
    }

    path_ = path;
    file_ = std::move(f);
    file_size_ = total_file_size;
    version_ = version;
    alignment_ = alignment;
    header_end_offset_ = header_end;
    tensor_data_offset_ = data_offset;
    parsed_ = true;
    return true;
  }

 public:
  // #11455: combined placement and payload lookup for standard split GGUF.
  // Parse siblings sequentially; retain only each descriptor and its already-open
  // payload file, not another tokenizer/metadata table per shard.
  bool open_pack_and_parse(const std::string& path, std::string* err = nullptr,
                           const GgufReaderLimits& limits = GgufReaderLimits{}) {
    if (!open_and_parse(path, err, limits)) return false;
    auto fail = [&](std::string msg) { reset_parsed_state(); if (err) *err = std::move(msg); return false; };
    // Standard converter writes split.tensors.count as I32; accept unsigned too.
    auto declared = [](const GgufReader& r) -> std::optional<uint64_t> {
      const auto* v = r.get_kv("split.tensors.count");
      if (!v) return {};
      if (auto n = v->as_i32(); n && *n >= 0) return static_cast<uint64_t>(*n);
      return v->as_u64_widening();
    };
    auto count = get_u64("split.count");
    // Check filenames as well: never treat a numbered partial pack without
    // split metadata as a complete zero-SSD model.
    const size_t leaf = path.find_last_of('/');
    const size_t leaf_len = leaf == std::string::npos ? path.size() : path.size() - leaf - 1;
    const size_t n = path.size();
    const bool numbered = leaf_len >= 20 && path[n-20]=='-' &&
        path.compare(n-14,4,"-of-")==0 && (path.ends_with(".gguf") || path.ends_with(".GGUF")) &&
        path.find_first_not_of("0123456789",n-19) == n-14 && path.find_first_not_of("0123456789",n-10) == n-5;
    if (!count && !numbered && !get_kv("split.no") && !get_kv("split.count") && !get_kv("split.tensors.count"))
      return true;
    if (!count || !*count || *count > 99999 || get_u64("split.no") != 0ULL) return fail("invalid first GGUF shard");
    auto total = declared(*this);
    const bool has_first_total=get_kv("split.tensors.count")!=nullptr;
    if (has_first_total && !total) return fail("invalid total GGUF tensor count type");
    const uint64_t first_total=total.value_or(0);
    const uint64_t directory_limit=std::min(limits.max_tensors,
        limits.max_total_kv_bytes / static_cast<uint64_t>(sizeof(GgufParsedTensor) +
                                                      sizeof(std::pair<const std::string,size_t>)));
    if (first_total>directory_limit || (first_total && tensor_count()>first_total) ||
        tensor_count()>directory_limit) return fail("invalid total GGUF tensor count");
    auto five = [](uint32_t x) {
      std::string out(5, '0'); for (int i=4;i>=0;--i) { out[static_cast<size_t>(i)]=char('0' + x%10U); x/=10U; }
      return out;
    };
    if ((*count > 1 || numbered) && (!numbered || path.compare(n-19,5,"00001") ||
        path.compare(n-10,5,five(static_cast<uint32_t>(*count))))) return fail("start from the first named GGUF shard");
    // Architectural labels are advisory here; the native execution
    // contract verifies required tensors and physical geometry separately.
    for (uint32_t id=1; id<*count; ++id) {
      std::string sibling = path; sibling.replace(n-19,5,five(id+1U));
      GgufReader part;
      part.codec_registry_ = codec_registry_; part.ggml_type_map_ = ggml_type_map_;
      auto remaining = limits;
      remaining.max_tensors = (first_total ? first_total : directory_limit) - tensor_count();
      if (!part.open_and_parse_impl(sibling, err, remaining, false)) { reset_parsed_state(); return false; }
      const auto later=declared(part);
      const bool has_later=part.get_kv("split.tensors.count")!=nullptr;
      if (part.get_u64("split.no") != id || part.get_u64("split.count") != count ||
          (has_later && !later) ||
          !strata::artifact::split_tensors_count_ok(first_total,has_first_total,has_later,later.value_or(0)))
        return fail("inconsistent GGUF shard metadata");
      const size_t base=tensors_.size();
      // Transfer already-owned hash nodes instead of copying each sibling name
      // and allocating its index node a second time.
      for (auto& [_,index] : part.tensor_index_) index+=base;
      tensor_index_.merge(part.tensor_index_);
      if (!part.tensor_index_.empty()) return fail("duplicate tensor across GGUF shards");
      for (auto& t : part.tensors_) {
        t.shard_index = id;
        tensors_.push_back(std::move(t));
      }
      other_shards_.push_back({std::move(part.file_),part.file_size_});
    }
    if (!strata::artifact::split_full_set_tensors_ok(first_total,has_first_total,tensor_count(),true)) return fail("incomplete GGUF tensor directory");
    return true;
  }

  uint64_t tensor_file_size(const GgufParsedTensor& t) const noexcept {
    return t.shard_index == 0U ? file_size_ :
        (t.shard_index <= other_shards_.size() ? other_shards_[t.shard_index-1U].size : 0);
  }
  bool is_parsed() const noexcept { return parsed_; }
  const std::string& path() const noexcept { return path_; }
  uint32_t version() const noexcept { return version_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint64_t alignment() const noexcept { return alignment_; }
  uint64_t header_end_offset() const noexcept { return header_end_offset_; }
  uint64_t tensor_data_offset() const noexcept { return tensor_data_offset_; }
  uint64_t tensor_data_size() const noexcept { return file_size_ - tensor_data_offset_; }

  size_t kv_count() const noexcept { return kv_map_.size(); }
  size_t tensor_count() const noexcept { return tensors_.size(); }
  const std::vector<std::string>& kv_keys() const noexcept { return kv_order_; }
  const std::vector<GgufParsedTensor>& tensors() const noexcept { return tensors_; }

  const GgufValue* get_kv(std::string_view key) const {
    auto it = strata::common::find_string(kv_map_, key);
    return (it == kv_map_.end()) ? nullptr : &it->second;
  }

  std::optional<std::string_view> get_string_view(std::string_view key) const {
    const auto* v=get_kv(key);const auto* s=v?v->as_string():nullptr;
    return s?std::optional<std::string_view>(*s):std::nullopt;
  }

  std::optional<std::string> get_string(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    if (!v) return std::nullopt;
    const std::string* s = v->as_string();
    return s ? std::optional<std::string>(*s) : std::nullopt;
  }

  std::optional<uint32_t> get_u32(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    return v ? v->as_u32() : std::nullopt;
  }

  std::optional<uint64_t> get_u64(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    return v ? v->as_u64_widening() : std::nullopt;
  }

  std::optional<float> get_f32(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    return v ? v->as_f32() : std::nullopt;
  }

  std::optional<bool> get_bool(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    return v ? v->as_bool() : std::nullopt;
  }

  const GgufArray* get_array(std::string_view key) const {
    const GgufValue* v = get_kv(key);
    return v ? v->as_array() : nullptr;
  }

  const GgufParsedTensor* find_tensor(std::string_view name) const {
    auto it = strata::common::find_string(tensor_index_, name);
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
  }

  bool read_tensor_range(const GgufParsedTensor& t, uint64_t relative, void* dst,
                         size_t n) const {
    if (!parsed_ || relative > t.byte_size || n > t.byte_size-relative ||
        t.shard_index > other_shards_.size()) return false;
    const uint64_t file_size=tensor_file_size(t);
    if (t.absolute_offset>file_size || relative>file_size-t.absolute_offset ||
        n>file_size-t.absolute_offset-relative) return false;
    const auto& payload=t.shard_index ? other_shards_[t.shard_index-1U].file : file_;
    return payload.read_exact_at(dst,n,t.absolute_offset+relative);
  }

  // Reads a parsed tensor's raw payload bytes safely using RAII ScopedFile.
  bool read_tensor_bytes(std::string_view tensor_name,
                         std::vector<uint8_t>& out,
                         std::string* err = nullptr,
                         uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL) const {
    out.clear();
    if (!parsed_) {
      if (err) *err = "GGUF file has not been parsed";
      return false;
    }
    const GgufParsedTensor* t = find_tensor(tensor_name);
    if (!t) {
      if (err) *err = "GGUF tensor not found: " + std::string(tensor_name);
      return false;
    }
    // An unknown layout admitted for directory inspection has no proven
    // extent. It is not a successfully loaded zero-byte tensor.
    if (!t->byte_size && t->num_elements) {
      if (err) *err="GGUF payload extent is unknown";
      return false;
    }
    if (t->byte_size > max_bytes) {
      if (err) *err = "GGUF tensor byte_size exceeds read safety bound";
      return false;
    }
    if (t->byte_size > static_cast<uint64_t>(out.max_size())) {
      if (err) *err = "GGUF tensor byte_size exceeds output vector capacity";
      return false;
    }
    bool ovf = false;
    const uint64_t end_off = checked_add_u64(t->absolute_offset, t->byte_size, &ovf);
    if (ovf || end_off > tensor_file_size(*t)) {
      if (err) *err = "GGUF tensor bounds exceed file size";
      return false;
    }
    if (end_off > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      if (err) *err = "GGUF tensor range exceeds off_t range";
      return false;
    }

    try {out.resize(static_cast<size_t>(t->byte_size));}
    catch(const std::bad_alloc&) {if(err)*err="GGUF payload allocation failed";return false;}
    if (!read_tensor_range(*t,0,out.data(),out.size())) {
      out.clear();
      if (err) *err = "short read while reading GGUF tensor payload";
      return false;
    }
    return true;
  }

  // Summarizes 0-SSD tier placement across all parsed tensors and checks MoE layer coverage.
  GgufPlacementSummary summarize_placement(std::string_view hybrid_pattern = kHybridPattern) const {
    GgufPlacementSummary s{};
    std::set<uint32_t> ram_moe_layers;

    for (const auto& t : tensors_) {
      if (t.tier == GgufTensorTier::Ddr5RamHotVramCache) {
        ++s.ram_cache_tensor_count;
        s.ram_cache_bytes = checked_add_u64(s.ram_cache_bytes, t.byte_size);
        if (t.sublayer_index) {
          ram_moe_layers.insert(*t.sublayer_index);
        }
      } else {
        ++s.vram_tensor_count;
        s.vram_bytes = checked_add_u64(s.vram_bytes, t.byte_size);
      }
    }

    s.moe_sublayers_routed_to_ram_cache.assign(ram_moe_layers.begin(), ram_moe_layers.end());

    std::vector<SublayerKind> kinds;
    const PatternSummary pat = parse_hybrid_pattern(hybrid_pattern, &kinds);
    if (pat.valid) {
      for (uint32_t idx = 0; idx < static_cast<uint32_t>(kinds.size()); ++idx) {
        if (kinds[idx] == SublayerKind::MoeFfn &&
            ram_moe_layers.find(idx) == ram_moe_layers.end()) {
          s.missing_moe_sublayers.push_back(idx);
        }
      }
      s.all_28_moe_sublayers_routed =
          s.missing_moe_sublayers.empty() && (ram_moe_layers.size() >= kNumMoeLayers);
    }
    return s;
  }

 private:
  void reset_parsed_state() {
    parsed_ = false;
    file_.close();
    other_shards_.clear();
    path_.clear();
    file_size_ = 0;
    version_ = 0;
    alignment_ = kGgufDefaultAlignment;
    header_end_offset_ = 0;
    tensor_data_offset_ = 0;
    kv_map_.clear();
    kv_order_.clear();
    tensors_.clear();
    tensor_index_.clear();
  }

  QuantCodecRegistry codec_registry_;
  GgufTypeMapper ggml_type_map_;

  bool parsed_ = false;
  std::string path_;
  mutable ScopedFile file_;
  struct Shard { mutable ScopedFile file; uint64_t size; };
  std::vector<Shard> other_shards_;
  uint64_t file_size_ = 0;
  uint32_t version_ = 0;
  uint64_t alignment_ = kGgufDefaultAlignment;
  uint64_t header_end_offset_ = 0;
  uint64_t tensor_data_offset_ = 0;
  strata::common::OwnedStringMap<GgufValue> kv_map_;
  std::vector<std::string> kv_order_;
  std::vector<GgufParsedTensor> tensors_;
  strata::common::OwnedStringMap<size_t> tensor_index_;
};

} // namespace strata::nemochonk
