#pragma once

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_quant_codec.hpp"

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

inline constexpr uint64_t kGgufDefaultAlignment = 32ULL;
inline constexpr uint64_t kGgufMaxAlignment = 1ULL << 20U; // 1 MiB power-of-2 cap
inline constexpr uint32_t kGgufMaxTensorDims = 8U;
inline constexpr uint32_t kGgufMaxArrayDepth = 8U;

struct GgufReaderLimits {
  uint64_t max_kv_entries = 65536ULL;
  uint64_t max_tensors = 65536ULL;
  uint64_t max_string_bytes = 4ULL * 1024ULL * 1024ULL;
  uint64_t max_array_elements = 1000000ULL;
  uint64_t max_total_kv_bytes = 64ULL * 1024ULL * 1024ULL;
  uint32_t max_array_depth = kGgufMaxArrayDepth;
  bool strict_tensor_bounds = true;
  bool strict_tensor_alignment = true;
  bool allow_unknown_ggml_types = false;
};

// ============================================================================
// GGUF Typed Metadata Values (All Standard GGUF v2/v3 Types)
// ============================================================================

enum class GgufValueType : uint32_t {
  Uint8 = 0,
  Int8 = 1,
  Uint16 = 2,
  Int16 = 3,
  Uint32 = 4,
  Int32 = 5,
  Float32 = 6,
  Bool = 7,
  String = 8,
  Array = 9,
  Uint64 = 10,
  Int64 = 11,
  Float64 = 12,
};

inline bool is_valid_gguf_value_type(uint32_t raw) noexcept {
  return raw <= static_cast<uint32_t>(GgufValueType::Float64);
}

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
  if (has_dot_exps || has_under_exps) {
    return GgufTensorTier::Ddr5RamHotVramCache;
  }

  // 4. Trunk, GDP, DSA, Dense FFN, routers, embeddings, output/lm_head stay in VRAM.
  return GgufTensorTier::VramResident;
}

// ============================================================================
// Parsed GGUF Tensor Descriptor & Placement Summary
// ============================================================================

struct GgufParsedTensor {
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

inline bool is_power_of_two_u64(uint64_t v) noexcept {
  return v != 0ULL && (v & (v - 1ULL)) == 0ULL;
}

inline bool align_up_u64_checked(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
  if (alignment == 0ULL) return false;
  if (alignment == 1ULL) {
    out = value;
    return true;
  }
  const uint64_t rem = value % alignment;
  if (rem == 0ULL) {
    out = value;
    return true;
  }
  const uint64_t pad = alignment - rem;
  bool ovf = false;
  const uint64_t aligned = checked_add_u64(value, pad, &ovf);
  if (ovf) return false;
  out = aligned;
  return true;
}

inline uint64_t min_bytes_for_gguf_value_type(GgufValueType t) noexcept {
  switch (t) {
    case GgufValueType::Uint8:
    case GgufValueType::Int8:
    case GgufValueType::Bool:
      return 1ULL;
    case GgufValueType::Uint16:
    case GgufValueType::Int16:
      return 2ULL;
    case GgufValueType::Uint32:
    case GgufValueType::Int32:
    case GgufValueType::Float32:
      return 4ULL;
    case GgufValueType::Uint64:
    case GgufValueType::Int64:
    case GgufValueType::Float64:
    case GgufValueType::String: // minimum 8-byte length prefix
      return 8ULL;
    case GgufValueType::Array: // minimum 4-byte elem_type + 8-byte count
      return 12ULL;
  }
  return 1ULL;
}

class BoundedFileCursor {
 public:
  BoundedFileCursor(const ScopedFile& file,
                    uint64_t file_size,
                    const GgufReaderLimits& limits) noexcept
      : file_(file), file_size_(file_size), limits_(limits) {}

  uint64_t pos() const noexcept { return pos_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint64_t remaining() const noexcept { return file_size_ - pos_; }

  bool charge_kv_bytes(uint64_t n, std::string* err) {
    bool ovf = false;
    const uint64_t next = checked_add_u64(kv_bytes_used_, n, &ovf);
    if (ovf || next > limits_.max_total_kv_bytes) {
      if (err) *err = "GGUF metadata total size exceeds safety limit";
      return false;
    }
    kv_bytes_used_ = next;
    return true;
  }

  bool read_bytes(void* dst, size_t n, std::string* err) {
    const uint64_t n64 = static_cast<uint64_t>(n);
    if (n64 > remaining()) {
      if (err) *err = "unexpected EOF while reading GGUF binary stream";
      return false;
    }
    if (n > 0 && !file_.read_exact(dst, n)) {
      if (err) *err = "short read from GGUF file";
      return false;
    }
    pos_ += n64;
    return true;
  }

  bool read_u8(uint8_t& out, std::string* err) {
    return read_bytes(&out, 1, err);
  }

  bool read_i8(int8_t& out, std::string* err) {
    uint8_t raw = 0;
    if (!read_u8(raw, err)) return false;
    out = static_cast<int8_t>(raw);
    return true;
  }

  bool read_u16(uint16_t& out, std::string* err) {
    std::array<uint8_t, 2> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    out = static_cast<uint16_t>(static_cast<uint16_t>(b[0]) |
                                (static_cast<uint16_t>(b[1]) << 8U));
    return true;
  }

  bool read_i16(int16_t& out, std::string* err) {
    uint16_t raw = 0;
    if (!read_u16(raw, err)) return false;
    out = static_cast<int16_t>(raw);
    return true;
  }

  bool read_u32(uint32_t& out, std::string* err) {
    std::array<uint8_t, 4> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    out = static_cast<uint32_t>(b[0]) |
          (static_cast<uint32_t>(b[1]) << 8U) |
          (static_cast<uint32_t>(b[2]) << 16U) |
          (static_cast<uint32_t>(b[3]) << 24U);
    return true;
  }

  bool read_i32(int32_t& out, std::string* err) {
    uint32_t raw = 0;
    if (!read_u32(raw, err)) return false;
    out = static_cast<int32_t>(raw);
    return true;
  }

  bool read_u64(uint64_t& out, std::string* err) {
    std::array<uint8_t, 8> b{};
    if (!read_bytes(b.data(), b.size(), err)) return false;
    out = 0;
    for (size_t i = 0; i < 8; ++i) {
      out |= (static_cast<uint64_t>(b[i]) << (8U * i));
    }
    return true;
  }

  bool read_i64(int64_t& out, std::string* err) {
    uint64_t raw = 0;
    if (!read_u64(raw, err)) return false;
    out = static_cast<int64_t>(raw);
    return true;
  }

  bool read_f32(float& out, std::string* err) {
    uint32_t bits = 0;
    if (!read_u32(bits, err)) return false;
    std::memcpy(&out, &bits, sizeof(float));
    return true;
  }

  bool read_f64(double& out, std::string* err) {
    uint64_t bits = 0;
    if (!read_u64(bits, err)) return false;
    std::memcpy(&out, &bits, sizeof(double));
    return true;
  }

  bool read_bool(bool& out, std::string* err) {
    uint8_t raw = 0;
    if (!read_u8(raw, err)) return false;
    if (raw > 1U) {
      if (err) *err = "invalid GGUF bool byte (expected 0 or 1)";
      return false;
    }
    out = (raw == 1U);
    return true;
  }

  bool read_string(std::string& out, bool charge_kv_budget, std::string* err) {
    out.clear();
    uint64_t len = 0;
    if (!read_u64(len, err)) return false;
    if (len > limits_.max_string_bytes) {
      if (err) *err = "GGUF string length exceeds safety bound";
      return false;
    }
    if (len > remaining()) {
      if (err) *err = "GGUF string length exceeds remaining file bytes";
      return false;
    }
    if (len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "GGUF string length exceeds addressable size_t";
      return false;
    }
    if (charge_kv_budget && !charge_kv_bytes(len, err)) {
      return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len > 0 && !read_bytes(out.data(), static_cast<size_t>(len), err)) {
      out.clear();
      return false;
    }
    return true;
  }

  bool read_value(GgufValueType vtype, GgufValue& out, uint32_t depth, std::string* err) {
    if (depth > limits_.max_array_depth) {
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
  const ScopedFile& file_;
  uint64_t file_size_ = 0;
  uint64_t pos_ = 0;
  uint64_t kv_bytes_used_ = 0;
  GgufReaderLimits limits_;
};

} // namespace detail

// ============================================================================
// Binary GGUF v2/v3 Reader with Future-Quantization Extensibility
// ============================================================================

class GgufReader {
 public:
  GgufReader() { register_default_ggml_types(); }

  // Runtime registration of future or custom GGML type IDs -> QuantCodecRegistry codec name.
  bool register_ggml_type_mapping(uint32_t type_id, std::string codec_name) {
    if (codec_name.empty()) return false;
    ggml_type_map_[type_id] = std::move(codec_name);
    return true;
  }

  // Convenience helper to register both a new QuantFormatSpec and its GGML type ID mapping.
  bool register_future_quant_codec(uint32_t type_id, const QuantFormatSpec& spec) {
    if (!codec_registry_.register_codec(spec)) return false;
    return register_ggml_type_mapping(type_id, spec.name);
  }

  std::optional<std::string> resolve_ggml_type_name(uint32_t type_id) const {
    auto it = ggml_type_map_.find(type_id);
    if (it == ggml_type_map_.end()) return std::nullopt;
    return it->second;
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

    // Parse all typed metadata KV entries.
    kv_order_.reserve(static_cast<size_t>(kv_count));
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
      if (!cursor.read_value(static_cast<GgufValueType>(raw_vtype), val, 0U, err)) {
        return false;
      }
      if (kv_map_.find(key) != kv_map_.end()) {
        if (err) *err = "duplicate GGUF metadata key: " + key;
        return false;
      }
      kv_order_.push_back(key);
      kv_map_.emplace(std::move(key), std::move(val));
    }

    // Determine alignment (default 32 bytes; overridden by valid general.alignment).
    uint64_t alignment = kGgufDefaultAlignment;
    if (const GgufValue* align_kv = get_kv("general.alignment")) {
      auto a = align_kv->as_u64_widening();
      if (!a || !detail::is_power_of_two_u64(*a) || *a > kGgufMaxAlignment) {
        if (err) *err = "invalid general.alignment value in GGUF metadata";
        return false;
      }
      alignment = *a;
    }

    // Parse all tensor descriptors.
    tensors_.reserve(static_cast<size_t>(tensor_count));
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
      uint64_t num_elems = 1ULL;
      bool elem_ovf = false;
      for (uint32_t d = 0; d < n_dims; ++d) {
        if (!cursor.read_u64(t.dims[d], err)) return false;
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
      auto mapped_codec = resolve_ggml_type_name(t.ggml_type_id);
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
        t.codec_name = *mapped_codec;
        if (!compute_tensor_byte_size(t.num_elements, t.codec_name, t.byte_size,
                                      t.reasoning_quality_warning, err)) {
          return false;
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

    path_ = path;
    file_size_ = total_file_size;
    version_ = version;
    alignment_ = alignment;
    header_end_offset_ = header_end;
    tensor_data_offset_ = data_offset;
    parsed_ = true;
    return true;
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
    auto it = kv_map_.find(std::string(key));
    return (it == kv_map_.end()) ? nullptr : &it->second;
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
    auto it = tensor_index_.find(std::string(name));
    if (it == tensor_index_.end()) return nullptr;
    return &tensors_[it->second];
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
    if (t->byte_size > max_bytes) {
      if (err) *err = "GGUF tensor byte_size exceeds read safety bound";
      return false;
    }
    if (t->byte_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "GGUF tensor byte_size exceeds addressable size_t";
      return false;
    }
    bool ovf = false;
    const uint64_t end_off = checked_add_u64(t->absolute_offset, t->byte_size, &ovf);
    if (ovf || end_off > file_size_) {
      if (err) *err = "GGUF tensor bounds exceed file size";
      return false;
    }
    if (t->absolute_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      if (err) *err = "GGUF tensor offset exceeds off_t range";
      return false;
    }

    ScopedFile f = ScopedFile::open_read(path_, err);
    if (!f.is_open()) return false;
    if (::fseeko(f.get(), static_cast<off_t>(t->absolute_offset), SEEK_SET) != 0) {
      if (err) *err = "failed to seek to GGUF tensor offset";
      return false;
    }
    out.resize(static_cast<size_t>(t->byte_size));
    if (t->byte_size > 0ULL && !f.read_exact(out.data(), out.size())) {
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
  void register_default_ggml_types() {
    // Matches GgufTypeMapper in nemochonk_checkpoint_loader.hpp for full consistency.
    ggml_type_map_[0] = "F32";
    ggml_type_map_[1] = "FP16";
    ggml_type_map_[8] = "Q8_0";
    ggml_type_map_[12] = "Q4_K_M";
    ggml_type_map_[17] = "IQ2_XXS";
    ggml_type_map_[18] = "IQ2_XS";
    ggml_type_map_[19] = "IQ3_XXS";
    ggml_type_map_[21] = "IQ3_S";
    ggml_type_map_[22] = "IQ2_S";
    ggml_type_map_[23] = "IQ3_XS";
    ggml_type_map_[24] = "IQ3_M";
    ggml_type_map_[25] = "IQ2_M";
    ggml_type_map_[30] = "BF16";
    ggml_type_map_[39] = "MXFP4";
    ggml_type_map_[40] = "MXFP8";
  }

  void reset_parsed_state() {
    parsed_ = false;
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

  bool compute_tensor_byte_size(uint64_t num_elements,
                                std::string_view codec_name,
                                uint64_t& out_bytes,
                                bool& out_reasoning_warning,
                                std::string* err) const {
    out_bytes = 0ULL;
    out_reasoning_warning = false;

    if (auto prim = primitive_dtype_bytes(codec_name)) {
      bool ovf = false;
      const uint64_t total = checked_mul_u64(num_elements, *prim, &ovf);
      if (ovf) {
        if (err) *err = "primitive tensor byte size overflow for codec: " + std::string(codec_name);
        return false;
      }
      out_bytes = total;
      return true;
    }

    const std::string_view lookup_name = (codec_name == "F16") ? std::string_view("FP16") : codec_name;
    auto spec = codec_registry_.find(lookup_name);
    if (!spec) {
      if (err) *err = "unknown quantization codec in QuantCodecRegistry: " + std::string(codec_name);
      return false;
    }
    out_reasoning_warning = !spec->reasoning_quality_safe;
    QuantFormatSpec unaligned_spec = *spec;
    unaligned_spec.alignment_bytes = 1;
    bool ovf = false;
    const uint64_t total = packed_weight_bytes(num_elements, unaligned_spec, &ovf);
    if (ovf) {
      if (err) *err = "packed tensor byte size overflow for codec: " + std::string(codec_name);
      return false;
    }
    out_bytes = total;
    return true;
  }

  QuantCodecRegistry codec_registry_;
  std::unordered_map<uint32_t, std::string> ggml_type_map_;

  bool parsed_ = false;
  std::string path_;
  uint64_t file_size_ = 0;
  uint32_t version_ = 0;
  uint64_t alignment_ = kGgufDefaultAlignment;
  uint64_t header_end_offset_ = 0;
  uint64_t tensor_data_offset_ = 0;
  std::unordered_map<std::string, GgufValue> kv_map_;
  std::vector<std::string> kv_order_;
  std::vector<GgufParsedTensor> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace strata::nemochonk
