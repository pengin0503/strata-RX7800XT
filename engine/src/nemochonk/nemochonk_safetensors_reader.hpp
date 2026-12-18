#pragma once

#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_quant_codec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#if !defined(_WIN32)
#include <cerrno>
#include <unistd.h>
#endif
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Constants & Conversion Helpers
// ============================================================================

inline constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ULL * 1024ULL * 1024ULL; // 64 MiB
inline constexpr uint64_t kMaxSafetensorsIndexBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB

inline float bf16_to_f32(uint16_t bits) noexcept {
  const uint32_t u32 = static_cast<uint32_t>(bits) << 16U;
  float out = 0.0f;
  std::memcpy(&out, &u32, sizeof(out));
  return out;
}

inline uint16_t f32_to_bf16_rne(float value) noexcept {
  uint32_t u32 = 0;
  std::memcpy(&u32, &value, sizeof(u32));
  // Preserve NaN as quiet NaN in BF16.
  if ((u32 & 0x7F800000U) == 0x7F800000U && (u32 & 0x007FFFFFU) != 0U) {
    return static_cast<uint16_t>((u32 >> 16U) | 0x0040U);
  }
  const uint32_t lsb = (u32 >> 16U) & 1U;
  const uint32_t rounding_bias = 0x00007FFFU + lsb;
  u32 += rounding_bias;
  return static_cast<uint16_t>(u32 >> 16U);
}

inline float f16_to_f32(uint16_t bits) noexcept {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((bits >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(bits & 0x03FFU);

  uint32_t out_bits = 0;
  if (exp == 0U) {
    if (mant == 0U) {
      out_bits = sign;
    } else {
      // Subnormal FP16 -> normalized FP32
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400U) == 0U) {
        m <<= 1U;
        --e;
      }
      m &= 0x03FFU;
      const uint32_t f32_exp = static_cast<uint32_t>(e + 127) << 23U;
      out_bits = sign | f32_exp | (m << 13U);
    }
  } else if (exp == 0x1FU) {
    out_bits = sign | 0x7F800000U | (mant << 13U);
  } else {
    const uint32_t f32_exp = (exp + 112U) << 23U;
    out_bits = sign | f32_exp | (mant << 13U);
  }

  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

inline std::string paired_qscale_tensor_name(std::string_view weight_tensor_name) {
  constexpr std::string_view kWeightSuffix = ".weight";
  if (weight_tensor_name.size() >= kWeightSuffix.size() &&
      weight_tensor_name.substr(weight_tensor_name.size() - kWeightSuffix.size()) ==
          kWeightSuffix) {
    std::string out(weight_tensor_name.substr(0, weight_tensor_name.size() - kWeightSuffix.size()));
    out += ".qscale_weight";
    return out;
  }
  std::string out(weight_tensor_name);
  out += ".qscale_weight";
  return out;
}

inline bool is_safe_shard_filename(std::string_view name) noexcept {
  if (name.empty()) return false;
  if (name.front() == '/' || name.front() == '\\') return false;
  if (name.find('\0') != std::string_view::npos) return false;
  if (name.find('\\') != std::string_view::npos) return false;
  // Reject any ".." path component to prevent directory traversal.
  size_t pos = 0;
  while (pos <= name.size()) {
    const size_t slash = name.find('/', pos);
    const std::string_view comp =
        (slash == std::string_view::npos) ? name.substr(pos) : name.substr(pos, slash - pos);
    if (comp == ".." || comp.empty()) return false;
    if (slash == std::string_view::npos) break;
    pos = slash + 1U;
  }
  return true;
}

// ============================================================================
// Exact Byte-Length Calculation (Overflow-Checked via checked_mul_u64)
// ============================================================================

inline bool compute_exact_safetensors_byte_length(std::string_view dtype,
                                                  const std::vector<uint64_t>& shape,
                                                  const QuantCodecRegistry& codec_reg,
                                                  uint64_t& out_num_elements,
                                                  uint64_t& out_expected_bytes,
                                                  std::string* err = nullptr) {
  out_num_elements = 0;
  out_expected_bytes = 0;

  uint64_t elems = 1ULL;
  bool ovf = false;
  for (uint64_t dim : shape) {
    elems = checked_mul_u64(elems, dim, &ovf);
    if (ovf) {
      if (err) *err = "tensor shape element product overflowed uint64_t";
      return false;
    }
  }
  out_num_elements = elems;

  if (auto elem_bytes = primitive_dtype_bytes(dtype)) {
    const uint64_t total_bytes = checked_mul_u64(elems, *elem_bytes, &ovf);
    if (ovf) {
      if (err) *err = "tensor byte length (shape * dtype_size) overflowed uint64_t";
      return false;
    }
    out_expected_bytes = total_bytes;
    return true;
  }

  // Fallback for packed quantization codecs registered in QuantCodecRegistry (e.g., MXFP4).
  if (auto spec = codec_reg.find(dtype)) {
    QuantFormatSpec exact_spec = *spec;
    exact_spec.alignment_bytes = 1U;
    const uint64_t total_bytes = packed_weight_bytes(elems, exact_spec, &ovf);
    if (ovf) {
      if (err) *err = "packed codec tensor byte length overflowed uint64_t";
      return false;
    }
    out_expected_bytes = total_bytes;
    return true;
  }

  if (err) *err = "unsupported safetensors dtype: " + std::string(dtype);
  return false;
}

// ============================================================================
// MXFP4 (FP4 E2M1 + E8M0 Scale) Dequantization Helper
// ============================================================================

inline float decode_fp4_e2m1_nibble(uint8_t nibble) noexcept {
  return kSharedMxfp4E2M1Lut[static_cast<size_t>(nibble & 0x0FU)];
}

inline float decode_e8m0_scale(uint8_t exponent_bits) noexcept {
  if (exponent_bits == 0xFFU) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const int exp_unbiased = static_cast<int>(exponent_bits) - 127;
  return std::ldexp(1.0f, exp_unbiased);
}

// Decodes packed MXFP4 blocks (32 weights per block: 16 nibble bytes + 1 E8M0 scale byte = 17 B)
// into FP32 weights.
inline bool decode_mxfp4_blocks(const uint8_t* raw_bytes,
                                size_t raw_size,
                                uint64_t num_elements,
                                std::vector<float>& out_f32,
                                std::string* err = nullptr) {
  out_f32.clear();
  if (num_elements == 0ULL) return true;
  if (!raw_bytes) {
    if (err) *err = "null MXFP4 input buffer";
    return false;
  }
  constexpr uint64_t kBlockElems = 32ULL;
  constexpr uint64_t kBlockBytes = 17ULL; // 16 bytes (32 x 4-bit) + 1 byte E8M0 scale
  const uint64_t num_blocks =
      (num_elements / kBlockElems) + ((num_elements % kBlockElems) != 0ULL ? 1ULL : 0ULL);
  bool ovf = false;
  const uint64_t required_bytes = checked_mul_u64(num_blocks, kBlockBytes, &ovf);
  if (ovf || required_bytes != static_cast<uint64_t>(raw_size)) {
    if (err) *err = "MXFP4 raw byte size does not match expected block layout";
    return false;
  }
  if (num_elements > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    if (err) *err = "MXFP4 element count exceeds host size_t";
    return false;
  }

  out_f32.resize(static_cast<size_t>(num_elements));
  uint64_t out_idx = 0;
  for (uint64_t b = 0; b < num_blocks; ++b) {
    const uint8_t* blk = raw_bytes + static_cast<size_t>(b * kBlockBytes);
    const float scale = decode_e8m0_scale(blk[16]);
    if (!std::isfinite(scale)) {
      out_f32.clear();
      if (err) *err = "non-finite E8M0 scale in MXFP4 block";
      return false;
    }
    for (size_t i = 0; i < 16U && out_idx < num_elements; ++i) {
      const uint8_t packed = blk[i];
      out_f32[static_cast<size_t>(out_idx++)] = decode_fp4_e2m1_nibble(packed & 0x0FU) * scale;
      if (out_idx < num_elements) {
        out_f32[static_cast<size_t>(out_idx++)] =
            decode_fp4_e2m1_nibble(static_cast<uint8_t>((packed >> 4U) & 0x0FU)) * scale;
      }
    }
  }
  return true;
}

// ============================================================================
// Tensor Descriptors & Trunk Load Report
// ============================================================================

struct SafetensorsTensorDescriptor {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t num_elements = 0;
  uint64_t data_begin = 0;    // offset relative to data section start
  uint64_t data_end = 0;      // exclusive end relative to data section start
  uint64_t byte_length = 0;   // data_end - data_begin (verified == expected_bytes)
  uint64_t file_offset = 0;   // absolute byte offset in shard file
};

struct ResolvedTensorLocation {
  std::string shard_filename;
  std::string shard_path;
  SafetensorsTensorDescriptor tensor;
};

struct TrunkLoadReport {
  std::string tensor_name;
  std::string qscale_tensor_name;
  bool has_qscale_weight = false;
  float qscale_value = 0.0f;
  TrunkScaleMode applied_mode = TrunkScaleMode::PreConvertedDirect;
  TrunkQscaleInspection qscale_inspection{};
  float max_abs_before = 0.0f;
  float max_abs_after = 0.0f;
};

// ============================================================================
// Single-Shard Binary Safetensors Reader (RAII ScopedFile)
// ============================================================================

class SafetensorsShardReader {
 public:
  SafetensorsShardReader() = default;
  ~SafetensorsShardReader() = default;

  SafetensorsShardReader(const SafetensorsShardReader&) = delete;
  SafetensorsShardReader& operator=(const SafetensorsShardReader&) = delete;

  SafetensorsShardReader(SafetensorsShardReader&&) noexcept = default;
  SafetensorsShardReader& operator=(SafetensorsShardReader&&) noexcept = default;

  bool open(const std::string& path,
            std::string* err = nullptr,
            uint64_t max_header_bytes = kMaxSafetensorsHeaderBytes,
            const QuantCodecRegistry& codec_reg = QuantCodecRegistry{}) {
    close();

    ScopedFile f = ScopedFile::open_read(path, err);
    if (!f.is_open()) return false;

    uint64_t total_file_size = 0;
    if (!f.file_size(total_file_size) || total_file_size < 8ULL) {
      if (err) *err = "safetensors file too small (< 8 bytes): " + path;
      return false;
    }

    std::array<uint8_t, 8> len_buf{};
    if (!f.read_exact(len_buf.data(), len_buf.size())) {
      if (err) *err = "failed to read 8-byte safetensors header length: " + path;
      return false;
    }
    uint64_t header_len = 0;
    for (size_t i = 0; i < 8U; ++i) {
      header_len |= (static_cast<uint64_t>(len_buf[i]) << (8U * i));
    }

    if (header_len == 0ULL) {
      if (err) *err = "safetensors header length is 0: " + path;
      return false;
    }
    if (header_len > max_header_bytes) {
      if (err) *err = "safetensors header length exceeds safety cap: " + path;
      return false;
    }
    bool ovf = false;
    const uint64_t data_offset = checked_add_u64(8ULL, header_len, &ovf);
    if (ovf || data_offset > total_file_size) {
      if (err) *err = "safetensors header length exceeds file size: " + path;
      return false;
    }

    std::string header_json(static_cast<size_t>(header_len), '\0');
    if (!f.read_exact(header_json.data(), header_json.size())) {
      if (err) *err = "failed to read safetensors header JSON: " + path;
      return false;
    }

    detail::JsonValue root;
    detail::MiniJsonParser parser(header_json);
    if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
      if (err && err->empty()) *err = "safetensors header must be a JSON object: " + path;
      return false;
    }

    const uint64_t data_bytes = total_file_size - data_offset;
    std::unordered_map<std::string, std::string> parsed_metadata;
    std::unordered_map<std::string, SafetensorsTensorDescriptor> parsed_tensors;
    parsed_tensors.reserve(root.obj_val.size());

    for (const auto& [name, val] : root.obj_val) {
      if (name == "__metadata__") {
        if (val.kind != detail::JsonValue::Kind::Object) {
          if (err) *err = "safetensors __metadata__ must be a JSON object";
          return false;
        }
        for (const auto& [mk, mv] : val.obj_val) {
          if (mv.kind == detail::JsonValue::Kind::String) {
            parsed_metadata.emplace(mk, mv.str_val);
          }
        }
        continue;
      }

      if (name.empty()) {
        if (err) *err = "safetensors contains empty tensor name";
        return false;
      }
      if (val.kind != detail::JsonValue::Kind::Object) {
        if (err) *err = "safetensors tensor entry is not a JSON object: " + name;
        return false;
      }

      const auto* dt = val.find("dtype");
      if (!dt || dt->kind != detail::JsonValue::Kind::String || dt->str_val.empty()) {
        if (err) *err = "safetensors tensor missing valid dtype: " + name;
        return false;
      }

      const auto* sh = val.find("shape");
      if (!sh || sh->kind != detail::JsonValue::Kind::Array) {
        if (err) *err = "safetensors tensor missing shape array: " + name;
        return false;
      }

      SafetensorsTensorDescriptor desc{};
      desc.name = name;
      desc.dtype = dt->str_val;
      desc.shape.reserve(sh->arr_val.size());
      for (const auto& dim_v : sh->arr_val) {
        uint64_t d = 0;
        if (!dim_v.as_u64(d)) {
          if (err) *err = "invalid non-u64 dimension in shape for tensor: " + name;
          return false;
        }
        desc.shape.push_back(d);
      }

      const auto* offs = val.find("data_offsets");
      if (!offs || offs->kind != detail::JsonValue::Kind::Array || offs->arr_val.size() != 2U) {
        if (err) *err = "safetensors tensor missing [begin, end] data_offsets: " + name;
        return false;
      }
      uint64_t begin_off = 0;
      uint64_t end_off = 0;
      if (!offs->arr_val[0].as_u64(begin_off) || !offs->arr_val[1].as_u64(end_off)) {
        if (err) *err = "invalid non-u64 integer in data_offsets for tensor: " + name;
        return false;
      }
      if (begin_off > end_off) {
        if (err) *err = "safetensors data_offsets begin > end for tensor: " + name;
        return false;
      }
      if (end_off > data_bytes) {
        if (err) *err = "safetensors data_offsets end exceeds data section size for tensor: " + name;
        return false;
      }

      uint64_t expected_elems = 0;
      uint64_t expected_bytes = 0;
      std::string size_err;
      if (!compute_exact_safetensors_byte_length(
              desc.dtype, desc.shape, codec_reg, expected_elems, expected_bytes, &size_err)) {
        if (err) *err = size_err + " (tensor: " + name + ")";
        return false;
      }

      const uint64_t actual_bytes = end_off - begin_off;
      if (actual_bytes != expected_bytes) {
        if (err) {
          *err = "safetensors byte length mismatch for tensor '" + name + "': data_offsets span " +
                 std::to_string(actual_bytes) + " bytes, expected " +
                 std::to_string(expected_bytes) + " bytes";
        }
        return false;
      }

      bool off_ovf = false;
      const uint64_t abs_offset = checked_add_u64(data_offset, begin_off, &off_ovf);
      if (off_ovf || abs_offset > total_file_size) {
        if (err) *err = "safetensors absolute file offset overflow for tensor: " + name;
        return false;
      }

      desc.num_elements = expected_elems;
      desc.data_begin = begin_off;
      desc.data_end = end_off;
      desc.byte_length = actual_bytes;
      desc.file_offset = abs_offset;
      parsed_tensors.emplace(name, std::move(desc));
    }

    if (parsed_tensors.size() > 1U) {
      std::vector<std::pair<uint64_t, uint64_t>> spans;
      spans.reserve(parsed_tensors.size());
      for (const auto& [_, d] : parsed_tensors) {
        if (d.byte_length > 0ULL) {
          spans.emplace_back(d.data_begin, d.data_end);
        }
      }
      std::sort(spans.begin(), spans.end());
      for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
          if (err) *err = "safetensors tensor data_offsets overlap";
          return false;
        }
      }
    }

    file_ = std::move(f);
    path_ = path;
    file_size_ = total_file_size;
    header_length_ = header_len;
    data_section_offset_ = data_offset;
    data_section_size_ = data_bytes;
    metadata_ = std::move(parsed_metadata);
    tensors_ = std::move(parsed_tensors);
    return true;
  }

  void close() noexcept {
    file_.close();
    path_.clear();
    file_size_ = 0;
    header_length_ = 0;
    data_section_offset_ = 0;
    data_section_size_ = 0;
    metadata_.clear();
    tensors_.clear();
  }

  bool is_open() const noexcept { return file_.is_open(); }
  const std::string& path() const noexcept { return path_; }
  uint64_t file_size() const noexcept { return file_size_; }
  uint64_t header_length() const noexcept { return header_length_; }
  uint64_t data_section_offset() const noexcept { return data_section_offset_; }
  uint64_t data_section_size() const noexcept { return data_section_size_; }
  const std::unordered_map<std::string, std::string>& metadata() const noexcept {
    return metadata_;
  }
  size_t tensor_count() const noexcept { return tensors_.size(); }

  bool has_tensor(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
  }

  const SafetensorsTensorDescriptor* find_tensor(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    return (it == tensors_.end()) ? nullptr : &it->second;
  }

  std::vector<std::string> list_tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) names.push_back(k);
    std::sort(names.begin(), names.end());
    return names;
  }

  bool read_tensor_bytes(std::string_view name,
                         std::vector<uint8_t>& out_bytes,
                         std::string* err = nullptr,
                         uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL) const {
    out_bytes.clear();
    if (!file_.is_open()) {
      if (err) *err = "safetensors shard is not open";
      return false;
    }
    const auto* desc = find_tensor(name);
    if (!desc) {
      if (err) *err = "tensor not found in shard: " + std::string(name);
      return false;
    }
    if (desc->byte_length > max_bytes) {
      if (err) *err = "tensor byte length exceeds safety cap: " + std::string(name);
      return false;
    }
    if (desc->byte_length > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "tensor byte length exceeds host size_t: " + std::string(name);
      return false;
    }
    if (desc->file_offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) {
      if (err) *err = "tensor file offset exceeds off_t range: " + std::string(name);
      return false;
    }

    out_bytes.resize(static_cast<size_t>(desc->byte_length));
    if (desc->byte_length == 0ULL) return true;

#if !defined(_WIN32)
    const int fd = ::fileno(file_.get());
    if (fd < 0) {
      out_bytes.clear();
      if (err) *err = "invalid file descriptor for shard: " + std::string(name);
      return false;
    }
    size_t done = 0U;
    while (done < out_bytes.size()) {
      ssize_t got = -1;
      do {
        got = ::pread(fd, out_bytes.data() + done, out_bytes.size() - done,
                      static_cast<off_t>(desc->file_offset + static_cast<uint64_t>(done)));
      } while (got < 0 && errno == EINTR);
      if (got <= 0) {
        out_bytes.clear();
        if (err) *err = "short pread while reading tensor bytes: " + std::string(name);
        return false;
      }
      done += static_cast<size_t>(got);
    }
#else
    if (::fseeko(file_.get(), static_cast<off_t>(desc->file_offset), SEEK_SET) != 0 ||
        !file_.read_exact(out_bytes.data(), out_bytes.size())) {
      out_bytes.clear();
      if (err) *err = "short read while reading tensor bytes: " + std::string(name);
      return false;
    }
#endif
    return true;
  }

  bool read_scalar_f32(std::string_view name, float& out_val, std::string* err = nullptr) const {
    const auto* desc = find_tensor(name);
    if (!desc) {
      if (err) *err = "scalar tensor not found: " + std::string(name);
      return false;
    }
    if (desc->num_elements != 1ULL) {
      if (err) *err = "expected scalar tensor (1 element) for: " + std::string(name);
      return false;
    }
    std::vector<uint8_t> raw;
    if (!read_tensor_bytes(name, raw, err)) return false;

    if (desc->dtype == "F32" || desc->dtype == "FP32") {
      if (raw.size() != 4U) {
        if (err) *err = "unexpected F32 scalar byte size";
        return false;
      }
      uint32_t bits = static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 8U) |
                      (static_cast<uint32_t>(raw[2]) << 16U) |
                      (static_cast<uint32_t>(raw[3]) << 24U);
      std::memcpy(&out_val, &bits, sizeof(out_val));
      return true;
    }
    if (desc->dtype == "BF16") {
      if (raw.size() != 2U) {
        if (err) *err = "unexpected BF16 scalar byte size";
        return false;
      }
      const uint16_t bits =
          static_cast<uint16_t>(raw[0]) | static_cast<uint16_t>(static_cast<uint16_t>(raw[1]) << 8U);
      out_val = bf16_to_f32(bits);
      return true;
    }
    if (desc->dtype == "F16" || desc->dtype == "FP16") {
      if (raw.size() != 2U) {
        if (err) *err = "unexpected F16 scalar byte size";
        return false;
      }
      const uint16_t bits =
          static_cast<uint16_t>(raw[0]) | static_cast<uint16_t>(static_cast<uint16_t>(raw[1]) << 8U);
      out_val = f16_to_f32(bits);
      return true;
    }
    if (desc->dtype == "F64" || desc->dtype == "FP64") {
      if (raw.size() != 8U) {
        if (err) *err = "unexpected F64 scalar byte size";
        return false;
      }
      uint64_t bits = 0;
      for (size_t i = 0; i < 8U; ++i) {
        bits |= (static_cast<uint64_t>(raw[i]) << (8U * i));
      }
      double d = 0.0;
      std::memcpy(&d, &bits, sizeof(d));
      out_val = static_cast<float>(d);
      return true;
    }
    if (err) *err = "unsupported scalar dtype '" + desc->dtype + "' for: " + std::string(name);
    return false;
  }

  bool read_bf16_as_f32(std::string_view name,
                        std::vector<float>& out_f32,
                        std::string* err = nullptr) const {
    out_f32.clear();
    const auto* desc = find_tensor(name);
    if (!desc) {
      if (err) *err = "BF16 tensor not found: " + std::string(name);
      return false;
    }
    if (desc->dtype != "BF16") {
      if (err) *err = "expected BF16 dtype for tensor '" + std::string(name) + "', got " + desc->dtype;
      return false;
    }
    std::vector<uint8_t> raw;
    if (!read_tensor_bytes(name, raw, err)) return false;

    const size_t n = raw.size() / 2U;
    out_f32.resize(n);
    for (size_t i = 0; i < n; ++i) {
      const uint16_t bits = static_cast<uint16_t>(raw[2U * i]) |
                            static_cast<uint16_t>(static_cast<uint16_t>(raw[2U * i + 1U]) << 8U);
      out_f32[i] = bf16_to_f32(bits);
    }
    return true;
  }

 private:
  ScopedFile file_;
  std::string path_;
  uint64_t file_size_ = 0;
  uint64_t header_length_ = 0;
  uint64_t data_section_offset_ = 0;
  uint64_t data_section_size_ = 0;
  std::unordered_map<std::string, std::string> metadata_;
  std::unordered_map<std::string, SafetensorsTensorDescriptor> tensors_;
};

// ============================================================================
// Multi-Shard Consolidated Safetensors Index Reader + E4M3 Grid Guard
// ============================================================================

class ConsolidatedSafetensorsReader {
 public:
  ConsolidatedSafetensorsReader() = default;
  ~ConsolidatedSafetensorsReader() = default;

  ConsolidatedSafetensorsReader(const ConsolidatedSafetensorsReader&) = delete;
  ConsolidatedSafetensorsReader& operator=(const ConsolidatedSafetensorsReader&) = delete;

  ConsolidatedSafetensorsReader(ConsolidatedSafetensorsReader&&) noexcept = default;
  ConsolidatedSafetensorsReader& operator=(ConsolidatedSafetensorsReader&&) noexcept = default;

  // Opens a checkpoint directory containing `consolidated.safetensors.index.json`
  // (or a custom index filename) and validates every shard referenced in `weight_map`.
  bool open_directory(const std::string& checkpoint_dir,
                      std::string* err = nullptr,
                      const std::string& index_filename = "consolidated.safetensors.index.json",
                      uint64_t max_header_bytes = kMaxSafetensorsHeaderBytes,
                      const QuantCodecRegistry& codec_reg = QuantCodecRegistry{}) {
    close();
    if (checkpoint_dir.empty()) {
      if (err) *err = "checkpoint directory path is empty";
      return false;
    }
    if (!is_safe_shard_filename(index_filename)) {
      if (err) *err = "unsafe index filename: " + index_filename;
      return false;
    }

    const std::string base =
        (checkpoint_dir.back() == '/') ? checkpoint_dir : (checkpoint_dir + "/");
    const std::string index_path = base + index_filename;

    std::string index_json;
    {
      ScopedFile idx_file = ScopedFile::open_read(index_path, err);
      if (!idx_file.is_open()) return false;
      if (!idx_file.read_bounded_string(
              static_cast<size_t>(kMaxSafetensorsIndexBytes), index_json, err)) {
        return false;
      }
    }

    SafetensorsIndexMetadata parsed_index{};
    if (!parse_safetensors_index_json(index_json, parsed_index, err)) {
      return false;
    }
    if (parsed_index.weight_map.empty()) {
      if (err) *err = "safetensors index weight_map is empty";
      return false;
    }

    std::set<std::string> unique_shard_names;
    for (const auto& [tensor_name, shard_name] : parsed_index.weight_map) {
      if (tensor_name.empty()) {
        if (err) *err = "weight_map contains empty tensor name";
        return false;
      }
      if (!is_safe_shard_filename(shard_name)) {
        if (err) *err = "unsafe shard filename in weight_map: " + shard_name;
        return false;
      }
      unique_shard_names.insert(shard_name);
    }

    std::unordered_map<std::string, SafetensorsShardReader> opened_shards;
    opened_shards.reserve(unique_shard_names.size());
    for (const std::string& shard_name : unique_shard_names) {
      SafetensorsShardReader shard;
      if (!shard.open(base + shard_name, err, max_header_bytes, codec_reg)) {
        return false;
      }
      opened_shards.emplace(shard_name, std::move(shard));
    }

    // Verify that every tensor in weight_map exists in its designated shard.
    for (const auto& [tensor_name, shard_name] : parsed_index.weight_map) {
      const auto it = opened_shards.find(shard_name);
      if (it == opened_shards.end() || !it->second.has_tensor(tensor_name)) {
        if (err) {
          *err = "weight_map tensor '" + tensor_name + "' not found in shard '" + shard_name + "'";
        }
        return false;
      }
    }

    checkpoint_dir_ = base;
    index_ = std::move(parsed_index);
    shards_ = std::move(opened_shards);
    return true;
  }

  void close() noexcept {
    shards_.clear();
    index_ = SafetensorsIndexMetadata{};
    checkpoint_dir_.clear();
  }

  bool is_open() const noexcept { return !shards_.empty(); }
  uint64_t declared_total_size() const noexcept { return index_.declared_total_size; }
  size_t shard_count() const noexcept { return shards_.size(); }
  size_t tensor_count() const noexcept { return index_.weight_map.size(); }

  bool has_tensor(std::string_view tensor_name) const {
    return index_.weight_map.find(std::string(tensor_name)) != index_.weight_map.end();
  }

  std::optional<ResolvedTensorLocation> resolve(std::string_view tensor_name,
                                                std::string* err = nullptr) const {
    const auto wm_it = index_.weight_map.find(std::string(tensor_name));
    if (wm_it == index_.weight_map.end()) {
      if (err) *err = "tensor not found in weight_map: " + std::string(tensor_name);
      return std::nullopt;
    }
    const auto sh_it = shards_.find(wm_it->second);
    if (sh_it == shards_.end()) {
      if (err) *err = "shard not loaded for tensor: " + std::string(tensor_name);
      return std::nullopt;
    }
    const auto* desc = sh_it->second.find_tensor(tensor_name);
    if (!desc) {
      if (err) *err = "tensor missing in shard header: " + std::string(tensor_name);
      return std::nullopt;
    }
    ResolvedTensorLocation loc{};
    loc.shard_filename = wm_it->second;
    loc.shard_path = sh_it->second.path();
    loc.tensor = *desc;
    return loc;
  }

  bool read_tensor_bytes(std::string_view tensor_name,
                         std::vector<uint8_t>& out_bytes,
                         std::string* err = nullptr) const {
    const auto wm_it = index_.weight_map.find(std::string(tensor_name));
    if (wm_it == index_.weight_map.end()) {
      out_bytes.clear();
      if (err) *err = "tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    const auto sh_it = shards_.find(wm_it->second);
    if (sh_it == shards_.end()) {
      out_bytes.clear();
      if (err) *err = "shard not loaded for tensor: " + std::string(tensor_name);
      return false;
    }
    return sh_it->second.read_tensor_bytes(tensor_name, out_bytes, err);
  }

  bool read_scalar_f32(std::string_view tensor_name,
                       float& out_val,
                       std::string* err = nullptr) const {
    const auto wm_it = index_.weight_map.find(std::string(tensor_name));
    if (wm_it == index_.weight_map.end()) {
      if (err) *err = "scalar tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    const auto sh_it = shards_.find(wm_it->second);
    if (sh_it == shards_.end()) {
      if (err) *err = "shard not loaded for scalar tensor: " + std::string(tensor_name);
      return false;
    }
    return sh_it->second.read_scalar_f32(tensor_name, out_val, err);
  }

  // Reads a BF16 trunk tensor with mandatory qscale_weight E4M3 Grid Guard:
  // - Rejects TrunkScaleMode::InvalidMultiplyScale unconditionally.
  // - When paired with `*.qscale_weight`, enforces TrunkScaleMode::E4M3GridRoundOnly
  //   (rounding weights to the E4M3 grid via quantize_e4m3fn(W / qscale) * qscale,
  //   NEVER multiplying W * qscale_weight).
  // - Verifies max|W / qscale| ~= 448.0 when strict_ratio_check is true.
  bool read_bf16_trunk_tensor(std::string_view tensor_name,
                              std::vector<float>& out_f32,
                              TrunkScaleMode mode = TrunkScaleMode::E4M3GridRoundOnly,
                              TrunkLoadReport* report = nullptr,
                              std::string* err = nullptr,
                              bool strict_ratio_check = true,
                              float ratio_rel_tol = kDefaultQscaleRatioRelTol) const {
    out_f32.clear();
    if (report) {
      *report = TrunkLoadReport{};
      report->tensor_name = std::string(tensor_name);
    }

    // 1. Mandatory guard: immediately reject InvalidMultiplyScale.
    if (mode == TrunkScaleMode::InvalidMultiplyScale || !validate_trunk_scale_mode(mode, err)) {
      if (err && err->empty()) {
        *err = "Rejected InvalidMultiplyScale: multiplying BF16 trunk W * qscale_weight is forbidden.";
      }
      return false;
    }

    const auto wm_it = index_.weight_map.find(std::string(tensor_name));
    if (wm_it == index_.weight_map.end()) {
      if (err) *err = "BF16 trunk tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    const auto sh_it = shards_.find(wm_it->second);
    if (sh_it == shards_.end()) {
      if (err) *err = "shard not loaded for BF16 trunk tensor: " + std::string(tensor_name);
      return false;
    }

    std::vector<float> weights;
    if (!sh_it->second.read_bf16_as_f32(tensor_name, weights, err)) {
      return false;
    }

    float max_abs_before = 0.0f;
    for (float w : weights) {
      if (!std::isfinite(w)) {
        if (err) *err = "non-finite BF16 weight in tensor: " + std::string(tensor_name);
        return false;
      }
      const float aw = std::fabs(w);
      if (aw > max_abs_before) max_abs_before = aw;
    }

    const std::string qscale_name = paired_qscale_tensor_name(tensor_name);
    const bool has_qscale = has_tensor(qscale_name);

    if (has_qscale) {
      if (mode != TrunkScaleMode::E4M3GridRoundOnly) {
        if (err) {
          *err = "BF16 trunk tensor '" + std::string(tensor_name) + "' is paired with '" +
                 qscale_name + "'; TrunkScaleMode::E4M3GridRoundOnly is required.";
        }
        return false;
      }

      float qscale = 0.0f;
      if (!read_scalar_f32(qscale_name, qscale, err)) {
        return false;
      }
      if (!std::isfinite(qscale) || qscale <= 0.0f) {
        if (err) *err = "invalid non-positive or non-finite qscale_weight: " + qscale_name;
        return false;
      }

      TrunkQscaleInspection insp{};
      if (max_abs_before > 0.0f) {
        insp = inspect_trunk_qscale_weight(max_abs_before, qscale, ratio_rel_tol);
        if (strict_ratio_check && !insp.valid_e4m3_grid_marker) {
          if (err) *err = insp.diagnostic;
          return false;
        }
      } else {
        insp.valid_e4m3_grid_marker = true;
        insp.max_abs_w = 0.0f;
        insp.qscale = qscale;
        insp.expected_ratio = kFp8E4M3Max;
        insp.recommended_mode = TrunkScaleMode::E4M3GridRoundOnly;
        insp.diagnostic = "all-zero BF16 trunk tensor with positive qscale_weight";
      }

      float max_abs_after = 0.0f;
      for (float& w : weights) {
        float rounded = 0.0f;
        if (!round_trunk_bf16_to_e4m3_grid_checked(
                w, qscale, TrunkScaleMode::E4M3GridRoundOnly, rounded, err)) {
          return false;
        }
        w = rounded;
        const float aw = std::fabs(w);
        if (aw > max_abs_after) max_abs_after = aw;
      }

      if (report) {
        report->has_qscale_weight = true;
        report->qscale_tensor_name = qscale_name;
        report->qscale_value = qscale;
        report->applied_mode = TrunkScaleMode::E4M3GridRoundOnly;
        report->qscale_inspection = std::move(insp);
        report->max_abs_before = max_abs_before;
        report->max_abs_after = max_abs_after;
      }
      out_f32 = std::move(weights);
      return true;
    }

    // No paired qscale_weight: direct BF16 -> FP32 load.
    if (report) {
      report->has_qscale_weight = false;
      report->applied_mode = TrunkScaleMode::PreConvertedDirect;
      report->max_abs_before = max_abs_before;
      report->max_abs_after = max_abs_before;
    }
    out_f32 = std::move(weights);
    return true;
  }

  // Reads and decodes an MXFP4 expert tensor (dtype "MXFP4") into FP32 weights.
  bool read_mxfp4_expert_tensor(std::string_view tensor_name,
                                std::vector<float>& out_f32,
                                std::string* err = nullptr) const {
    out_f32.clear();
    const auto loc = resolve(tensor_name, err);
    if (!loc) return false;
    if (loc->tensor.dtype != "MXFP4") {
      if (err) {
        *err = "expected MXFP4 dtype for expert tensor '" + std::string(tensor_name) + "', got " +
               loc->tensor.dtype;
      }
      return false;
    }
    std::vector<uint8_t> raw;
    if (!read_tensor_bytes(tensor_name, raw, err)) return false;
    return decode_mxfp4_blocks(raw.data(), raw.size(), loc->tensor.num_elements, out_f32, err);
  }

 private:
  std::string checkpoint_dir_;
  SafetensorsIndexMetadata index_{};
  std::unordered_map<std::string, SafetensorsShardReader> shards_;
};

} // namespace strata::nemochonk
