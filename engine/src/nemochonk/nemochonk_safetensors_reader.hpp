#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_checkpoint_loader.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_quant_codec.hpp"

#if defined(__has_include)
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../include/strata/common/checked_io.hpp"
#endif
#else
#include "../../include/strata/common/checked_io.hpp"
#endif
#if defined(__has_include)
#if __has_include("strata/common/safetensors_core.hpp")
#include "strata/common/safetensors_core.hpp"
#else
#include "../../include/strata/common/safetensors_core.hpp"
#endif
#else
#include "../../include/strata/common/safetensors_core.hpp"
#endif
#if defined(__has_include)
#if __has_include("strata/kernels/f16_bits.hpp")
#include "strata/kernels/f16_bits.hpp"
#else
#include "../../include/strata/kernels/f16_bits.hpp"
#endif
#else
#include "../../include/strata/kernels/f16_bits.hpp"
#endif
#if defined(__has_include)
#if __has_include("strata/kernels/bf16_bits.hpp")
#include "strata/kernels/bf16_bits.hpp"
#else
#include "../../include/strata/kernels/bf16_bits.hpp"
#endif
#else
#include "../../include/strata/kernels/bf16_bits.hpp"
#endif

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
#include <span>
#include <new>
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
  return strata::kernels::f32_from_bf16(bits);
}

inline uint16_t f32_to_bf16_rne(float value) noexcept {
  return strata::kernels::bf16_from_f32(value);
}

inline float f16_to_f32(uint16_t bits) noexcept {
  return strata::kernels::f32_from_f16(bits);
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

using strata::common::is_safe_shard_filename;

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

  if (shape.size() > 128U) {
    if (err) *err = "tensor shape rank exceeds safety cap (128)";
    return false;
  }
  uint64_t elems = 1ULL;
  if (std::find(shape.begin(),shape.end(),uint64_t{0}) != shape.end()) elems = 0;
  for (uint64_t dim : shape) {
    if (!strata::common::checked_mul_u64(elems, dim, elems)) {
      if (err) *err = "tensor shape element product overflowed uint64_t";
      return false;
    }
  }
  out_num_elements = elems;

  if (auto elem_bytes = strata::common::safetensors_dtype_element_bytes(dtype)) {
    if (!strata::common::checked_mul_u64(elems, *elem_bytes, out_expected_bytes)) {
      if (err) *err = "tensor byte length (shape * dtype_size) overflowed uint64_t";
      return false;
    }
    return true;
  }

  // Packed Safetensors dtypes require complete fixed-block byte geometry.
  // Mixed file labels and nominal bpw alone cannot prove the payload length.
  if (const auto* spec = codec_reg.find_spec(dtype)) {
    const auto wire = fixed_block_wire_bytes(spec->block_size, spec->exact_block_bytes, elems);
    if (!wire) {
      if (err) *err = "packed codec requires exact fixed-block wire geometry: " + std::string(dtype);
      return false;
    }
    out_expected_bytes = *wire;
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
  // Preserve Safetensors' stricter NaN sentinel rejection while sharing the
  // exact finite OCP E8M0 power-of-two decoder with other quantized paths.
  return exponent_bits == 0xFFU ? std::numeric_limits<float>::quiet_NaN()
                                : decode_e8m0_scale_canonical(exponent_bits);
}

inline constexpr size_t kSafetensorsMxfp4Elements = 32;
inline constexpr size_t kSafetensorsMxfp4Bytes = 17;

inline bool validate_mxfp4_layout(uint64_t num_elements, uint64_t raw_size,
                                  size_t max_elements, uint64_t& num_blocks,
                                  std::string* err = nullptr) {
  num_blocks = ceil_div_u64_safe(num_elements, kSafetensorsMxfp4Elements);
  bool overflow = false;
  const uint64_t required_bytes = checked_mul_u64(num_blocks, kSafetensorsMxfp4Bytes, &overflow);
  if (overflow || required_bytes != raw_size) {
    if (err) *err = "MXFP4 raw byte size does not match expected block layout";
    return false;
  }
  if (num_elements > max_elements) {
    if (err) *err = "MXFP4 element count exceeds host vector capacity";
    return false;
  }
  return true;
}

// This Safetensors layout interleaves low/high nibbles and stores E8M0 LAST.
// Do not substitute the distinct GGUF MXFP4 wire layout.
inline bool expand_safetensors_mxfp4_block(const uint8_t* block, float* dst,
                                          size_t count, std::string* err) {
  const float scale = decode_e8m0_scale(block[16]);
  if (!std::isfinite(scale)) {
    if (err) *err = "non-finite E8M0 scale in MXFP4 block";
    return false;
  }
  // Complete pairs have no per-nibble output bounds branch.
  const size_t pairs = count / 2;
  for (size_t i = 0; i < pairs; ++i) {
    const uint8_t packed = block[i];
    dst[2*i] = decode_fp4_e2m1_nibble(packed) * scale;
    dst[2*i+1] = decode_fp4_e2m1_nibble(static_cast<uint8_t>(packed >> 4U)) * scale;
  }
  if (count % 2) dst[count-1] = decode_fp4_e2m1_nibble(block[pairs]) * scale;
  return true;
}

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
  uint64_t num_blocks = 0;
  if (!validate_mxfp4_layout(num_elements, raw_size, out_f32.max_size(), num_blocks, err)) return false;
  out_f32.resize(static_cast<size_t>(num_elements));
  for (uint64_t b = 0; b < num_blocks; ++b) {
    const size_t i = static_cast<size_t>(b * kSafetensorsMxfp4Elements);
    const size_t count = std::min(kSafetensorsMxfp4Elements, out_f32.size() - i);
    if (!expand_safetensors_mxfp4_block(raw_bytes + b*kSafetensorsMxfp4Bytes,
                                       out_f32.data() + i, count, err)) {
      out_f32.clear();
      return false;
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

    if (header_len > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "safetensors header length exceeds host size_t: " + path;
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
    strata::common::OwnedStringMap<SafetensorsTensorDescriptor> parsed_tensors;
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
    return strata::common::find_string(tensors_, name) != tensors_.end();
  }

  const SafetensorsTensorDescriptor* find_tensor(std::string_view name) const {
    auto it = strata::common::find_string(tensors_, name);
    return (it == tensors_.end()) ? nullptr : &it->second;
  }

  std::vector<std::string> list_tensor_names() const {
    std::vector<std::string> names;
    names.reserve(tensors_.size());
    for (const auto& [k, _] : tensors_) names.push_back(k);
    std::sort(names.begin(), names.end());
    return names;
  }

  bool read_tensor_bytes(std::string_view name, std::vector<uint8_t>& out_bytes,
                         std::string* err = nullptr,
                         uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL) const {
    return read_tensor_bytes_resolved(find_tensor(name), name, out_bytes, err, max_bytes);
  }

  // Caller-owned packed storage; reads only requested bytes, including
  // large expert tensors that need not fit a temporary vector.
  bool read_tensor_range(std::string_view name,uint64_t relative,std::span<uint8_t> out,
                         std::string* err=nullptr) const {
    return read_tensor_range_resolved(find_tensor(name),name,relative,out,err);
  }

  bool read_scalar_f32(std::string_view name, float& out_val, std::string* err = nullptr) const {
    return read_scalar_f32_resolved(find_tensor(name), name, out_val, err);
  }

  bool read_bf16_as_f32(std::string_view name, std::vector<float>& out_f32,
                        std::string* err = nullptr) const {
    return read_bf16_as_f32_resolved(find_tensor(name), name, out_f32, err);
  }

  bool read_mxfp4_as_f32(std::string_view name, std::vector<float>& out_f32,
                         std::string* err = nullptr) const {
    return read_mxfp4_as_f32_resolved(find_tensor(name), name, out_f32, err);
  }

 private:
  friend class ConsolidatedSafetensorsReader;

  bool read_tensor_range_resolved(const SafetensorsTensorDescriptor* desc,std::string_view name,
                                  uint64_t relative,std::span<uint8_t> out,std::string* err) const {
    if(!file_.is_open() || !desc) {
      if(err)*err="safetensors tensor not found or shard closed: "+std::string(name);
      return false;
    }
    if(relative>desc->byte_length || out.size()>desc->byte_length-relative ||
       desc->file_offset>file_size_ || relative>file_size_-desc->file_offset ||
       out.size()>file_size_-desc->file_offset-relative) {
      if(err)*err="safetensors tensor range exceeds payload: "+std::string(name);
      return false;
    }
    if(!file_.read_exact_at(out.data(),out.size(),desc->file_offset+relative)) {
      if(err)*err="short read while reading tensor range: "+std::string(name);
      return false;
    }
    return true;
  }

  bool read_tensor_bytes_resolved(const SafetensorsTensorDescriptor* desc,
                                 std::string_view name,
                         std::vector<uint8_t>& out_bytes,
                         std::string* err = nullptr,
                         uint64_t max_bytes = 256ULL * 1024ULL * 1024ULL) const {
    out_bytes.clear();
    if (!file_.is_open()) {
      if (err) *err = "safetensors shard is not open";
      return false;
    }
    if (!desc) {
      if (err) *err = "tensor not found in shard: " + std::string(name);
      return false;
    }
    if (!validate_payload_range(desc,name,max_bytes,err)) return false;
    if(desc->byte_length>out_bytes.max_size()) {
      if(err)*err="tensor exceeds output vector capacity";
      return false;
    }
    try { out_bytes.resize(static_cast<size_t>(desc->byte_length)); }
    catch(const std::bad_alloc&) { if(err)*err="tensor payload allocation failed";return false; }
    if (!read_payload(desc,name,out_bytes.data(),err)) {
      out_bytes.clear();
      return false;
    }
    return true;
  }

  bool read_scalar_f32_resolved(const SafetensorsTensorDescriptor* desc,
                                 std::string_view name, float& out_val, std::string* err = nullptr) const {
    if (!desc) {
      if (err) *err = "scalar tensor not found: " + std::string(name);
      return false;
    }
    if (desc->num_elements != 1ULL) {
      if (err) *err = "expected scalar tensor (1 element) for: " + std::string(name);
      return false;
    }
    // Known scalar formats have at most eight bytes. Read the validated
    // descriptor directly into stack scratch; no second tensor lookup or
    // heap allocation for a qscale.
    uint8_t raw[8]{};
    const bool supported=desc->dtype=="F32" || desc->dtype=="FP32" ||
        desc->dtype=="BF16" || desc->dtype=="F16" || desc->dtype=="FP16" ||
        desc->dtype=="F64" || desc->dtype=="FP64";
    if(!supported) {
      if(err) *err="unsupported scalar dtype '"+desc->dtype+"' for: "+std::string(name);
      return false;
    }
    const size_t n=(desc->dtype=="F32" || desc->dtype=="FP32")?4:
        (desc->dtype=="F64" || desc->dtype=="FP64")?8:2;
    if(desc->byte_length!=n) {
      if(err) *err="unexpected scalar byte size";
      return false;
    }
    if(!file_.is_open()) {if(err) *err="safetensors shard is not open";return false;}
    if(!validate_payload_range(desc,name,8,err) ||
       !read_payload(desc,name,raw,err)) return false;

    if (desc->dtype == "F32" || desc->dtype == "FP32") {
      uint32_t bits = static_cast<uint32_t>(raw[0]) | (static_cast<uint32_t>(raw[1]) << 8U) |
                      (static_cast<uint32_t>(raw[2]) << 16U) |
                      (static_cast<uint32_t>(raw[3]) << 24U);
      std::memcpy(&out_val, &bits, sizeof(out_val));
      return true;
    }
    if (desc->dtype == "BF16") {
      const uint16_t bits =
          static_cast<uint16_t>(raw[0]) | static_cast<uint16_t>(static_cast<uint16_t>(raw[1]) << 8U);
      out_val = bf16_to_f32(bits);
      return true;
    }
    if (desc->dtype == "F16" || desc->dtype == "FP16") {
      const uint16_t bits =
          static_cast<uint16_t>(raw[0]) | static_cast<uint16_t>(static_cast<uint16_t>(raw[1]) << 8U);
      out_val = f16_to_f32(bits);
      return true;
    }
    if (desc->dtype == "F64" || desc->dtype == "FP64") {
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

  bool read_bf16_as_f32_resolved(const SafetensorsTensorDescriptor* desc,
                                 std::string_view name,
                        std::vector<float>& out_f32,
                        std::string* err = nullptr) const {
    out_f32.clear();
    if (!desc) {
      if (err) *err = "BF16 tensor not found: " + std::string(name);
      return false;
    }
    if (desc->dtype != "BF16") {
      if (err) *err = "expected BF16 dtype for tensor '" + std::string(name) + "', got " + desc->dtype;
      return false;
    }
    constexpr uint64_t kLimit=256ULL*1024ULL*1024ULL;
    if(!file_.is_open()) {if(err) *err="safetensors shard is not open";return false;}
    if(!validate_payload_range(desc,name,kLimit,err)) return false;
    if(desc->byte_length%2 || desc->byte_length/2>out_f32.max_size()) {
      if(err) *err="invalid BF16 payload length";
      return false;
    }
    // The float output is the only large buffer. Read the halfwords into
    // its first half, then widen backwards. Unsigned-char aliases object
    // representations legally; backward order never overwrites an unread
    // halfword. Peak workspace drops from 6 to 4 bytes per element.
    const size_t n=static_cast<size_t>(desc->byte_length/2);
    out_f32.resize(n);
    auto* raw=reinterpret_cast<uint8_t*>(out_f32.data());
    if(!read_payload(desc,name,raw,err)) {out_f32.clear();return false;}
    size_t i=n;
    // Load a complete tile before expanding, so the compiler can vectorize
    // the independent inner loop despite source/destination aliasing.
    const uint16_t one=1;
    const bool little=*reinterpret_cast<const unsigned char*>(&one)==1;
    while(i>=16) {
      i-=16;
      uint16_t h[16];
      std::memcpy(h,raw+2*i,sizeof(h));
      for(size_t j=0;j<16;++j) {
        const uint16_t bits=little?h[j]:uint16_t((h[j]<<8)|(h[j]>>8));
        out_f32[i+j]=bf16_to_f32(bits);
      }
    }
    while(i>0) {
      --i;
      const uint16_t bits=uint16_t(raw[2*i]) | (uint16_t(raw[2*i+1])<<8);
      out_f32[i]=bf16_to_f32(bits);
    }
    return true;
  }

  bool read_mxfp4_as_f32_resolved(const SafetensorsTensorDescriptor* desc,
                                 std::string_view name, std::vector<float>& out_f32,
                         std::string* err = nullptr) const {
    out_f32.clear();
    if (!desc) {
      if (err) *err = "tensor not found in shard: " + std::string(name);
      return false;
    }
    if (desc->dtype != "MXFP4") {
      if (err) *err = "expected MXFP4 dtype for expert tensor '" + std::string(name) + "', got " + desc->dtype;
      return false;
    }
    if (!file_.is_open()) { if (err) *err = "safetensors shard is not open"; return false; }
    constexpr uint64_t kLimit = 256ULL*1024ULL*1024ULL;
    uint64_t blocks = 0;
    if (!validate_payload_range(desc, name, kLimit, err) ||
        !validate_mxfp4_layout(desc->num_elements, desc->byte_length, out_f32.max_size(), blocks, err)) return false;
    if (blocks == 0) return true;
    const size_t count = static_cast<size_t>(desc->num_elements);
    // The final FP32 allocation doubles as the packed staging area. Only
    // 1-4 weights need a 17-byte stack staging area instead.
    out_f32.resize(count);
    std::array<uint8_t, kSafetensorsMxfp4Bytes> tile{};
    if (desc->byte_length > count * sizeof(float)) {
      if (!read_payload(desc, name, tile.data(), err) ||
          !expand_safetensors_mxfp4_block(tile.data(), out_f32.data(), count, err)) {
        out_f32.clear();
        return false;
      }
      return true;
    }
    auto* raw = reinterpret_cast<uint8_t*>(out_f32.data());
    if (!read_payload(desc, name, raw, err)) {
      out_f32.clear();
      return false;
    }
    while (blocks > 0) {
      --blocks;
      const size_t pos = static_cast<size_t>(blocks * kSafetensorsMxfp4Elements);
      // Copy only this block before expanding backward. Earlier packed
      // blocks remain untouched by the much wider output rows.
      std::memcpy(tile.data(), raw + blocks*kSafetensorsMxfp4Bytes, tile.size());
      const size_t active = std::min(kSafetensorsMxfp4Elements, count-pos);
      if (!expand_safetensors_mxfp4_block(tile.data(), out_f32.data()+pos, active, err)) {
        out_f32.clear();
        return false;
      }
    }
    return true;
  }

  bool validate_payload_range(const SafetensorsTensorDescriptor* desc,std::string_view name,
                              uint64_t max_bytes,std::string* err) const {
    if(desc->file_offset>file_size_ || desc->byte_length>file_size_-desc->file_offset) {
      if(err)*err="tensor range exceeds shard size: "+std::string(name);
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
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (desc->file_offset > max_off || desc->byte_length > max_off - desc->file_offset) {
      if (err) *err = "tensor file range exceeds off_t range: " + std::string(name);
      return false;
    }

    return true;
  }

  bool read_payload(const SafetensorsTensorDescriptor* desc,std::string_view name,
                    uint8_t* dst,std::string* err) const {
    if (!file_.read_exact_at(dst, static_cast<size_t>(desc->byte_length), desc->file_offset)) {
      if (err) *err = "short read while reading tensor bytes: " + std::string(name);
      return false;
    }
    return true;
  }

  ScopedFile file_;
  std::string path_;
  uint64_t file_size_ = 0;
  uint64_t header_length_ = 0;
  uint64_t data_section_offset_ = 0;
  uint64_t data_section_size_ = 0;
  std::unordered_map<std::string, std::string> metadata_;
  strata::common::OwnedStringMap<SafetensorsTensorDescriptor> tensors_;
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

    std::set<std::string_view> unique_shard_names;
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
    for (std::string_view shard_name : unique_shard_names) {
      SafetensorsShardReader shard;
      if (!shard.open(base + std::string(shard_name), err, max_header_bytes, codec_reg)) {
        return false;
      }
      opened_shards.emplace(std::string(shard_name), std::move(shard));
    }

    // Resolve every indexed tensor once against the immutable open shard
    // headers. std::unordered_map node addresses survive move with these
    // standard allocators. No descriptor/path copies or repeated shard
    // and local tensor lookups on subsequent reads.
    strata::common::OwnedStringMap<BoundTensor> bound;
    bound.reserve(parsed_index.weight_map.size());
    for (auto it = parsed_index.weight_map.begin(); it != parsed_index.weight_map.end();) {
      auto node = parsed_index.weight_map.extract(it++);
      const auto& tensor_name = node.key();
      const auto& shard_name = node.mapped();
      const auto sh = opened_shards.find(shard_name);
      const auto* desc = sh == opened_shards.end() ? nullptr : sh->second.find_tensor(tensor_name);
      if (!desc) {
        if (err) *err = "weight_map tensor '" + tensor_name + "' not found in shard '" + shard_name + "'";
        return false;
      }
      bound.emplace(std::move(node.key()), BoundTensor{&sh->first, &sh->second, desc});
    }

    declared_total_size_ = parsed_index.declared_total_size;
    shards_ = std::move(opened_shards);
    bound_ = std::move(bound);
    return true;
  }

  void close() noexcept {
    bound_.clear();
    shards_.clear();
    declared_total_size_ = 0;
  }

  bool is_open() const noexcept { return !shards_.empty(); }
  uint64_t declared_total_size() const noexcept { return declared_total_size_; }
  size_t shard_count() const noexcept { return shards_.size(); }
  size_t tensor_count() const noexcept { return bound_.size(); }

  bool has_tensor(std::string_view tensor_name) const {
    return find_bound(tensor_name) != nullptr;
  }

  struct LocationView {std::string_view shard_filename;const SafetensorsTensorDescriptor& tensor;};
  // Valid until this reader closes, reloads or moves.
  std::optional<LocationView> locate(std::string_view name,std::string* err=nullptr) const {
    const auto* b=find_bound(name);
    if(!b) {if(err)*err="tensor not found in weight_map: "+std::string(name);return std::nullopt;}
    return LocationView{*b->shard_name,*b->desc};
  }

  std::optional<ResolvedTensorLocation> resolve(std::string_view tensor_name,
                                                std::string* err = nullptr) const {
    const auto* bound = find_bound(tensor_name);
    if (!bound) {
      if (err) *err = "tensor not found in weight_map: " + std::string(tensor_name);
      return std::nullopt;
    }
    ResolvedTensorLocation loc{};
    loc.shard_filename = *bound->shard_name;
    loc.shard_path = bound->shard->path();
    loc.tensor = *bound->desc;
    return loc;
  }

  bool read_tensor_bytes(std::string_view tensor_name,
                         std::vector<uint8_t>& out_bytes,
                         std::string* err = nullptr,
                         uint64_t max_bytes=256ULL*1024ULL*1024ULL) const {
    const auto* bound = find_bound(tensor_name);
    if (!bound) {
      out_bytes.clear();
      if (err) *err = "tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    return bound->shard->read_tensor_bytes_resolved(bound->desc, tensor_name, out_bytes, err,max_bytes);
  }

  bool read_tensor_range(std::string_view tensor_name,uint64_t relative,std::span<uint8_t> out,
                         std::string* err=nullptr) const {
    const auto* b=find_bound(tensor_name);
    if(!b) {
      if(err)*err="tensor not found in weight_map: "+std::string(tensor_name);
      return false;
    }
    return b->shard->read_tensor_range_resolved(b->desc,tensor_name,relative,out,err);
  }

  bool read_scalar_f32(std::string_view tensor_name,
                       float& out_val,
                       std::string* err = nullptr) const {
    const auto* bound = find_bound(tensor_name);
    if (!bound) {
      if (err) *err = "scalar tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    return bound->shard->read_scalar_f32_resolved(bound->desc, tensor_name, out_val, err);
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

    const auto* bound = find_bound(tensor_name);
    if (!bound) {
      if (err) *err = "BF16 trunk tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }

    // Reuse the caller's previous output allocation while keeping it empty
    // until all qscale validation and grid conversion succeeds.
    std::vector<float> weights;
    weights.swap(out_f32);
    if (!bound->shard->read_bf16_as_f32_resolved(bound->desc, tensor_name, weights, err)) {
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
    const auto* qscale_bound = find_bound(qscale_name);

    if (qscale_bound) {
      if (mode != TrunkScaleMode::E4M3GridRoundOnly) {
        if (err) {
          *err = "BF16 trunk tensor '" + std::string(tensor_name) + "' is paired with '" +
                 qscale_name + "'; TrunkScaleMode::E4M3GridRoundOnly is required.";
        }
        return false;
      }

      float qscale = 0.0f;
      if (!qscale_bound->shard->read_scalar_f32_resolved(qscale_bound->desc, qscale_name, qscale, err)) {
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
      if (!round_bf16_trunk_grid_bulk(weights, qscale, max_abs_after, err)) return false;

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
    const auto* bound = find_bound(tensor_name);
    if (!bound) {
      if (err) *err = "tensor not found in weight_map: " + std::string(tensor_name);
      return false;
    }
    return bound->shard->read_mxfp4_as_f32_resolved(bound->desc, tensor_name, out_f32, err);
  }

 private:
  struct BoundTensor {
    const std::string* shard_name;
    const SafetensorsShardReader* shard;
    const SafetensorsTensorDescriptor* desc;
  };
  const BoundTensor* find_bound(std::string_view name) const {
    const auto it = strata::common::find_string(bound_, name);
    return it == bound_.end() ? nullptr : &it->second;
  }

  uint64_t declared_total_size_ = 0;
  std::unordered_map<std::string, SafetensorsShardReader> shards_;
  strata::common::OwnedStringMap<BoundTensor> bound_;
};

} // namespace strata::nemochonk
