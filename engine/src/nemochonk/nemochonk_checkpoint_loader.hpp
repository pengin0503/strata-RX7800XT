#pragma once

#if __has_include("strata/common/owned_string_map.hpp")
#include "strata/common/owned_string_map.hpp"
#else
#include "../../include/strata/common/owned_string_map.hpp"
#endif
#include "nemochonk_config.hpp"

#include "nemochonk_quant_codec.hpp"
#if __has_include("strata/common/safetensors_core.hpp")
#include "strata/common/safetensors_core.hpp"
#else
#include "../../include/strata/common/safetensors_core.hpp"
#endif

#if defined(__has_include)
#if __has_include("strata/common/gguf_wire.hpp")
#include "strata/common/gguf_wire.hpp"
#else
#include "../../include/strata/common/gguf_wire.hpp"
#endif
#else
#include "../../include/strata/common/gguf_wire.hpp"
#endif


#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#if !defined(_WIN32)
#include <fcntl.h>
#endif
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// ============================================================================
// Overflow-checked integer arithmetic & strict string-to-number parsing
// (Zero raw atoi/atol/atoll, zero static getenv)
// ============================================================================

// checked_add_u64 provided by nemochonk_quant_codec.hpp

inline uint64_t checked_sub_u64(uint64_t a, uint64_t b, bool* underflow = nullptr) {
  if (a < b) {
    if (underflow) *underflow = true;
    return 0;
  }
  return a - b;
}

inline bool parse_u64_strict(std::string_view s, uint64_t& out) {
  if (s.empty()) return false;
  // Reject leading '+' or '-' or whitespace explicitly.
  if (s.front() < '0' || s.front() > '9') return false;
  uint64_t val = 0;
  const char* begin = s.data();
  const char* end = s.data() + s.size();
  auto [ptr, ec] = std::from_chars(begin, end, val, 10);
  if (ec != std::errc{} || ptr != end) return false;
  out = val;
  return true;
}

inline bool parse_u32_strict(std::string_view s, uint32_t& out) {
  uint64_t tmp = 0;
  if (!parse_u64_strict(s, tmp) || tmp > std::numeric_limits<uint32_t>::max()) {
    return false;
  }
  out = static_cast<uint32_t>(tmp);
  return true;
}

inline bool parse_f64_strict(std::string_view s, double& out) {
  if (s.empty()) return false;
  double val = 0.0;
  const char* begin = s.data();
  const char* end = s.data() + s.size();
  auto [ptr, ec] = std::from_chars(begin, end, val);
  if (ec != std::errc{} || ptr != end || !std::isfinite(val)) return false;
  out = val;
  return true;
}

// ============================================================================
// Safe File-Handle RAII
// ============================================================================

class ScopedFile {
 public:
  ScopedFile() = default;
  explicit ScopedFile(std::FILE* fp) noexcept : fp_(fp) {}

  ~ScopedFile() noexcept { close(); }

  ScopedFile(const ScopedFile&) = delete;
  ScopedFile& operator=(const ScopedFile&) = delete;

  ScopedFile(ScopedFile&& other) noexcept : fp_(std::exchange(other.fp_, nullptr)) {}
  ScopedFile& operator=(ScopedFile&& other) noexcept {
    if (this != &other) {
      close();
      fp_ = std::exchange(other.fp_, nullptr);
    }
    return *this;
  }

  static ScopedFile open_read(const std::string& path, std::string* err = nullptr) {
    if (path.empty() || path.find('\0') != std::string::npos) {
      if (err) *err = "empty or NUL-containing file path";
      return ScopedFile{};
    }
#if !defined(_WIN32)
    // Check the descriptor actually opened, not a separate path lookup.
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    std::FILE* fp = nullptr;
    if (fd >= 0) {
      struct stat st{};
      if (::fstat(fd,&st) == 0 && S_ISREG(st.st_mode)) fp = ::fdopen(fd,"rb");
      if (!fp) ::close(fd);
    }
#else
    std::FILE* fp = std::fopen(path.c_str(), "rb");
#endif
    if (!fp) {
      if (err) *err = "failed to open file for reading: " + path;
      return ScopedFile{};
    }
    return ScopedFile{fp};
  }

  bool is_open() const noexcept { return fp_ != nullptr; }
  std::FILE* get() const noexcept { return fp_; }

  void close() noexcept {
    if (fp_) {
      std::fclose(fp_);
      fp_ = nullptr;
    }
  }

  bool file_size(uint64_t& out_size) const {
    if (!fp_) return false;
#if !defined(_WIN32)
    // Weight/checkpoint files are regular files. Fetch size directly from
    // the same open inode without disturbing stdio's position or buffers.
    struct stat st{};
    if (::fstat(::fileno(fp_), &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0) {
      out_size = static_cast<uint64_t>(st.st_size);
      return true;
    }
#endif
    const auto saved = ::ftello(fp_);
    if (saved < 0) return false;
    if (::fseeko(fp_, 0, SEEK_END) != 0) return false;
    const auto end_pos = ::ftello(fp_);
    if (::fseeko(fp_, saved, SEEK_SET) != 0 || end_pos < 0) return false;
    out_size = static_cast<uint64_t>(end_pos);
    return true;
  }

  bool read_exact(void* dst, size_t n) const {
    if (!fp_) return false;
    if (n == 0) return true;
    if (!dst) return false;
    return std::fread(dst, 1, n, fp_) == n;
  }

  bool read_exact_at(void* dst, size_t n, uint64_t offset) const {
    if (!fp_) return false;
#if !defined(_WIN32)
    return strata::common::pread_exact_fd(::fileno(fp_), dst, n, offset);
#else
    const uint64_t max_off = static_cast<uint64_t>(std::numeric_limits<off_t>::max());
    if (offset > max_off || n > max_off - offset) return false;
    return ::fseeko(fp_, static_cast<off_t>(offset), SEEK_SET) == 0 && read_exact(dst,n);
#endif
  }

  bool read_bounded_string(size_t max_bytes, std::string& out, std::string* err = nullptr) const {
    out.clear();
    uint64_t sz = 0;
    if (!file_size(sz)) {
      if (err) *err = "failed to determine file size";
      return false;
    }
    if (sz > static_cast<uint64_t>(max_bytes)) {
      if (err) *err = "file size exceeds bounded safety limit";
      return false;
    }
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !read_exact_at(out.data(), static_cast<size_t>(sz), 0)) {
      out.clear();
      if (err) *err = "short read while reading file";
      return false;
    }
    return true;
  }

 private:
  std::FILE* fp_ = nullptr;
};

// ============================================================================
// Critical qscale_weight FP8 E4M3 Grid Guard
// ============================================================================
// Native Mistral NemoChonk BF16 trunk weights carry `qscale_weight` as an
// FP8 E4M3FN grid marker (max|W/scale| ~= 448.0), NOT a dequantization scale.
// Multiplying W * qscale_weight shrinks weights by ~4000x and collapses
// generation into repetitive `"O le le le..."` garbage.

inline constexpr float kFp8E4M3Max = 448.0f;
inline constexpr float kFp8E4M3MinSubnormal = 1.0f / 512.0f; // 2^-9
inline constexpr float kDefaultQscaleRatioRelTol = 0.05f;     // 5% tolerance around 448.0

struct TrunkQscaleInspection {
  bool valid_e4m3_grid_marker = false;
  float max_abs_w = 0.0f;
  float qscale = 0.0f;
  float observed_ratio = 0.0f;
  float expected_ratio = kFp8E4M3Max;
  TrunkScaleMode recommended_mode = TrunkScaleMode::E4M3GridRoundOnly;
  std::string diagnostic;
};

inline TrunkQscaleInspection inspect_trunk_qscale_weight(
    float max_abs_w, float qscale, float rel_tol = kDefaultQscaleRatioRelTol) {
  TrunkQscaleInspection res{};
  res.max_abs_w = max_abs_w;
  res.qscale = qscale;
  res.expected_ratio = kFp8E4M3Max;
  res.recommended_mode = TrunkScaleMode::E4M3GridRoundOnly;

  if (!std::isfinite(max_abs_w) || !std::isfinite(qscale) || !std::isfinite(rel_tol)) {
    res.diagnostic = "non-finite input to inspect_trunk_qscale_weight";
    return res;
  }
  if (max_abs_w <= 0.0f || qscale <= 0.0f || rel_tol < 0.0f) {
    res.diagnostic = "max_abs_w and qscale must be strictly positive (and rel_tol >= 0)";
    return res;
  }

  const double ratio_d = static_cast<double>(max_abs_w) / static_cast<double>(qscale);
  if (!std::isfinite(ratio_d)) {
    res.diagnostic = "max|W|/qscale overflowed finite range";
    return res;
  }
  res.observed_ratio = static_cast<float>(ratio_d);

  const double expected_d = static_cast<double>(kFp8E4M3Max);
  const double diff_d = std::fabs(ratio_d - expected_d);
  if (diff_d <= expected_d * static_cast<double>(rel_tol)) {
    res.valid_e4m3_grid_marker = true;
    res.recommended_mode = TrunkScaleMode::E4M3GridRoundOnly;
    res.diagnostic =
        "Verified FP8 E4M3 grid marker (max|W/scale| ~= 448): round to E4M3 grid only; "
        "do NOT multiply W * qscale.";
  } else {
    res.valid_e4m3_grid_marker = false;
    res.diagnostic =
        "qscale_weight ratio max|W/scale| deviates from FP8 E4M3 max (448.0); "
        "refusing unsafe rescaling.";
  }
  return res;
}

// Rounds a scalar in the FP8 E4M3FN value domain to the nearest representable
// FP8 E4M3FN value (round-to-nearest-even, saturating at +/-448.0).
inline float quantize_scalar_to_fp8_e4m3fn(float x) {
  if (std::isnan(x)) return x;
  const bool neg = std::signbit(x);
  const float ax = std::fabs(x);
  if (ax == 0.0f) return neg ? -0.0f : 0.0f;
  if (ax >= kFp8E4M3Max) return neg ? -kFp8E4M3Max : kFp8E4M3Max;

  // Subnormal region: |x| < 2^-6 = 1/64 = 0.015625; step = 2^-9 = 1/512.
  constexpr float kMinNormal = 1.0f / 64.0f;
  if (ax < kMinNormal) {
    const float scaled = ax * 512.0f; // in [0, 8)
    const float rounded = std::nearbyint(scaled); // round-to-nearest-even in default FE_TONEAREST
    const float val = rounded * kFp8E4M3MinSubnormal;
    return neg ? -val : val;
  }

  // Normal region: x = (1 + m/8) * 2^e, e in [-6, 8], m in [0, 7] (for e==8, m in [0, 6]).
  int exp_unbiased = 0;
  const float frac = std::frexp(ax, &exp_unbiased); // ax = frac * 2^exp_unbiased, frac in [0.5, 1.0)
  // Convert to [1.0, 2.0) * 2^(exp_unbiased - 1)
  const int e = exp_unbiased - 1;
  const float sig = frac * 2.0f; // in [1.0, 2.0)
  const float m_scaled = (sig - 1.0f) * 8.0f; // in [0.0, 8.0)
  float m_rounded = std::nearbyint(m_scaled);

  int final_e = e;
  if (m_rounded >= 8.0f) {
    m_rounded = 0.0f;
    ++final_e;
  }

  // Saturate at max E4M3FN normal: e = 8, m = 6 -> 1.75 * 256 = 448.0
  if (final_e > 8 || (final_e == 8 && m_rounded > 6.0f)) {
    return neg ? -kFp8E4M3Max : kFp8E4M3Max;
  }

  const float val = std::ldexp(1.0f + m_rounded * 0.125f, final_e);
  return neg ? -val : val;
}

// Strictly rounds a BF16 trunk weight `w` onto the FP8 E4M3 grid defined by `qscale`:
//   w_grid = quantize_e4m3fn(w / qscale) * qscale
// Preserves the weight's original magnitude and NEVER multiplies `w * qscale` as a
// raw dequantization factor.
inline float round_trunk_bf16_to_e4m3_grid(float w, float qscale) {
  if (!std::isfinite(w) || !std::isfinite(qscale) || qscale <= 0.0f) {
    return std::numeric_limits<float>::quiet_NaN();
  }
  const double norm_d = static_cast<double>(w) / static_cast<double>(qscale);
  if (!std::isfinite(norm_d)) {
    const float clamped = (norm_d < 0.0) ? -kFp8E4M3Max : kFp8E4M3Max;
    return static_cast<float>(static_cast<double>(clamped) * static_cast<double>(qscale));
  }
  const float q_e4m3 = quantize_scalar_to_fp8_e4m3fn(static_cast<float>(norm_d));
  return static_cast<float>(static_cast<double>(q_e4m3) * static_cast<double>(qscale));
}

inline bool round_trunk_bf16_to_e4m3_grid_checked(float w,
                                                  float qscale,
                                                  TrunkScaleMode mode,
                                                  float& out_w,
                                                  std::string* err = nullptr) {
  if (mode == TrunkScaleMode::InvalidMultiplyScale) {
    if (err) {
      *err = "Rejected InvalidMultiplyScale: multiplying BF16 trunk W * qscale divides weights "
             "by ~4000 and produces \"O le le le...\" repetitive garbage.";
    }
    return false;
  }
  if (!validate_trunk_scale_mode(mode, err)) {
    return false;
  }
  if (!std::isfinite(w)) {
    if (err) *err = "non-finite trunk weight";
    return false;
  }
  if (mode == TrunkScaleMode::PreConvertedDirect) {
    out_w = w;
    return true;
  }
  const float rounded = round_trunk_bf16_to_e4m3_grid(w, qscale);
  if (!std::isfinite(rounded)) {
    if (err) *err = "invalid qscale or non-finite E4M3 grid result";
    return false;
  }
  out_w = rounded;
  return true;
}

// Bulk BF16 trunk conversion. The existing scalar routine is the oracle,
// including signed zero, saturation, rounding mode and error semantics.
// A tensor has one qscale, and BF16 has only 2^16 bit patterns. Memoize
// encountered patterns rather than repeating expensive div/frexp/ldexp
// for every weight. The tiny-tensor path avoids cache allocation.
inline bool round_bf16_trunk_grid_bulk(std::vector<float>& weights, float qscale,
                                      float& max_abs_after, std::string* err = nullptr) {
  constexpr size_t kCacheThreshold = 1U << 16U;
  constexpr size_t kPatterns = 1U << 16U;
  std::vector<float> values;
  // Each page of entries carries a validity bit. Zero initialization avoids
  // touching the 256 KiB value table on a small tensor.
  std::vector<uint64_t> valid;
  if (weights.size() >= kCacheThreshold) {
    values.resize(kPatterns);
    valid.resize(kPatterns / 64U);
  }
  max_abs_after = 0.0f;
  for (float& w : weights) {
    float rounded = 0.0f;
    const uint32_t bits = std::bit_cast<uint32_t>(w);
    if (!valid.empty() && (bits & 0xFFFFU) == 0U) {
      const uint32_t key = bits >> 16U;
      const uint64_t mask = uint64_t{1} << (key % 64U);
      auto& word = valid[key / 64U];
      if (word & mask) {
        rounded = values[key];
      } else {
        if (!round_trunk_bf16_to_e4m3_grid_checked(
                w, qscale, TrunkScaleMode::E4M3GridRoundOnly, rounded, err)) return false;
        values[key] = rounded;
        word |= mask;
      }
    } else {
      // This path deliberately preserves exact scalar behavior for non-BF16
      // float input too, even though the loader only supplies widened BF16.
      if (!round_trunk_bf16_to_e4m3_grid_checked(
              w, qscale, TrunkScaleMode::E4M3GridRoundOnly, rounded, err)) return false;
    }
    w = rounded;
    max_abs_after = std::max(max_abs_after, std::fabs(w));
  }
  return true;
}

// ============================================================================
// Overflow-Checked Tensor Offset & Size Validation
// ============================================================================

struct TensorExtent {
  std::string name;
  std::string dtype_or_codec;
  std::vector<uint64_t> shape;
  uint64_t data_offset = 0;
  uint64_t data_size = 0;
  bool has_data_size = false;
};

struct TensorValidationResult {
  bool valid = false;
  uint64_t num_elements = 0;
  uint64_t expected_min_bytes = 0;
  uint64_t expected_aligned_bytes = 0;
  uint64_t end_offset = 0;
  bool overflow_detected = false;
  bool reasoning_quality_warning = false;
  std::string resolved_codec;
  std::string error;
};

inline bool checked_tensor_num_elements(const std::vector<uint64_t>& shape, uint64_t& out_elems) {
  uint64_t acc = 1;
  bool ovf = false;
  if (std::find(shape.begin(),shape.end(),uint64_t{0})!=shape.end()) {
    out_elems=0; return true;
  }
  for (uint64_t d : shape) {
    acc = checked_mul_u64(acc, d, &ovf);
    if (ovf) return false;
  }
  out_elems = acc;
  return true;
}

inline std::optional<uint64_t> primitive_dtype_bytes(std::string_view dtype) {
  // Retain legacy aliases while sharing the actual Safetensors primitive
  // layout, including newer F8_E8M0 and C64 wire types.
  if (dtype=="FP8_E4M3") dtype="F8_E4M3";
  else if (dtype=="FP16") dtype="F16";
  else if (dtype=="FP32") dtype="F32";
  else if (dtype=="FP64") dtype="F64";
  return strata::common::safetensors_dtype_element_bytes(dtype);
}

namespace detail {

inline TensorValidationResult validate_tensor_extent_impl(const TensorExtent& t,
                                                         const QuantCodecRegistry& reg,
                                                         uint64_t payload_size_bytes,
                                                         bool check_payload_bounds,
                                                         bool gguf) {
  TensorValidationResult res{};
  if (t.name.empty()) {
    res.error = "tensor has empty name";
    return res;
  }
  if (!checked_tensor_num_elements(t.shape, res.num_elements)) {
    res.overflow_detected = true;
    res.error = "tensor shape element product overflow for " + t.name;
    return res;
  }

  if (gguf && (t.shape.empty() || res.num_elements == 0)) {
    res.error = "empty GGUF tensor shape for " + t.name;
    return res;
  }

  bool ovf = false;
  if (auto elem_bytes = primitive_dtype_bytes(t.dtype_or_codec)) {
    res.resolved_codec = t.dtype_or_codec;
    const uint64_t exact = checked_mul_u64(res.num_elements, *elem_bytes, &ovf);
    if (ovf) {
      res.overflow_detected = true;
      res.error = "tensor byte size overflow for " + t.name;
      return res;
    }
    res.expected_min_bytes = exact;
    res.expected_aligned_bytes = exact;
  } else {
    const auto* spec = reg.find_spec(t.dtype_or_codec);
    if (!spec) {
      res.error = "unknown quantization codec/dtype '" + t.dtype_or_codec + "' for " + t.name;
      return res;
    }
    res.resolved_codec = spec->name;
    res.reasoning_quality_warning = !spec->reasoning_quality_safe;

    // Look up by resolved name so custom IDs aliased to a standard type
    // also validate with the exact physical layout.
    if (gguf && spec->exact_block_bytes) {
      const auto bytes = fixed_block_wire_bytes(spec->block_size, spec->exact_block_bytes,
                                                res.num_elements, t.shape.front());
      if (!bytes) {
        res.error = "invalid GGML row width or byte count for " + t.name;
        return res;
      }
      res.expected_min_bytes = *bytes;
      res.expected_aligned_bytes = *bytes;
    } else {
      res.expected_min_bytes=packed_weight_payload_bytes(res.num_elements,*spec,&ovf);
      res.expected_aligned_bytes=ovf ? res.expected_min_bytes
          : align_packed_weight_bytes(res.expected_min_bytes,spec->alignment_bytes,&ovf);
    }
    if (ovf) {
      res.overflow_detected = true;
      res.error = "packed tensor byte size overflow for " + t.name;
      return res;
    }
  }

  const uint64_t effective_size =
      (t.has_data_size || t.data_size > 0) ? t.data_size : res.expected_min_bytes;
  if (effective_size < res.expected_min_bytes) {
    res.error = "tensor byte size smaller than expected minimum for " + t.name;
    return res;
  }

  res.end_offset = checked_add_u64(t.data_offset, effective_size, &ovf);
  if (ovf) {
    res.overflow_detected = true;
    res.error = "tensor end offset overflow for " + t.name;
    return res;
  }

  if ((check_payload_bounds || payload_size_bytes > 0) && res.end_offset > payload_size_bytes) {
    res.error = "tensor end offset exceeds payload size for " + t.name;
    return res;
  }

  res.valid = true;
  return res;
}

} // namespace detail

inline TensorValidationResult validate_tensor_extent(const TensorExtent& t,
                                                     const QuantCodecRegistry& reg,
                                                     uint64_t payload_size_bytes,
                                                     bool check_payload_bounds = false) {
  return detail::validate_tensor_extent_impl(t, reg, payload_size_bytes, check_payload_bounds, false);
}

// ============================================================================
// Lightweight Self-Contained JSON Parser (Bounded Depth, Zero atoi)
// ============================================================================

namespace detail {

struct JsonValue {
  enum class Kind : uint8_t { Null, Bool, Number, String, Array, Object };
  Kind kind = Kind::Null;
  bool bool_val = false;
  std::string raw_number;
  std::string str_val;
  std::vector<JsonValue> arr_val;
  strata::common::OwnedStringMap<JsonValue> obj_val;

  const JsonValue* find(std::string_view key) const {
    if (kind != Kind::Object) return nullptr;
    auto it = strata::common::find_string(obj_val, key);
    return (it == obj_val.end()) ? nullptr : &it->second;
  }

  bool as_u64(uint64_t& out) const {
    if (kind != Kind::Number) return false;
    return parse_u64_strict(raw_number, out);
  }

  bool as_u32(uint32_t& out) const {
    if (kind != Kind::Number) return false;
    return parse_u32_strict(raw_number, out);
  }

  bool as_f64(double& out) const {
    if (kind != Kind::Number) return false;
    return parse_f64_strict(raw_number, out);
  }
};

class MiniJsonParser {
 public:
  explicit MiniJsonParser(std::string_view src) : src_(src) {}

  bool parse(JsonValue& out, std::string* err = nullptr) {
    skip_ws();
    if (!parse_value(out, 0, err)) return false;
    skip_ws();
    if (pos_ != src_.size()) {
      if (err) *err = "trailing characters after JSON document";
      return false;
    }
    return true;
  }

 private:
  static constexpr uint32_t kMaxDepth = 32;

  void skip_ws() {
    while (pos_ < src_.size()) {
      const char c = src_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        ++pos_;
      } else {
        break;
      }
    }
  }

  bool parse_value(JsonValue& out, uint32_t depth, std::string* err) {
    if (depth > kMaxDepth) {
      if (err) *err = "JSON nesting depth exceeds safety limit";
      return false;
    }
    skip_ws();
    if (pos_ >= src_.size()) {
      if (err) *err = "unexpected end of JSON";
      return false;
    }
    const char c = src_[pos_];
    if (c == '{') return parse_object(out, depth + 1, err);
    if (c == '[') return parse_array(out, depth + 1, err);
    if (c == '"') {
      out.kind = JsonValue::Kind::String;
      return parse_string(out.str_val, err);
    }
    if (c == 't' && src_.substr(pos_, 4) == "true") {
      pos_ += 4;
      out.kind = JsonValue::Kind::Bool;
      out.bool_val = true;
      return true;
    }
    if (c == 'f' && src_.substr(pos_, 5) == "false") {
      pos_ += 5;
      out.kind = JsonValue::Kind::Bool;
      out.bool_val = false;
      return true;
    }
    if (c == 'n' && src_.substr(pos_, 4) == "null") {
      pos_ += 4;
      out.kind = JsonValue::Kind::Null;
      return true;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
      return parse_number(out, err);
    }
    if (err) *err = "unexpected token in JSON";
    return false;
  }

  // Scan complete ordinary byte spans a machine word at a time. Quote,
  // backslash and controls are the only events requiring the existing
  // scalar JSON string state machine. Bytewise arithmetic can yield an
  // extra hit adjacent to an event (borrow), never a missed event.
  void scan_plain_string(std::string& out) {
    constexpr uint64_t ones=0x0101010101010101ULL;
    constexpr uint64_t high=0x8080808080808080ULL;
    const auto has_zero=[&](uint64_t word) {
      return ((word-ones)&~word&high)!=0;
    };
    const size_t begin=pos_;
    while(src_.size()-pos_>=sizeof(uint64_t)) {
      uint64_t word;
      std::memcpy(&word,src_.data()+pos_,sizeof(word));
      if(has_zero(word^ones*uint64_t('"')) || has_zero(word^ones*uint64_t('\\')) ||
         (((word-ones*0x20U)&~word&high)!=0)) break;
      pos_+=sizeof(word);
    }
    while(pos_<src_.size()) {
      const auto c=static_cast<unsigned char>(src_[pos_]);
      if(c=='"'||c=='\\'||c<0x20U) break;
      ++pos_;
    }
    out.append(src_.substr(begin,pos_-begin));
  }

  bool parse_string(std::string& out, std::string* err) {
    out.clear();
    if (pos_ >= src_.size() || src_[pos_] != '"') {
      if (err) *err = "expected '\"'";
      return false;
    }
    ++pos_;
    while (pos_ < src_.size()) {
      scan_plain_string(out);
      if (pos_==src_.size()) break;
      const char c = src_[pos_++];
      if (c == '"') return true;
      if (c == '\\') {
        if (pos_ >= src_.size()) {
          if (err) *err = "unterminated escape in JSON string";
          return false;
        }
        const char esc = src_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            auto parse_u16 = [&](uint32_t& u) -> bool {
              if (pos_ + 4 > src_.size()) {
                if (err) *err = "truncated unicode escape in JSON string";
                return false;
              }
              u = 0U;
              for (size_t i = 0; i < 4; ++i) {
                const char h = src_[pos_++];
                u <<= 4;
                if (h >= '0' && h <= '9') u |= static_cast<uint32_t>(h - '0');
                else if (h >= 'a' && h <= 'f') u |= static_cast<uint32_t>(10 + (h - 'a'));
                else if (h >= 'A' && h <= 'F') u |= static_cast<uint32_t>(10 + (h - 'A'));
                else {
                  if (err) *err = "invalid hex digit in JSON unicode escape";
                  return false;
                }
              }
              return true;
            };
            uint32_t cp = 0U;
            if (!parse_u16(cp)) return false;
            if (cp >= 0xDC00U && cp <= 0xDFFFU) {
              if (err) *err = "unpaired low surrogate in JSON string";
              return false;
            }
            if (cp >= 0xD800U && cp <= 0xDBFFU) {
              if (pos_ + 2 > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1] != 'u') {
                if (err) *err = "unpaired high surrogate in JSON string";
                return false;
              }
              pos_ += 2;
              uint32_t low = 0U;
              if (!parse_u16(low)) return false;
              if (low < 0xDC00U || low > 0xDFFFU) {
                if (err) *err = "invalid low surrogate in JSON string";
                return false;
              }
              cp = 0x10000U + (((cp - 0xD800U) << 10) | (low - 0xDC00U));
            }
            if (cp == 0U) {
              if (err) *err = "NUL escape not allowed in JSON string";
              return false;
            }
            if (cp < 0x80U) {
              out.push_back(static_cast<char>(cp));
            } else if (cp < 0x800U) {
              out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
              out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
            } else if (cp < 0x10000U) {
              out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
              out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
              out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
            } else {
              out.push_back(static_cast<char>(0xF0U | (cp >> 18)));
              out.push_back(static_cast<char>(0x80U | ((cp >> 12) & 0x3FU)));
              out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
              out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
            }
            break;
          }
          default:
            if (err) *err = "invalid escape in JSON string";
            return false;
        }
      } else {
        // Plain scan stops only at a quote, escape or raw control.
        if (err) *err = "unescaped control character in JSON string";
        return false;
      }
    }
    if (err) *err = "unterminated JSON string";
    return false;
  }

  bool parse_number(JsonValue& out, std::string* err) {
    const size_t start = pos_;
    if (src_[pos_] == '-') ++pos_;
    if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
      if (err) *err = "invalid JSON number";
      return false;
    }
    if (src_[pos_] == '0') {
      ++pos_;
      if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
        if (err) *err = "leading zero not allowed in JSON number";
        return false;
      }
    } else {
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && src_[pos_] == '.') {
      ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        if (err) *err = "invalid JSON fractional number";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
      ++pos_;
      if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
      if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
        if (err) *err = "invalid JSON exponent";
        return false;
      }
      while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
    }
    out.kind = JsonValue::Kind::Number;
    out.raw_number.assign(src_.substr(start, pos_ - start));
    return true;
  }

  bool parse_array(JsonValue& out, uint32_t depth, std::string* err) {
    out.kind = JsonValue::Kind::Array;
    ++pos_; // skip '['
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == ']') {
      ++pos_;
      return true;
    }
    while (pos_ < src_.size()) {
      JsonValue elem;
      if (!parse_value(elem, depth, err)) return false;
      out.arr_val.push_back(std::move(elem));
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < src_.size() && src_[pos_] == ']') {
        ++pos_;
        return true;
      }
      if (err) *err = "expected ',' or ']' in JSON array";
      return false;
    }
    if (err) *err = "unterminated JSON array";
    return false;
  }

  bool parse_object(JsonValue& out, uint32_t depth, std::string* err) {
    out.kind = JsonValue::Kind::Object;
    ++pos_; // skip '{'
    skip_ws();
    if (pos_ < src_.size() && src_[pos_] == '}') {
      ++pos_;
      return true;
    }
    while (pos_ < src_.size()) {
      skip_ws();
      std::string key;
      if (!parse_string(key, err)) return false;
      skip_ws();
      if (pos_ >= src_.size() || src_[pos_] != ':') {
        if (err) *err = "expected ':' in JSON object";
        return false;
      }
      ++pos_;
      JsonValue val;
      if (!parse_value(val, depth, err)) return false;
      if (!out.obj_val.emplace(std::move(key), std::move(val)).second) {
        if (err) *err = "duplicate key in JSON object";
        return false;
      }
      skip_ws();
      if (pos_ < src_.size() && src_[pos_] == ',') {
        ++pos_;
        continue;
      }
      if (pos_ < src_.size() && src_[pos_] == '}') {
        ++pos_;
        return true;
      }
      if (err) *err = "expected ',' or '}' in JSON object";
      return false;
    }
    if (err) *err = "unterminated JSON object";
    return false;
  }

  std::string_view src_;
  size_t pos_ = 0;
};

} // namespace detail

// ============================================================================
// Format 1: Official Mistral Consolidated Safetensors Metadata & Validator
// ============================================================================

struct MistralParamsMetadata {
  std::string hybrid_pattern;
  uint32_t dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t vocab_size = 0;
  uint32_t n_layers = 0;
  bool tied_embeddings = false;
  float rope_theta = 0.0f;
  uint32_t moe_num_experts = 0;
  uint32_t moe_top_k = 0;
  uint32_t moe_num_shared_experts = 0;
  uint32_t mtp_layers = 0;
};

struct TekkenMetadata {
  std::string version;
  uint32_t vocab_size = 0;
  uint32_t num_special_tokens = 0;
  bool has_think_tokens = false;
};

struct SafetensorsIndexMetadata {
  uint64_t declared_total_size = 0;
  strata::common::OwnedStringMap<std::string> weight_map;
};

struct MistralCheckpointValidationResult {
  bool valid = false;
  PatternSummary pattern_summary{};
  uint32_t total_tensors = 0;
  uint32_t qscale_weight_tensors = 0;
  uint32_t unique_shards = 0;
  bool has_embeddings = false;
  bool has_lm_head = false;
  bool has_mtp = false;
  TrunkScaleMode required_trunk_scale_mode = TrunkScaleMode::E4M3GridRoundOnly;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

inline bool parse_mistral_params_json(std::string_view json_text,
                                      MistralParamsMetadata& out,
                                      std::string* err = nullptr) {
  detail::JsonValue root;
  detail::MiniJsonParser parser(json_text);
  if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
    if (err && err->empty()) *err = "params.json root must be a JSON object";
    return false;
  }

  out = MistralParamsMetadata{};
  if (const auto* p = root.find("hybrid_pattern")) {
    if (p->kind == detail::JsonValue::Kind::String) out.hybrid_pattern = p->str_val;
  } else if (const auto* p2 = root.find("pattern")) {
    if (p2->kind == detail::JsonValue::Kind::String) out.hybrid_pattern = p2->str_val;
  }

  if (const auto* v = root.find("dim")) v->as_u32(out.dim);
  if (const auto* v = root.find("hidden_dim")) v->as_u32(out.hidden_dim);
  if (const auto* v = root.find("vocab_size")) v->as_u32(out.vocab_size);
  if (const auto* v = root.find("n_layers")) {
    v->as_u32(out.n_layers);
  } else if (const auto* v2 = root.find("num_sublayers")) {
    v2->as_u32(out.n_layers);
  }
  if (const auto* v = root.find("tied_embeddings")) {
    if (v->kind == detail::JsonValue::Kind::Bool) out.tied_embeddings = v->bool_val;
  }
  if (const auto* v = root.find("rope_theta")) {
    double d = 0.0;
    if (v->as_f64(d)) out.rope_theta = static_cast<float>(d);
  }
  if (const auto* v = root.find("mtp_layers")) v->as_u32(out.mtp_layers);

  if (const auto* moe = root.find("moe")) {
    if (moe->kind == detail::JsonValue::Kind::Object) {
      if (const auto* v = moe->find("num_experts")) v->as_u32(out.moe_num_experts);
      if (const auto* v = moe->find("num_experts_per_tok")) v->as_u32(out.moe_top_k);
      else if (const auto* v2 = moe->find("top_k")) v2->as_u32(out.moe_top_k);
      if (const auto* v = moe->find("num_shared_experts")) v->as_u32(out.moe_num_shared_experts);
    }
  }
  return true;
}

inline bool parse_tekken_json(std::string_view json_text,
                              TekkenMetadata& out,
                              std::string* err = nullptr) {
  detail::JsonValue root;
  detail::MiniJsonParser parser(json_text);
  if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
    if (err && err->empty()) *err = "tekken.json root must be a JSON object";
    return false;
  }

  out = TekkenMetadata{};
  const detail::JsonValue* cfg = root.find("config");
  const detail::JsonValue* src = (cfg && cfg->kind == detail::JsonValue::Kind::Object) ? cfg : &root;

  if (const auto* v = src->find("version")) {
    if (v->kind == detail::JsonValue::Kind::String) out.version = v->str_val;
    else if (v->kind == detail::JsonValue::Kind::Number) out.version = "v" + v->raw_number;
  } else if (const auto* v2 = src->find("tekken_version")) {
    if (v2->kind == detail::JsonValue::Kind::String) out.version = v2->str_val;
    else if (v2->kind == detail::JsonValue::Kind::Number) out.version = "v" + v2->raw_number;
  }

  if (const auto* v = src->find("default_vocab_size")) {
    v->as_u32(out.vocab_size);
  } else if (const auto* v2 = src->find("vocab_size")) {
    v2->as_u32(out.vocab_size);
  }
  if (const auto* v = src->find("default_num_special_tokens")) {
    v->as_u32(out.num_special_tokens);
  }

  if (const auto* st = root.find("special_tokens")) {
    if (st->kind == detail::JsonValue::Kind::Array) {
      bool found_open = false;
      bool found_close = false;
      for (const auto& item : st->arr_val) {
        if (item.kind == detail::JsonValue::Kind::Object) {
          if (const auto* tok = item.find("token_str")) {
            if (tok->kind == detail::JsonValue::Kind::String) {
              if (tok->str_val == "[THINK]") found_open = true;
              if (tok->str_val == "[/THINK]") found_close = true;
            }
          }
        }
      }
      out.has_think_tokens = found_open && found_close;
    }
  }
  return true;
}

inline bool parse_safetensors_index_json(std::string_view json_text,
                                         SafetensorsIndexMetadata& out,
                                         std::string* err = nullptr) {
  detail::JsonValue root;
  detail::MiniJsonParser parser(json_text);
  if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
    if (err && err->empty()) *err = "safetensors index root must be a JSON object";
    return false;
  }

  SafetensorsIndexMetadata staged;
  if (const auto* meta = root.find("metadata")) {
    if (meta->kind != detail::JsonValue::Kind::Object) {
      if (err) *err = "safetensors index metadata must be an object";
      return false;
    }
    if (const auto* ts=meta->find("total_size")) {
      const bool ok=ts->kind==detail::JsonValue::Kind::Number
          ? ts->as_u64(staged.declared_total_size)
          : ts->kind==detail::JsonValue::Kind::String &&
             parse_u64_strict(ts->str_val,staged.declared_total_size);
      if (!ok) {if (err) *err="invalid safetensors index total_size";return false;}
    }
  }

  auto wm_it=strata::common::find_string(root.obj_val,"weight_map");
  auto* wm=wm_it==root.obj_val.end()?nullptr:&wm_it->second;
  if (!wm || wm->kind != detail::JsonValue::Kind::Object) {
    if (err) *err = "safetensors index missing 'weight_map' object";
    return false;
  }
  staged.weight_map.reserve(wm->obj_val.size());
  // The JSON tree dies here. Transfer its already-owned filename and
  // tensor-name allocations instead of holding a duplicate index in RAM.
  // Validate each member before moving it, and release each old JSON node
  // immediately rather than accumulating two complete maps.
  while(!wm->obj_val.empty()) {
    auto node=wm->obj_val.extract(wm->obj_val.begin());
    const auto& tname=node.key();
    auto& sval=node.mapped();
    if (tname.empty() || sval.kind != detail::JsonValue::Kind::String ||
        !strata::common::is_safe_shard_filename(sval.str_val) ||
        sval.str_val.find('/') != std::string::npos) {
      if (err) *err = "invalid shard filename in weight_map for tensor: " + tname;
      return false;
    }
    staged.weight_map.emplace(std::move(node.key()), std::move(sval.str_val));
  }
  out=std::move(staged);
  return true;
}

// Parses a binary .safetensors file header safely using ScopedFile RAII, validating
// the 8-byte little-endian header length and all tensor [start, end] offsets against
// the file's data section size without integer overflow.
inline bool parse_safetensors_file_header(const std::string& path,
                                          std::vector<TensorExtent>& out_tensors,
                                          uint64_t& out_data_section_size,
                                          std::string* err = nullptr,
                                          uint64_t max_header_bytes = 64ULL * 1024ULL * 1024ULL) {
  out_tensors.clear();
  out_data_section_size = 0;

  ScopedFile f = ScopedFile::open_read(path, err);
  if (!f.is_open()) return false;

  uint64_t total_file_size = 0;
  if (!f.file_size(total_file_size) || total_file_size < 8ULL) {
    if (err) *err = "safetensors file too small (< 8 bytes)";
    return false;
  }

  std::array<uint8_t, 8> len_buf{};
  if (!f.read_exact(len_buf.data(), len_buf.size())) {
    if (err) *err = "failed to read safetensors header length";
    return false;
  }
  uint64_t header_len = 0;
  for (size_t i = 0; i < 8; ++i) {
    header_len |= (static_cast<uint64_t>(len_buf[i]) << (8U * i));
  }

  bool ovf = false;
  const uint64_t header_end = checked_add_u64(8ULL, header_len, &ovf);
  if (ovf || header_len == 0 || header_len > max_header_bytes ||
       header_len > std::numeric_limits<size_t>::max() || header_end > total_file_size) {
    if (err) *err = "invalid or oversized safetensors header length";
    return false;
  }

  std::string header_json(static_cast<size_t>(header_len), '\0');
  if (!f.read_exact(header_json.data(), header_json.size())) {
    if (err) *err = "failed to read safetensors header JSON";
    return false;
  }

  detail::JsonValue root;
  detail::MiniJsonParser parser(header_json);
  if (!parser.parse(root, err) || root.kind != detail::JsonValue::Kind::Object) {
    if (err && err->empty()) *err = "safetensors header must be a JSON object";
    return false;
  }

  const uint64_t data_section_size = total_file_size - header_end;
  std::vector<TensorExtent> staged;
  staged.reserve(root.obj_val.size());

  for (const auto& [name, val] : root.obj_val) {
    if (name == "__metadata__") {
      if (val.kind != detail::JsonValue::Kind::Object) {
        if (err) *err = "invalid safetensors metadata";
        return false;
      }
      continue;
    }
    if (name.empty()) {if(err)*err="empty tensor name";return false;}
    if (val.kind != detail::JsonValue::Kind::Object) {
      if (err) *err = "safetensors tensor entry is not an object: " + name;
      return false;
    }
    TensorExtent ext{};
    ext.name = name;

    const auto* dt = val.find("dtype");
    if (!dt || dt->kind != detail::JsonValue::Kind::String || dt->str_val.empty()) {
      if (err) *err = "safetensors tensor missing dtype: " + name;
      return false;
    }
    ext.dtype_or_codec = dt->str_val;

    const auto* sh = val.find("shape");
    if (!sh || sh->kind != detail::JsonValue::Kind::Array) {
      if (err) *err = "safetensors tensor missing shape array: " + name;
      return false;
    }
    if (sh->arr_val.size()>128) {if(err)*err="tensor rank exceeds safety cap";return false;}
    ext.shape.reserve(sh->arr_val.size());
    for (const auto& dim_v : sh->arr_val) {
      uint64_t d = 0;
      if (!dim_v.as_u64(d)) {
        if (err) *err = "invalid dimension in safetensors shape for: " + name;
        return false;
      }
      ext.shape.push_back(d);
    }

    const auto* offs = val.find("data_offsets");
    if (!offs || offs->kind != detail::JsonValue::Kind::Array || offs->arr_val.size() != 2) {
      if (err) *err = "safetensors tensor missing [start, end] data_offsets: " + name;
      return false;
    }
    uint64_t start_off = 0;
    uint64_t end_off = 0;
    if (!offs->arr_val[0].as_u64(start_off) || !offs->arr_val[1].as_u64(end_off)) {
      if (err) *err = "invalid integer in data_offsets for: " + name;
      return false;
    }
    if (end_off < start_off || end_off > data_section_size) {
      if (err) *err = "data_offsets out of bounds for: " + name;
      return false;
    }
    ext.data_offset = start_off;
    ext.data_size = end_off - start_off;
    ext.has_data_size = true;
    if (auto elem=primitive_dtype_bytes(ext.dtype_or_codec)) {
      uint64_t n=0, expected=0;
      if(!checked_tensor_num_elements(ext.shape,n) || !strata::common::checked_mul_u64(n,*elem,expected)
          || expected!=ext.data_size) {
        if(err)*err="inconsistent tensor byte length for "+name;
        return false;
      }
    }
    staged.push_back(std::move(ext));
  }
  std::vector<std::pair<uint64_t, uint64_t>> spans;
  spans.reserve(staged.size());
  for (const auto& t : staged) {
    if (t.data_size > 0U) {
      spans.emplace_back(t.data_offset, t.data_offset + t.data_size);
    }
  }
  std::sort(spans.begin(), spans.end());
  for (size_t i = 1U; i < spans.size(); ++i) {
    if (spans[i].first < spans[i - 1U].second) {
      if (err) *err = "overlapping tensor data_offsets in safetensors header";
      return false;
    }
  }
  out_tensors=std::move(staged);
  out_data_section_size=data_section_size;
  return true;
}

inline MistralCheckpointValidationResult validate_mistral_checkpoint(
    const MistralParamsMetadata& params,
    const SafetensorsIndexMetadata& index,
    const TekkenMetadata& tekken,
    TrunkScaleMode requested_scale_mode = TrunkScaleMode::E4M3GridRoundOnly) {
  MistralCheckpointValidationResult res{};

  // 1. Critical TrunkScaleMode guard
  std::string scale_err;
  if (!validate_trunk_scale_mode(requested_scale_mode, &scale_err)) {
    res.errors.push_back(scale_err);
  }

  // 2. Validate params.json hybrid pattern and architecture constants
  res.pattern_summary = parse_hybrid_pattern(params.hybrid_pattern);
  if (!res.pattern_summary.valid || params.hybrid_pattern != kHybridPattern) {
    res.errors.push_back("params.json hybrid_pattern does not match NemoChonk-Nano 72-sublayer layout");
  }
  if (params.dim != kDim) {
    res.errors.push_back("params.json dim mismatch (expected 3072)");
  }
  if (params.hidden_dim != kHiddenDim) {
    res.errors.push_back("params.json hidden_dim mismatch (expected 12288)");
  }
  if (params.vocab_size != kVocabSize) {
    res.errors.push_back("params.json vocab_size mismatch (expected 262144)");
  }
  if (params.n_layers != 0 && params.n_layers != kNumSublayers) {
    res.errors.push_back("params.json n_layers mismatch (expected 72)");
  }
  if (params.tied_embeddings != kTiedEmbeddings) {
    res.errors.push_back("params.json tied_embeddings must be false for NemoChonk-Nano");
  }
  if (params.moe_num_experts != 0 && params.moe_num_experts != kMoeNumRoutedExperts) {
    res.errors.push_back("params.json moe.num_experts mismatch (expected 512)");
  }
  if (params.moe_top_k != 0 && params.moe_top_k != kMoeTopK) {
    res.errors.push_back("params.json moe.top_k mismatch (expected 10)");
  }
  if (params.moe_num_shared_experts != 0 && params.moe_num_shared_experts != kMoeNumSharedExperts) {
    res.errors.push_back("params.json moe.num_shared_experts mismatch (expected 1)");
  }

  // 3. Validate tekken.json v15 262,144 vocab
  if (tekken.version != "v15" && tekken.version != "15") {
    res.errors.push_back("tekken.json version mismatch (expected v15)");
  }
  if (tekken.vocab_size != kVocabSize) {
    res.errors.push_back("tekken.json vocab_size mismatch (expected 262144)");
  }
  if (!tekken.has_think_tokens) {
    res.warnings.push_back("tekken.json special_tokens did not explicitly list [THINK]/[/THINK]");
  }

  // 4. Inspect consolidated.safetensors.index.json weight_map
  if (index.weight_map.empty()) {
    res.errors.push_back("consolidated.safetensors.index.json weight_map is empty");
  } else {
    std::unordered_set<std::string_view> shards;
    for (const auto& [tname, shard] : index.weight_map) {
      shards.insert(shard);
      if (tname.find("qscale_weight") != std::string::npos) {
        ++res.qscale_weight_tensors;
      }
      if (tname.find("tok_embeddings") != std::string::npos ||
          tname.find("embed_tokens") != std::string::npos) {
        res.has_embeddings = true;
      }
      if (tname.find("output.weight") != std::string::npos ||
          tname.find("lm_head") != std::string::npos) {
        res.has_lm_head = true;
      }
      if (tname.find("mtp") != std::string::npos) {
        res.has_mtp = true;
      }
    }
    res.total_tensors = static_cast<uint32_t>(index.weight_map.size());
    res.unique_shards = static_cast<uint32_t>(shards.size());
    if (!res.has_embeddings) {
      res.errors.push_back("weight_map missing token embedding tensor");
    }
    if (!res.has_lm_head) {
      res.errors.push_back("weight_map missing untied output/lm_head tensor");
    }
    if (res.qscale_weight_tensors > 0) {
      res.required_trunk_scale_mode = TrunkScaleMode::E4M3GridRoundOnly;
      res.warnings.push_back(
          "Detected qscale_weight tensors: enforce E4M3GridRoundOnly (round to E4M3 grid; "
          "never multiply W * qscale).");
    } else {
      res.required_trunk_scale_mode = TrunkScaleMode::PreConvertedDirect;
    }
  }

  res.valid = res.errors.empty();
  return res;
}

inline MistralCheckpointValidationResult inspect_mistral_checkpoint_dir(
    const std::string& dir_path,
    TrunkScaleMode requested_scale_mode = TrunkScaleMode::E4M3GridRoundOnly,
    size_t max_json_bytes = 64ULL * 1024ULL * 1024ULL) {
  MistralCheckpointValidationResult res{};
  if (dir_path.empty() || dir_path.find('\0') != std::string::npos) {
    res.errors.push_back("empty or invalid checkpoint directory path");
    res.valid = false;
    return res;
  }
  const std::string base =
      (!dir_path.empty() && dir_path.back() == '/') ? dir_path : (dir_path + "/");

  auto read_then_parse = [&](const std::string& filename, auto parse) {
    std::string content, err;
    ScopedFile f=ScopedFile::open_read(base+filename,&err);
    if (!f.is_open() || !f.read_bounded_string(max_json_bytes,content,&err)) {
      res.errors.push_back(filename+": "+err);
      return false;
    }
    if (!parse(content,err)) {
      res.errors.push_back(filename+" parse error: "+err);
      return false;
    }
    return true;
  };
  MistralParamsMetadata params{};
  SafetensorsIndexMetadata index{};
  TekkenMetadata tekken{};
  // Release the input buffer and parsed tree of each JSON before opening
  // the next one. In particular, do not retain a complete tekken vocabulary
  // string while parsing a large weight index.
  const bool ok_p=read_then_parse("params.json",[&](const auto& text,auto& err){return parse_mistral_params_json(text,params,&err);});
  const bool ok_i=read_then_parse("consolidated.safetensors.index.json",[&](const auto& text,auto& err){return parse_safetensors_index_json(text,index,&err);});
  const bool ok_t=read_then_parse("tekken.json",[&](const auto& text,auto& err){return parse_tekken_json(text,tekken,&err);});
  if (!ok_p || !ok_i || !ok_t) {
    res.valid=false; return res;
  }
  return validate_mistral_checkpoint(params, index, tekken, requested_scale_mode);
}

// ============================================================================
// Format 2: GGUF Metadata Validator & Full-Layer MoE CPU Placement Generator
// ============================================================================

using strata::common::kGgufMagic;
using strata::common::kGgufMinSupportedVersion;
using strata::common::kGgufMaxSupportedVersion;
inline constexpr uint32_t kMoePlacementUpperBoundSublayer = 69;

// Extensible GGUF GGMLType ID -> QuantCodecRegistry name mapper.
// Any future or custom quant tensor type can be registered at runtime without
// modifying engine code.
class GgufTypeMapper {
 public:
  GgufTypeMapper() = default;

  bool register_type_id(uint32_t ggml_type_id, std::string codec_name) {
    if (codec_name.empty()) return false;
    if (const auto* known = ggml_block_layout(ggml_type_id)) {
      // Existing physical wire IDs cannot be reinterpreted as unrelated
      // codecs. Add new IDs or aliases instead.
      return codec_name == known->name;
    }
    id_to_codec_[ggml_type_id] = std::move(codec_name);
    return true;
  }

  std::optional<std::string> resolve(uint32_t ggml_type_id) const {
    if (const auto* known = ggml_block_layout(ggml_type_id)) return std::string(known->name);
    auto it = id_to_codec_.find(ggml_type_id);
    if (it == id_to_codec_.end()) return std::nullopt;
    return it->second;
  }

 private:
  std::unordered_map<uint32_t, std::string> id_to_codec_;
};

struct GgufTensorInfo {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t ggml_type_id = 0;
  std::string codec_name; // Optional override; if empty, resolved via GgufTypeMapper
  uint64_t offset = 0;
  uint64_t declared_bytes = 0; // Optional; if 0, validated from codec packed size
};

namespace detail {

// The upstream file folds each FFN into the preceding GDP or DSA mixer.
inline constexpr uint32_t kCheckpointMixerCount = kNumGdpLayers + kNumDsaLayers;
inline constexpr auto kCheckpointBlockIds = [] {
  std::array<uint32_t, kNumSublayers> ids{};
  uint32_t mixers = 0;
  for (size_t i = 0; i < kHybridPattern.size(); ++i) {
    if (kHybridPattern[i] == 'M' || kHybridPattern[i] == '*') ++mixers;
    ids[i] = mixers - 1U;
  }
  return ids;
}();
static_assert(kCheckpointBlockIds.back() + 1U == kCheckpointMixerCount);

inline bool read_folded_ffn_lengths(strata::common::GgufCursor& cursor, std::string* err) {
  uint32_t elem_type = 0;
  uint64_t count = 0;
  if (!cursor.read_u32(elem_type, err) || !cursor.read_u64(count, err)) return false;
  if (elem_type != static_cast<uint32_t>(strata::common::GgufValueType::Int32) ||
      count != kCheckpointMixerCount) {
    if (err) *err = "expected 40 INT32 entries for nemochonk.feed_forward_length";
    return false;
  }
  std::array<int32_t, kCheckpointMixerCount> expected{};
  for (size_t i = 0; i < kHybridPattern.size(); ++i) {
    if (kHybridPattern[i] == '-') expected[kCheckpointBlockIds[i]] = kHiddenDim;
  }
  std::array<int32_t, kCheckpointMixerCount> lengths{};
  if (!cursor.read_le_integral_array(lengths.data(),lengths.size(),err)) return false;
  for (size_t block = 0; block < expected.size(); ++block) {
    const int32_t length=lengths[block];
    if (length != expected[block]) {
      if (err) *err = "nemochonk.feed_forward_length mismatch at block " + std::to_string(block);
      return false;
    }
  }
  return true;
}

} // namespace detail

struct GgufMetadata {
  uint32_t version = 3;
  std::string architecture;
  std::string hybrid_pattern;
  uint32_t block_count = 0;
  uint32_t embedding_length = 0;
  uint32_t feed_forward_length = 0;
  uint32_t vocab_size = 0;
  uint32_t expert_count = 0;
  uint32_t expert_used_count = 0;
  uint64_t tensor_data_size = 0;
  std::vector<GgufTensorInfo> tensors;
};

struct MoeLayerPlacementRule {
  uint32_t sublayer_index = 0;
  std::string ot_pattern;
  std::string device = "CPU";
};

struct GgufPlacementPlan {
  bool valid = false;
  uint32_t moe_sublayers_covered = 0;
  uint32_t max_sublayer_bound = kMoePlacementUpperBoundSublayer;
  std::string unified_ot_flag;
  std::vector<MoeLayerPlacementRule> per_layer_rules;
  std::vector<uint32_t> stranded_gpu_moe_layers;
  std::string error;
};

// Auto-generates full-layer `-ot exps=CPU` equivalent placement across all 28 MoE
// sublayers up to sublayer 69 so late MoE layers (60, 62, 65, 67) are never stranded on GPU.
inline GgufPlacementPlan generate_full_layer_moe_cpu_placement(
    std::string_view hybrid_pattern = kHybridPattern) {
  GgufPlacementPlan plan{};
  std::vector<SublayerKind> kinds;
  const PatternSummary summary = parse_hybrid_pattern(hybrid_pattern, &kinds);
  if (!summary.valid) {
    plan.error = "invalid hybrid_pattern; cannot generate full-layer MoE CPU placement";
    return plan;
  }

  plan.per_layer_rules.reserve(summary.moe);
  uint32_t highest_moe = 0;
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(kinds.size()); ++idx) {
    if (kinds[idx] == SublayerKind::MoeFfn) {
      MoeLayerPlacementRule rule{};
      rule.sublayer_index = idx;
      rule.ot_pattern = "blk\\." + std::to_string(idx) + "\\.ffn_.*_exps\\.=CPU";
      rule.device = "CPU";
      plan.per_layer_rules.push_back(std::move(rule));
      highest_moe = idx;
    }
  }

  plan.moe_sublayers_covered = static_cast<uint32_t>(plan.per_layer_rules.size());
  plan.max_sublayer_bound = std::max(kMoePlacementUpperBoundSublayer, highest_moe);
  plan.unified_ot_flag = "-ot \"blk\\.(?:[0-9]|[1-6][0-9])\\.ffn_.*_exps\\.=CPU\"";
  plan.valid = (plan.moe_sublayers_covered == kNumMoeLayers &&
                highest_moe <= plan.max_sublayer_bound &&
                plan.stranded_gpu_moe_layers.empty());
  return plan;
}

// Verifies that a set of CPU-offloaded sublayer indices covers ALL 28 MoE sublayers
// (preventing partial-range -ot rules like 0..59 from stranding late MoE layers on GPU).
inline bool verify_moe_placement_covers_all_layers(
    const std::vector<uint32_t>& offloaded_sublayers,
    std::string_view hybrid_pattern = kHybridPattern,
    std::vector<uint32_t>* out_stranded = nullptr) {
  if (out_stranded) out_stranded->clear();
  std::vector<SublayerKind> kinds;
  const PatternSummary summary = parse_hybrid_pattern(hybrid_pattern, &kinds);
  if (!summary.valid) return false;

  std::set<uint32_t> covered(offloaded_sublayers.begin(), offloaded_sublayers.end());
  bool all_covered = true;
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(kinds.size()); ++idx) {
    if (kinds[idx] == SublayerKind::MoeFfn && covered.find(idx) == covered.end()) {
      all_covered = false;
      if (out_stranded) out_stranded->push_back(idx);
    }
  }
  return all_covered;
}

struct GgufValidationResult {
  bool valid = false;
  PatternSummary pattern_summary{};
  GgufPlacementPlan placement_plan{};
  uint64_t total_tensor_bytes = 0;
  uint32_t validated_tensors = 0;
  bool reasoning_quality_warning = false;
  std::vector<std::string> resolved_codecs;
  std::vector<std::string> errors;
  std::vector<std::string> warnings;
};

inline GgufValidationResult validate_gguf_metadata(
    const GgufMetadata& meta,
    const QuantCodecRegistry& reg,
    const GgufTypeMapper& mapper = GgufTypeMapper{}) {
  GgufValidationResult res{};

  if (meta.version < kGgufMinSupportedVersion || meta.version > kGgufMaxSupportedVersion) {
    res.errors.push_back("unsupported GGUF version (expected v2 or v3)");
  }
  if (meta.architecture != "nemochonk") {
    res.errors.push_back("GGUF general.architecture must be 'nemochonk'");
  }

  const std::string_view pat =
      meta.hybrid_pattern.empty() ? kHybridPattern : std::string_view(meta.hybrid_pattern);
  res.pattern_summary = parse_hybrid_pattern(pat);
  if (!res.pattern_summary.valid || pat != kHybridPattern) {
    res.errors.push_back("GGUF nemochonk.hybrid_pattern does not match 72-sublayer layout");
  }

  const bool folded = meta.block_count == detail::kCheckpointMixerCount;
  if (!folded && meta.block_count != kNumSublayers) {
    res.errors.push_back("GGUF nemochonk.block_count mismatch (expected 40 or 72)");
  }
  if (meta.embedding_length != kDim) {
    res.errors.push_back("GGUF nemochonk.embedding_length mismatch (expected 3072)");
  }
  if (meta.feed_forward_length != kHiddenDim) {
    res.errors.push_back("GGUF nemochonk.feed_forward_length mismatch (expected 12288)");
  }
  if (meta.vocab_size != kVocabSize) {
    res.errors.push_back("GGUF nemochonk.vocab_size mismatch (expected 262144)");
  }
  if (meta.expert_count != kMoeNumRoutedExperts) {
    res.errors.push_back("GGUF nemochonk.expert_count mismatch (expected 512)");
  }
  if (meta.expert_used_count != kMoeTopK) {
    res.errors.push_back("GGUF nemochonk.expert_used_count mismatch (expected 10)");
  }

  // Generate full-layer MoE CPU placement across all 28 MoE sublayers up to sublayer 69
  res.placement_plan = generate_full_layer_moe_cpu_placement(pat);
  if (!res.placement_plan.valid) {
    res.errors.push_back(res.placement_plan.error);
  } else if (folded && pat == kHybridPattern) {
    // Keep logical sublayer indices, but match the physical blk.N tensor names.
    for (auto& rule : res.placement_plan.per_layer_rules) {
      const auto block = detail::kCheckpointBlockIds[rule.sublayer_index];
      rule.ot_pattern = "blk\\." + std::to_string(block) + "\\.ffn_.*_exps\\.=CPU";
    }
  }

  std::set<std::string> codec_set;
  std::set<std::string> seen_names;
  std::vector<std::pair<uint64_t, uint64_t>> tensor_spans;
  tensor_spans.reserve(meta.tensors.size());
  bool total_ovf = false;

  for (const auto& t : meta.tensors) {
    if (!seen_names.insert(t.name).second) {
      res.errors.push_back("duplicate GGUF tensor name: " + t.name);
      continue;
    }
    std::string codec = t.codec_name;
    if (codec.empty()) {
      auto mapped = mapper.resolve(t.ggml_type_id);
      if (!mapped) {
        res.errors.push_back("unregistered GGUF ggml_type_id " +
                             std::to_string(t.ggml_type_id) + " for tensor " + t.name);
        continue;
      }
      codec = *mapped;
    }

    TensorExtent ext{};
    ext.name = t.name;
    ext.dtype_or_codec = codec;
    ext.shape = t.dims;
    ext.data_offset = t.offset;
    ext.data_size = t.declared_bytes;

    const TensorValidationResult tv =
        detail::validate_tensor_extent_impl(ext, reg, meta.tensor_data_size, true, /*gguf=*/true);
    if (!tv.valid) {
      res.errors.push_back(tv.error);
      continue;
    }

    if (tv.end_offset > t.offset) {
      tensor_spans.emplace_back(t.offset, tv.end_offset);
    }

    ++res.validated_tensors;
    codec_set.insert(tv.resolved_codec);
    if (tv.reasoning_quality_warning) {
      res.reasoning_quality_warning = true;
    }
    const uint64_t sz = (t.declared_bytes > 0) ? t.declared_bytes : tv.expected_min_bytes;
    res.total_tensor_bytes = checked_add_u64(res.total_tensor_bytes, sz, &total_ovf);
    if (total_ovf) {
      res.errors.push_back("total GGUF tensor bytes overflowed u64");
      break;
    }
  }
  std::sort(tensor_spans.begin(), tensor_spans.end());
  for (size_t i = 1U; i < tensor_spans.size(); ++i) {
    if (tensor_spans[i].first < tensor_spans[i - 1U].second) {
      res.errors.push_back("overlapping GGUF tensor data ranges");
      break;
    }
  }

  if (res.reasoning_quality_warning) {
    res.warnings.push_back(
        "One or more GGUF tensors use an ultra-low-bit quant flagged as reasoning_quality_safe=false.");
  }
  res.resolved_codecs.assign(codec_set.begin(), codec_set.end());
  res.valid = res.errors.empty();
  return res;
}

// ============================================================================
// Binary GGUF Header Reader (RAII ScopedFile, Bounded Allocations)
// ============================================================================

namespace detail {

inline bool read_le_u32(const ScopedFile& f, uint32_t& out) {
  std::array<uint8_t, 4> b{};
  if (!f.read_exact(b.data(), b.size())) return false;
  out = static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8U) |
        (static_cast<uint32_t>(b[2]) << 16U) | (static_cast<uint32_t>(b[3]) << 24U);
  return true;
}

inline bool read_le_u64(const ScopedFile& f, uint64_t& out) {
  std::array<uint8_t, 8> b{};
  if (!f.read_exact(b.data(), b.size())) return false;
  out = 0;
  for (size_t i = 0; i < 8; ++i) {
    out |= (static_cast<uint64_t>(b[i]) << (8U * i));
  }
  return true;
}

inline bool remaining_file_bytes(const ScopedFile& f, uint64_t total_file_size, uint64_t& rem) {
  const auto cur = ::ftello(f.get());
  if (cur < 0 || static_cast<uint64_t>(cur) > total_file_size) return false;
  rem = total_file_size - static_cast<uint64_t>(cur);
  return true;
}

inline bool seek_forward_bounded(const ScopedFile& f, uint64_t total_file_size, uint64_t n) {
  uint64_t rem = 0;
  if (!remaining_file_bytes(f, total_file_size, rem) || n > rem) return false;
  if (n == 0ULL) return true;
  if (n > static_cast<uint64_t>(std::numeric_limits<off_t>::max())) return false;
  return ::fseeko(f.get(), static_cast<off_t>(n), SEEK_CUR) == 0;
}

using strata::common::gguf_fixed_scalar_bytes;

inline bool read_gguf_string(const ScopedFile& f,
                             std::string& out,
                             uint64_t total_file_size = std::numeric_limits<uint64_t>::max(),
                             uint64_t max_len = 1024ULL * 1024ULL) {
  uint64_t rem = std::numeric_limits<uint64_t>::max();
  if (total_file_size != std::numeric_limits<uint64_t>::max()) {
    if (!remaining_file_bytes(f, total_file_size, rem)) return false;
  }
  strata::common::GgufCursorLimits lim{};
  lim.max_string_bytes = max_len;
  strata::common::GgufCursor cur(f.get(), rem, lim);
  return cur.read_string(out, /*charge_kv_budget=*/false, nullptr);
}

inline bool skip_gguf_value(const ScopedFile& f,
                            uint32_t vtype,
                            uint64_t total_file_size,
                            uint32_t depth = 0) {
  uint64_t rem = 0ULL;
  if (!remaining_file_bytes(f, total_file_size, rem)) return false;
  strata::common::GgufCursorLimits lim{};
  lim.max_string_bytes = 1024ULL * 1024ULL;
  strata::common::GgufCursor cur(f.get(), rem, lim);
  return cur.skip_value(vtype, depth, nullptr);
}

} // namespace detail

inline bool parse_gguf_file_header(const std::string& path,
                                   GgufMetadata& out,
                                   std::string* err = nullptr,
                                   uint64_t max_kv_entries = 65536ULL,
                                   uint64_t max_tensors = 65536ULL) {
  out = GgufMetadata{};
  ScopedFile f = ScopedFile::open_read(path, err);
  if (!f.is_open()) return false;

  uint64_t total_file_size = 0;
  if (!f.file_size(total_file_size) || total_file_size < 24ULL) {
    if (err) *err = "GGUF file too small (< 24 bytes)";
    return false;
  }

  strata::common::GgufCursorLimits cur_limits{};
  cur_limits.max_string_bytes = 1024ULL * 1024ULL;
  strata::common::GgufCursor cursor(f.get(), total_file_size, cur_limits);

  strata::common::GgufHeader hdr{};
  if (!cursor.read_header(hdr, err)) {
    return false;
  }
  const uint64_t tensor_count = hdr.tensor_count;
  const uint64_t kv_count = hdr.kv_count;
  if (kv_count > max_kv_entries || tensor_count > max_tensors) {
    if (err) *err = "GGUF header counts exceed safety bounds";
    return false;
  }
  {
    bool ovf = false;
    const uint64_t min_kv = checked_mul_u64(kv_count, 12ULL, &ovf);
    const uint64_t min_t = checked_mul_u64(tensor_count, 24ULL, &ovf);
    const uint64_t min_hdr = checked_add_u64(min_kv, min_t, &ovf);
    if (ovf || min_hdr > cursor.remaining()) {
      if (err) *err = "GGUF header counts exceed remaining file size";
      return false;
    }
  }
  out.version = hdr.version;
  uint64_t data_align = strata::common::kGgufDefaultAlignment;
  bool folded_ffn = false;

  for (uint64_t i = 0; i < kv_count; ++i) {
    std::string key;
    uint32_t vtype = 0;
    if (!cursor.read_string(key, /*charge_kv_budget=*/false, nullptr) ||
        !cursor.read_u32(vtype, nullptr)) {
      if (err) *err = "failed reading GGUF KV entry";
      return false;
    }
    if (vtype == static_cast<uint32_t>(strata::common::GgufValueType::String) &&
        (key == "general.architecture" || key == "nemochonk.hybrid_pattern")) {
      std::string sval;
      if (!cursor.read_string(sval, /*charge_kv_budget=*/false, nullptr)) {
        if (err) *err = "failed reading GGUF string value for " + key;
        return false;
      }
      if (key == "general.architecture") out.architecture = std::move(sval);
      else out.hybrid_pattern = std::move(sval);
    } else if (key == "general.alignment" &&
               (vtype == static_cast<uint32_t>(strata::common::GgufValueType::Uint32) ||
                vtype == static_cast<uint32_t>(strata::common::GgufValueType::Uint64))) {
      uint64_t aval = 0;
      if (vtype == static_cast<uint32_t>(strata::common::GgufValueType::Uint32)) {
        uint32_t a32 = 0;
        if (!cursor.read_u32(a32, nullptr)) {
          if (err) *err = "failed reading general.alignment";
          return false;
        }
        aval = a32;
      } else if (!cursor.read_u64(aval, nullptr)) {
        if (err) *err = "failed reading general.alignment";
        return false;
      }
      if (!strata::common::is_power_of_two_u64(aval) || aval > 65536ULL) {
        if (err) *err = "invalid general.alignment value";
        return false;
      }
      data_align = aval;
    } else if (key == "nemochonk.feed_forward_length" &&
               vtype == static_cast<uint32_t>(strata::common::GgufValueType::Array)) {
      if (!detail::read_folded_ffn_lengths(cursor, err)) return false;
      folded_ffn = true;
      out.feed_forward_length = kHiddenDim;
    } else if (vtype == static_cast<uint32_t>(strata::common::GgufValueType::Uint32) &&
               (key == "nemochonk.block_count" || key == "nemochonk.embedding_length" ||
                key == "nemochonk.feed_forward_length" || key == "nemochonk.vocab_size" ||
                key == "nemochonk.expert_count" || key == "nemochonk.expert_used_count")) {
      uint32_t uval = 0;
      if (!cursor.read_u32(uval, nullptr)) {
        if (err) *err = "failed reading GGUF u32 value for " + key;
        return false;
      }
      if (key == "nemochonk.block_count") out.block_count = uval;
      else if (key == "nemochonk.embedding_length") out.embedding_length = uval;
      else if (key == "nemochonk.feed_forward_length") out.feed_forward_length = uval;
      else if (key == "nemochonk.vocab_size") out.vocab_size = uval;
      else if (key == "nemochonk.expert_count") out.expert_count = uval;
      else if (key == "nemochonk.expert_used_count") out.expert_used_count = uval;
    } else {
      if (!cursor.skip_value(vtype, 0U, nullptr)) {
        if (err) *err = "failed skipping GGUF KV value for " + key;
        return false;
      }
    }
  }

  if (folded_ffn != (out.block_count == detail::kCheckpointMixerCount)) {
    if (err) *err = "nemochonk.feed_forward_length encoding inconsistent with block_count";
    return false;
  }

  {
    bool ovf = false;
    const uint64_t min_t = checked_mul_u64(tensor_count, 24ULL, &ovf);
    if (ovf || min_t > cursor.remaining()) {
      if (err) *err = "GGUF tensor_count exceeds remaining file size";
      return false;
    }
  }
  out.tensors.reserve(static_cast<size_t>(tensor_count));
  for (uint64_t i = 0; i < tensor_count; ++i) {
    GgufTensorInfo t{};
    uint32_t n_dims = 0;
    if (!cursor.read_string(t.name, /*charge_kv_budget=*/false, nullptr) ||
        !cursor.read_u32(n_dims, nullptr) || n_dims == 0U ||
        n_dims > strata::common::kGgufMaxTensorDims) {
      if (err) *err = "invalid GGUF tensor descriptor";
      return false;
    }
    t.dims.resize(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      if (!cursor.read_u64(t.dims[d], nullptr)) {
        if (err) *err = "truncated GGUF tensor dimension";
        return false;
      }
    }
    if (!cursor.read_u32(t.ggml_type_id, nullptr) || !cursor.read_u64(t.offset, nullptr)) {
      if (err) *err = "truncated GGUF tensor type/offset";
      return false;
    }
    out.tensors.push_back(std::move(t));
  }

  uint64_t data_start = cursor.pos();
  if (!strata::common::align_up_u64_checked(data_start, data_align, data_start) ||
      data_start > total_file_size) {
    if (err) *err = "GGUF aligned tensor data start exceeds file size";
    return false;
  }
  out.tensor_data_size = total_file_size - data_start;
  return true;
}

} // namespace strata::nemochonk
