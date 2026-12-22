#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — GGUF Control Vector Runtime & Fused Residual Steering
//
// Target:
//   - alesha-pro/Muse-Glimmer-1.5-30B-refusal-direction (1.36 MB GGUF)
//   - Standard llama.cpp schema: general.architecture == "controlvector",
//     tensors named "direction.{layer}" (1D [6656], F32 or F16).
//   - 52 layers x 6656 x 4 B = 1,384,448 B (1.320 MiB) FP32
//     or 692,224 B (0.660 MiB) FP16 -> permanently resident in 64 MiB MALL!
//   - Supports both Additive steering (h += s * d) and Projection/Abliteration
//     mode (h -= s * (h . v) * v) matching Strata's cvec.cu.
// ============================================================================

#include "glimmer_config.hpp"
#include "strata/common/gguf_wire.hpp"
#include "strata/quant/fp16.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace strata::glimmer::cvec {

inline constexpr uint32_t kNumLayers = GlimmerConfig::kNumLayers;    // 52
inline constexpr uint32_t kHiddenSize = GlimmerConfig::kHiddenSize;  // 6656
inline constexpr uint64_t kFp32TableBytes =
    uint64_t{kNumLayers} * kHiddenSize * sizeof(float);  // 1,384,448 B
inline constexpr uint64_t kFp16TableBytes =
    uint64_t{kNumLayers} * kHiddenSize * sizeof(uint16_t);  // 692,224 B

static_assert(kFp32TableBytes == 1384448ULL);
static_assert(kFp16TableBytes == 692224ULL);

enum class StorageDtype : uint8_t { kFp32 = 0, kFp16 = 1 };
enum class SteeringMode : uint8_t { kAdd = 0, kProject = 1 };

struct VectorSpec {
  std::string path;
  float weight = 1.0f;
};

struct ControlVectorConfig {
  std::vector<VectorSpec> vectors;
  float global_scale = 1.0f;
  uint32_t layer_start = 1U;
  uint32_t layer_end = kNumLayers - 1U;
  bool enabled = true;
  StorageDtype device_dtype = StorageDtype::kFp32;
  SteeringMode mode = SteeringMode::kAdd;
};

struct alignas(64) DeviceControlState {
  uint32_t enabled = 0U;
  float global_scale = 1.0f;
  uint32_t layer_start = 1U;
  uint32_t layer_end = kNumLayers - 1U;
  uint64_t layer_mask = 0ULL;
  uint32_t is_fp16 = 0U;
  uint32_t mode = 0U;              // 0 = kAdd, 1 = kProject
  uint64_t table_dev_addr = 0ULL;  // Contiguous [52, 6656] FP32/FP16 device table address
  uint32_t reserved[6]{};
};
static_assert(sizeof(DeviceControlState) == 64);

struct LoadedVectorInfo {
  std::string path;
  std::string model_hint;
  float weight = 1.0f;
  uint32_t layers_found = 0U;
  uint64_t layer_mask = 0ULL;
};

struct RuntimeStatus {
  bool loaded = false;
  bool enabled = false;
  float global_scale = 1.0f;
  uint32_t layer_start = 1U;
  uint32_t layer_end = kNumLayers - 1U;
  uint32_t active_layers = 0U;
  uint64_t vram_bytes = 0ULL;
  uint64_t digest = 0ULL;
  StorageDtype storage_dtype = StorageDtype::kFp32;
  SteeringMode mode = SteeringMode::kAdd;
  std::vector<LoadedVectorInfo> vectors;
};

namespace detail {

[[nodiscard]] inline bool parse_direction_layer(std::string_view name,
                                                uint32_t& out_layer) noexcept {
  if (!name.starts_with("direction.")) return false;
  std::string_view num = name.substr(10U);
  if (num.empty() || num.size() > 4U) return false;
  uint32_t val = 0U;
  for (char c : num) {
    if (c < '0' || c > '9') return false;
    val = val * 10U + static_cast<uint32_t>(c - '0');
  }
  out_layer = val;
  return true;
}

[[nodiscard]] inline uint64_t fnv1a_mix(uint64_t h, const void* data, std::size_t n) noexcept {
  const auto* p = static_cast<const uint8_t*>(data);
  for (std::size_t i = 0; i < n; ++i) {
    h ^= static_cast<uint64_t>(p[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

[[nodiscard]] inline constexpr uint64_t pack_layer_range(uint32_t start, uint32_t end) noexcept {
  return (static_cast<uint64_t>(start) << 32U) | static_cast<uint64_t>(end);
}

[[nodiscard]] inline int64_t file_tell64(std::FILE* fp) noexcept {
#if defined(_WIN32)
  return static_cast<int64_t>(_ftelli64(fp));
#else
  return static_cast<int64_t>(::ftello(fp));
#endif
}

[[nodiscard]] inline bool file_seek64(std::FILE* fp, uint64_t offset) noexcept {
  if (offset > static_cast<uint64_t>(INT64_MAX)) return false;
#if defined(_WIN32)
  return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
  return ::fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

}  // namespace detail

class ControlVectorRuntime {
 public:
  [[nodiscard]] bool load(const ControlVectorConfig& cfg, std::string& err) {
    if (cfg.vectors.empty()) {
      err = "no control vector files specified";
      return false;
    }
    if (!std::isfinite(cfg.global_scale)) {
      err = "non-finite control vector global_scale";
      return false;
    }
    if (cfg.layer_start > cfg.layer_end || cfg.layer_end >= kNumLayers) {
      err = "invalid control vector layer range";
      return false;
    }

    std::vector<float> accum(static_cast<std::size_t>(kNumLayers) * kHiddenSize, 0.0f);
    uint64_t combined_mask = 0ULL;
    std::vector<LoadedVectorInfo> infos;
    infos.reserve(cfg.vectors.size());

    for (const auto& spec : cfg.vectors) {
      if (!std::isfinite(spec.weight)) {
        err = "non-finite control vector weight for " + spec.path;
        return false;
      }
      LoadedVectorInfo info{};
      info.path = spec.path;
      info.weight = spec.weight;
      if (!load_single_gguf(spec.path, spec.weight, accum, info, err)) {
        return false;
      }
      combined_mask |= info.layer_mask;
      infos.push_back(std::move(info));
    }

    if (combined_mask == 0ULL) {
      err = "no valid direction.{layer} tensors found across control vectors";
      return false;
    }

    std::unique_lock<std::shared_mutex> lk(mu_);
    dir_f32_ = std::move(accum);
    vectors_ = std::move(infos);
    layer_mask_ = combined_mask;
    storage_dtype_ = cfg.device_dtype;
    mode_.store(static_cast<uint8_t>(cfg.mode), std::memory_order_release);
    enabled_.store(cfg.enabled, std::memory_order_release);
    global_scale_.store(cfg.global_scale, std::memory_order_release);
    layer_range_packed_.store(detail::pack_layer_range(cfg.layer_start, cfg.layer_end),
                              std::memory_order_release);
    loaded_ = true;
    recompute_digest_locked();
    return true;
  }

  [[nodiscard]] bool load_from_memory(uint32_t layer_idx,
                                      std::span<const float> direction,
                                      float weight,
                                      std::string& err) {
    if (layer_idx >= kNumLayers || direction.size() != kHiddenSize || !std::isfinite(weight)) {
      err = "invalid in-memory control vector parameters";
      return false;
    }
    // Validate all elements BEFORE mutating dir_f32_ (no partial mutation on failure).
    for (uint32_t i = 0; i < kHiddenSize; ++i) {
      if (!std::isfinite(direction[i])) {
        err = "non-finite element in control vector";
        return false;
      }
    }

    std::unique_lock<std::shared_mutex> lk(mu_);
    if (dir_f32_.size() != static_cast<std::size_t>(kNumLayers) * kHiddenSize) {
      dir_f32_.assign(static_cast<std::size_t>(kNumLayers) * kHiddenSize, 0.0f);
    }
    const std::size_t base = static_cast<std::size_t>(layer_idx) * kHiddenSize;
    std::vector<float> staged(kHiddenSize);
    for (uint32_t i = 0; i < kHiddenSize; ++i) {
      const float updated = dir_f32_[base + i] + weight * direction[i];
      if (!std::isfinite(updated)) {
        return false;
      }
      staged[i] = updated;
    }
    std::copy(staged.begin(), staged.end(), dir_f32_.begin() + static_cast<std::ptrdiff_t>(base));
    layer_mask_ |= (1ULL << layer_idx);
    loaded_ = true;
    enabled_.store(true, std::memory_order_release);
    recompute_digest_locked();
    return true;
  }

  void set_enabled(bool on) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    enabled_.store(on, std::memory_order_release);
  }

  void set_mode(SteeringMode mode) noexcept {
    std::unique_lock<std::shared_mutex> lk(mu_);
    mode_.store(static_cast<uint8_t>(mode), std::memory_order_release);
  }

  [[nodiscard]] bool set_scale(float scale) noexcept {
    if (!std::isfinite(scale)) return false;
    std::unique_lock<std::shared_mutex> lk(mu_);
    global_scale_.store(scale, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool set_layer_range(uint32_t start, uint32_t end) noexcept {
    if (start > end || end >= kNumLayers) return false;
    std::unique_lock<std::shared_mutex> lk(mu_);
    layer_range_packed_.store(detail::pack_layer_range(start, end), std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool is_layer_active(uint32_t layer_idx) const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return is_layer_active_locked(layer_idx);
  }

  void apply_cpu_f32(uint32_t layer_idx, std::span<float> h_residual) const noexcept {
    if (h_residual.size() != kHiddenSize) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    if (!is_layer_active_locked(layer_idx)) return;
    const float scale = global_scale_.load(std::memory_order_acquire);
    const auto mode = static_cast<SteeringMode>(mode_.load(std::memory_order_acquire));
    const std::size_t base = static_cast<std::size_t>(layer_idx) * kHiddenSize;

    if (mode == SteeringMode::kProject) {
      double dot = 0.0;
      double norm_sq = 0.0;
      for (uint32_t i = 0; i < kHiddenSize; ++i) {
        const double dv = static_cast<double>(dir_f32_[base + i]);
        dot += static_cast<double>(h_residual[i]) * dv;
        norm_sq += dv * dv;
      }
      if (std::isfinite(norm_sq) && norm_sq > 1e-24 && std::isfinite(dot)) {
        const float coeff = static_cast<float>(static_cast<double>(scale) * (dot / norm_sq));
        if (std::isfinite(coeff)) {
          for (uint32_t i = 0; i < kHiddenSize; ++i) {
            h_residual[i] = std::fma(-coeff, dir_f32_[base + i], h_residual[i]);
          }
        }
      }
      return;
    }

    for (uint32_t i = 0; i < kHiddenSize; ++i) {
      h_residual[i] = std::fma(scale, dir_f32_[base + i], h_residual[i]);
    }
  }

  void apply_fused_post_ffw_norm_res_cpu_f32(
      uint32_t layer_idx,
      std::span<float> h_residual,
      std::span<const float> ffn_out,
      std::span<const float> post_ffw_w,
      float eps = GlimmerConfig::kPostNormEps,
      float weight_shift = GlimmerConfig::kBlockNormWeightShift) const noexcept {
    if (h_residual.size() != kHiddenSize || ffn_out.size() != kHiddenSize ||
        post_ffw_w.size() != kHiddenSize) {
      return;
    }
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < kHiddenSize; ++i) {
      const double v = std::isfinite(ffn_out[i]) ? static_cast<double>(ffn_out[i]) : 0.0;
      sum_sq += v * v;
    }
    const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : GlimmerConfig::kPostNormEps;
    const float denom = static_cast<float>(sum_sq / static_cast<double>(kHiddenSize)) + safe_eps;
    const float inv_rms = (std::isfinite(denom) && denom > 0.0f) ? (1.0f / std::sqrt(denom)) : 0.0f;

    std::shared_lock<std::shared_mutex> lk(mu_);
    const bool active = is_layer_active_locked(layer_idx);
    const float scale = active ? global_scale_.load(std::memory_order_acquire) : 0.0f;
    const auto mode = static_cast<SteeringMode>(mode_.load(std::memory_order_acquire));
    const std::size_t base = static_cast<std::size_t>(layer_idx) * kHiddenSize;

    for (uint32_t i = 0; i < kHiddenSize; ++i) {
      const float fo = std::isfinite(ffn_out[i]) ? ffn_out[i] : 0.0f;
      const float pw = std::isfinite(post_ffw_w[i]) ? post_ffw_w[i] : 0.0f;
      const float hr = std::isfinite(h_residual[i]) ? h_residual[i] : 0.0f;
      float hv = std::fma(fo * inv_rms, weight_shift + pw, hr);
      if (active && mode == SteeringMode::kAdd) {
        hv = std::fma(scale, dir_f32_[base + i], hv);
      }
      h_residual[i] = hv;
    }
    if (active && mode == SteeringMode::kProject) {
      double dot = 0.0;
      double norm_sq = 0.0;
      for (uint32_t i = 0; i < kHiddenSize; ++i) {
        const double dv = static_cast<double>(dir_f32_[base + i]);
        dot += static_cast<double>(h_residual[i]) * dv;
        norm_sq += dv * dv;
      }
      if (std::isfinite(norm_sq) && norm_sq > 1e-24 && std::isfinite(dot)) {
        const float coeff = static_cast<float>(static_cast<double>(scale) * (dot / norm_sq));
        if (std::isfinite(coeff)) {
          for (uint32_t i = 0; i < kHiddenSize; ++i) {
            h_residual[i] = std::fma(-coeff, dir_f32_[base + i], h_residual[i]);
          }
        }
      }
    }
  }

  [[nodiscard]] DeviceControlState device_state() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const uint64_t packed = layer_range_packed_.load(std::memory_order_acquire);
    DeviceControlState st{};
    st.enabled = (loaded_ && enabled_.load(std::memory_order_acquire)) ? 1U : 0U;
    st.global_scale = global_scale_.load(std::memory_order_acquire);
    st.layer_start = static_cast<uint32_t>(packed >> 32U);
    st.layer_end = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    st.layer_mask = layer_mask_;
    st.is_fp16 = (storage_dtype_ == StorageDtype::kFp16) ? 1U : 0U;
    st.mode = static_cast<uint32_t>(mode_.load(std::memory_order_acquire));
    return st;
  }

  [[nodiscard]] uint64_t active_cache_key() const noexcept {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return active_cache_key_locked();
  }

  [[nodiscard]] RuntimeStatus status() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    const uint64_t packed = layer_range_packed_.load(std::memory_order_acquire);
    RuntimeStatus st{};
    st.loaded = loaded_;
    st.enabled = enabled_.load(std::memory_order_acquire);
    st.global_scale = global_scale_.load(std::memory_order_acquire);
    st.layer_start = static_cast<uint32_t>(packed >> 32U);
    st.layer_end = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    st.storage_dtype = storage_dtype_;
    st.mode = static_cast<SteeringMode>(mode_.load(std::memory_order_acquire));
    st.vram_bytes = loaded_
                        ? ((storage_dtype_ == StorageDtype::kFp16) ? kFp16TableBytes : kFp32TableBytes)
                        : 0ULL;
    st.digest = active_cache_key_locked();
    st.vectors = vectors_;
    uint32_t count = 0U;
    for (uint32_t l = st.layer_start; l <= st.layer_end && l < kNumLayers; ++l) {
      if (((layer_mask_ >> l) & 1ULL) != 0ULL) ++count;
    }
    st.active_layers = (st.loaded && st.enabled) ? count : 0U;
    return st;
  }

  // Thread-safe snapshot copy under shared_lock (avoids dangling span across concurrent load()).
  [[nodiscard]] std::vector<float> host_table_f32_snapshot() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return dir_f32_;
  }
  [[nodiscard]] std::vector<float> host_table_f32() const { return host_table_f32_snapshot(); }

 private:
  [[nodiscard]] bool is_layer_active_locked(uint32_t layer_idx) const noexcept {
    if (!loaded_ || layer_idx >= kNumLayers) return false;
    if (!enabled_.load(std::memory_order_acquire)) return false;
    if (global_scale_.load(std::memory_order_acquire) == 0.0f) return false;
    const uint64_t packed = layer_range_packed_.load(std::memory_order_acquire);
    const uint32_t ls = static_cast<uint32_t>(packed >> 32U);
    const uint32_t le = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    if (layer_idx < ls || layer_idx > le) return false;
    return ((layer_mask_ >> layer_idx) & 1ULL) != 0ULL;
  }

  [[nodiscard]] uint64_t active_cache_key_locked() const noexcept {
    if (!loaded_ || !enabled_.load(std::memory_order_acquire)) return 0ULL;
    const float sc = global_scale_.load(std::memory_order_acquire);
    if (sc == 0.0f) return 0ULL;
    const uint64_t packed = layer_range_packed_.load(std::memory_order_acquire);
    const uint8_t m = mode_.load(std::memory_order_acquire);
    uint64_t h = digest_;
    h = detail::fnv1a_mix(h, &sc, sizeof(sc));
    h = detail::fnv1a_mix(h, &packed, sizeof(packed));
    h = detail::fnv1a_mix(h, &m, sizeof(m));
    return h;
  }

  void recompute_digest_locked() noexcept {
    uint64_t h = 14695981039346656037ULL;
    h = detail::fnv1a_mix(h, &layer_mask_, sizeof(layer_mask_));
    h = detail::fnv1a_mix(h, dir_f32_.data(), dir_f32_.size() * sizeof(float));
    digest_ = h;
  }

  [[nodiscard]] static bool load_single_gguf(const std::string& path,
                                             float weight,
                                             std::vector<float>& accum,
                                             LoadedVectorInfo& info,
                                             std::string& err) {
    strata::common::RoFileDescriptor fd;
    if (!fd.open(path)) {
      err = "failed to open control vector file: " + path;
      return false;
    }
    uint64_t fsize = 0ULL;
    if (!fd.file_size(fsize)) {
      err = "failed to stat control vector file: " + path;
      return false;
    }
    struct FileCloser {
      void operator()(std::FILE* f) const noexcept { if (f) std::fclose(f); }
    };
    std::unique_ptr<std::FILE, FileCloser> fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
      err = "failed to open control vector stream: " + path;
      return false;
    }
    strata::common::GgufCursor cur(fp.get(), fsize, strata::common::GgufCursorLimits{});
    strata::common::GgufHeader hdr{};
    if (!cur.read_header(hdr, &err)) return false;

    std::string arch;
    uint32_t alignment = strata::common::kGgufDefaultAlignment;
    for (uint64_t i = 0; i < hdr.kv_count; ++i) {
      std::string key;
      if (!cur.read_string(key, true, &err)) return false;
      uint32_t raw_type = 0U;
      if (!cur.read_u32(raw_type, &err)) return false;
      if (!strata::common::is_valid_gguf_value_type(raw_type)) {
        err = "invalid GGUF value type in control vector";
        return false;
      }
      const auto vtype = static_cast<strata::common::GgufValueType>(raw_type);
      if (key == "general.architecture" && vtype == strata::common::GgufValueType::String) {
        if (!cur.read_string(arch, true, &err)) return false;
      } else if (key == "controlvector.model_hint" && vtype == strata::common::GgufValueType::String) {
        if (!cur.read_string(info.model_hint, true, &err)) return false;
      } else if (key == "general.alignment" && vtype == strata::common::GgufValueType::Uint32) {
        if (!cur.read_u32(alignment, &err)) return false;
      } else {
        if (!cur.skip_value(raw_type, 0U, &err)) return false;
      }
    }

    if (arch != "controlvector") {
      err = "GGUF architecture is not controlvector: " + arch;
      return false;
    }
    if (alignment == 0U || (alignment & (alignment - 1U)) != 0U ||
        alignment > strata::common::kGgufMaxAlignment) {
      err = "invalid GGUF alignment in control vector";
      return false;
    }

    struct PendingTensor {
      uint32_t layer = 0;
      uint32_t ggml_type = 0;
      uint64_t rel_offset = 0;
    };
    if (hdr.tensor_count > 1024ULL) {
      err = "excessive tensor count in control vector GGUF";
      return false;
    }
    std::vector<PendingTensor> pending;
    pending.reserve(static_cast<std::size_t>(hdr.tensor_count));
    uint64_t seen_mask = 0ULL;

    for (uint64_t i = 0; i < hdr.tensor_count; ++i) {
      std::string tname;
      if (!cur.read_string(tname, false, &err)) return false;
      uint32_t n_dims = 0U;
      if (!cur.read_u32(n_dims, &err)) return false;
      if (n_dims > strata::common::kGgufMaxTensorDims) {
        err = "invalid tensor rank in control vector";
        return false;
      }
      uint64_t dim0 = 0ULL;
      for (uint32_t d = 0; d < n_dims; ++d) {
        uint64_t dv = 0ULL;
        if (!cur.read_u64(dv, &err)) return false;
        if (d == 0U) dim0 = dv;
      }
      uint32_t gtype = 0U;
      uint64_t rel_off = 0ULL;
      if (!cur.read_u32(gtype, &err) || !cur.read_u64(rel_off, &err)) return false;

      uint32_t layer_idx = 0U;
      if (detail::parse_direction_layer(tname, layer_idx)) {
        if (layer_idx >= kNumLayers) continue;
        if (((seen_mask >> layer_idx) & 1ULL) != 0ULL) {
          err = "duplicate control vector tensor for layer " + std::to_string(layer_idx);
          return false;
        }
        if (n_dims != 1U || dim0 != kHiddenSize) {
          err = "control vector tensor " + tname + " shape mismatch (expected [6656])";
          return false;
        }
        if (gtype != 0U && gtype != 1U) {
          err = "control vector tensor " + tname + " must be F32 (0) or F16 (1)";
          return false;
        }
        seen_mask |= (1ULL << layer_idx);
        pending.push_back(PendingTensor{layer_idx, gtype, rel_off});
      }
    }

    const int64_t cur_pos = detail::file_tell64(fp.get());
    if (cur_pos < 0) {
      err = "ftell failed on control vector GGUF";
      return false;
    }
    uint64_t data_off = 0ULL;
    if (!strata::common::align_up_u64_checked(static_cast<uint64_t>(cur_pos), alignment, data_off) ||
        data_off > fsize) {
      err = "control vector tensor data offset exceeds file size";
      return false;
    }

    std::vector<uint8_t> raw_buf(static_cast<std::size_t>(kHiddenSize) * sizeof(float));
    for (const auto& pt : pending) {
      const uint64_t elem_sz = (pt.ggml_type == 0U) ? sizeof(float) : sizeof(uint16_t);
      const uint64_t need = static_cast<uint64_t>(kHiddenSize) * elem_sz;
      if (pt.rel_offset > fsize - data_off || need > (fsize - data_off) - pt.rel_offset) {
        err = "control vector tensor payload out of bounds";
        return false;
      }
      const uint64_t abs_off = data_off + pt.rel_offset;
      if (!detail::file_seek64(fp.get(), abs_off) ||
          std::fread(raw_buf.data(), 1U, static_cast<std::size_t>(need), fp.get()) !=
              static_cast<std::size_t>(need)) {
        err = "failed reading control vector tensor payload";
        return false;
      }
      const std::size_t dst_base = static_cast<std::size_t>(pt.layer) * kHiddenSize;
      for (uint32_t i = 0; i < kHiddenSize; ++i) {
        float v = 0.0f;
        if (pt.ggml_type == 0U) {
          std::memcpy(&v, raw_buf.data() + static_cast<std::size_t>(i) * sizeof(float), sizeof(float));
        } else {
          uint16_t h = 0U;
          std::memcpy(&h, raw_buf.data() + static_cast<std::size_t>(i) * sizeof(uint16_t), sizeof(uint16_t));
          v = strata::quant::fp16_to_fp32(h);
        }
        if (!std::isfinite(v)) {
          err = "non-finite value in control vector payload";
          return false;
        }
        const float next_val = accum[dst_base + i] + weight * v;
        if (!std::isfinite(next_val)) {
          err = "control vector accumulation overflow";
          return false;
        }
        accum[dst_base + i] = next_val;
      }
      info.layer_mask |= (1ULL << pt.layer);
      ++info.layers_found;
    }

    return true;
  }

  mutable std::shared_mutex mu_;
  bool loaded_ = false;
  uint64_t layer_mask_ = 0ULL;
  uint64_t digest_ = 0ULL;
  StorageDtype storage_dtype_ = StorageDtype::kFp32;
  std::atomic<uint8_t> mode_{static_cast<uint8_t>(SteeringMode::kAdd)};
  std::atomic<bool> enabled_{false};
  std::atomic<float> global_scale_{1.0f};
  std::atomic<uint64_t> layer_range_packed_{detail::pack_layer_range(1U, kNumLayers - 1U)};
  std::vector<float> dir_f32_;
  std::vector<LoadedVectorInfo> vectors_;
};

}  // namespace strata::glimmer::cvec
