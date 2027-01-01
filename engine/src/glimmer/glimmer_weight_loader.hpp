#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Header-Only GGUF Weight Loader & Residency Mapper
//
// Directly reuses Strata GGUF wire & checked I/O primitives (read-only):
//   - strata/common/gguf_wire.hpp
//   - strata/common/checked_io.hpp
//
// Features:
//   - Overflow-safe compute_tensor_extent() validating dim[0] % qk == 0.
//   - RAII MappedGgufFile (Linux mmap PROT_READ/MAP_PRIVATE + posix_madvise,
//     safe non-POSIX fallback via RoFileDescriptor + host buffer).
//   - GlimmerModelWeightMap with strict duplicate/overlap/alignment/truncation
//     checks and apply_residency_plan() mapping 52L layers -> GPU/PinnedRAM.
//   - Supports Target Model, DFlash-2 Drafter, and mmproj Vision artifacts.
//   - SyntheticGgufBuilder for deterministic unit & E2E tests without 12 GB GGUF.
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_gguf_schema.hpp"
#include "glimmer_mckp_quant_dispatch.hpp"
#include "glimmer_memory_planner.hpp"

#include "strata/common/checked_io.hpp"
#include "strata/common/gguf_wire.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::glimmer::loader {

// Wave s11p65: default mlock ceiling for 32 GiB DDR5 desktop safety.
// Larger mappings or RLIMIT_MEMLOCK-constrained environments fall back to POSIX_MADV_WILLNEED.
inline constexpr uint64_t kDefaultMlockMaxBytes = 12ULL * 1024ULL * 1024ULL * 1024ULL;

// Default-OFF load-time experiment: ask the kernel to prefetch the mapped
// GGUF pages before the sequential weight upload starts.
[[nodiscard]] inline bool gguf_prefetch_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

// Start kernel readahead for a GGUF path without keeping a mapping or a file
// descriptor. Used to overlap drafter I/O with target model parsing/upload.
[[nodiscard]] inline bool gguf_prefetch_path(const std::string& path) noexcept {
#if defined(__linux__) && defined(POSIX_FADV_WILLNEED)
  strata::common::RoFileDescriptor fd;
  if (!fd.open(path)) return false;
  return ::posix_fadvise(fd.fd(), 0, 0, POSIX_FADV_WILLNEED) == 0;
#else
  (void)path;
  return false;
#endif
}

// Default-OFF load-time experiment: after weights are uploaded, release the
// read-only GGUF mapping and drop its clean page-cache pages. Serving never
// touches the mapped weights again, so the 15 GB host mapping is not kept
// resident for the process lifetime.
[[nodiscard]] inline bool gguf_drop_cache_enabled(const char* setting) noexcept {
  return setting != nullptr && std::string_view(setting) == "1";
}

enum class ArtifactKind : uint8_t {
  kTargetModel = 0,
  kDFlash2Drafter = 1,
  kMmprojVision = 2,
};

struct TensorExtent {
  uint64_t element_count = 0ULL;
  uint64_t byte_size = 0ULL;
  uint16_t qk = 0U;
  uint16_t block_bytes = 0U;
};

[[nodiscard]] inline bool compute_tensor_extent(
    uint32_t raw_ggml_type,
    std::span<const uint64_t> dims,
    TensorExtent& out,
    std::string* err = nullptr) noexcept {
  out = TensorExtent{};
  if (!mckp::is_supported_ggml_type(raw_ggml_type)) {
    if (err) *err = "unsupported ggml_type: " + std::to_string(raw_ggml_type);
    return false;
  }
  if (dims.empty() || dims.size() > strata::common::kGgufMaxTensorDims) {
    if (err) *err = "invalid tensor rank";
    return false;
  }
  const auto spec = mckp::quant_spec(static_cast<mckp::GgmlType>(raw_ggml_type));
  if (spec.qk == 0U || spec.block_bytes == 0U) {
    if (err) *err = "invalid quant block spec";
    return false;
  }
  if (dims[0] == 0ULL || (dims[0] % static_cast<uint64_t>(spec.qk)) != 0ULL) {
    if (err) *err = "innermost tensor dim[0] must be a positive multiple of qk";
    return false;
  }

  uint64_t rows = 1ULL;
  for (size_t i = 1; i < dims.size(); ++i) {
    if (dims[i] == 0ULL) {
      if (err) *err = "tensor dimension must be positive";
      return false;
    }
    uint64_t next_rows = 0ULL;
    if (!strata::common::checked_mul_u64(rows, dims[i], next_rows)) {
      if (err) *err = "tensor row count overflow";
      return false;
    }
    rows = next_rows;
  }

  uint64_t elems = 0ULL;
  if (!strata::common::checked_mul_u64(dims[0], rows, elems)) {
    if (err) *err = "tensor element count overflow";
    return false;
  }

  const uint64_t blocks_per_row = dims[0] / static_cast<uint64_t>(spec.qk);
  uint64_t row_bytes = 0ULL;
  if (!strata::common::checked_mul_u64(blocks_per_row, static_cast<uint64_t>(spec.block_bytes),
                                       row_bytes)) {
    if (err) *err = "tensor row_bytes overflow";
    return false;
  }

  uint64_t total_bytes = 0ULL;
  if (!strata::common::checked_mul_u64(row_bytes, rows, total_bytes)) {
    if (err) *err = "tensor total_bytes overflow";
    return false;
  }

  out.element_count = elems;
  out.byte_size = total_bytes;
  out.qk = spec.qk;
  out.block_bytes = spec.block_bytes;
  return true;
}

// ============================================================================
// RAII Read-Only Memory-Mapped GGUF File (Linux mmap + madvise)
// ============================================================================
class MappedGgufFile {
 public:
  MappedGgufFile() = default;
  ~MappedGgufFile() { close(); }

  MappedGgufFile(const MappedGgufFile&) = delete;
  MappedGgufFile& operator=(const MappedGgufFile&) = delete;

  MappedGgufFile(MappedGgufFile&& other) noexcept { move_from(std::move(other)); }
  MappedGgufFile& operator=(MappedGgufFile&& other) noexcept {
    if (this != &other) {
      close();
      move_from(std::move(other));
    }
    return *this;
  }

  [[nodiscard]] bool open(const std::string& path,
                          bool sequential_hint = true,
                          std::string* err = nullptr,
                          bool mlock_weights = false,
                          size_t mlock_max_bytes = static_cast<size_t>(kDefaultMlockMaxBytes)) {
    close();
    path_ = path;
#if defined(__unix__) || defined(__APPLE__)
    strata::common::RoFileDescriptor fd;
    if (!fd.open(path)) {
      if (err) *err = "failed to open GGUF file: " + path;
      return false;
    }
    uint64_t size = 0;
    if (!fd.file_size(size) || !size || size > std::numeric_limits<size_t>::max()) {
      if (err) *err = "failed to stat GGUF file or file is empty: " + path;
      return false;
    }
    const size_t sz = static_cast<size_t>(size);
    void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd.fd(), 0);
    if (ptr == MAP_FAILED) {
      if (err) *err = "mmap failed for GGUF file: " + path;
      return false;
    }
#if defined(POSIX_MADV_SEQUENTIAL) && defined(POSIX_MADV_RANDOM)
    (void)::posix_madvise(ptr, sz, sequential_hint ? POSIX_MADV_SEQUENTIAL : POSIX_MADV_RANDOM);
#else
    (void)sequential_hint;
#endif
    mlocked_ = false;
    if (mlock_weights) {
      // mlock itself faults in pages; do not issue an extra whole-file
      // WILLNEED before checking the host limit. Explicit prefetch remains
      // a separate, user-controlled option.
      // Wave s11p65: guard mlock against 32 GiB DDR5 pressure and RLIMIT_MEMLOCK.
      bool allow_mlock = (sz <= mlock_max_bytes);
#if defined(RLIMIT_MEMLOCK)
      if (allow_mlock) {
        struct rlimit rl{};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
          allow_mlock = (sz <= static_cast<size_t>(rl.rlim_cur));
        }
      }
#endif
      if (allow_mlock && ::mlock(ptr, sz) == 0) {
        mlocked_ = true;
      }
    }
    mapped_ptr_ = static_cast<const uint8_t*>(ptr);
    mapped_size_ = sz;
    using_mmap_ = true;
    mapped_fd_ = std::move(fd);
    return true;
#else
    (void)sequential_hint;
    (void)mlock_weights;
    (void)mlock_max_bytes;
    strata::common::RoFileDescriptor fd;
    if (!fd.open(path)) {
      if (err) *err = "failed to open GGUF file: " + path;
      return false;
    }
    uint64_t sz = 0ULL;
    if (!fd.size_bytes(sz) || sz == 0ULL ||
        sz > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      if (err) *err = "invalid GGUF file size: " + path;
      return false;
    }
    owned_buf_.resize(static_cast<size_t>(sz));
    if (!fd.read_exact_at(0ULL, owned_buf_.data(), owned_buf_.size())) {
      owned_buf_.clear();
      if (err) *err = "failed to read GGUF file: " + path;
      return false;
    }
    mapped_ptr_ = owned_buf_.data();
    mapped_size_ = owned_buf_.size();
    using_mmap_ = false;
    return true;
#endif
  }

  void open_from_memory(std::vector<uint8_t> bytes, std::string virtual_path = "<memory>") {
    close();
    path_ = std::move(virtual_path);
    owned_buf_ = std::move(bytes);
    mapped_ptr_ = owned_buf_.empty() ? nullptr : owned_buf_.data();
    mapped_size_ = owned_buf_.size();
    using_mmap_ = false;
  }

  void close() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    if (using_mmap_ && mapped_ptr_ != nullptr && mapped_size_ > 0U) {
      if (mlocked_) {
        (void)::munlock(const_cast<uint8_t*>(mapped_ptr_), mapped_size_);
      }
      ::munmap(const_cast<uint8_t*>(mapped_ptr_), mapped_size_);
    }
#endif
    mapped_fd_.close();
    mapped_ptr_ = nullptr;
    mapped_size_ = 0U;
    using_mmap_ = false;
    mlocked_ = false;
    owned_buf_.clear();
    path_.clear();
  }

  [[nodiscard]] bool is_open() const noexcept { return mapped_ptr_ != nullptr && mapped_size_ > 0U; }
  // Best-effort page-cache readahead for the current read-only mapping.
  [[nodiscard]] bool prefetch_willneed() const noexcept {
#if (defined(__unix__) || defined(__APPLE__)) && defined(POSIX_MADV_WILLNEED)
    if (using_mmap_ && mapped_ptr_ != nullptr && mapped_size_ > 0U) {
      return ::posix_madvise(const_cast<uint8_t*>(mapped_ptr_), mapped_size_,
                             POSIX_MADV_WILLNEED) == 0;
    }
#endif
    return false;
  }
  [[nodiscard]] const uint8_t* data() const noexcept { return mapped_ptr_; }
  [[nodiscard]] size_t size() const noexcept { return mapped_size_; }
  [[nodiscard]] std::span<const uint8_t> bytes() const noexcept {
    return {mapped_ptr_, mapped_size_};
  }
  [[nodiscard]] const std::string& path() const noexcept { return path_; }

  // Best-effort drop of the file's clean page-cache pages. The mapping stays
  // readable (subsequent accesses fault from the file again).
  [[nodiscard]] bool drop_page_cache() const noexcept {
#if defined(__linux__)
    return using_mmap_ && mapped_fd_.valid() &&
           ::posix_fadvise(mapped_fd_.fd(), 0, 0, POSIX_FADV_DONTNEED) == 0;
#else
    return false;
#endif
  }

 private:
  void move_from(MappedGgufFile&& other) noexcept {
    path_ = std::move(other.path_);
    mapped_fd_ = std::move(other.mapped_fd_);
    owned_buf_ = std::move(other.owned_buf_);
    mlocked_ = other.mlocked_;
    other.mlocked_ = false;
    mapped_ptr_ = other.mapped_ptr_;
    mapped_size_ = other.mapped_size_;
    using_mmap_ = other.using_mmap_;
    other.mapped_ptr_ = nullptr;
    other.mapped_size_ = 0U;
    other.using_mmap_ = false;
  }

  std::string path_;
  strata::common::RoFileDescriptor mapped_fd_;
  std::vector<uint8_t> owned_buf_;
  const uint8_t* mapped_ptr_ = nullptr;
  size_t mapped_size_ = 0U;
  bool using_mmap_ = false;
  bool mlocked_ = false;
};

// ============================================================================
// Loaded Tensor Slice & Residency Assignment
// ============================================================================
struct LoadedTensorView {
  std::string name;
  GlimmerTensorRole role = GlimmerTensorRole::kUnknown;
  int32_t layer_idx = -1;
  mckp::GgmlType ggml_type = mckp::GgmlType::kF32;
  std::vector<uint64_t> dims;
  uint64_t file_offset = 0ULL;
  uint64_t byte_size = 0ULL;
  const uint8_t* host_ptr = nullptr;
  mem::Residency residency = mem::Residency::kGpuVram;

  [[nodiscard]] std::span<const uint8_t> payload() const noexcept {
    return {host_ptr, static_cast<size_t>(byte_size)};
  }
};

struct GlimmerModelWeightMap {
  ArtifactKind kind = ArtifactKind::kTargetModel;
  GlimmerGgufSummary summary{};
  MappedGgufFile file;
  std::vector<LoadedTensorView> tensors;
  struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view s) const noexcept {
      return std::hash<std::string_view>{}(s);
    }
  };
  std::unordered_map<std::string, size_t, StringHash, std::equal_to<>> by_name;
  uint64_t total_tensor_bytes = 0ULL;
  uint64_t gpu_assigned_bytes = 0ULL;
  uint64_t host_assigned_bytes = 0ULL;

  [[nodiscard]] const LoadedTensorView* find(std::string_view name) const noexcept {
    auto it = by_name.find(name);
    if (it == by_name.end()) return nullptr;
    return &tensors[it->second];
  }

  [[nodiscard]] bool load_from_mapped(MappedGgufFile&& mapped,
                                      ArtifactKind artifact_kind,
                                      std::string& err,
                                      bool inspect_from_mapping = false) {
    if (!mapped.is_open()) {
      err = "cannot load weight map from unopened MappedGgufFile";
      return false;
    }

    GlimmerGgufSummary parsed{};
    // Always validate the bytes of the actual mapping. Reopening an
    // identically-named replacement can pair unrelated metadata and weights.
    // The legacy flag is accepted for CLI compatibility; both arms now use
    // the safe mapping path.
    (void)inspect_from_mapping;
    const bool inspected = inspect_glimmer_gguf_bytes(mapped.bytes(), parsed, err);
    if (!inspected) {
      return false;
    }

    const uint64_t data_base = parsed.tensor_data_offset;
    const uint64_t file_sz = static_cast<uint64_t>(mapped.size());

    struct RangeCheck {
      uint64_t start;
      size_t idx;
    };
    bool ordered = true;
    uint64_t last_start=0;
    std::vector<LoadedTensorView> staged_tensors;
    std::unordered_map<std::string, size_t, StringHash, std::equal_to<>> staged_by_name;
    uint64_t staged_total_bytes = 0ULL;
    staged_tensors.reserve(parsed.tensors.size());
    staged_by_name.reserve(parsed.tensors.size());

    for (size_t i = 0; i < parsed.tensors.size(); ++i) {
      const auto& t = parsed.tensors[i];
      if (!staged_by_name.emplace(t.name,staged_tensors.size()).second) {
        err = "duplicate tensor name in GGUF: " + t.name;
        return false;
      }

      TensorExtent ext{};
      if (!compute_tensor_extent(t.ggml_type, t.dims, ext, &err)) {
        err = "tensor " + t.name + ": " + err;
        return false;
      }

      if (parsed.alignment > 0U && (t.data_offset % parsed.alignment) != 0ULL) {
        err = "tensor " + t.name + " offset not aligned to GGUF alignment";
        return false;
      }

      uint64_t abs_off = 0ULL;
      uint64_t abs_end = 0ULL;
      if (!strata::common::checked_add_u64(data_base, t.data_offset, abs_off) ||
          !strata::common::checked_add_u64(abs_off, ext.byte_size, abs_end) ||
          abs_end > file_sz) {
        err = "tensor payload exceeds GGUF file bounds: " + t.name;
        return false;
      }

      uint64_t next_total = 0ULL;
      if (!strata::common::checked_add_u64(staged_total_bytes, ext.byte_size, next_total)) {
        err = "total tensor bytes overflow";
        return false;
      }
      staged_total_bytes = next_total;

      LoadedTensorView view{};
      view.name = t.name;
      view.role = t.role;
      view.layer_idx = t.layer_idx;
      view.ggml_type = static_cast<mckp::GgmlType>(t.ggml_type);
      view.dims = t.dims;
      view.file_offset = abs_off;
      view.byte_size = ext.byte_size;
      view.host_ptr = mapped.data() + static_cast<size_t>(abs_off);
      view.residency = (artifact_kind == ArtifactKind::kMmprojVision)
                           ? mem::Residency::kPinnedHostRam
                           : mem::Residency::kGpuVram;

      if (!staged_tensors.empty() && abs_off < last_start) ordered = false;
      last_start = abs_off;
      staged_tensors.push_back(std::move(view));
    }

    // Sorted physical directories are usual: avoid the second range
    // vector and sort entirely on this path. Preserve the sorted fallback.
    const auto overlap = [&](size_t a, size_t b) {
      const auto& first=staged_tensors[a]; const auto& second=staged_tensors[b];
      if (second.file_offset >= first.file_offset + first.byte_size) return false;
      err = "overlapping tensor payloads between " + first.name + " and " + second.name;
      return true;
    };
    if (ordered) {
      for (size_t i=1;i<staged_tensors.size();++i) if (overlap(i-1,i)) return false;
    } else {
      std::vector<RangeCheck> ranges;
      ranges.reserve(staged_tensors.size());
      for (size_t i=0;i<staged_tensors.size();++i) {
        const auto& t=staged_tensors[i];
        ranges.push_back({t.file_offset,i});
      }
      std::sort(ranges.begin(), ranges.end(),
                [](const RangeCheck& a, const RangeCheck& b) { return a.start < b.start; });
      for (size_t i=1;i<ranges.size();++i)
        if (overlap(ranges[i-1].idx,ranges[i].idx)) return false;
    }

    // Wave s11p55: commit atomically only after full validation succeeds.
    kind = artifact_kind;
    file = std::move(mapped);
    summary = std::move(parsed);
    tensors = std::move(staged_tensors);
    by_name = std::move(staged_by_name);
    total_tensor_bytes = staged_total_bytes;
    recompute_residency_totals();
    return true;
  }

  [[nodiscard]] bool load_file(const std::string& path,
                               ArtifactKind artifact_kind,
                               std::string& err,
                               bool inspect_from_mapping = false) {
    MappedGgufFile mapped;
    if (!mapped.open(path, true, &err)) return false;
    return load_from_mapped(std::move(mapped), artifact_kind, err, inspect_from_mapping);
  }

  void apply_residency_plan(const mem::ResidencyPlan& plan) noexcept {
    for (auto& t : tensors) {
      if (kind == ArtifactKind::kMmprojVision) {
        t.residency = plan.resolved_vision;
      } else if (kind == ArtifactKind::kDFlash2Drafter) {
        t.residency = mem::Residency::kGpuVram;
      } else if (t.layer_idx >= 0) {
        t.residency = (static_cast<uint32_t>(t.layer_idx) < plan.gpu_layers)
                          ? mem::Residency::kGpuVram
                          : mem::Residency::kPinnedHostRam;
      } else if (t.name == "token_embd.weight" &&
                 plan.resolved_token_embd == mem::Residency::kPinnedHostRam) {
        // Wave s11p58: CPU-resident token_embd stays in pinned host RAM (0 B GPU VRAM).
        t.residency = mem::Residency::kPinnedHostRam;
      } else {
        // Embeddings, output_norm, and lm_head stay resident on GPU when any GPU layers exist.
        t.residency = (plan.gpu_layers > 0U) ? mem::Residency::kGpuVram
                                             : mem::Residency::kPinnedHostRam;
      }
    }
    recompute_residency_totals();
  }

 private:
  void recompute_residency_totals() noexcept {
    gpu_assigned_bytes = 0ULL;
    host_assigned_bytes = 0ULL;
    for (const auto& t : tensors) {
      if (t.residency == mem::Residency::kGpuVram) {
        uint64_t next = 0ULL;
        gpu_assigned_bytes = strata::common::checked_add_u64(gpu_assigned_bytes, t.byte_size, next)
                                 ? next
                                 : std::numeric_limits<uint64_t>::max();
      } else if (t.residency == mem::Residency::kPinnedHostRam) {
        uint64_t next = 0ULL;
        host_assigned_bytes = strata::common::checked_add_u64(host_assigned_bytes, t.byte_size, next)
                                  ? next
                                  : std::numeric_limits<uint64_t>::max();
      }
    }
  }
};

// ============================================================================
// SyntheticGgufBuilder — Deterministic In-Memory GGUF v3 Builder for Tests
// ============================================================================
class SyntheticGgufBuilder {
 public:
  explicit SyntheticGgufBuilder(uint32_t alignment = 32U) : alignment_(alignment) {}

  void add_kv_string(std::string key, std::string val) {
    kv_entries_.push_back(KvEntry{std::move(key), strata::common::GgufValueType::String,
                                  std::move(val), 0U});
  }

  void add_kv_u32(std::string key, uint32_t val) {
    kv_entries_.push_back(KvEntry{std::move(key), strata::common::GgufValueType::Uint32,
                                  {}, val});
  }

  void add_kv_bool_array(std::string key, const std::vector<uint8_t>& values) {
    kv_entries_.push_back(KvEntry{std::move(key), strata::common::GgufValueType::Array,
        static_cast<uint32_t>(strata::common::GgufValueType::Bool),
        static_cast<uint64_t>(values.size()), values});
  }

  void add_kv_u32_array(std::string key, const std::vector<uint32_t>& values) {
    std::vector<uint8_t> bytes(values.size() * sizeof(uint32_t));
    if (!values.empty()) {
      std::memcpy(bytes.data(), values.data(), bytes.size());
    }
    kv_entries_.push_back(KvEntry{std::move(key), strata::common::GgufValueType::Array,
        static_cast<uint32_t>(strata::common::GgufValueType::Uint32),
        static_cast<uint64_t>(values.size()), std::move(bytes)});
  }

  void add_tensor(std::string name,
                  mckp::GgmlType ggml_type,
                  std::vector<uint64_t> dims,
                  std::vector<uint8_t> payload) {
    tensors_.push_back(TensorEntry{std::move(name), static_cast<uint32_t>(ggml_type),
                                   std::move(dims), std::move(payload)});
  }

  [[nodiscard]] std::vector<uint8_t> build() const {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
      uint8_t b[4];
      std::memcpy(b, &v, 4);
      out.insert(out.end(), b, b + 4);
    };
    auto push_u64 = [&](uint64_t v) {
      uint8_t b[8];
      std::memcpy(b, &v, 8);
      out.insert(out.end(), b, b + 8);
    };
    auto push_str = [&](std::string_view s) {
      push_u64(static_cast<uint64_t>(s.size()));
      out.insert(out.end(), s.begin(), s.end());
    };

    // Header
    out.reserve(256U);
    out.push_back('G'); out.push_back('G'); out.push_back('U'); out.push_back('F');
    push_u32(3U);
    push_u64(static_cast<uint64_t>(tensors_.size()));
    push_u64(static_cast<uint64_t>(kv_entries_.size()));

    // KV metadata
    for (const auto& kv : kv_entries_) {
      push_str(kv.key);
      push_u32(static_cast<uint32_t>(kv.type));
      if (kv.type == strata::common::GgufValueType::String) {
        push_str(kv.str_val);
      } else if (kv.type == strata::common::GgufValueType::Uint32) {
        push_u32(kv.u32_val);
      } else if (kv.type == strata::common::GgufValueType::Array) {
        push_u32(kv.array_elem_type);
        push_u64(kv.array_count);
        out.insert(out.end(), kv.array_bytes.begin(), kv.array_bytes.end());
      }
    }

    // Compute aligned relative tensor offsets
    std::vector<uint64_t> rel_offsets;
    rel_offsets.reserve(tensors_.size());
    uint64_t rel_cur = 0ULL;
    for (const auto& t : tensors_) {
      const uint64_t rem = (alignment_ > 0U) ? (rel_cur % alignment_) : 0ULL;
      if (rem != 0ULL) rel_cur += (alignment_ - rem);
      rel_offsets.push_back(rel_cur);
      rel_cur += static_cast<uint64_t>(t.payload.size());
    }

    // Tensor info table
    for (size_t i = 0; i < tensors_.size(); ++i) {
      const auto& t = tensors_[i];
      push_str(t.name);
      push_u32(static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) push_u64(d);
      push_u32(t.ggml_type);
      push_u64(rel_offsets[i]);
    }

    // Pad header to alignment
    if (alignment_ > 0U) {
      const size_t rem = out.size() % alignment_;
      if (rem != 0U) out.insert(out.end(), alignment_ - rem, 0U);
    }
    const size_t data_base = out.size();
    out.resize(data_base + static_cast<size_t>(rel_cur), 0U);
    for (size_t i = 0; i < tensors_.size(); ++i) {
      const auto& t = tensors_[i];
      if (!t.payload.empty()) {
        std::memcpy(out.data() + data_base + static_cast<size_t>(rel_offsets[i]),
                    t.payload.data(), t.payload.size());
      }
    }
    return out;
  }

 private:
  struct KvEntry {
    std::string key;
    strata::common::GgufValueType type;
    std::string str_val;
    uint32_t u32_val = 0U;
    uint32_t array_elem_type = 0U;
    uint64_t array_count = 0U;
    std::vector<uint8_t> array_bytes;
    KvEntry() = default;
    KvEntry(std::string k, strata::common::GgufValueType t, std::string s, uint32_t u)
        : key(std::move(k)), type(t), str_val(std::move(s)), u32_val(u) {}
    KvEntry(std::string k, strata::common::GgufValueType t, uint32_t et,
            uint64_t cnt, std::vector<uint8_t> bytes)
        : key(std::move(k)), type(t), array_elem_type(et), array_count(cnt),
          array_bytes(std::move(bytes)) {}
  };
  struct TensorEntry {
    std::string name;
    uint32_t ggml_type = 0U;
    std::vector<uint64_t> dims;
    std::vector<uint8_t> payload;
  };

  uint32_t alignment_ = 32U;
  std::vector<KvEntry> kv_entries_;
  std::vector<TensorEntry> tensors_;
};

}  // namespace strata::glimmer::loader
