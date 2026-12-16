#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace strata::kernels::r20_gdn {

// ---------------------------------------------------------------------------
// R20 Lane 01: GDN 30-Layer Compact Decode Slab & Lifetime Split Contract
// Track A Exact (Delta-KLD = 0.0) | Target: RX 7800 XT (gfx1101, ROCm 10.2)
//
// Hard invariants:
//   - Zero cached or raw environment-variable reads (explicit config struct only)
//   - Default-OFF explicit configuration struct (`enabled = false`)
//   - `alignas(16)` on all LDS/shared staging structs
// ---------------------------------------------------------------------------

inline constexpr std::size_t kQ8BlockElements = 32;
inline constexpr std::size_t kQ8BlockBytes = 34;     // 2 B FP16 scale + 32 B int8 quants
inline constexpr std::size_t kBf16ElementBytes = 2;  // 2 B BF16
inline constexpr std::size_t kBf16BlockBytes = kQ8BlockElements * kBf16ElementBytes;  // 64 B

inline constexpr std::uint32_t kDefaultGdnLayerCount = 30;
inline constexpr std::size_t kGdnProjectionCount = 3;

// Exact R18 post-HC GDN 30-layer decode bandwidth reference figures.
inline constexpr std::uint64_t kR18Gdn30LayerBf16Bytes = 641'138'688ULL;
inline constexpr std::uint64_t kR20Gdn30LayerQ8Bytes =
    (kR18Gdn30LayerBf16Bytes / kBf16BlockBytes) * kQ8BlockBytes;  // 340,604,928 B/token
inline constexpr std::uint64_t kR20Gdn30LayerSavedBytes =
    kR18Gdn30LayerBf16Bytes - kR20Gdn30LayerQ8Bytes;              // 300,533,760 B/token

static_assert(kR18Gdn30LayerBf16Bytes % kBf16BlockBytes == 0,
              "R18 GDN BF16 baseline must be a multiple of 64-byte Q8_0 block size");
static_assert(kR20Gdn30LayerQ8Bytes == 340'604'928ULL);
static_assert(kR20Gdn30LayerSavedBytes == 300'533'760ULL);

enum class GdnProjectionKind : std::uint8_t {
  InProjQkvz = 0,
  InProjBa = 1,
  OutProj = 2,
};

enum class ExecutionPhase : std::uint8_t {
  Decode = 0,
  Prefill = 1,
};

enum class AdmissionStatus : std::uint8_t {
  Ok = 0,
  DisabledByConfig = 1,
  ShapeMismatch = 2,
  NonFiniteScale = 3,
  BitMismatch = 4,
};

// Explicit default-OFF runtime configuration. Caller populates this from parsed
// CLI/settings; this header never queries process environment variables.
struct GdnCompactDecodeConfig {
  bool enabled = false;                    // Default OFF until RX 7800 XT A/B passes
  bool strict_bit_exact_admission = true;  // Reject any single-bit BF16 mismatch
  bool reject_nonfinite_scales = true;     // Reject FP16 NaN / +/-Inf scales
  bool enable_prefill_scoped_tile = true;  // Single scoped BF16 tile per layer in prefill
  std::uint32_t prefill_tile_rows = 128;   // Max rows materialized in prefill scratch tile
  std::uint32_t expected_gdn_layers = kDefaultGdnLayerCount;
};

// Standard GGUF Q8_0 block: 2-byte IEEE 754 binary16 scale + 32 int8 quants.
struct Q8_0Block {
  std::uint16_t d_fp16 = 0;
  std::array<std::int8_t, kQ8BlockElements> qs{};
};
static_assert(sizeof(Q8_0Block) == kQ8BlockBytes, "Q8_0Block must be packed to 34 bytes");
static_assert(alignof(Q8_0Block) == 2, "Q8_0Block must be 2-byte aligned");

// RDNA3 Wave32 LDS/shared staging structs — strictly 16-byte aligned.
struct alignas(16) GdnCompactLdsTileHeader {
  std::uint32_t layer_idx = 0;
  std::uint32_t row_begin = 0;
  std::uint32_t row_count = 0;
  std::uint32_t cols = 0;
};
static_assert(alignof(GdnCompactLdsTileHeader) == 16);
static_assert(sizeof(GdnCompactLdsTileHeader) == 16);

struct alignas(16) GdnQ8BlockLdsStaging {
  std::array<std::int8_t, kQ8BlockElements> qs{};
  float scale_fp32 = 0.0f;
  std::array<std::uint32_t, 3> pad{};
};
static_assert(alignof(GdnQ8BlockLdsStaging) == 16);
static_assert(sizeof(GdnQ8BlockLdsStaging) == 48);

// ---------------------------------------------------------------------------
// Exact IEEE 754 FP16 -> FP32 and FP32 -> BF16 (Round-to-Nearest-Even)
//
// Exactness property (zero double-rounding):
//   Every finite binary16 value has an 11-bit significand and exponent in
//   [-24, 15]. Every int8 value has an 8-bit magnitude in [0, 128].
//   Their exact real product has at most 11 + 8 = 19 <= 24 bits of significand
//   and magnitude in {0} U [2^-24, 65504 * 128], strictly inside binary32's
//   normal range [2^-126, 2^128). Therefore:
//     float prod = fp16_to_fp32(d_fp16) * static_cast<float>(q);
//   is mathematically exact, and `fp32_to_bf16_rne(prod)` performs single-step
//   IEEE 754 round-to-nearest-even to BF16.
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr bool fp16_is_finite(std::uint16_t h) noexcept {
  return (h & 0x7C00u) != 0x7C00u;
}

[[nodiscard]] constexpr bool fp16_is_inf(std::uint16_t h) noexcept {
  return (h & 0x7FFFu) == 0x7C00u;
}

[[nodiscard]] constexpr bool fp16_is_nan(std::uint16_t h) noexcept {
  return ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
}

[[nodiscard]] inline float fp16_to_fp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = static_cast<std::uint32_t>((h >> 10) & 0x1Fu);
  const std::uint32_t mant = static_cast<std::uint32_t>(h & 0x03FFu);

  std::uint32_t f32_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      f32_bits = sign;
    } else {
      std::uint32_t m = mant;
      std::uint32_t e = 127u - 14u;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      f32_bits = sign | (e << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    if (mant == 0u) {
      f32_bits = sign | 0x7F800000u;
    } else {
      f32_bits = sign | 0x7FC00000u | (mant << 13);
    }
  } else {
    f32_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  return std::bit_cast<float>(f32_bits);
}

[[nodiscard]] inline std::uint16_t fp32_to_bf16_rne(float f) noexcept {
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(f);
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    // Preserve sign and quiet the NaN.
    return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (bits >> 16) & 1u;
  const std::uint32_t rounding_bias = 0x00007FFFu + lsb;
  return static_cast<std::uint16_t>((bits + rounding_bias) >> 16);
}

[[nodiscard]] inline std::uint16_t q8_0_element_to_bf16_rne(
    std::uint16_t d_fp16,
    std::int8_t q) noexcept {
  const float scale = fp16_to_fp32(d_fp16);
  const float prod = scale * static_cast<float>(q);
  return fp32_to_bf16_rne(prod);
}

inline void dequantize_q8_0_block_to_bf16_rne(
    const Q8_0Block& block,
    std::span<std::uint16_t, kQ8BlockElements> out_bf16) noexcept {
  const float scale = fp16_to_fp32(block.d_fp16);
  for (std::size_t i = 0; i < kQ8BlockElements; ++i) {
    out_bf16[i] = fp32_to_bf16_rne(scale * static_cast<float>(block.qs[i]));
  }
}

// ---------------------------------------------------------------------------
// Descriptor & Exact Logical Byte Accounting
// ---------------------------------------------------------------------------

struct GdnProjectionDesc {
  std::uint32_t layer_idx = 0;
  GdnProjectionKind kind = GdnProjectionKind::InProjQkvz;
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
  std::size_t q8_block_offset = 0;
  std::size_t bf16_elem_offset = 0;

  [[nodiscard]] constexpr bool has_valid_shape() const noexcept {
    return rows > 0 && cols > 0 && (cols % kQ8BlockElements == 0);
  }

  [[nodiscard]] constexpr std::uint64_t num_elements() const noexcept {
    return static_cast<std::uint64_t>(rows) * static_cast<std::uint64_t>(cols);
  }

  [[nodiscard]] constexpr std::uint64_t num_blocks() const noexcept {
    return num_elements() / kQ8BlockElements;
  }

  [[nodiscard]] constexpr std::uint64_t bf16_bytes() const noexcept {
    return num_elements() * kBf16ElementBytes;
  }

  [[nodiscard]] constexpr std::uint64_t q8_bytes() const noexcept {
    return num_blocks() * kQ8BlockBytes;
  }

  [[nodiscard]] constexpr std::uint64_t saved_bytes() const noexcept {
    return bf16_bytes() - q8_bytes();
  }
};

struct GdnCompactByteAccounting {
  std::uint64_t total_elements = 0;
  std::uint64_t total_blocks = 0;
  std::uint64_t bf16_decode_bytes = 0;
  std::uint64_t q8_decode_bytes = 0;
  std::uint64_t saved_decode_bytes = 0;
  std::uint64_t prefill_tile_scratch_bytes = 0;
  double reduction_fraction = 0.0;

  [[nodiscard]] static constexpr GdnCompactByteAccounting from_bf16_baseline_bytes(
      std::uint64_t bf16_bytes,
      std::uint64_t prefill_scratch_bytes = 0) noexcept {
    GdnCompactByteAccounting acc{};
    acc.bf16_decode_bytes = bf16_bytes;
    acc.total_elements = bf16_bytes / kBf16ElementBytes;
    acc.total_blocks = bf16_bytes / kBf16BlockBytes;
    acc.q8_decode_bytes = acc.total_blocks * kQ8BlockBytes;
    acc.saved_decode_bytes = acc.bf16_decode_bytes - acc.q8_decode_bytes;
    acc.prefill_tile_scratch_bytes = prefill_scratch_bytes;
    acc.reduction_fraction = (acc.bf16_decode_bytes > 0)
                                 ? static_cast<double>(acc.saved_decode_bytes) /
                                       static_cast<double>(acc.bf16_decode_bytes)
                                 : 0.0;
    return acc;
  }

  [[nodiscard]] static inline GdnCompactByteAccounting from_descriptors(
      std::span<const GdnProjectionDesc> descriptors,
      std::uint32_t prefill_tile_rows = 128) noexcept {
    GdnCompactByteAccounting acc{};
    std::uint32_t max_cols = 0;
    for (const auto& d : descriptors) {
      acc.total_elements += d.num_elements();
      acc.total_blocks += d.num_blocks();
      acc.bf16_decode_bytes += d.bf16_bytes();
      acc.q8_decode_bytes += d.q8_bytes();
      max_cols = std::max(max_cols, d.cols);
    }
    acc.saved_decode_bytes = acc.bf16_decode_bytes - acc.q8_decode_bytes;
    acc.prefill_tile_scratch_bytes =
        static_cast<std::uint64_t>(prefill_tile_rows) *
        static_cast<std::uint64_t>(max_cols) * kBf16ElementBytes;
    acc.reduction_fraction = (acc.bf16_decode_bytes > 0)
                                 ? static_cast<double>(acc.saved_decode_bytes) /
                                       static_cast<double>(acc.bf16_decode_bytes)
                                 : 0.0;
    return acc;
  }
};

struct AdmissionReport {
  AdmissionStatus status = AdmissionStatus::DisabledByConfig;
  std::uint32_t failing_layer = 0;
  GdnProjectionKind failing_projection = GdnProjectionKind::InProjQkvz;
  std::uint64_t failing_block_index = 0;
  std::uint64_t failing_element_index = 0;
  std::uint16_t expected_bf16_bits = 0;
  std::uint16_t actual_bf16_bits = 0;
  std::uint16_t failing_scale_fp16 = 0;
  std::uint64_t verified_blocks = 0;
  std::uint64_t verified_elements = 0;
  GdnCompactByteAccounting accounting{};

  [[nodiscard]] constexpr bool ok() const noexcept {
    return status == AdmissionStatus::Ok;
  }
};

// Published read-only decode view pointing directly into the compact Q8_0 slab.
struct GdnDecodeProjectionView {
  std::uint32_t layer_idx = 0;
  GdnProjectionKind kind = GdnProjectionKind::InProjQkvz;
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
  std::span<const Q8_0Block> q8_blocks{};

  [[nodiscard]] constexpr std::uint32_t blocks_per_row() const noexcept {
    return cols / static_cast<std::uint32_t>(kQ8BlockElements);
  }
};

// ---------------------------------------------------------------------------
// Compact Decode Slab with Strict Admission & Atomic Publication/Rollback
// ---------------------------------------------------------------------------

class GdnCompactDecodeSlab {
 public:
  GdnCompactDecodeSlab() = default;

  [[nodiscard]] bool is_published() const noexcept { return published_; }

  [[nodiscard]] std::uint32_t num_layers() const noexcept {
    return published_ ? num_layers_ : 0u;
  }

  [[nodiscard]] const GdnCompactByteAccounting& accounting() const noexcept {
    return accounting_;
  }

  // Unpublishes all pointers immediately (safe rollback).
  void rollback() noexcept {
    published_ = false;
    num_layers_ = 0;
    published_slab_ = {};
    published_descs_.clear();
    lookup_index_.clear();
    accounting_ = {};
  }

  // Validates shapes, FP16 scale finiteness, and bit-exact Q8_0 -> BF16 RNE
  // parity across all layers and projections BEFORE publishing any pointers.
  // Any failure rolls back to unpublished state so stale/corrupt pointers are
  // never observable.
  [[nodiscard]] AdmissionReport try_admit_and_publish(
      const GdnCompactDecodeConfig& config,
      std::span<const GdnProjectionDesc> descriptors,
      std::span<const Q8_0Block> q8_slab,
      std::span<const std::uint16_t> reference_bf16) noexcept {
    AdmissionReport report{};

    if (!config.enabled) {
      rollback();
      report.status = AdmissionStatus::DisabledByConfig;
      return report;
    }

    if (descriptors.empty() || config.expected_gdn_layers == 0 ||
        descriptors.size() !=
            static_cast<std::size_t>(config.expected_gdn_layers) * kGdnProjectionCount) {
      rollback();
      report.status = AdmissionStatus::ShapeMismatch;
      return report;
    }

    const std::size_t total_slots =
        static_cast<std::size_t>(config.expected_gdn_layers) * kGdnProjectionCount;
    std::vector<std::size_t> candidate_lookup(total_slots, kInvalidIndex);

    std::uint64_t total_blocks_required = 0;
    std::uint64_t total_elems_required = 0;

    for (std::size_t idx = 0; idx < descriptors.size(); ++idx) {
      const auto& d = descriptors[idx];
      const std::uint8_t proj_idx = static_cast<std::uint8_t>(d.kind);
      if (!d.has_valid_shape() || d.layer_idx >= config.expected_gdn_layers ||
          proj_idx >= kGdnProjectionCount) {
        rollback();
        report.status = AdmissionStatus::ShapeMismatch;
        report.failing_layer = d.layer_idx;
        report.failing_projection = d.kind;
        return report;
      }

      const std::size_t slot =
          static_cast<std::size_t>(d.layer_idx) * kGdnProjectionCount + proj_idx;
      if (candidate_lookup[slot] != kInvalidIndex) {
        // Duplicate (layer, projection) entry.
        rollback();
        report.status = AdmissionStatus::ShapeMismatch;
        report.failing_layer = d.layer_idx;
        report.failing_projection = d.kind;
        return report;
      }
      candidate_lookup[slot] = idx;

      const std::uint64_t n_blocks = d.num_blocks();
      const std::uint64_t n_elems = d.num_elements();
      if (d.q8_block_offset > q8_slab.size() ||
          n_blocks > (q8_slab.size() - d.q8_block_offset)) {
        rollback();
        report.status = AdmissionStatus::ShapeMismatch;
        report.failing_layer = d.layer_idx;
        report.failing_projection = d.kind;
        return report;
      }
      if (config.strict_bit_exact_admission) {
        if (d.bf16_elem_offset > reference_bf16.size() ||
            n_elems > (reference_bf16.size() - d.bf16_elem_offset)) {
          rollback();
          report.status = AdmissionStatus::ShapeMismatch;
          report.failing_layer = d.layer_idx;
          report.failing_projection = d.kind;
          return report;
        }
      }

      total_blocks_required += n_blocks;
      total_elems_required += n_elems;
    }

    if (total_blocks_required == 0 || total_elems_required == 0) {
      rollback();
      report.status = AdmissionStatus::ShapeMismatch;
      return report;
    }

    // Exhaustive per-block scale finiteness and bit-exact BF16 roundtrip check.
    std::array<std::uint16_t, kQ8BlockElements> dequant_buf{};
    for (const auto& d : descriptors) {
      const std::uint64_t n_blocks = d.num_blocks();
      for (std::uint64_t b = 0; b < n_blocks; ++b) {
        const Q8_0Block& blk = q8_slab[d.q8_block_offset + static_cast<std::size_t>(b)];
        if (config.reject_nonfinite_scales && !fp16_is_finite(blk.d_fp16)) {
          rollback();
          report.status = AdmissionStatus::NonFiniteScale;
          report.failing_layer = d.layer_idx;
          report.failing_projection = d.kind;
          report.failing_block_index = b;
          report.failing_scale_fp16 = blk.d_fp16;
          return report;
        }

        if (config.strict_bit_exact_admission) {
          dequantize_q8_0_block_to_bf16_rne(blk, dequant_buf);
          const std::size_t base_elem =
              d.bf16_elem_offset + static_cast<std::size_t>(b) * kQ8BlockElements;
          for (std::size_t e = 0; e < kQ8BlockElements; ++e) {
            const std::uint16_t expected = reference_bf16[base_elem + e];
            const std::uint16_t actual = dequant_buf[e];
            if (actual != expected) {
              rollback();
              report.status = AdmissionStatus::BitMismatch;
              report.failing_layer = d.layer_idx;
              report.failing_projection = d.kind;
              report.failing_block_index = b;
              report.failing_element_index = b * kQ8BlockElements + e;
              report.expected_bf16_bits = expected;
              report.actual_bf16_bits = actual;
              report.failing_scale_fp16 = blk.d_fp16;
              return report;
            }
          }
          report.verified_elements += kQ8BlockElements;
        }
        ++report.verified_blocks;
      }
    }

    // Commit atomically only after 100% of admission checks pass.
    published_descs_.assign(descriptors.begin(), descriptors.end());
    lookup_index_ = std::move(candidate_lookup);
    published_slab_ = q8_slab;
    num_layers_ = config.expected_gdn_layers;
    accounting_ = GdnCompactByteAccounting::from_descriptors(
        published_descs_, config.prefill_tile_rows);
    published_ = true;

    report.status = AdmissionStatus::Ok;
    report.accounting = accounting_;
    return report;
  }

  // Decode phase reads directly from the compact Q8_0 slab without any BF16 copy.
  [[nodiscard]] std::optional<GdnDecodeProjectionView> decode_view(
      std::uint32_t layer_idx,
      GdnProjectionKind kind) const noexcept {
    if (!published_ || layer_idx >= num_layers_) {
      return std::nullopt;
    }
    const std::uint8_t proj_idx = static_cast<std::uint8_t>(kind);
    if (proj_idx >= kGdnProjectionCount) {
      return std::nullopt;
    }
    const std::size_t slot =
        static_cast<std::size_t>(layer_idx) * kGdnProjectionCount + proj_idx;
    const std::size_t desc_idx = lookup_index_[slot];
    if (desc_idx == kInvalidIndex) {
      return std::nullopt;
    }
    const auto& d = published_descs_[desc_idx];
    return GdnDecodeProjectionView{
        .layer_idx = d.layer_idx,
        .kind = d.kind,
        .rows = d.rows,
        .cols = d.cols,
        .q8_blocks = published_slab_.subspan(
            d.q8_block_offset, static_cast<std::size_t>(d.num_blocks())),
    };
  }

  [[nodiscard]] std::uint32_t max_projection_cols() const noexcept {
    if (!published_) {
      return 0;
    }
    std::uint32_t m = 0;
    for (const auto& d : published_descs_) {
      m = std::max(m, d.cols);
    }
    return m;
  }

 private:
  static constexpr std::size_t kInvalidIndex = std::numeric_limits<std::size_t>::max();

  bool published_ = false;
  std::uint32_t num_layers_ = 0;
  std::span<const Q8_0Block> published_slab_{};
  std::vector<GdnProjectionDesc> published_descs_{};
  std::vector<std::size_t> lookup_index_{};
  GdnCompactByteAccounting accounting_{};
};

// ---------------------------------------------------------------------------
// Prefill Scoped BF16 Tile Materializer
//
// Enforces the Prefill/Decode representation-lifetime split:
//   - Decode reads `GdnCompactDecodeSlab::decode_view(...)` directly (Q8_0).
//   - Prefill materializes at most ONE transient BF16 tile at a time into a
//     single reusable scratch buffer, preventing persistent BF16 weight
//     duplication across the 30 GDN layers.
// ---------------------------------------------------------------------------

class GdnPrefillScopedTileMaterializer {
 public:
  class ScopedBf16TileView {
   public:
    ScopedBf16TileView() = default;
    ~ScopedBf16TileView() { release(); }

    ScopedBf16TileView(const ScopedBf16TileView&) = delete;
    ScopedBf16TileView& operator=(const ScopedBf16TileView&) = delete;

    ScopedBf16TileView(ScopedBf16TileView&& other) noexcept
        : owner_(other.owner_),
          header_(other.header_),
          data_(other.data_) {
      other.owner_ = nullptr;
      other.data_ = {};
    }

    ScopedBf16TileView& operator=(ScopedBf16TileView&& other) noexcept {
      if (this != &other) {
        release();
        owner_ = other.owner_;
        header_ = other.header_;
        data_ = other.data_;
        other.owner_ = nullptr;
        other.data_ = {};
      }
      return *this;
    }

    [[nodiscard]] const GdnCompactLdsTileHeader& header() const noexcept { return header_; }
    [[nodiscard]] std::span<const std::uint16_t> bf16_weights() const noexcept { return data_; }
    [[nodiscard]] std::size_t byte_size() const noexcept {
      return data_.size() * kBf16ElementBytes;
    }

   private:
    friend class GdnPrefillScopedTileMaterializer;

    ScopedBf16TileView(GdnPrefillScopedTileMaterializer* owner,
                       GdnCompactLdsTileHeader header,
                       std::span<const std::uint16_t> data) noexcept
        : owner_(owner), header_(header), data_(data) {}

    void release() noexcept {
      if (owner_ != nullptr) {
        owner_->active_tile_ = false;
        owner_ = nullptr;
        data_ = {};
      }
    }

    GdnPrefillScopedTileMaterializer* owner_ = nullptr;
    GdnCompactLdsTileHeader header_{};
    std::span<const std::uint16_t> data_{};
  };

  explicit GdnPrefillScopedTileMaterializer(std::uint32_t max_tile_rows,
                                            std::uint32_t max_cols)
      : max_tile_rows_(max_tile_rows),
        max_cols_(max_cols),
        scratch_(static_cast<std::size_t>(max_tile_rows) * static_cast<std::size_t>(max_cols)) {}

  [[nodiscard]] bool has_active_tile() const noexcept { return active_tile_; }

  [[nodiscard]] std::size_t peak_scratch_bytes() const noexcept {
    return scratch_.size() * kBf16ElementBytes;
  }

  [[nodiscard]] std::optional<ScopedBf16TileView> materialize_tile(
      const GdnCompactDecodeSlab& slab,
      std::uint32_t layer_idx,
      GdnProjectionKind kind,
      std::uint32_t row_begin,
      std::uint32_t requested_rows) noexcept {
    // Enforce single active tile at any instant (no cross-layer BF16 duplication).
    if (active_tile_ || requested_rows == 0 || requested_rows > max_tile_rows_) {
      return std::nullopt;
    }

    const auto view = slab.decode_view(layer_idx, kind);
    if (!view.has_value()) {
      return std::nullopt;
    }
    if (view->cols > max_cols_ || row_begin >= view->rows) {
      return std::nullopt;
    }

    const std::uint32_t clamped_rows =
        std::min(requested_rows, view->rows - row_begin);
    const std::uint32_t blocks_per_row = view->blocks_per_row();
    const std::size_t total_elems =
        static_cast<std::size_t>(clamped_rows) * static_cast<std::size_t>(view->cols);

    for (std::uint32_t r = 0; r < clamped_rows; ++r) {
      const std::size_t src_row_block_base =
          static_cast<std::size_t>(row_begin + r) * static_cast<std::size_t>(blocks_per_row);
      const std::size_t dst_row_elem_base =
          static_cast<std::size_t>(r) * static_cast<std::size_t>(view->cols);
      for (std::uint32_t b = 0; b < blocks_per_row; ++b) {
        const Q8_0Block& blk = view->q8_blocks[src_row_block_base + b];
        std::span<std::uint16_t, kQ8BlockElements> dst_span(
            scratch_.data() + dst_row_elem_base +
                static_cast<std::size_t>(b) * kQ8BlockElements,
            kQ8BlockElements);
        dequantize_q8_0_block_to_bf16_rne(blk, dst_span);
      }
    }

    active_tile_ = true;
    const GdnCompactLdsTileHeader hdr{
        .layer_idx = layer_idx,
        .row_begin = row_begin,
        .row_count = clamped_rows,
        .cols = view->cols,
    };
    return ScopedBf16TileView(
        this, hdr, std::span<const std::uint16_t>(scratch_.data(), total_elems));
  }

 private:
  std::uint32_t max_tile_rows_ = 0;
  std::uint32_t max_cols_ = 0;
  bool active_tile_ = false;
  std::vector<std::uint16_t> scratch_{};
};

}  // namespace strata::kernels::r20_gdn
