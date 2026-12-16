#include "strata/kernels/r20_gdn_compact_decode.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

using namespace strata::kernels::r20_gdn;

void require_true(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    std::exit(1);
  }
}

#define REQUIRE(cond) require_true((cond), #cond, __LINE__)

// Independent double-precision IEEE 754 reference oracle for FP16 -> double
// and double -> BF16 round-to-nearest-even (no shared code with header).
double fp16_to_double_oracle(std::uint16_t h) noexcept {
  const int sign = (h & 0x8000u) ? -1 : 1;
  const int exp = static_cast<int>((h >> 10) & 0x1Fu);
  const int mant = static_cast<int>(h & 0x03FFu);
  if (exp == 0) {
    if (mant == 0) {
      return sign < 0 ? -0.0 : 0.0;
    }
    return static_cast<double>(sign) * std::ldexp(static_cast<double>(mant), -24);
  }
  if (exp == 31) {
    if (mant == 0) {
      return sign < 0 ? -std::numeric_limits<double>::infinity()
                      : std::numeric_limits<double>::infinity();
    }
    return std::numeric_limits<double>::quiet_NaN();
  }
  return static_cast<double>(sign) *
         std::ldexp(static_cast<double>(1024 + mant), exp - 25);
}

std::uint16_t double_to_bf16_rne_oracle(double d) noexcept {
  const std::uint64_t bits = std::bit_cast<std::uint64_t>(d);
  const std::uint16_t sign16 = static_cast<std::uint16_t>((bits >> 48) & 0x8000u);
  const std::uint64_t abs_bits = bits & 0x7FFFFFFFFFFFFFFFULL;
  if (abs_bits == 0ULL) {
    return sign16;  // Preserve +/-0.0
  }
  if (abs_bits > 0x7FF0000000000000ULL) {
    return static_cast<std::uint16_t>(sign16 | 0x7FC0u);  // Quiet NaN
  }
  if (abs_bits == 0x7FF0000000000000ULL) {
    return static_cast<std::uint16_t>(sign16 | 0x7F80u);  // +/-Inf
  }

  const int exp_d = static_cast<int>((abs_bits >> 52) & 0x7FFULL) - 1023;
  const std::uint64_t mant52 = abs_bits & 0x000FFFFFFFFFFFFFULL;
  // All finite FP16 * int8 nonzero values have |d| in [2^-24, 65504*128],
  // which is strictly inside BF16's normal exponent range [-126, 127].
  const int bf16_exp = exp_d + 127;
  REQUIRE(bf16_exp >= 1 && bf16_exp <= 254);

  // BF16 keeps top 7 of the 52 mantissa bits (bits 51..45).
  // Bit 44 is the half-way round bit; bits 43..0 are sticky bits.
  std::uint64_t top7 = mant52 >> 45;
  const std::uint64_t round_bit = (mant52 >> 44) & 1ULL;
  const std::uint64_t sticky = mant52 & ((1ULL << 44) - 1ULL);
  const std::uint64_t lsb = top7 & 1ULL;

  std::uint32_t out_exp = static_cast<std::uint32_t>(bf16_exp);
  if (round_bit != 0ULL && (sticky != 0ULL || lsb != 0ULL)) {
    ++top7;
    if (top7 == 128ULL) {
      top7 = 0ULL;
      ++out_exp;
    }
  }
  return static_cast<std::uint16_t>(sign16 | (out_exp << 7) |
                                    static_cast<std::uint16_t>(top7));
}

// Build a synthetic 30-layer GDN slab with all 3 projections per layer.
struct SyntheticGdnFixture {
  std::vector<GdnProjectionDesc> descs;
  std::vector<Q8_0Block> q8_slab;
  std::vector<std::uint16_t> bf16_ref;
};

SyntheticGdnFixture build_30_layer_fixture(std::uint32_t num_layers = 30) {
  SyntheticGdnFixture fx{};
  // Compact test shapes preserving 30 layers x {in_proj_qkvz, in_proj_ba, out_proj}
  // with Q8_0 block-aligned columns (multiples of 32).
  struct ProjShape {
    GdnProjectionKind kind;
    std::uint32_t rows;
    std::uint32_t cols;
  };
  constexpr std::array<ProjShape, 3> kShapes{{
      {GdnProjectionKind::InProjQkvz, 48, 64},
      {GdnProjectionKind::InProjBa, 16, 64},
      {GdnProjectionKind::OutProj, 32, 96},
  }};

  // Deterministic finite FP16 scales including subnormals, negative scales,
  // tie-to-even candidates, and normal scales.
  constexpr std::array<std::uint16_t, 8> kFiniteScales{{
      0x3C00u,  // +1.0
      0xBC00u,  // -1.0
      0x2E66u,  // ~0.1
      0xAE66u,  // ~-0.1
      0x0001u,  // min positive subnormal 2^-24
      0x8001u,  // min negative subnormal -2^-24
      0x3555u,  // ~0.33325 (tie-rich mantissa)
      0x4900u,  // +10.0
  }};

  std::size_t q8_offset = 0;
  std::size_t bf16_offset = 0;
  std::uint32_t seed = 0x13579BDFu;

  for (std::uint32_t layer = 0; layer < num_layers; ++layer) {
    for (const auto& s : kShapes) {
      GdnProjectionDesc d{};
      d.layer_idx = layer;
      d.kind = s.kind;
      d.rows = s.rows;
      d.cols = s.cols;
      d.q8_block_offset = q8_offset;
      d.bf16_elem_offset = bf16_offset;
      fx.descs.push_back(d);

      const std::uint64_t n_blocks = d.num_blocks();
      for (std::uint64_t b = 0; b < n_blocks; ++b) {
        Q8_0Block blk{};
        blk.d_fp16 = kFiniteScales[(layer + b) % kFiniteScales.size()];
        for (std::size_t i = 0; i < kQ8BlockElements; ++i) {
          seed = seed * 1664525u + 1013904223u;
          blk.qs[i] = static_cast<std::int8_t>(static_cast<int>((seed >> 24) & 0xFFu) - 128);
          fx.bf16_ref.push_back(q8_0_element_to_bf16_rne(blk.d_fp16, blk.qs[i]));
        }
        fx.q8_slab.push_back(blk);
      }

      q8_offset += static_cast<std::size_t>(n_blocks);
      bf16_offset += static_cast<std::size_t>(d.num_elements());
    }
  }
  return fx;
}

void test_exhaustive_fp16_x_int8_bf16_rne_parity() {
  std::uint64_t finite_count = 0;
  std::uint64_t nonfinite_count = 0;
  std::uint64_t pairs_checked = 0;

  for (std::uint32_t h_u32 = 0; h_u32 <= 0xFFFFu; ++h_u32) {
    const std::uint16_t h = static_cast<std::uint16_t>(h_u32);
    if (!fp16_is_finite(h)) {
      ++nonfinite_count;
      REQUIRE(fp16_is_inf(h) || fp16_is_nan(h));
      continue;
    }
    ++finite_count;
    REQUIRE(!fp16_is_inf(h) && !fp16_is_nan(h));

    const double scale_d = fp16_to_double_oracle(h);
    for (int q = -128; q <= 127; ++q) {
      const std::int8_t q8 = static_cast<std::int8_t>(q);
      const std::uint16_t actual = q8_0_element_to_bf16_rne(h, q8);
      const std::uint16_t expected =
          double_to_bf16_rne_oracle(scale_d * static_cast<double>(q));
      if (actual != expected) {
        std::fprintf(stderr,
                     "FAIL: exhaustive parity mismatch at h=0x%04x q=%d: "
                     "actual=0x%04x expected=0x%04x\n",
                     h, q, actual, expected);
        std::exit(1);
      }
      ++pairs_checked;
    }
  }

  REQUIRE(finite_count == 63488ULL);
  REQUIRE(nonfinite_count == 2048ULL);
  REQUIRE(pairs_checked == 63488ULL * 256ULL);  // 16,252,928 exact pairs
  std::printf("[PASS] Exhaustive FP16 x int8 -> BF16 RNE parity: %llu pairs, 0 mismatches\n",
              static_cast<unsigned long long>(pairs_checked));
}

void test_default_off_and_alignment_invariants() {
  static_assert(alignof(GdnCompactLdsTileHeader) == 16);
  static_assert(alignof(GdnQ8BlockLdsStaging) == 16);

  GdnCompactDecodeConfig default_cfg{};
  REQUIRE(!default_cfg.enabled);
  REQUIRE(default_cfg.strict_bit_exact_admission);
  REQUIRE(default_cfg.reject_nonfinite_scales);
  REQUIRE(default_cfg.expected_gdn_layers == 30u);

  auto fx = build_30_layer_fixture(30);
  GdnCompactDecodeSlab slab;
  const auto rep = slab.try_admit_and_publish(default_cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
  REQUIRE(rep.status == AdmissionStatus::DisabledByConfig);
  REQUIRE(!slab.is_published());
  REQUIRE(!slab.decode_view(0, GdnProjectionKind::InProjQkvz).has_value());
  std::printf("[PASS] Default-OFF config & alignas(16) LDS invariants\n");
}

void test_nonfinite_scale_rejection() {
  constexpr std::array<std::uint16_t, 8> kBadScales{{
      0x7C00u,  // +Inf
      0xFC00u,  // -Inf
      0x7C01u,  // +sNaN
      0xFC01u,  // -sNaN
      0x7E00u,  // +qNaN
      0xFE00u,  // -qNaN
      0x7FFFu,  // +qNaN max payload
      0xFFFFu,  // -qNaN max payload
  }};

  GdnCompactDecodeConfig cfg{};
  cfg.enabled = true;

  for (const std::uint16_t bad_scale : kBadScales) {
    auto fx = build_30_layer_fixture(30);
    // Inject nonfinite scale into layer 17, OutProj, block 3.
    const std::size_t target_desc_idx = 17u * 3u + 2u;
    const std::size_t bad_block_local = 3u;
    const std::size_t bad_block_global =
        fx.descs[target_desc_idx].q8_block_offset + bad_block_local;
    fx.q8_slab[bad_block_global].d_fp16 = bad_scale;

    GdnCompactDecodeSlab slab;
    const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(rep.status == AdmissionStatus::NonFiniteScale);
    REQUIRE(rep.failing_layer == 17u);
    REQUIRE(rep.failing_projection == GdnProjectionKind::OutProj);
    REQUIRE(rep.failing_block_index == bad_block_local);
    REQUIRE(rep.failing_scale_fp16 == bad_scale);
    REQUIRE(!slab.is_published());
    REQUIRE(!slab.decode_view(17, GdnProjectionKind::OutProj).has_value());
  }
  std::printf("[PASS] Nonfinite FP16 scale rejection (%zu patterns)\n", kBadScales.size());
}

void test_shape_mismatch_rejection() {
  GdnCompactDecodeConfig cfg{};
  cfg.enabled = true;

  // Case 1: cols not divisible by 32.
  {
    auto fx = build_30_layer_fixture(30);
    fx.descs[0].cols = 63;
    GdnCompactDecodeSlab slab;
    const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(rep.status == AdmissionStatus::ShapeMismatch);
    REQUIRE(!slab.is_published());
  }

  // Case 2: truncated Q8_0 slab.
  {
    auto fx = build_30_layer_fixture(30);
    fx.q8_slab.pop_back();
    GdnCompactDecodeSlab slab;
    const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(rep.status == AdmissionStatus::ShapeMismatch);
    REQUIRE(!slab.is_published());
  }

  // Case 3: truncated BF16 reference buffer.
  {
    auto fx = build_30_layer_fixture(30);
    fx.bf16_ref.pop_back();
    GdnCompactDecodeSlab slab;
    const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(rep.status == AdmissionStatus::ShapeMismatch);
    REQUIRE(!slab.is_published());
  }

  // Case 4: wrong layer count (29 instead of 30).
  {
    auto fx = build_30_layer_fixture(29);
    GdnCompactDecodeSlab slab;
    const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(rep.status == AdmissionStatus::ShapeMismatch);
    REQUIRE(!slab.is_published());
  }

  std::printf("[PASS] Shape mismatch rejection (4 malformed cases)\n");
}

void test_single_bit_corruption_rollback() {
  GdnCompactDecodeConfig cfg{};
  cfg.enabled = true;

  auto fx = build_30_layer_fixture(30);
  GdnCompactDecodeSlab slab;

  // First admit a clean 30-layer slab and confirm pointers are published.
  const auto clean_rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
  REQUIRE(clean_rep.ok());
  REQUIRE(slab.is_published());
  REQUIRE(slab.num_layers() == 30u);
  REQUIRE(slab.decode_view(29, GdnProjectionKind::OutProj).has_value());

  // Corrupt every single bit (bits 0..15) of a single BF16 element in layer 12,
  // InProjBa, and confirm strict rejection AND full rollback of published pointers.
  const std::size_t desc_idx = 12u * 3u + 1u;  // Layer 12, InProjBa
  const std::size_t elem_local = 73u;          // Block 2, lane 9
  const std::size_t elem_global = fx.descs[desc_idx].bf16_elem_offset + elem_local;
  const std::uint16_t orig_bits = fx.bf16_ref[elem_global];

  for (unsigned bit = 0; bit < 16; ++bit) {
    // Re-publish clean state before each corruption check to verify rollback.
    fx.bf16_ref[elem_global] = orig_bits;
    REQUIRE(slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref).ok());
    REQUIRE(slab.is_published());

    fx.bf16_ref[elem_global] = static_cast<std::uint16_t>(orig_bits ^ (1u << bit));
    const auto bad_rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
    REQUIRE(bad_rep.status == AdmissionStatus::BitMismatch);
    REQUIRE(bad_rep.failing_layer == 12u);
    REQUIRE(bad_rep.failing_projection == GdnProjectionKind::InProjBa);
    REQUIRE(bad_rep.failing_block_index == elem_local / kQ8BlockElements);
    REQUIRE(bad_rep.failing_element_index == elem_local);
    REQUIRE(bad_rep.expected_bf16_bits == fx.bf16_ref[elem_global]);
    REQUIRE(bad_rep.actual_bf16_bits == orig_bits);

    // Rollback invariant: previously published pointers must now be withdrawn.
    REQUIRE(!slab.is_published());
    REQUIRE(!slab.decode_view(12, GdnProjectionKind::InProjBa).has_value());
    REQUIRE(!slab.decode_view(0, GdnProjectionKind::InProjQkvz).has_value());
  }

  std::printf("[PASS] Single-bit BF16 corruption rejection & atomic rollback (all 16 bit positions)\n");
}

void test_prefill_decode_lifetime_split() {
  GdnCompactDecodeConfig cfg{};
  cfg.enabled = true;
  cfg.prefill_tile_rows = 16;

  auto fx = build_30_layer_fixture(30);
  GdnCompactDecodeSlab slab;
  const auto rep = slab.try_admit_and_publish(cfg, fx.descs, fx.q8_slab, fx.bf16_ref);
  REQUIRE(rep.ok());

  // Decode phase: direct Q8_0 slab view across all 30 layers x 3 projections.
  for (std::uint32_t layer = 0; layer < 30; ++layer) {
    for (std::uint8_t p = 0; p < 3; ++p) {
      const auto kind = static_cast<GdnProjectionKind>(p);
      const auto dv = slab.decode_view(layer, kind);
      REQUIRE(dv.has_value());
      REQUIRE(dv->layer_idx == layer);
      REQUIRE(dv->kind == kind);
      REQUIRE(dv->q8_blocks.size() == fx.descs[layer * 3u + p].num_blocks());
    }
  }

  // Prefill phase: single reusable scoped BF16 tile buffer (no persistent BF16 copy).
  GdnPrefillScopedTileMaterializer materializer(cfg.prefill_tile_rows, slab.max_projection_cols());
  REQUIRE(materializer.peak_scratch_bytes() ==
          static_cast<std::size_t>(cfg.prefill_tile_rows) * slab.max_projection_cols() * 2u);
  REQUIRE(materializer.peak_scratch_bytes() * 20u < slab.accounting().bf16_decode_bytes);

  for (std::uint32_t layer = 0; layer < 30; ++layer) {
    for (std::uint8_t p = 0; p < 3; ++p) {
      const auto& d = fx.descs[layer * 3u + p];
      for (std::uint32_t row = 0; row < d.rows; row += cfg.prefill_tile_rows) {
        auto tile = materializer.materialize_tile(
            slab, layer, d.kind, row, cfg.prefill_tile_rows);
        REQUIRE(tile.has_value());
        REQUIRE(materializer.has_active_tile());

        // Attempting to materialize a second concurrent tile must be rejected
        // to prevent BF16 weight duplication.
        auto nested = materializer.materialize_tile(slab, layer, d.kind, row, 1);
        REQUIRE(!nested.has_value());

        const auto weights = tile->bf16_weights();
        const std::size_t ref_base =
            d.bf16_elem_offset + static_cast<std::size_t>(row) * d.cols;
        REQUIRE(weights.size() ==
                static_cast<std::size_t>(tile->header().row_count) * d.cols);
        for (std::size_t i = 0; i < weights.size(); ++i) {
          REQUIRE(weights[i] == fx.bf16_ref[ref_base + i]);
        }
      }
      REQUIRE(!materializer.has_active_tile());
    }
  }

  std::printf("[PASS] Prefill/Decode lifetime split (single-tile scratch=%zu B vs BF16=%llu B)\n",
              materializer.peak_scratch_bytes(),
              static_cast<unsigned long long>(slab.accounting().bf16_decode_bytes));
}

void test_byte_savings_accounting() {
  // Verify exact R18 -> R20 GDN 30-layer decode byte accounting.
  constexpr std::uint64_t kPrefillScratchExample = 128ULL * 4096ULL * 2ULL;  // 1 MiB tile
  const auto r20 = GdnCompactByteAccounting::from_bf16_baseline_bytes(
      kR18Gdn30LayerBf16Bytes, kPrefillScratchExample);

  REQUIRE(r20.bf16_decode_bytes == 641'138'688ULL);
  REQUIRE(r20.q8_decode_bytes == 340'604'928ULL);
  REQUIRE(r20.saved_decode_bytes == 300'533'760ULL);
  REQUIRE(r20.total_blocks == 10'017'792ULL);
  REQUIRE(r20.total_elements == 320'569'344ULL);
  REQUIRE(r20.prefill_tile_scratch_bytes == 1'048'576ULL);
  REQUIRE(std::abs(r20.reduction_fraction - (15.0 / 32.0)) < 1e-12);

  // Verify descriptor-based accounting matches exact 15/32 reduction ratio.
  auto fx = build_30_layer_fixture(30);
  const auto acc = GdnCompactByteAccounting::from_descriptors(fx.descs, 16);
  REQUIRE(acc.bf16_decode_bytes == fx.bf16_ref.size() * 2ULL);
  REQUIRE(acc.q8_decode_bytes == fx.q8_slab.size() * 34ULL);
  REQUIRE(acc.saved_decode_bytes == acc.bf16_decode_bytes - acc.q8_decode_bytes);
  REQUIRE(std::abs(acc.reduction_fraction - (15.0 / 32.0)) < 1e-12);

  std::printf("[PASS] Byte savings accounting: %llu B -> %llu B (saved %llu B, %.3f%%)\n",
              static_cast<unsigned long long>(r20.bf16_decode_bytes),
              static_cast<unsigned long long>(r20.q8_decode_bytes),
              static_cast<unsigned long long>(r20.saved_decode_bytes),
              r20.reduction_fraction * 100.0);
}

}  // namespace

int main() {
  test_exhaustive_fp16_x_int8_bf16_rne_parity();
  test_default_off_and_alignment_invariants();
  test_nonfinite_scale_rejection();
  test_shape_mismatch_rejection();
  test_single_bit_corruption_rollback();
  test_prefill_decode_lifetime_split();
  test_byte_savings_accounting();
  std::printf("ALL R20 LANE 01 TESTS PASSED (0 failures).\n");
  return 0;
}
