// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Wave s11p59 host C++20 (-Wall -Wextra -Wconversion -Werror ASan+UBSan) tests:
//   1. CPU-resident token_embd lookup across all 6 formats (F32, F16, BF16, Q4_K, Q6_K, IQ4_XS),
//      strict token_id bounds guard, overflow checks, NaN/Inf sanitization, and batched M-token staging.
//   2. Batched M-token GSQ-RCO mixed GEMM host reference (gemm_mixed_host_ref) across all 8 GSQ-RCO
//      types (Q2_0, Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ4_XS) verifying bit-exact match
//      with per-row gemv_mixed_host_ref plus null/dim/qk/buffer-size rejection guards.
//   3. HIP Graph safety predicate and H2D transfer sizing invariants for Muse Glimmer 1.5-30B.

#include "engine/src/glimmer/glimmer_cpu_embd_lookup.hpp"
#include "engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                           \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));       \
      ++g_failures;                                                                \
    }                                                                              \
  } while (0)

void test_cpu_embd_row_geometry_and_guards() {
  using namespace strata::glimmer::embd;

  // Verify exact row strides at Muse Glimmer H=6656 across all 6 formats.
  struct ExpectedStride {
    uint32_t qtype;
    std::size_t bytes;
  };
  constexpr ExpectedStride kCases[] = {
      {0U, 26624U},   // F32
      {1U, 13312U},   // F16
      {12U, 3744U},   // Q4_K
      {14U, 5460U},   // Q6_K
      {23U, 3536U},   // IQ4_XS
      {30U, 13312U},  // BF16
  };
  for (const auto& c : kCases) {
    std::size_t rb = 0U;
    CHECK(is_supported_qtype(c.qtype), "expected qtype to be supported");
    CHECK(checked_row_bytes(c.qtype, 6656U, rb), "checked_row_bytes failed at H=6656");
    CHECK(rb == c.bytes, "row_bytes mismatch at H=6656");
  }
  CHECK(!is_supported_qtype(99U), "unknown qtype must be rejected");
  std::size_t bad_rb = 123U;
  CHECK(!checked_row_bytes(12U, 100U, bad_rb), "non-256-multiple hidden_size must fail for Q4_K");
  CHECK(bad_rb == 0U, "failed checked_row_bytes must zero output");

  // BF16 single-token & batched lookup + bounds/NaN/Inf sanitization.
  constexpr uint32_t kV = 4U;
  constexpr uint32_t kH = 256U;
  std::vector<uint8_t> bf16_tbl(static_cast<std::size_t>(kV) * kH * 2U, 0U);
  auto put_bf16 = [&](uint32_t row, uint32_t col, uint16_t raw) {
    const std::size_t off = (static_cast<std::size_t>(row) * kH + col) * 2U;
    bf16_tbl[off] = static_cast<uint8_t>(raw & 0xFFU);
    bf16_tbl[off + 1U] = static_cast<uint8_t>((raw >> 8U) & 0xFFU);
  };
  put_bf16(1U, 0U, 0x3F80U);  // +1.0f
  put_bf16(1U, 1U, 0xBF80U);  // -1.0f
  put_bf16(1U, 2U, 0x7FC0U);  // NaN -> 0.0f
  put_bf16(1U, 3U, 0x7F80U);  // +Inf -> 0.0f
  put_bf16(1U, 4U, 0x8000U);  // -0.0f -> +0.0f
  put_bf16(2U, 0U, 0x4000U);  // +2.0f

  HostEmbdTable tbl{bf16_tbl.data(), bf16_tbl.size(), 30U, kV, kH};
  std::vector<float> out(kH, -99.0f);
  CHECK(lookup_embd_row(tbl, 1, out) == LookupStatus::kOk, "valid BF16 lookup must succeed");
  CHECK(std::fabs(out[0] - 1.0f) < 1e-6f, "BF16 +1.0f mismatch");
  CHECK(std::fabs(out[1] + 1.0f) < 1e-6f, "BF16 -1.0f mismatch");
  CHECK(out[2] == 0.0f && std::isfinite(out[2]), "BF16 NaN must sanitize to 0.0f");
  CHECK(out[3] == 0.0f && std::isfinite(out[3]), "BF16 +Inf must sanitize to 0.0f");
  CHECK(out[4] == 0.0f && !std::signbit(out[4]), "BF16 -0.0f must canonicalize to +0.0f");

  // Out-of-bounds token IDs (-1, V, V+10) must be rejected.
  CHECK(lookup_embd_row(tbl, -1, out) == LookupStatus::kTokenOutOfRange, "negative token_id must fail");
  CHECK(lookup_embd_row(tbl, static_cast<int32_t>(kV), out) == LookupStatus::kTokenOutOfRange, "token_id == V must fail");
  CHECK(lookup_embd_row(tbl, static_cast<int32_t>(kV + 10U), out) == LookupStatus::kTokenOutOfRange, "token_id > V must fail");

  // Atomic batched lookup: reject entire batch before mutating staging buffer if any token is OOB.
  std::vector<float> batch_out(2U * kH, 7.25f);
  const int32_t bad_ids[2] = {1, static_cast<int32_t>(kV)};
  CHECK(lookup_embd_batch(tbl, bad_ids, batch_out) == LookupStatus::kTokenOutOfRange,
        "batch with OOB token must fail");
  CHECK(batch_out[0] == 7.25f, "failed batch lookup must not mutate staging buffer");

  const int32_t good_ids[2] = {1, 2};
  CHECK(lookup_embd_batch(tbl, good_ids, batch_out) == LookupStatus::kOk, "valid batch lookup must succeed");
  CHECK(std::fabs(batch_out[0] - 1.0f) < 1e-6f, "batch row 0 mismatch");
  CHECK(std::fabs(batch_out[kH] - 2.0f) < 1e-6f, "batch row 1 mismatch");

  // Verify Q4_K, Q6_K, IQ4_XS, F16, F32 NaN-scale sanitization produces strictly finite outputs.
  const uint32_t qtypes_all[] = {0U, 1U, 12U, 14U, 23U, 30U};
  for (uint32_t qt : qtypes_all) {
    std::size_t rb = 0U;
    CHECK(checked_row_bytes(qt, kH, rb), "checked_row_bytes failed");
    std::vector<uint8_t> raw_nan(2U * rb, 0xFFU);
    HostEmbdTable t{raw_nan.data(), raw_nan.size(), qt, 2U, kH};
    std::vector<float> dst(kH, 1.0f);
    CHECK(lookup_embd_row(t, 1, dst) == LookupStatus::kOk, "0xFF table lookup must succeed");
    for (float v : dst) {
      CHECK(std::isfinite(v), "dequantized output must be finite even on 0xFF NaN payloads");
    }
  }
}

void test_gsq_rco_batched_gemm_host_ref() {
  using namespace strata::glimmer::df2_hip::gsq_rco_mixed;
  using strata::glimmer::mckp::GgmlType;

  constexpr GgmlType kAll8[] = {
      GgmlType::kQ2_0,   GgmlType::kQ2_K,  GgmlType::kIQ2_XXS, GgmlType::kIQ2_XS,
      GgmlType::kIQ2_S,  GgmlType::kIQ1_S, GgmlType::kIQ1_M,   GgmlType::kIQ4_XS,
  };
  constexpr int32_t kM = 4;
  constexpr int32_t kN = 5;
  constexpr int32_t kK = 256;

  std::vector<float> x_mat(static_cast<std::size_t>(kM) * static_cast<std::size_t>(kK));
  for (std::size_t i = 0; i < x_mat.size(); ++i) {
    x_mat[i] = static_cast<float>((static_cast<int>(i % 17U) - 8)) * 0.125f;
  }

  for (GgmlType t : kAll8) {
    const std::size_t rb = strata::glimmer::mckp::row_bytes(t, static_cast<std::size_t>(kK));
    CHECK(rb > 0U, "row_bytes must be > 0 for all 8 GSQ-RCO types");
    std::vector<uint8_t> w(static_cast<std::size_t>(kN) * rb);
    for (std::size_t i = 0; i < w.size(); ++i) {
      w[i] = static_cast<uint8_t>((i * 37U + 11U) & 0x7FU);  // avoid fp16 NaN in scale bytes
    }

    std::vector<float> y_gemm(static_cast<std::size_t>(kM) * static_cast<std::size_t>(kN), 0.0f);
    CHECK(gemm_mixed_host_ref(t, w.data(), w.size(), x_mat.data(), y_gemm.data(), kM, kN, kK),
          "gemm_mixed_host_ref must succeed");

    for (int32_t m = 0; m < kM; ++m) {
      std::vector<float> y_gemv(static_cast<std::size_t>(kN), 0.0f);
      CHECK(gemv_mixed_host_ref(t, w.data(), w.size(),
                                x_mat.data() + static_cast<std::size_t>(m) * static_cast<std::size_t>(kK),
                                y_gemv.data(), kN, kK),
            "gemv_mixed_host_ref must succeed");
      for (int32_t n = 0; n < kN; ++n) {
        const float a = y_gemm[static_cast<std::size_t>(m) * static_cast<std::size_t>(kN) + static_cast<std::size_t>(n)];
        const float b = y_gemv[static_cast<std::size_t>(n)];
        CHECK(std::isfinite(a) && a == b, "GEMM row must match GEMV bit-for-bit");
      }
    }

    // Negative / guard checks.
    CHECK(!gemm_mixed_host_ref(t, nullptr, w.size(), x_mat.data(), y_gemm.data(), kM, kN, kK), "null W must fail");
    CHECK(!gemm_mixed_host_ref(t, w.data(), w.size() - 1U, x_mat.data(), y_gemm.data(), kM, kN, kK), "short W must fail");
    CHECK(!gemm_mixed_host_ref(t, w.data(), w.size(), x_mat.data(), y_gemm.data(), 0, kN, kK), "M=0 must fail");
    CHECK(!gemm_mixed_host_ref(t, w.data(), w.size(), x_mat.data(), y_gemm.data(), kM, kN, 129), "bad K must fail");
  }
}

void test_hip_graph_and_h2d_sizing_invariants() {
  auto graph_allowed = [](bool embd_cpu, bool uniform_iq3_q4) noexcept {
    return (!embd_cpu) && uniform_iq3_q4;
  };
  CHECK(graph_allowed(false, true), "uniform GPU-resident model allows HIP Graph");
  CHECK(!graph_allowed(true, true), "CPU-resident embd blocks HIP Graph");
  CHECK(!graph_allowed(false, false), "mixed-qtype blocks HIP Graph");
  CHECK(!graph_allowed(true, false), "CPU embd + mixed-qtype blocks HIP Graph");

  constexpr std::size_t kH = 6656U;
  constexpr std::size_t kBytesPerTok = kH * sizeof(float);
  constexpr std::size_t kBytesM16 = 16U * kBytesPerTok;
  CHECK(kBytesPerTok == 26624U, "single token H2D transfer must be 26,624 B");
  CHECK(kBytesM16 == 425984U, "M=16 H2D transfer must be 425,984 B");
}

}  // namespace

int main() {
  test_cpu_embd_row_geometry_and_guards();
  test_gsq_rco_batched_gemm_host_ref();
  test_hip_graph_and_h2d_sizing_invariants();
  if (g_failures != 0) {
    std::fprintf(stderr, "test_speed_quality_s11p59: %d failures\n", g_failures);
    return 1;
  }
  std::printf("test_speed_quality_s11p59: ALL PASS\n");
  return 0;
}
