#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <unordered_set>
#include <vector>

#include "../engine/src/mix/mix_longctx_yarn_leansparse.hpp"

namespace {

using namespace strata::mix;

int g_failures = 0;

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

double topk_recall(const std::vector<float>& ref_scores,
                   const std::vector<float>& approx_scores, std::size_t k) {
  const std::size_t n = ref_scores.size();
  if (n == 0 || k == 0 || approx_scores.size() != n) return 0.0;
  const std::size_t effective_k = std::min(k, n);
  const auto k_diff = static_cast<std::ptrdiff_t>(effective_k);
  std::vector<std::size_t> ref_idx(n), app_idx(n);
  std::iota(ref_idx.begin(), ref_idx.end(), 0);
  std::iota(app_idx.begin(), app_idx.end(), 0);

  std::partial_sort(ref_idx.begin(), ref_idx.begin() + k_diff, ref_idx.end(),
                    [&](std::size_t a, std::size_t b) {
                      return ref_scores[a] > ref_scores[b];
                    });
  std::partial_sort(app_idx.begin(), app_idx.begin() + k_diff, app_idx.end(),
                    [&](std::size_t a, std::size_t b) {
                      return approx_scores[a] > approx_scores[b];
                    });

  std::unordered_set<std::size_t> ref_set(ref_idx.begin(), ref_idx.begin() + k_diff);
  std::size_t hits = 0;
  for (std::size_t i = 0; i < effective_k; ++i) {
    if (ref_set.count(app_idx[i]) > 0) ++hits;
  }
  return static_cast<double>(hits) / static_cast<double>(effective_k);
}

void test_1m_vram_compression_accounting() {
  // Using representative 1M ix_pooled total: 1,280 MiB FP16/BF16 baseline
  // = 5,242,880 vectors of dim=128 (5,242,880 * 128 * 2B = 1,342,177,280 B = 1,280 MiB)
  constexpr std::size_t kNumVecs = 5242880;
  constexpr std::size_t kDim = 128;

  const auto acc_int8 = LeanSparseQuantizer::compute_accounting(
      kNumVecs, kDim, LeanSparseMode::Int8Symmetric, 64);
  const auto acc_int4 = LeanSparseQuantizer::compute_accounting(
      kNumVecs, kDim, LeanSparseMode::Int4PackedSymmetric, 64);

  const double int8_mib =
      static_cast<double>(acc_int8.total_quantized_bytes()) / (1024.0 * 1024.0);
  const double int4_mib =
      static_cast<double>(acc_int4.total_quantized_bytes()) / (1024.0 * 1024.0);

  CHECK(int8_mib < 700.0 && int8_mib > 300.0,
        "INT8 1M ix_pooled must be < 700 MiB (vs 1,280 MiB FP16)");
  CHECK(int4_mib < 360.0 && int4_mib > 150.0,
        "INT4 packed 1M ix_pooled must be < 360 MiB (~170-340 MiB target)");
  CHECK(acc_int4.total_quantized_bytes() < acc_int8.total_quantized_bytes(),
        "INT4 packed must be strictly smaller than INT8");
}

void test_needle_and_topk_recall_parity() {
  constexpr std::size_t kBlocks = 4096;  // 256K..1M representative block scan
  constexpr std::size_t kDim = 128;

  std::uint32_t seed = 0x1048576u;
  auto next_f = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    const int32_t s = static_cast<int32_t>((seed >> 8) & 0xFFFFu) - 32768;
    return static_cast<float>(s) / 32768.0f;
  };

  std::vector<float> query(kDim);
  for (auto& q : query) q = next_f();

  std::vector<std::vector<float>> keys(kBlocks, std::vector<float>(kDim));
  for (std::size_t b = 0; b < kBlocks; ++b) {
    for (std::size_t d = 0; d < kDim; ++d) {
      keys[b][d] = next_f();
    }
  }

  // Inject 3 planted bilingual needle blocks at start, middle, and far tail
  const std::size_t needles[3] = {17, 2048, 4091};
  for (int n = 0; n < 3; ++n) {
    const float boost = 0.85f + 0.05f * static_cast<float>(n);
    for (std::size_t d = 0; d < kDim; ++d) {
      keys[needles[n]][d] = query[d] * boost + 0.05f * next_f();
    }
  }

  std::vector<float> ref_scores(kBlocks, 0.0f);
  std::vector<float> int8_scores(kBlocks, 0.0f);
  std::vector<float> int4_scores(kBlocks, 0.0f);

  for (std::size_t b = 0; b < kBlocks; ++b) {
    float dot = 0.0f;
    for (std::size_t d = 0; d < kDim; ++d) dot += query[d] * keys[b][d];
    ref_scores[b] = dot;

    const auto q8 = LeanSparseQuantizer::quantize_int8(keys[b].data(), kDim, 64);
    const auto q4 = LeanSparseQuantizer::quantize_int4(keys[b].data(), kDim, 64);
    int8_scores[b] = LeanSparseQuantizer::dot_int8(query.data(), q8);
    int4_scores[b] = LeanSparseQuantizer::dot_int4(query.data(), q4);
    CHECK(std::isfinite(int8_scores[b]) && std::isfinite(int4_scores[b]),
          "quantized block scores must be finite");
  }

  // 1. All 3 planted needles must be ranked in top-3 for both INT8 and INT4!
  auto check_needles_top3 = [&](const std::vector<float>& scores, const char* label) {
    std::vector<std::size_t> idx(kBlocks);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 3, idx.end(),
                      [&](std::size_t a, std::size_t b) {
                        return scores[a] > scores[b];
                      });
    std::unordered_set<std::size_t> top3(idx.begin(), idx.begin() + 3);
    int found = 0;
    for (std::size_t nid : needles) {
      if (top3.count(nid) > 0) ++found;
    }
    CHECK(found == 3, label);
  };
  check_needles_top3(ref_scores, "FP32 reference must recover 3/3 needles in top-3");
  check_needles_top3(int8_scores, "INT8 LeanSparse must recover 3/3 needles in top-3");
  check_needles_top3(int4_scores, "INT4 LeanSparse must recover 3/3 needles in top-3");

  // 2. Top-K recall gates
  const double r16_int8 = topk_recall(ref_scores, int8_scores, 16);
  const double r64_int8 = topk_recall(ref_scores, int8_scores, 64);
  const double r64_int4 = topk_recall(ref_scores, int4_scores, 64);

  CHECK(r16_int8 >= 0.93, "INT8 Recall@16 must be >= 93%");
  CHECK(r64_int8 >= 0.95, "INT8 Recall@64 must be >= 95%");
  CHECK(r64_int4 >= 0.85, "INT4 Recall@64 must be >= 85%");
}

}  // namespace

int main() {
  test_1m_vram_compression_accounting();
  test_needle_and_topk_recall_parity();
  if (g_failures > 0) {
    std::fprintf(stderr, "leansparse_1m_recall_parity_test: %d FAILURES\n",
                 g_failures);
    return 1;
  }
  std::printf("leansparse_1m_recall_parity_test: ALL PASS\n");
  return 0;
}
