#include "nemochonk_zen5_threadpool.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <vector>

namespace {

using namespace strata::nemochonk;
using namespace strata::nemochonk::cpu;

int g_failures = 0;

void check_true(bool cond, const char* msg, int line) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, msg);
    ++g_failures;
  }
}

#define EXPECT_TRUE(cond) check_true((cond), #cond, __LINE__)

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, uint32_t* bit_mismatches) {
  if (bit_mismatches) *bit_mismatches = 0U;
  if (a.size() != b.size()) {
    if (bit_mismatches) *bit_mismatches = static_cast<uint32_t>(std::max(a.size(), b.size()));
    return std::numeric_limits<float>::infinity();
  }
  float max_d = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (!std::isfinite(d) || d > max_d) max_d = d;
    if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
      if (bit_mismatches) ++(*bit_mismatches);
    }
  }
  return max_d;
}

std::vector<uint8_t> make_random_mxfp4_matrix(uint32_t rows, uint32_t k, std::mt19937& rng) {
  const uint32_t blocks_per_row = (k + kMxfp4BlockSize - 1U) / kMxfp4BlockSize;
  const size_t stride = static_cast<size_t>(blocks_per_row) * kMxfp4BytesPerBlock;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * stride, 0U);
  std::uniform_int_distribution<int> code_dist(0, 15);
  std::uniform_int_distribution<int> exp_dist(121, 128); // 2^-6 .. 2^1

  uint8_t codes[32]{};
  for (uint32_t r = 0; r < rows; ++r) {
    uint8_t* row_ptr = buf.data() + static_cast<size_t>(r) * stride;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      for (uint32_t j = 0; j < 32U; ++j) {
        codes[j] = static_cast<uint8_t>(code_dist(rng));
      }
      const uint8_t e8m0 = static_cast<uint8_t>(exp_dist(rng));
      pack_mxfp4_block(codes, e8m0, row_ptr + static_cast<size_t>(b) * kMxfp4BytesPerBlock);
    }
  }
  return buf;
}

std::vector<uint8_t> make_random_q8_0_matrix(uint32_t rows, uint32_t k, std::mt19937& rng) {
  const uint32_t blocks_per_row = (k + kQ8_0BlockSize - 1U) / kQ8_0BlockSize;
  const size_t stride = static_cast<size_t>(blocks_per_row) * kQ8_0BytesPerBlock;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * stride, 0U);
  std::uniform_int_distribution<int> q_dist(-64, 64);
  std::uniform_real_distribution<float> scale_dist(0.005f, 0.05f);

  int8_t qs[32]{};
  for (uint32_t r = 0; r < rows; ++r) {
    uint8_t* row_ptr = buf.data() + static_cast<size_t>(r) * stride;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
      for (uint32_t j = 0; j < 32U; ++j) {
        qs[j] = static_cast<int8_t>(q_dist(rng));
      }
      const uint16_t d_fp16 = fp32_to_fp16(scale_dist(rng));
      pack_q8_0_block(qs, d_fp16, row_ptr + static_cast<size_t>(b) * kQ8_0BytesPerBlock);
    }
  }
  return buf;
}

// Custom runtime-registered codec (2-bit ternary: 4 weights/byte) to verify pluggability.
float dot_row_ternary_custom(const uint8_t* weights, const float* act, uint32_t k) {
  if (!weights || !act || k == 0U) return 0.0f;
  double acc = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const uint8_t byte = weights[i >> 2U];
    const uint8_t code = static_cast<uint8_t>((byte >> ((i & 3U) * 2U)) & 0x03U);
    const float a = sanitize_finite_f32(act[i]);
    if (code == 1U) acc += static_cast<double>(a);
    else if (code == 2U) acc -= static_cast<double>(a);
  }
  const float out = static_cast<float>(acc);
  return std::isfinite(out) ? out : 0.0f;
}

void test_config_and_l3_tiling() {
  EXPECT_TRUE(clamp_zen5_thread_count(0U) == 1U);
  EXPECT_TRUE(clamp_zen5_thread_count(1U) == 1U);
  EXPECT_TRUE(clamp_zen5_thread_count(8U) == 8U);
  EXPECT_TRUE(clamp_zen5_thread_count(16U) == 16U);
  EXPECT_TRUE(clamp_zen5_thread_count(64U) == 16U);

  Zen5ColdExpertExecutor default_exec;
  EXPECT_TRUE(default_exec.num_threads() == kZen5DefaultThreads);

  // Verify L3 tiling fits per-core working set cleanly inside 32 MiB shared L3.
  const uint64_t mxfp4_up_stride = (kMoeExpertLatentDim / kMxfp4BlockSize) * kMxfp4BytesPerBlock;
  const uint64_t mxfp4_down_stride = (kMoeExpertHiddenDim / kMxfp4BlockSize) * kMxfp4BytesPerBlock;
  const uint32_t up_tile = compute_l3_row_tile(mxfp4_up_stride, kMoeExpertLatentDim * sizeof(float), 8U);
  const uint32_t down_tile =
      compute_l3_row_tile(mxfp4_down_stride, kMoeExpertHiddenDim * sizeof(float), 8U);

  EXPECT_TRUE(up_tile >= kZen5MinTileRows && up_tile <= kZen5MaxTileRows);
  EXPECT_TRUE(down_tile >= kZen5MinTileRows && down_tile <= kZen5MaxTileRows);
  EXPECT_TRUE((up_tile % kZen5CacheLineFloats) == 0U);
  EXPECT_TRUE((down_tile % kZen5CacheLineFloats) == 0U);

  // Total 8-core simultaneous tile footprint must stay well within 32 MiB shared L3.
  const uint64_t total_up_l3_bytes = 8ULL * static_cast<uint64_t>(up_tile) * mxfp4_up_stride;
  const uint64_t total_down_l3_bytes = 8ULL * static_cast<uint64_t>(down_tile) * mxfp4_down_stride;
  EXPECT_TRUE(total_up_l3_bytes < kZen5L3CacheBytes / 4ULL);
  EXPECT_TRUE(total_down_l3_bytes < kZen5L3CacheBytes / 4ULL);
}

void test_cache_line_64b_isolation() {
  // Compile-time and runtime 64-byte alignment verification for per-worker state & accumulators.
  EXPECT_TRUE(alignof(Zen5WorkerSlot) == 64U);
  EXPECT_TRUE((sizeof(Zen5WorkerSlot) % 64U) == 0U);
  EXPECT_TRUE(alignof(Zen5WorkerAccumulator) == 64U);
  EXPECT_TRUE((sizeof(Zen5WorkerAccumulator) % 64U) == 0U);

  Zen5ColdExpertExecutor exec8(8U);
  for (uint32_t w = 0U; w < 8U; ++w) {
    const auto slot_addr = reinterpret_cast<uintptr_t>(&exec8.worker_slot(w));
    const auto acc_addr = reinterpret_cast<uintptr_t>(&exec8.worker_accumulator(w));
    const auto buf_addr = reinterpret_cast<uintptr_t>(exec8.worker_accumulator(w).tile_buf);
    EXPECT_TRUE((slot_addr % 64U) == 0U);
    EXPECT_TRUE((acc_addr % 64U) == 0U);
    EXPECT_TRUE((buf_addr % 64U) == 0U);
    EXPECT_TRUE(exec8.worker_slot(w).worker_id == w);

    if (w > 0U) {
      const auto prev_slot_addr = reinterpret_cast<uintptr_t>(&exec8.worker_slot(w - 1U));
      const auto prev_acc_addr = reinterpret_cast<uintptr_t>(&exec8.worker_accumulator(w - 1U));
      EXPECT_TRUE((slot_addr - prev_slot_addr) >= 64U);
      EXPECT_TRUE((acc_addr - prev_acc_addr) >= 64U);
    }
  }
}

void test_zen5_stream_store_f32_parity() {
  // Guard null and zero-length calls cleanly.
  zen5_stream_store_f32(nullptr, nullptr, 0U);
  float dummy = 1.0f;
  zen5_stream_store_f32(&dummy, &dummy, 0U);
  EXPECT_TRUE(dummy == 1.0f);

  // 64-byte aligned destination and source storage with canary margins.
  constexpr size_t kMaxElems = 3104U;
  constexpr size_t kCanaryFloats = 16U; // 64 bytes before and after
  constexpr float kCanaryVal = -987654.25f;

  struct alignas(64) AlignedBuf {
    std::array<float, kMaxElems + 2U * kCanaryFloats> data{};
  };

  auto dst_holder = std::make_unique<AlignedBuf>();
  auto src_holder = std::make_unique<AlignedBuf>();
  EXPECT_TRUE((reinterpret_cast<uintptr_t>(dst_holder->data.data()) % 64U) == 0U);

  std::mt19937 rng(9700512U);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  for (size_t i = 0U; i < kMaxElems; ++i) {
    src_holder->data[i] = dist(rng);
  }
  // Inject edge IEEE-754 bit patterns (negative zero, subnormal, +inf, -inf).
  src_holder->data[0] = -0.0f;
  src_holder->data[1] = 0.0f;
  src_holder->data[2] = std::numeric_limits<float>::denorm_min();
  src_holder->data[3] = std::numeric_limits<float>::infinity();
  src_holder->data[4] = -std::numeric_limits<float>::infinity();

  // 1. Aligned destination across multiples of 16 AND unaligned tail lengths.
  const std::array<size_t, 16> aligned_sizes = {
      0U, 1U, 7U, 15U, 16U, 17U, 31U, 32U, 33U, 63U, 64U, 65U, 255U, 256U, 769U, 3072U};

  for (size_t n : aligned_sizes) {
    dst_holder->data.fill(kCanaryVal);
    float* dst = dst_holder->data.data() + kCanaryFloats;
    EXPECT_TRUE((reinterpret_cast<uintptr_t>(dst) % 64U) == 0U);

    zen5_stream_store_f32(dst, src_holder->data.data(), n);

    for (size_t c = 0U; c < kCanaryFloats; ++c) {
      EXPECT_TRUE(std::bit_cast<uint32_t>(dst_holder->data[c]) ==
                  std::bit_cast<uint32_t>(kCanaryVal));
    }
    for (size_t i = 0U; i < n; ++i) {
      EXPECT_TRUE(std::bit_cast<uint32_t>(dst[i]) ==
                  std::bit_cast<uint32_t>(src_holder->data[i]));
    }
    for (size_t c = 0U; c < kCanaryFloats; ++c) {
      EXPECT_TRUE(std::bit_cast<uint32_t>(dst[n + c]) ==
                  std::bit_cast<uint32_t>(kCanaryVal));
    }
  }

  // 2. Unaligned destination offsets (1, 3, 7, 15 floats off 64B boundary) + unaligned tails.
  const std::array<size_t, 4> offsets = {1U, 3U, 7U, 15U};
  const std::array<size_t, 7> unaligned_sizes = {1U, 5U, 15U, 16U, 17U, 49U, 273U};
  for (size_t off : offsets) {
    for (size_t n : unaligned_sizes) {
      dst_holder->data.fill(kCanaryVal);
      float* dst = dst_holder->data.data() + kCanaryFloats + off;
      const float* src = src_holder->data.data() + off;

      zen5_stream_store_f32(dst, src, n);

      for (size_t i = 0U; i < kCanaryFloats + off; ++i) {
        EXPECT_TRUE(std::bit_cast<uint32_t>(dst_holder->data[i]) ==
                    std::bit_cast<uint32_t>(kCanaryVal));
      }
      for (size_t i = 0U; i < n; ++i) {
        EXPECT_TRUE(std::bit_cast<uint32_t>(dst[i]) == std::bit_cast<uint32_t>(src[i]));
      }
      for (size_t c = 0U; c < kCanaryFloats; ++c) {
        EXPECT_TRUE(std::bit_cast<uint32_t>(dst[n + c]) ==
                    std::bit_cast<uint32_t>(kCanaryVal));
      }
    }
  }
}

void test_hybrid_spin_pause_and_condvar_barrier_modes() {
  // Exercise both spin-pause fast path (default kZen5DefaultSpinPauseIters) and
  // immediate condvar sleep fallback (spin_pause_iters = 0) across 1, 4, and 8 threads.
  for (uint32_t spin_iters : {0U, 64U, kZen5DefaultSpinPauseIters}) {
    Zen5ThreadPool pool1(1U, spin_iters);
    Zen5ThreadPool pool4(4U, spin_iters);
    Zen5ThreadPool pool8(8U, spin_iters);
    EXPECT_TRUE(pool8.spin_pause_iters() == spin_iters);

    constexpr uint32_t kElems = 512U;
    std::vector<uint64_t> out1(kElems, 0ULL);
    std::vector<uint64_t> out4(kElems, 0ULL);
    std::vector<uint64_t> out8(kElems, 0ULL);

    // Simulate 40 back-to-back MoE layers.
    for (uint32_t layer = 0U; layer < 40U; ++layer) {
      auto run = [&](Zen5ThreadPool& pool, std::vector<uint64_t>& out) {
        pool.parallel_for_static_with_worker(
            kElems, [&](uint32_t /*worker_id*/, uint32_t begin, uint32_t end) {
              for (uint32_t i = begin; i < end; ++i) {
                out[i] = out[i] * 31ULL + static_cast<uint64_t>(layer * 17U + i + 1U);
              }
            });
      };
      run(pool1, out1);
      run(pool4, out4);
      run(pool8, out8);
    }

    EXPECT_TRUE(out1 == out4);
    EXPECT_TRUE(out1 == out8);
    EXPECT_TRUE(pool8.worker_slot(0U).jobs_executed == 40ULL);
  }
}

void test_bit_identical_full_top10_cold_experts() {
  // Full NemoChonk-Nano-95B-A7B dimensions:
  // dim=3072 -> expert_latent=768 -> top-10 cold experts (expert_hidden=4096) -> dim=3072
  std::mt19937 rng(20261218U);
  ExpertDequantDotRegistry registry;

  const FullMoeColdExpertDims dims{};
  EXPECT_TRUE(dims.model_dim == 3072U);
  EXPECT_TRUE(dims.latent_dim == 768U);
  EXPECT_TRUE(dims.hidden_dim == 4096U);

  auto w_in_buf = make_random_mxfp4_matrix(dims.latent_dim, dims.model_dim, rng);
  auto w_out_buf = make_random_mxfp4_matrix(dims.model_dim, dims.latent_dim, rng);
  FullMoeProjectionWeights proj{w_in_buf.data(), w_out_buf.data(), 0ULL, 0ULL};

  constexpr uint32_t kNumExperts = 12U;
  std::vector<std::vector<uint8_t>> w_up_bufs(kNumExperts);
  std::vector<std::vector<uint8_t>> w_down_bufs(kNumExperts);
  std::vector<BottleneckExpertWeights> table(kNumExperts);
  for (uint32_t e = 0; e < kNumExperts; ++e) {
    w_up_bufs[e] = make_random_mxfp4_matrix(dims.hidden_dim, dims.latent_dim, rng);
    w_down_bufs[e] = make_random_mxfp4_matrix(dims.latent_dim, dims.hidden_dim, rng);
    table[e] = BottleneckExpertWeights{w_up_bufs[e].data(), w_down_bufs[e].data(), 0ULL, 0ULL};
  }

  std::uniform_real_distribution<float> act_dist(-0.5f, 0.5f);
  std::vector<float> x_model(dims.model_dim);
  for (float& v : x_model) v = act_dist(rng);

  // Route top-10 cold experts via the reference NORMALIZED_SIGMOID router.
  std::vector<float> logits(kNumExperts);
  std::vector<float> bias(kNumExperts, 0.0f);
  for (uint32_t e = 0; e < kNumExperts; ++e) {
    logits[e] = act_dist(rng) * 4.0f;
  }
  const auto picks = route_512_top10_normalized_sigmoid(logits.data(), bias.data(), kNumExperts);

  Zen5ColdExpertExecutor exec1(1U);
  Zen5ColdExpertExecutor exec4(4U);
  Zen5ColdExpertExecutor exec8(8U);

  std::vector<float> y1(dims.model_dim, 0.0f);
  std::vector<float> y4(dims.model_dim, 0.0f);
  std::vector<float> y8(dims.model_dim, 0.0f);

  EXPECT_TRUE(exec1.execute_cold_experts_full(
      registry, "MXFP4", proj, picks.data(), kMoeTopK, table.data(), kNumExperts,
      x_model.data(), y1.data(), dims));
  EXPECT_TRUE(exec4.execute_cold_experts_full(
      registry, "MXFP4", proj, picks.data(), kMoeTopK, table.data(), kNumExperts,
      x_model.data(), y4.data(), dims));
  EXPECT_TRUE(exec8.execute_cold_experts_full(
      registry, "MXFP4", proj, picks.data(), kMoeTopK, table.data(), kNumExperts,
      x_model.data(), y8.data(), dims));

  // Verify non-trivial output (not all zeros).
  float max_abs_y = 0.0f;
  for (float v : y1) max_abs_y = std::max(max_abs_y, std::fabs(v));
  EXPECT_TRUE(max_abs_y > 1e-3f);

  uint32_t bits_1_vs_4 = 0U;
  uint32_t bits_1_vs_8 = 0U;
  uint32_t bits_4_vs_8 = 0U;
  const float diff_1_vs_4 = max_abs_diff(y1, y4, &bits_1_vs_4);
  const float diff_1_vs_8 = max_abs_diff(y1, y8, &bits_1_vs_8);
  const float diff_4_vs_8 = max_abs_diff(y4, y8, &bits_4_vs_8);

  EXPECT_TRUE(diff_1_vs_4 == 0.0f && bits_1_vs_4 == 0U);
  EXPECT_TRUE(diff_1_vs_8 == 0.0f && bits_1_vs_8 == 0U);
  EXPECT_TRUE(diff_4_vs_8 == 0.0f && bits_4_vs_8 == 0U);

  // Also verify latent-space execution matches accumulate_routed_cold_experts_ffn bit-for-bit.
  std::vector<float> x_latent(dims.latent_dim);
  for (float& v : x_latent) v = act_dist(rng);

  std::vector<float> ref_latent(dims.latent_dim, 0.0f);
  std::vector<float> par_latent(dims.latent_dim, 0.0f);
  const BottleneckExpertDims bdims{dims.latent_dim, dims.hidden_dim};

  EXPECT_TRUE(accumulate_routed_cold_experts_ffn(
      registry, "MXFP4", picks.data(), kMoeTopK, table.data(), kNumExperts,
      x_latent.data(), ref_latent.data(), bdims, true));
  EXPECT_TRUE(exec8.execute_cold_experts_latent(
      registry, "MXFP4", picks.data(), kMoeTopK, table.data(), kNumExperts,
      x_latent.data(), par_latent.data(), bdims, true));

  uint32_t ref_bit_diff = 0U;
  const float ref_max_diff = max_abs_diff(ref_latent, par_latent, &ref_bit_diff);
  EXPECT_TRUE(ref_max_diff == 0.0f && ref_bit_diff == 0U);
}

void test_pluggable_codecs_q8_and_custom() {
  std::mt19937 rng(777U);
  ExpertDequantDotRegistry registry;
  EXPECT_TRUE(registry.register_kernel("Ternary_1_58b_Custom", &dot_row_ternary_custom, 32U, 8U));

  const BottleneckExpertDims dims{128U, 256U};
  constexpr uint32_t kNumExperts = 10U;

  std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
  std::vector<float> x_latent(dims.latent_dim);
  for (float& v : x_latent) v = act_dist(rng);

  std::array<RoutedExpertPick, kMoeTopK> picks{};
  for (uint32_t p = 0; p < kMoeTopK; ++p) {
    picks[p] = RoutedExpertPick{static_cast<uint16_t>(p), 0.316f * (1.0f + 0.05f * static_cast<float>(p))};
  }

  // Q8_0 parity across 1 vs 8 threads.
  {
    std::vector<std::vector<uint8_t>> up(kNumExperts), down(kNumExperts);
    std::vector<BottleneckExpertWeights> table(kNumExperts);
    for (uint32_t e = 0; e < kNumExperts; ++e) {
      up[e] = make_random_q8_0_matrix(dims.hidden_dim, dims.latent_dim, rng);
      down[e] = make_random_q8_0_matrix(dims.latent_dim, dims.hidden_dim, rng);
      table[e] = BottleneckExpertWeights{up[e].data(), down[e].data(), 0ULL, 0ULL};
    }

    Zen5ColdExpertExecutor exec1(1U);
    Zen5ColdExpertExecutor exec8(8U);
    std::vector<float> y1(dims.latent_dim), y8(dims.latent_dim);
    EXPECT_TRUE(exec1.execute_cold_experts_latent(
        registry, "Q8_0", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y1.data(), dims, true));
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "Q8_0", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y8.data(), dims, true));

    uint32_t bit_diff = 0U;
    EXPECT_TRUE(max_abs_diff(y1, y8, &bit_diff) == 0.0f && bit_diff == 0U);
  }

  // Custom runtime-registered codec parity across 1 vs 4 vs 8 threads.
  {
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const size_t up_row_bytes = (dims.latent_dim + 3U) / 4U;
    const size_t down_row_bytes = (dims.hidden_dim + 3U) / 4U;
    std::vector<std::vector<uint8_t>> up(kNumExperts), down(kNumExperts);
    std::vector<BottleneckExpertWeights> table(kNumExperts);
    for (uint32_t e = 0; e < kNumExperts; ++e) {
      up[e].resize(dims.hidden_dim * up_row_bytes);
      down[e].resize(dims.latent_dim * down_row_bytes);
      for (uint8_t& b : up[e]) b = static_cast<uint8_t>(byte_dist(rng));
      for (uint8_t& b : down[e]) b = static_cast<uint8_t>(byte_dist(rng));
      table[e] = BottleneckExpertWeights{up[e].data(), down[e].data(), 0ULL, 0ULL};
    }

    Zen5ColdExpertExecutor exec1(1U);
    Zen5ColdExpertExecutor exec4(4U);
    Zen5ColdExpertExecutor exec8(8U);
    std::vector<float> y1(dims.latent_dim), y4(dims.latent_dim), y8(dims.latent_dim);
    EXPECT_TRUE(exec1.execute_cold_experts_latent(
        registry, "Ternary_1_58b_Custom", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y1.data(), dims, true));
    EXPECT_TRUE(exec4.execute_cold_experts_latent(
        registry, "Ternary_1_58b_Custom", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y4.data(), dims, true));
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "Ternary_1_58b_Custom", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y8.data(), dims, true));

    uint32_t b14 = 0U, b18 = 0U;
    EXPECT_TRUE(max_abs_diff(y1, y4, &b14) == 0.0f && b14 == 0U);
    EXPECT_TRUE(max_abs_diff(y1, y8, &b18) == 0.0f && b18 == 0U);
  }
}

void test_stress_200_back_to_back_moe_dispatches() {
  std::mt19937 rng(9700U);
  ExpertDequantDotRegistry registry;

  const BottleneckExpertDims dims{256U, 512U};
  constexpr uint32_t kNumExperts = 16U;
  std::vector<std::vector<uint8_t>> up(kNumExperts), down(kNumExperts);
  std::vector<BottleneckExpertWeights> table(kNumExperts);
  for (uint32_t e = 0; e < kNumExperts; ++e) {
    up[e] = make_random_mxfp4_matrix(dims.hidden_dim, dims.latent_dim, rng);
    down[e] = make_random_mxfp4_matrix(dims.latent_dim, dims.hidden_dim, rng);
    table[e] = BottleneckExpertWeights{up[e].data(), down[e].data(), 0ULL, 0ULL};
  }

  std::uniform_real_distribution<float> act_dist(-0.75f, 0.75f);
  std::vector<float> x_latent(dims.latent_dim);
  for (float& v : x_latent) v = act_dist(rng);

  Zen5ColdExpertExecutor exec1(1U);
  Zen5ColdExpertExecutor exec4(4U);
  Zen5ColdExpertExecutor exec8(8U);

  std::vector<float> y1(dims.latent_dim, 0.0f);
  std::vector<float> y4(dims.latent_dim, 0.0f);
  std::vector<float> y8(dims.latent_dim, 0.0f);

  constexpr uint32_t kNumLayers = 200U;
  for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
    std::array<RoutedExpertPick, kMoeTopK> picks{};
    for (uint32_t p = 0; p < kMoeTopK; ++p) {
      picks[p].expert_id = static_cast<uint16_t>((layer * 3U + p) % kNumExperts);
      picks[p].weight = 0.2f + 0.03f * static_cast<float>((layer + p) % 7U);
    }

    // Perturb one activation lane deterministically each layer.
    x_latent[layer % dims.latent_dim] =
        std::sin(static_cast<float>(layer + 1U) * 0.13f) * 0.5f;

    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "MXFP4", picks.data(), kMoeTopK, table.data(), kNumExperts,
        x_latent.data(), y8.data(), dims, true));

    // Spot-check exact bit-identity against 1-thread and 4-thread references every 20 layers and on final layer.
    if ((layer % 20U) == 0U || layer == kNumLayers - 1U) {
      EXPECT_TRUE(exec1.execute_cold_experts_latent(
          registry, "MXFP4", picks.data(), kMoeTopK, table.data(), kNumExperts,
          x_latent.data(), y1.data(), dims, true));
      EXPECT_TRUE(exec4.execute_cold_experts_latent(
          registry, "MXFP4", picks.data(), kMoeTopK, table.data(), kNumExperts,
          x_latent.data(), y4.data(), dims, true));
      uint32_t bit_diff_18 = 0U;
      uint32_t bit_diff_14 = 0U;
      const float d18 = max_abs_diff(y1, y8, &bit_diff_18);
      const float d14 = max_abs_diff(y1, y4, &bit_diff_14);
      EXPECT_TRUE(d18 == 0.0f && bit_diff_18 == 0U);
      EXPECT_TRUE(d14 == 0.0f && bit_diff_14 == 0U);
    }
  }

  EXPECT_TRUE(exec8.dispatch_count() == kNumLayers);
}

void test_empty_single_expert_and_edge_cases() {
  std::mt19937 rng(12345U);
  ExpertDequantDotRegistry registry;
  const BottleneckExpertDims dims{96U, 192U};

  auto w_up = make_random_mxfp4_matrix(dims.hidden_dim, dims.latent_dim, rng);
  auto w_down = make_random_mxfp4_matrix(dims.latent_dim, dims.hidden_dim, rng);
  BottleneckExpertWeights table[1] = {{w_up.data(), w_down.data(), 0ULL, 0ULL}};

  std::vector<float> x_latent(dims.latent_dim, 0.25f);
  Zen5ColdExpertExecutor exec1(1U);
  Zen5ColdExpertExecutor exec4(4U);
  Zen5ColdExpertExecutor exec8(8U);

  // 1. Empty picks with zero_init_output = true -> zeroes output cleanly.
  {
    std::vector<float> y(dims.latent_dim, 42.0f);
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "MXFP4", nullptr, 0U, table, 1U, x_latent.data(), y.data(), dims, true));
    for (float v : y) EXPECT_TRUE(v == 0.0f);
  }

  // 2. Empty picks with zero_init_output = false -> preserves existing output.
  {
    std::vector<float> y(dims.latent_dim, 3.5f);
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "MXFP4", nullptr, 0U, table, 1U, x_latent.data(), y.data(), dims, false));
    for (float v : y) EXPECT_TRUE(v == 3.5f);
  }

  // 3. Single expert pick -> bit-identical across 1, 4, and 8 threads.
  {
    const RoutedExpertPick single_pick{0U, 1.75f};
    std::vector<float> y1(dims.latent_dim, 0.0f);
    std::vector<float> y4(dims.latent_dim, 0.0f);
    std::vector<float> y8(dims.latent_dim, 0.0f);
    EXPECT_TRUE(exec1.execute_cold_experts_latent(
        registry, "MXFP4", &single_pick, 1U, table, 1U, x_latent.data(), y1.data(), dims, true));
    EXPECT_TRUE(exec4.execute_cold_experts_latent(
        registry, "MXFP4", &single_pick, 1U, table, 1U, x_latent.data(), y4.data(), dims, true));
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "MXFP4", &single_pick, 1U, table, 1U, x_latent.data(), y8.data(), dims, true));

    uint32_t b14 = 0U, b18 = 0U;
    EXPECT_TRUE(max_abs_diff(y1, y4, &b14) == 0.0f && b14 == 0U);
    EXPECT_TRUE(max_abs_diff(y1, y8, &b18) == 0.0f && b18 == 0U);
  }

  // 4. Zero-weight picks and duplicate expert IDs -> deterministic and race-free.
  {
    const RoutedExpertPick picks[3] = {
        {0U, 0.0f},
        {0U, 0.5f},
        {0U, 0.5f},
    };
    std::vector<float> y1(dims.latent_dim, 0.0f);
    std::vector<float> y8(dims.latent_dim, 0.0f);
    EXPECT_TRUE(exec1.execute_cold_experts_latent(
        registry, "MXFP4", picks, 3U, table, 1U, x_latent.data(), y1.data(), dims, true));
    EXPECT_TRUE(exec8.execute_cold_experts_latent(
        registry, "MXFP4", picks, 3U, table, 1U, x_latent.data(), y8.data(), dims, true));
    uint32_t b18 = 0U;
    EXPECT_TRUE(max_abs_diff(y1, y8, &b18) == 0.0f && b18 == 0U);
  }

  // 5. Invalid inputs return false cleanly without deadlocking.
  {
    std::vector<float> y(dims.latent_dim, 0.0f);
    const RoutedExpertPick bad_eid{5U, 1.0f};
    EXPECT_TRUE(!exec8.execute_cold_experts_latent(
        registry, "MXFP4", &bad_eid, 1U, table, 1U, x_latent.data(), y.data(), dims, true));
    const RoutedExpertPick ok_eid{0U, 1.0f};
    EXPECT_TRUE(!exec8.execute_cold_experts_latent(
        registry, "UnknownCodec", &ok_eid, 1U, table, 1U, x_latent.data(), y.data(), dims, true));
    EXPECT_TRUE(!exec8.execute_cold_experts_latent(
        registry, "MXFP4", &ok_eid, 1U, table, 1U, nullptr, y.data(), dims, true));
  }
}

void test_clean_raii_destructor_teardown() {
  // Idle teardown for 1, 4, 8, and 16 threads (no jobs dispatched).
  for (uint32_t tc : {1U, 4U, 8U, 16U}) {
    auto pool = std::make_unique<Zen5ThreadPool>(tc);
    EXPECT_TRUE(pool->num_threads() == tc);
    EXPECT_TRUE(pool->background_worker_count() == tc - 1U);
    pool.reset();
  }

  // Repeated create -> parallel_for_static -> immediate RAII destroy cycle.
  for (uint32_t iter = 0; iter < 16U; ++iter) {
    Zen5ThreadPool pool(8U);
    std::array<uint32_t, 64> slots{};
    pool.parallel_for_static(static_cast<uint32_t>(slots.size()), [&](uint32_t begin, uint32_t end) {
      for (uint32_t i = begin; i < end; ++i) {
        slots[i] = i + iter + 1U;
      }
    });
    for (uint32_t i = 0; i < slots.size(); ++i) {
      EXPECT_TRUE(slots[i] == i + iter + 1U);
    }
  }
}

} // namespace

int main() {
  test_config_and_l3_tiling();
  test_cache_line_64b_isolation();
  test_zen5_stream_store_f32_parity();
  test_hybrid_spin_pause_and_condvar_barrier_modes();
  test_bit_identical_full_top10_cold_experts();
  test_pluggable_codecs_q8_and_custom();
  test_stress_200_back_to_back_moe_dispatches();
  test_empty_single_expert_and_edge_cases();
  test_clean_raii_destructor_teardown();

  if (g_failures != 0) {
    std::fprintf(stderr, "FAILED: %d failure(s) in test_zen5_threadpool\n", g_failures);
    return 1;
  }
  std::printf("PASS: test_zen5_threadpool (ISA=%s, default_threads=%u, L3=%llu MiB)\n",
              active_simd_isa_name(),
              kZen5DefaultThreads,
              static_cast<unsigned long long>(kZen5L3CacheBytes / (1024ULL * 1024ULL)));
  return 0;
}
