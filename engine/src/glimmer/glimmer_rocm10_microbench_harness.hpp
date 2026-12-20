#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 10 Host Microbenchmark Suite &
// ROCm 10.2 (gfx1101 / RX 7800 XT) Hardware Verification Harness (--microbench)
//
// Drop-in C++20 header (namespace strata::glimmer::microbench) implementing:
//   - MicrobenchEntry & MicrobenchReport telemetry types
//   - validate_rx7800xt_bw_gbs() hardware bandwidth sanity check
//   - run_phase10_host_microbench(iterations = 20): steady_clock wall-clock
//     microbenchmarks over 5 live Glimmer hot-path primitives:
//       1. q8_1_fast_quant_6656   (glimmer_q8_1_quant_fast.hpp)
//       2. ffn_78block_mask_19968 (glimmer_swiglu_neuron_pruner.hpp)
//       3. turboquant_fwht_128    (glimmer_turboquant_kv.hpp)
//       4. tiled_lmhead_topk_4096 (glimmer_vocab_shortlist_lmhead.hpp)
//       5. flash_prefill_swa_64   (glimmer_flash_prefill_swa.hpp)
//   - format_microbench_report(report)
//   - format_rocm10_2_build_recipe()
//
// Compiles cleanly under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_flash_prefill_swa.hpp"
#include "glimmer_q8_1_quant_fast.hpp"
#include "glimmer_swiglu_neuron_pruner.hpp"
#include "glimmer_turboquant_kv.hpp"
#include "glimmer_vocab_shortlist_lmhead.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace strata::glimmer::microbench {

// ============================================================================
// Target Hardware & Default Harness Constants
// ============================================================================
inline constexpr double kRx7800XtPeakBandwidthGbs = 624.0;  // decimal GB/s (GDDR6)
inline constexpr uint32_t kDefaultMicrobenchIterations = 20U;
inline constexpr const char* kRx7800XtGfxArch = "gfx1101";
inline constexpr const char* kRocm10_2PackageName = "amdrocm10.2-gfx1101";

// ============================================================================
// Telemetry Structs
// ============================================================================
struct MicrobenchEntry {
  std::string name{};
  uint32_t iterations = 0U;
  double elapsed_us = 0.0;
  uint64_t bytes_processed = 0U;
  double gb_per_s = 0.0;
  bool valid_telemetry = false;
};

struct MicrobenchReport {
  std::vector<MicrobenchEntry> entries{};
  double total_elapsed_ms = 0.0;
  bool all_passed = false;
};

// ============================================================================
// Telemetry Validation & Optimization Barrier Helpers
// ============================================================================
[[nodiscard]] inline bool validate_rx7800xt_bw_gbs(
    double gb_per_s,
    double peak_bw_gbs = kRx7800XtPeakBandwidthGbs) noexcept {
  return std::isfinite(gb_per_s) && gb_per_s >= 0.0 &&
         std::isfinite(peak_bw_gbs) && peak_bw_gbs > 0.0 &&
         gb_per_s <= peak_bw_gbs;
}

[[nodiscard]] inline double compute_gb_per_s(uint64_t bytes_processed,
                                             double elapsed_us) noexcept {
  if (!std::isfinite(elapsed_us) || elapsed_us <= 0.0) {
    return 0.0;
  }
  // Decimal GB/s: (bytes / 1e9) / (elapsed_us / 1e6) == bytes / (elapsed_us * 1e3)
  return static_cast<double>(bytes_processed) / (elapsed_us * 1.0e3);
}

namespace detail {

inline volatile uint64_t g_microbench_sink = 0ULL;

inline void consume_sink_u64(uint64_t value) noexcept {
  const uint64_t cur = g_microbench_sink;
  g_microbench_sink = cur ^ value;
}

inline void consume_sink_f32(float value) noexcept {
  uint32_t bits = 0U;
  std::memcpy(&bits, &value, sizeof(bits));
  consume_sink_u64(static_cast<uint64_t>(bits));
}

[[nodiscard]] inline MicrobenchEntry finalize_entry(
    std::string name,
    uint32_t iterations,
    double elapsed_us,
    uint64_t bytes_processed,
    bool primitive_ok) noexcept {
  MicrobenchEntry e{};
  e.name = std::move(name);
  e.iterations = iterations;
  e.elapsed_us = elapsed_us;
  e.bytes_processed = bytes_processed;
  e.gb_per_s = compute_gb_per_s(bytes_processed, elapsed_us);

  const bool timing_ok = std::isfinite(e.elapsed_us) && e.elapsed_us >= 0.0;
  const bool bw_ok = validate_rx7800xt_bw_gbs(e.gb_per_s);
  e.valid_telemetry = primitive_ok && (iterations > 0U) &&
                      (bytes_processed > 0U) && timing_ok && bw_ok;
  return e;
}

// Deterministic pseudo-random float generator in [-1, 1] (no <random> overhead).
[[nodiscard]] inline float next_det_f32(uint64_t& state) noexcept {
  state += 0x9e3779b97f4a7c15ULL;
  uint64_t z = state;
  z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
  z = z ^ (z >> 31U);
  const uint32_t u24 = static_cast<uint32_t>(z >> 40U);
  return (static_cast<float>(u24) * (2.0f / 16777216.0f)) - 1.0f;
}

[[nodiscard]] inline MicrobenchEntry bench_q8_1_fast_quant_6656(
    uint32_t iterations) {
  constexpr size_t kN = strata::glimmer::q8_fast::kHiddenSize;       // 6656
  constexpr size_t kOutBytes = strata::glimmer::q8_fast::kHiddenQ8Bytes;  // 7488

  std::vector<float> src(kN, 0.0f);
  std::vector<uint8_t> dst(kOutBytes, 0U);
  uint64_t rng = 0x1020304050607080ULL;
  for (size_t i = 0U; i < kN; ++i) {
    src[i] = next_det_f32(rng) * 3.5f;
  }

  // Warmup (1 call, untimed)
  bool ok = strata::glimmer::q8_fast::quantize_row_q8_1_fast(src, dst);
  ok = ok && strata::glimmer::q8_fast::verify_q8_1_sum_invariant(dst, kN);

  const auto t0 = std::chrono::steady_clock::now();
  uint64_t checksum = 0ULL;
  for (uint32_t it = 0U; it < iterations; ++it) {
    const bool step_ok =
        strata::glimmer::q8_fast::quantize_row_q8_1_fast(src, dst);
    ok = ok && step_ok;
    checksum += static_cast<uint64_t>(dst[it % kOutBytes]);
  }
  const auto t1 = std::chrono::steady_clock::now();
  consume_sink_u64(checksum);

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  const uint64_t bytes_per_iter =
      static_cast<uint64_t>(kN * sizeof(float) + kOutBytes);
  return finalize_entry("q8_1_fast_quant_6656", iterations, elapsed_us,
                        static_cast<uint64_t>(iterations) * bytes_per_iter, ok);
}

[[nodiscard]] inline MicrobenchEntry bench_ffn_78block_mask_19968(
    uint32_t iterations) {
  constexpr size_t kI =
      static_cast<size_t>(strata::glimmer::ffn_sparse::kDefaultIntermediateSize);  // 19968

  std::vector<float> ffn_mid(kI, 0.0f);
  uint64_t rng = 0xCAFEBABE12345678ULL;
  for (size_t b = 0U; b < strata::glimmer::ffn_sparse::kNumSuperBlocks; ++b) {
    // Leave every 3rd super-block near-zero to exercise mixed active/inactive masks.
    const float scale = ((b % 3U) == 0U) ? 0.01f : 2.0f;
    const size_t base =
        b * static_cast<size_t>(strata::glimmer::ffn_sparse::kSuperBlockSize);
    for (size_t j = 0U; j < strata::glimmer::ffn_sparse::kSuperBlockSize; ++j) {
      ffn_mid[base + j] = next_det_f32(rng) * scale;
    }
  }

  constexpr float kTau = 0.05f;
  const auto warm_mask =
      strata::glimmer::ffn_sparse::build_ffn_active_block_mask(ffn_mid, kTau);
  bool ok = (warm_mask.active_count() > 0U) &&
            (warm_mask.active_count() < strata::glimmer::ffn_sparse::kNumSuperBlocks);

  const auto t0 = std::chrono::steady_clock::now();
  uint64_t checksum = 0ULL;
  for (uint32_t it = 0U; it < iterations; ++it) {
    const auto mask =
        strata::glimmer::ffn_sparse::build_ffn_active_block_mask(ffn_mid, kTau);
    checksum += static_cast<uint64_t>(mask.active_count());
    checksum ^= mask.words[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  consume_sink_u64(checksum);

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  const uint64_t bytes_per_iter = static_cast<uint64_t>(kI * sizeof(float));
  return finalize_entry("ffn_78block_mask_19968", iterations, elapsed_us,
                        static_cast<uint64_t>(iterations) * bytes_per_iter, ok);
}

[[nodiscard]] inline MicrobenchEntry bench_turboquant_fwht_128(
    uint32_t iterations) {
  constexpr size_t kD = static_cast<size_t>(strata::glimmer::turboquant::kHeadDim);  // 128
  std::array<float, kD> vec{};
  uint64_t rng = 0x517CC1B727220A95ULL;
  for (size_t i = 0U; i < kD; ++i) {
    vec[i] = next_det_f32(rng);
  }

  // Warmup
  auto warm = vec;
  strata::glimmer::turboquant::fwht_128_inplace(warm.data());
  bool ok = std::isfinite(warm[0]) && std::isfinite(warm[kD - 1U]);

  const auto t0 = std::chrono::steady_clock::now();
  float acc = 0.0f;
  for (uint32_t it = 0U; it < iterations; ++it) {
    strata::glimmer::turboquant::fwht_128_inplace(vec.data());
    acc += vec[static_cast<size_t>(it) % kD];
  }
  const auto t1 = std::chrono::steady_clock::now();
  consume_sink_f32(acc);
  ok = ok && std::isfinite(acc);

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  // In-place transform reads and writes kD floats per iteration.
  const uint64_t bytes_per_iter = static_cast<uint64_t>(2U * kD * sizeof(float));
  return finalize_entry("turboquant_fwht_128", iterations, elapsed_us,
                        static_cast<uint64_t>(iterations) * bytes_per_iter, ok);
}

[[nodiscard]] inline MicrobenchEntry bench_tiled_lmhead_topk_4096(
    uint32_t iterations) {
  constexpr uint32_t kVocab = 4096U;
  constexpr uint32_t kHidden = 128U;
  constexpr uint32_t kTile = 1024U;
  constexpr uint32_t kTopK = 16U;

  std::vector<float> hidden(kHidden, 0.0f);
  std::vector<float> weight(static_cast<size_t>(kVocab) * kHidden, 0.0f);
  uint64_t rng = 0xDEADBEEFCAFE1234ULL;
  for (size_t i = 0U; i < hidden.size(); ++i) {
    hidden[i] = next_det_f32(rng);
  }
  for (size_t i = 0U; i < weight.size(); ++i) {
    weight[i] = next_det_f32(rng) * 0.1f;
  }

  strata::glimmer::lmhead::LmHeadEvalConfig cfg{};
  cfg.vocab_size = kVocab;
  cfg.hidden_size = kHidden;
  cfg.tile_size = kTile;
  cfg.top_k = kTopK;
  cfg.apply_softcap = false;

  std::array<strata::glimmer::lmhead::TopKBuffer, 1> out_topk{};
  std::array<int32_t, 1> out_argmax{-1};

  // Warmup
  const auto warm_stats = strata::glimmer::lmhead::tiled_lmhead_topk_f32(
      hidden, weight, 1U, cfg, out_topk, out_argmax);
  bool ok = warm_stats.valid && (warm_stats.rows_scored == kVocab);

  const auto t0 = std::chrono::steady_clock::now();
  uint64_t checksum = 0ULL;
  for (uint32_t it = 0U; it < iterations; ++it) {
    const auto stats = strata::glimmer::lmhead::tiled_lmhead_topk_f32(
        hidden, weight, 1U, cfg, out_topk, out_argmax);
    ok = ok && stats.valid;
    checksum += static_cast<uint64_t>(std::max<int32_t>(0, out_argmax[0]));
  }
  const auto t1 = std::chrono::steady_clock::now();
  consume_sink_u64(checksum);

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  const uint64_t bytes_per_iter =
      static_cast<uint64_t>((hidden.size() + weight.size()) * sizeof(float));
  return finalize_entry("tiled_lmhead_topk_4096", iterations, elapsed_us,
                        static_cast<uint64_t>(iterations) * bytes_per_iter, ok);
}

[[nodiscard]] inline MicrobenchEntry bench_flash_prefill_swa_64(
    uint32_t iterations) {
  constexpr uint32_t kSeqQ = 64U;
  constexpr uint32_t kSeqKv = 64U;
  constexpr uint32_t kNumQHeads = 4U;
  constexpr uint32_t kNumKvHeads = 2U;
  constexpr uint32_t kHeadDim = 128U;

  strata::glimmer::flash_prefill::FlashPrefillConfig cfg{};
  cfg.br = 64U;
  cfg.bc = 64U;
  cfg.head_dim = kHeadDim;
  cfg.num_q_heads = kNumQHeads;
  cfg.num_kv_heads = kNumKvHeads;
  cfg.swa_window = 4096U;
  cfg.is_global_layer = false;
  cfg.apply_attn_gate = true;
  cfg.causal = true;

  const size_t q_elems =
      static_cast<size_t>(kSeqQ) * kNumQHeads * kHeadDim;
  const size_t kv_elems =
      static_cast<size_t>(kSeqKv) * kNumKvHeads * kHeadDim;
  const size_t gate_elems = static_cast<size_t>(kSeqQ) * kNumQHeads;

  std::vector<float> q(q_elems, 0.0f);
  std::vector<float> k(kv_elems, 0.0f);
  std::vector<float> v(kv_elems, 0.0f);
  std::vector<float> gate(gate_elems, 0.0f);
  std::vector<float> out(q_elems, 0.0f);

  uint64_t rng = 0xABCDEF0123456789ULL;
  for (size_t i = 0U; i < q_elems; ++i) {
    q[i] = next_det_f32(rng) * 0.25f;
  }
  for (size_t i = 0U; i < kv_elems; ++i) {
    k[i] = next_det_f32(rng) * 0.25f;
    v[i] = next_det_f32(rng) * 0.25f;
  }
  for (size_t i = 0U; i < gate_elems; ++i) {
    gate[i] = next_det_f32(rng);
  }

  strata::glimmer::flash_prefill::FlashPrefillStats stats{};
  bool ok = strata::glimmer::flash_prefill::flash_prefill_online_softmax_f32(
      q, k, v, gate, out, kSeqQ, kSeqKv, 0U, cfg, &stats);

  const auto t0 = std::chrono::steady_clock::now();
  float acc = 0.0f;
  for (uint32_t it = 0U; it < iterations; ++it) {
    const bool step_ok =
        strata::glimmer::flash_prefill::flash_prefill_online_softmax_f32(
            q, k, v, gate, out, kSeqQ, kSeqKv, 0U, cfg, &stats);
    ok = ok && step_ok;
    acc += out[static_cast<size_t>(it) % q_elems];
  }
  const auto t1 = std::chrono::steady_clock::now();
  consume_sink_f32(acc);
  ok = ok && std::isfinite(acc);

  const double elapsed_us =
      std::chrono::duration<double, std::micro>(t1 - t0).count();
  const uint64_t bytes_per_iter = static_cast<uint64_t>(
      (q.size() + k.size() + v.size() + gate.size() + out.size()) *
      sizeof(float));
  return finalize_entry("flash_prefill_swa_64", iterations, elapsed_us,
                        static_cast<uint64_t>(iterations) * bytes_per_iter, ok);
}

}  // namespace detail

// ============================================================================
// Public Entry Point: Run Phase 10 Host Microbenchmark Suite
// ============================================================================
[[nodiscard]] inline MicrobenchReport run_phase10_host_microbench(
    uint32_t iterations = kDefaultMicrobenchIterations) {
  MicrobenchReport report{};
  if (iterations == 0U) {
    report.all_passed = false;
    return report;
  }

  report.entries.reserve(5U);
  const auto suite_t0 = std::chrono::steady_clock::now();

  report.entries.push_back(detail::bench_q8_1_fast_quant_6656(iterations));
  report.entries.push_back(detail::bench_ffn_78block_mask_19968(iterations));
  report.entries.push_back(detail::bench_turboquant_fwht_128(iterations));
  report.entries.push_back(detail::bench_tiled_lmhead_topk_4096(iterations));
  report.entries.push_back(detail::bench_flash_prefill_swa_64(iterations));

  const auto suite_t1 = std::chrono::steady_clock::now();
  report.total_elapsed_ms =
      std::chrono::duration<double, std::milli>(suite_t1 - suite_t0).count();

  bool all_ok = std::isfinite(report.total_elapsed_ms) &&
                report.total_elapsed_ms >= 0.0 &&
                (report.entries.size() == 5U);
  for (const auto& entry : report.entries) {
    if (!entry.valid_telemetry) {
      all_ok = false;
    }
  }
  report.all_passed = all_ok;
  return report;
}

// ============================================================================
// Report & Ubuntu 24.04 + ROCm 10.2 (gfx1101) Build Recipe Formatters
// ============================================================================
[[nodiscard]] inline std::string format_microbench_report(
    const MicrobenchReport& report) {
  std::ostringstream oss;
  oss << "=== Meta Muse Glimmer 1.5 30B — Phase 10 Host Microbench Report ===\n";
  oss << std::left << std::setw(26) << "Kernel/Primitive"
      << std::right << std::setw(8) << "Iters"
      << std::setw(14) << "Elapsed(us)"
      << std::setw(14) << "Bytes"
      << std::setw(12) << "GB/s"
      << "  Status\n";
  oss << std::string(82, '-') << '\n';

  oss << std::fixed;
  for (const auto& e : report.entries) {
    oss << std::left << std::setw(26) << e.name
        << std::right << std::setw(8) << e.iterations
        << std::setw(14) << std::setprecision(2) << e.elapsed_us
        << std::setw(14) << e.bytes_processed
        << std::setw(12) << std::setprecision(3) << e.gb_per_s
        << "  " << (e.valid_telemetry ? "PASS" : "FAIL") << '\n';
  }

  oss << std::string(82, '-') << '\n';
  oss << "Total elapsed: " << std::setprecision(3) << report.total_elapsed_ms
      << " ms | Peak ref (RX 7800 XT gfx1101): " << std::setprecision(1)
      << kRx7800XtPeakBandwidthGbs << " GB/s | Overall: "
      << (report.all_passed ? "PASS" : "FAIL") << '\n';
  return oss.str();
}

[[nodiscard]] inline std::string format_rocm10_2_build_recipe() {
  std::ostringstream oss;
  oss << "# Ubuntu 24.04 + ROCm 10.2 (amdrocm10.2-gfx1101) Build & Verify Recipe\n";
  oss << "# Target GPU: AMD Radeon RX 7800 XT 16 GB (gfx1101, Wave32, 624 GB/s GDDR6)\n";
  oss << "\n";
  oss << "# 1) Environment check\n";
  oss << "export PATH=/opt/rocm/bin:$PATH\n";
  oss << "hipcc --version\n";
  oss << "rocm-smi --showproductname --showmeminfo vram\n";
  oss << "# (Install package amdrocm10.2-gfx1101 if hipcc is not present)\n";
  oss << "\n";
  oss << "# 2) Configure & build Release for gfx1101\n";
  oss << "cmake -S engine -B build_glimmer_rocm102 \\\n";
  oss << "  -DCMAKE_BUILD_TYPE=Release \\\n";
  oss << "  -DSTRATA_BUILD_GLIMMER=ON \\\n";
  oss << "  -DSTRATA_ENABLE_CUDA=OFF \\\n";
  oss << "  -DSTRATA_ENABLE_HIP=ON \\\n";
  oss << "  -DCMAKE_HIP_ARCHITECTURES=gfx1101\n";
  oss << "cmake --build build_glimmer_rocm102 --target glimmer_test_suite strata-glimmer -j$(nproc)\n";
  oss << "\n";
  oss << "# 3) Run unit tests, self-test, and host microbenchmark suite\n";
  oss << "ctest --test-dir build_glimmer_rocm102 -R glimmer --output-on-failure\n";
  oss << "./build_glimmer_rocm102/src/glimmer/strata-glimmer --self-test\n";
  oss << "./build_glimmer_rocm102/src/glimmer/strata-glimmer --microbench\n";
  oss << "\n";
  oss << "# 4) Run synthetic end-to-end RX 7800 XT benchmark (or use scripts/rocm102_verify_and_bench.sh)\n";
  oss << "./build_glimmer_rocm102/src/glimmer/strata-glimmer --bench --bench-prompt 16 --bench-gen 32 --bench-repeat 3\n";
  oss << "./build_glimmer_rocm102/src/glimmer/strata-glimmer --bench --bench-json --bench-prompt 16 --bench-gen 32 --bench-repeat 3\n";
  return oss.str();
}

}  // namespace strata::glimmer::microbench
