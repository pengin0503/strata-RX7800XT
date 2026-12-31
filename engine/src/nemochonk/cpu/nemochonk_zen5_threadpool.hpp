#ifndef STRATA_NEMOCHONK_CPU_ZEN5_THREADPOOL_HPP
#define STRATA_NEMOCHONK_CPU_ZEN5_THREADPOOL_HPP

#include "nemochonk_avx512_expert_dispatch.hpp"
#if __has_include("strata/common/cpu_simd_utils.hpp")
#include "strata/common/cpu_simd_utils.hpp"
#else
#include "../../../include/strata/common/cpu_simd_utils.hpp"
#endif
#if __has_include("strata/common/static_thread_pool.hpp")
#include "strata/common/static_thread_pool.hpp"
#else
#include "../../../include/strata/common/static_thread_pool.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strata::nemochonk::cpu {

// ============================================================================
// Ryzen 7 9700X (Zen 5, 8 Physical Cores, 32 MiB L3, 89.6 GB/s DDR5-5600)
// Deterministic AVX-512 Parallel Cold-Expert Threadpool & L3-Tiled GEMV Executor
// for NemoChonk-Nano-95B-A7B (dim=3072 -> latent=768 -> hidden=4096 -> dim=3072)
// ============================================================================

inline constexpr uint32_t kZen5DefaultThreads = 8U;
inline constexpr uint32_t kZen5MinThreads = 1U;
inline constexpr uint32_t kZen5MaxThreads = 16U;

inline constexpr uint64_t kZen5L3CacheBytes = 32ULL * 1024ULL * 1024ULL;       // 32 MiB shared L3
inline constexpr uint64_t kZen5L2CacheBytesPerCore = 1024ULL * 1024ULL;        // 1 MiB private L2
inline constexpr double kZen5Ddr5BandwidthGBps = 89.6;                         // DDR5-5600 dual-ch
inline constexpr uint32_t kZen5CacheLineBytes = static_cast<uint32_t>(strata::common::kCacheLineBytes);
inline constexpr uint32_t kZen5CacheLineFloats = kZen5CacheLineBytes / sizeof(float); // 16 floats

inline constexpr uint32_t kZen5MinTileRows = 16U;   // 64B output alignment -> zero false sharing
inline constexpr uint32_t kZen5MaxTileRows = 256U;
inline constexpr uint32_t kZen5DefaultPrefetchDistanceRows = 2U;

// Hybrid spin-pause budget before futex/condvar sleep: keeps all 8 Zen 5 cores
// awake in microseconds across 40-layer back-to-back MoE dispatches without
// spinning indefinitely when idle.
inline constexpr uint32_t kZen5DefaultSpinPauseIters = 2048U;

// Minimum float count for non-temporal streaming stores (16 cache lines = 1 KiB).
inline constexpr size_t kZen5NonTemporalStoreMinFloats = 256U;

inline constexpr uint32_t clamp_zen5_thread_count(uint32_t requested_threads) noexcept {
  if (requested_threads < kZen5MinThreads) return kZen5MinThreads;
  if (requested_threads > kZen5MaxThreads) return kZen5MaxThreads;
  return requested_threads;
}

inline constexpr uint32_t align_up_cache_line_floats(uint32_t count) noexcept {
  if (count == 0U) return 0U;
  if (count > std::numeric_limits<uint32_t>::max() - (kZen5CacheLineFloats - 1U)) return 0U;
  return (((count - 1U) / kZen5CacheLineFloats) + 1U) * kZen5CacheLineFloats;
}

inline void zen5_cpu_pause() noexcept {
  strata::common::cpu_relax_pause();
}

inline void prefetch_ddr5_stream(const void* ptr) noexcept {
  strata::common::prefetch_stream_l2(ptr);
}

// Writes `n` float32 elements from `src` to `dst_aligned64` using Zen 5 AVX-512
// non-temporal streaming stores (`vmovntps` / `_mm512_stream_ps` + `_mm_sfence()`)
// on 64-byte-aligned interior chunks, avoiding L3 Read-For-Ownership (RFO) traffic
// when writing large cold output buffers. Handles unaligned prefixes/tails cleanly
// and provides a bit-identical scalar fallback when AVX-512F is unavailable.
inline void zen5_stream_store_f32(float* dst_aligned64,
                                  const float* src,
                                  size_t n) noexcept {
  if (!dst_aligned64 || !src || n == 0U) return;
#if defined(__AVX512F__)
  const uintptr_t dst_addr = reinterpret_cast<uintptr_t>(dst_aligned64);
  const size_t misalign_bytes = static_cast<size_t>(dst_addr & 63U);
  if ((misalign_bytes & (sizeof(float) - 1U)) != 0U) {
    std::memcpy(dst_aligned64, src, n * sizeof(float));
    return;
  }

  size_t i = 0U;
  if (misalign_bytes != 0U) {
    const size_t lead = std::min<size_t>(n, (64U - misalign_bytes) / sizeof(float));
    for (; i < lead; ++i) {
      dst_aligned64[i] = src[i];
    }
  }

  bool used_nt_store = false;
  for (; i + 16U <= n; i += 16U) {
    const __m512 v = _mm512_loadu_ps(src + i);
    _mm512_stream_ps(dst_aligned64 + i, v);
    used_nt_store = true;
  }
  if (used_nt_store) {
    // Make weakly-ordered write-combining streaming stores globally visible
    // before subsequent reads or threadpool barrier release.
    _mm_sfence();
  }
  for (; i < n; ++i) {
    dst_aligned64[i] = src[i];
  }
#else
  for (size_t i = 0U; i < n; ++i) {
    dst_aligned64[i] = src[i];
  }
#endif
}

// Per-worker 64-byte cache-line-isolated types & L3 tiling delegated to strata::common.
using Zen5WorkerSlot = strata::common::WorkerSlot;
using Zen5WorkerAccumulator = strata::common::WorkerAccumulator;
using Zen5TilingConfig = strata::common::L3TilingConfig;

using strata::common::compute_l3_row_tile;

using strata::common::static_partition_range;

// ============================================================================
// Persistent RAII Zen 5 Threadpool (delegated to strata::common::StaticThreadPool)
// ============================================================================

class Zen5ThreadPool : public strata::common::StaticThreadPool {
 public:
  explicit Zen5ThreadPool(uint32_t num_threads = kZen5DefaultThreads,
                          uint32_t spin_pause_iters = kZen5DefaultSpinPauseIters)
      : strata::common::StaticThreadPool(clamp_zen5_thread_count(num_threads),
                                         spin_pause_iters) {}
};

// ============================================================================
// Full MoE Bottleneck Pipeline Types (dim=3072 -> latent=768 -> hidden=4096 -> dim=3072)
// ============================================================================

struct FullMoeColdExpertDims {
  uint32_t model_dim = kDim;                 // 3072
  uint32_t latent_dim = kMoeExpertLatentDim; // 768
  uint32_t hidden_dim = kMoeExpertHiddenDim; // 4096
};

struct FullMoeProjectionWeights {
  const uint8_t* w_in_proj = nullptr;      // [latent_dim x model_dim] quantized rows
  const uint8_t* w_out_proj = nullptr;     // [model_dim x latent_dim] quantized rows
  uint64_t in_proj_row_stride_bytes = 0;   // 0 => auto-derived from registry
  uint64_t out_proj_row_stride_bytes = 0;  // 0 => auto-derived from registry
};

// ============================================================================
// L3-Tiled Deterministic Cold-Expert Executor (Delta-KLD = 0.0 Across 1..16 Threads)
// ============================================================================

class Zen5ColdExpertExecutor {
 public:
  explicit Zen5ColdExpertExecutor(uint32_t num_threads = kZen5DefaultThreads,
                                  Zen5TilingConfig tiling = Zen5TilingConfig{})
      : pool_(num_threads),
        tiling_(tiling),
        worker_accumulators_(std::make_unique<Zen5WorkerAccumulator[]>(pool_.num_threads())) {}

  Zen5ColdExpertExecutor(const Zen5ColdExpertExecutor&) = delete;
  Zen5ColdExpertExecutor& operator=(const Zen5ColdExpertExecutor&) = delete;
  Zen5ColdExpertExecutor(Zen5ColdExpertExecutor&&) = delete;
  Zen5ColdExpertExecutor& operator=(Zen5ColdExpertExecutor&&) = delete;

  ~Zen5ColdExpertExecutor() = default;

  uint32_t num_threads() const noexcept { return pool_.num_threads(); }
  const Zen5TilingConfig& tiling_config() const noexcept { return tiling_; }
  uint64_t dispatch_count() const noexcept { return dispatch_count_; }

  const Zen5WorkerSlot& worker_slot(uint32_t worker_id) const noexcept {
    return pool_.worker_slot(worker_id);
  }

  const Zen5WorkerAccumulator& worker_accumulator(uint32_t worker_id) const noexcept {
    assert(worker_id < pool_.num_threads());
    return worker_accumulators_[worker_id];
  }

  // L3-tiled, DDR5-prefetched parallel quantized GEMV:
  //   out[r] = sanitize_finite_f32(dot(matrix_weights[r], act, k))
  // Bit-identical across any thread count (1..16) and identical to registry.gemv().
  bool gemv_tiled(const ExpertDequantDotRegistry& registry,
                  std::string_view codec_name,
                  const uint8_t* matrix_weights,
                  uint64_t row_stride_bytes_override,
                  const float* act,
                  float* out,
                  uint32_t rows,
                  uint32_t k) {
    return gemv_tiled_resolved(registry.find(codec_name), matrix_weights,
                               row_stride_bytes_override, act, out, rows, k);
  }

  // Synchronous use of a previously resolved immutable kernel descriptor.
  // The registry must not be mutated while executing a dispatched row.
  bool gemv_tiled_resolved(const DotKernelEntry* entry,
                           const uint8_t* matrix_weights,
                           uint64_t row_stride_bytes_override,
                           const float* act, float* out,
                           uint32_t rows, uint32_t k) {
    if (!entry || !entry->dot_row || !matrix_weights || !act || !out) return false;
    if (rows == 0U) return true;
    uint64_t stride = 0ULL;
    if (!resolve_dot_row_stride(dot_row_min_bytes(*entry, k), row_stride_bytes_override,
                                k, rows, stride)) return false;

    const DotRowFn fn = entry->dot_row;
    const uint64_t act_bytes = static_cast<uint64_t>(k) * sizeof(float);
    const uint32_t tile_rows =
        compute_l3_row_tile(stride, act_bytes, pool_.num_threads(), tiling_);
    const uint32_t num_tiles = ((rows - 1U) / tile_rows) + 1U;
    const uint32_t pf_dist = tiling_.prefetch_distance_rows;
    const size_t stride_sz = static_cast<size_t>(stride);
    const bool use_nt_store = (static_cast<size_t>(rows) >= kZen5NonTemporalStoreMinFloats) &&
                              ((reinterpret_cast<uintptr_t>(out) & (kZen5CacheLineBytes - 1U)) == 0U);

    pool_.parallel_for_static_with_worker(
        num_tiles, [&](uint32_t worker_id, uint32_t tile_begin, uint32_t tile_end) {
          Zen5WorkerAccumulator& acc_slot = worker_accumulators_[worker_id];
          for (uint32_t t = tile_begin; t < tile_end; ++t) {
            const uint32_t r_begin = t * tile_rows;
            const uint32_t r_end = std::min<uint32_t>(rows, r_begin + tile_rows);
            uint32_t r = r_begin;
            while (r < r_end) {
              const uint32_t chunk =
                  std::min<uint32_t>(r_end - r, Zen5WorkerAccumulator::kTileFloats);
              for (uint32_t c = 0U; c < chunk; ++c) {
                const uint32_t row = r + c;
                if (pf_dist > 0U && row + pf_dist < r_end) {
                  prefetch_ddr5_stream(matrix_weights +
                                       static_cast<size_t>(row + pf_dist) * stride_sz);
                }
                acc_slot.tile_buf[c] = sanitize_finite_f32(
                    fn(matrix_weights + static_cast<size_t>(row) * stride_sz, act, k));
              }
              if (use_nt_store) {
                zen5_stream_store_f32(out + r, acc_slot.tile_buf, static_cast<size_t>(chunk));
              } else {
                std::memcpy(out + r, acc_slot.tile_buf, static_cast<size_t>(chunk) * sizeof(float));
              }
              r += chunk;
            }
            acc_slot.tiles_processed.fetch_add(1ULL, std::memory_order_relaxed);
          }
        });
    return true;
  }

  // Parallel L3-tiled execution of active cold routed experts in bottleneck space:
  //   h[p][j]    = squared_relu_tanh_clamp16(dot(w_up_p[j], x_latent, latent_dim))
  //   out[p][i]  = sanitize_finite_f32(dot(w_down_p[i], h[p], hidden_dim))
  //   y_accum[i] = fixed-order sum over p = 0 .. num_picks - 1 of (route_w[p] * out[p][i])
  //
  // Deterministic guarantee: Delta-KLD = 0.0, bit-identical output across 1..16 threads
  // and bit-identical to accumulate_routed_cold_experts_ffn().
  bool execute_cold_experts_latent(const ExpertDequantDotRegistry& registry,
                                   std::string_view codec_name,
                                   const RoutedExpertPick* picks,
                                   uint32_t num_picks,
                                   const BottleneckExpertWeights* expert_weights_table,
                                   uint32_t num_experts_in_table,
                                   const float* x_latent,
                                   float* y_latent_accum,
                                   const BottleneckExpertDims& dims = BottleneckExpertDims{},
                                   bool zero_init_output = true) {
    return execute_cold_experts_latent_resolved(
        num_picks ? registry.find(codec_name) : nullptr, picks, num_picks,
        expert_weights_table, num_experts_in_table, x_latent, y_latent_accum,
        dims, zero_init_output);
  }

  bool execute_cold_experts_latent_resolved(const DotKernelEntry* entry,
                                   const RoutedExpertPick* picks,
                                   uint32_t num_picks,
                                   const BottleneckExpertWeights* expert_weights_table,
                                   uint32_t num_experts_in_table,
                                   const float* x_latent,
                                   float* y_latent_accum,
                                   const BottleneckExpertDims& dims,
                                   bool zero_init_output) {
    if (!x_latent || !y_latent_accum || dims.latent_dim == 0U || dims.hidden_dim == 0U) {
      return false;
    }
    {
      const size_t latent_bytes = static_cast<size_t>(dims.latent_dim) * sizeof(float);
      const uintptr_t x_beg = reinterpret_cast<uintptr_t>(x_latent);
      const uintptr_t y_beg = reinterpret_cast<uintptr_t>(y_latent_accum);
      if (latent_bytes > std::numeric_limits<uintptr_t>::max() - x_beg ||
          latent_bytes > std::numeric_limits<uintptr_t>::max() - y_beg) {
        return false;
      }
      const uintptr_t x_end = x_beg + latent_bytes;
      const uintptr_t y_end = y_beg + latent_bytes;
      if (!(y_end <= x_beg || x_end <= y_beg)) {
        return false;
      }
    }
    if (zero_init_output) {
      std::fill_n(y_latent_accum, dims.latent_dim, 0.0f);
    }
    if (num_picks == 0U) {
      ++dispatch_count_;
      return true;
    }
    if (!picks || !expert_weights_table) return false;

    if (!entry || !entry->dot_row) return false;
    const DotRowFn fn = entry->dot_row;

    const uint64_t default_up_stride = dot_row_min_bytes(*entry, dims.latent_dim);
    const uint64_t default_down_stride = dot_row_min_bytes(*entry, dims.hidden_dim);

    // Validate all picks up front and collect active (non-zero weight) experts in fixed order.
    active_experts_.clear();
    active_experts_.reserve(num_picks);
    uint64_t max_up_stride = 0ULL;
    uint64_t max_down_stride = 0ULL;

    for (uint32_t p = 0; p < num_picks; ++p) {
      const uint16_t eid = picks[p].expert_id;
      const float route_w = sanitize_finite_f32(picks[p].weight);
      if (eid >= num_experts_in_table) return false;
      if (route_w == 0.0f) continue;

      const BottleneckExpertWeights& ew = expert_weights_table[eid];
      if (!ew.w_up || !ew.w_down) return false;
      uint64_t up_s = 0ULL, down_s = 0ULL;
      if (!resolve_dot_row_stride(default_up_stride, ew.up_row_stride_bytes,
                                  dims.latent_dim, dims.hidden_dim, up_s) ||
          !resolve_dot_row_stride(default_down_stride, ew.down_row_stride_bytes,
                                  dims.hidden_dim, dims.latent_dim, down_s)) return false;

      max_up_stride = std::max(max_up_stride, up_s);
      max_down_stride = std::max(max_down_stride, down_s);
      active_experts_.push_back(ActiveExpertJob{ew.w_up, ew.w_down, up_s, down_s, route_w});
    }

    const uint32_t num_active = static_cast<uint32_t>(active_experts_.size());
    if (num_active == 0U) {
      ++dispatch_count_;
      return true;
    }

    // Allocate cache-line-padded per-expert scratch buffers (reused across dispatches).
    const uint32_t hidden_stride = align_up_cache_line_floats(dims.hidden_dim);
    const uint32_t latent_stride = align_up_cache_line_floats(dims.latent_dim);
    if (hidden_stride < dims.hidden_dim || latent_stride < dims.latent_dim ||
        static_cast<size_t>(hidden_stride) > std::numeric_limits<size_t>::max() / static_cast<size_t>(num_active) ||
        static_cast<size_t>(latent_stride) > std::numeric_limits<size_t>::max() / static_cast<size_t>(num_active)) {
      return false;
    }
    const size_t needed_hidden =
        static_cast<size_t>(num_active) * static_cast<size_t>(hidden_stride);
    const size_t needed_out =
        static_cast<size_t>(num_active) * static_cast<size_t>(latent_stride);
    if (scratch_hidden_.size() < needed_hidden) {
      scratch_hidden_.resize(needed_hidden, 0.0f);
    }
    if (scratch_expert_out_.size() < needed_out) {
      scratch_expert_out_.resize(needed_out, 0.0f);
    }

    const uint32_t pf_dist = tiling_.prefetch_distance_rows;

    // Phase 1: Flattened (expert, row_tile) L3-tiled Up-Projection + squared_relu_tanh_clamp16.
    // Flattening across all active experts avoids tail imbalance when num_active (10)
    // is not a multiple of num_threads (8).
    {
      const uint64_t up_act_bytes = static_cast<uint64_t>(dims.latent_dim) * sizeof(float);
      const uint32_t up_tile_rows =
          compute_l3_row_tile(max_up_stride, up_act_bytes, pool_.num_threads(), tiling_);
      const uint32_t tiles_per_expert = ((dims.hidden_dim - 1U) / up_tile_rows) + 1U;
      if (tiles_per_expert > std::numeric_limits<uint32_t>::max() / num_active) return false;
      const uint32_t total_tiles = num_active * tiles_per_expert;

      pool_.parallel_for_static(total_tiles, [&](uint32_t tile_begin, uint32_t tile_end) {
        for (uint32_t tidx = tile_begin; tidx < tile_end; ++tidx) {
          const uint32_t e = tidx / tiles_per_expert;
          const uint32_t local_t = tidx % tiles_per_expert;
          const ActiveExpertJob& job = active_experts_[e];
          const uint32_t j_begin = local_t * up_tile_rows;
          const uint32_t j_end = std::min<uint32_t>(dims.hidden_dim, j_begin + up_tile_rows);
          const size_t stride_sz = static_cast<size_t>(job.up_stride);
          float* dst_h = scratch_hidden_.data() +
                         static_cast<size_t>(e) * static_cast<size_t>(hidden_stride);

          for (uint32_t j = j_begin; j < j_end; ++j) {
            if (pf_dist > 0U && j + pf_dist < j_end) {
              prefetch_ddr5_stream(job.w_up + static_cast<size_t>(j + pf_dist) * stride_sz);
            }
            const float pre =
                fn(job.w_up + static_cast<size_t>(j) * stride_sz, x_latent, dims.latent_dim);
            dst_h[j] = squared_relu_tanh_clamp16(pre);
          }
        }
      });
    }

    // Phase 2: Flattened (expert, row_tile) L3-tiled Down-Projection.
    {
      const uint64_t down_act_bytes = static_cast<uint64_t>(dims.hidden_dim) * sizeof(float);
      const uint32_t down_tile_rows =
          compute_l3_row_tile(max_down_stride, down_act_bytes, pool_.num_threads(), tiling_);
      const uint32_t tiles_per_expert = ((dims.latent_dim - 1U) / down_tile_rows) + 1U;
      if (tiles_per_expert > std::numeric_limits<uint32_t>::max() / num_active) return false;
      const uint32_t total_tiles = num_active * tiles_per_expert;

      pool_.parallel_for_static(total_tiles, [&](uint32_t tile_begin, uint32_t tile_end) {
        for (uint32_t tidx = tile_begin; tidx < tile_end; ++tidx) {
          const uint32_t e = tidx / tiles_per_expert;
          const uint32_t local_t = tidx % tiles_per_expert;
          const ActiveExpertJob& job = active_experts_[e];
          const uint32_t i_begin = local_t * down_tile_rows;
          const uint32_t i_end = std::min<uint32_t>(dims.latent_dim, i_begin + down_tile_rows);
          const size_t stride_sz = static_cast<size_t>(job.down_stride);
          const float* src_h = scratch_hidden_.data() +
                               static_cast<size_t>(e) * static_cast<size_t>(hidden_stride);
          float* dst_y = scratch_expert_out_.data() +
                         static_cast<size_t>(e) * static_cast<size_t>(latent_stride);

          for (uint32_t i = i_begin; i < i_end; ++i) {
            if (pf_dist > 0U && i + pf_dist < i_end) {
              prefetch_ddr5_stream(job.w_down + static_cast<size_t>(i + pf_dist) * stride_sz);
            }
            const float val =
                fn(job.w_down + static_cast<size_t>(i) * stride_sz, src_h, dims.hidden_dim);
            dst_y[i] = sanitize_finite_f32(val);
          }
        }
      });
    }

    // Phase 3: Strict Fixed-Order Deterministic Reduction across active experts (0..num_active-1).
    // Uses per-worker alignas(64) tile accumulators and non-temporal streaming stores on
    // large outputs -> zero false sharing and exact bit-identical IEEE-754 results (Delta-KLD = 0.0).
    const uint32_t reduce_tile = Zen5WorkerAccumulator::kTileFloats; // 64 floats (256 B) per tile
    const uint32_t num_reduce_tiles = ((dims.latent_dim - 1U) / reduce_tile) + 1U;
    const bool use_nt_store =
        (static_cast<size_t>(dims.latent_dim) >= kZen5NonTemporalStoreMinFloats) &&
        ((reinterpret_cast<uintptr_t>(y_latent_accum) & (kZen5CacheLineBytes - 1U)) == 0U);

    pool_.parallel_for_static_with_worker(
        num_reduce_tiles, [&](uint32_t worker_id, uint32_t tile_begin, uint32_t tile_end) {
          Zen5WorkerAccumulator& acc_slot = worker_accumulators_[worker_id];
          for (uint32_t t = tile_begin; t < tile_end; ++t) {
            const uint32_t i_begin = t * reduce_tile;
            const uint32_t i_end = std::min<uint32_t>(dims.latent_dim, i_begin + reduce_tile);
            const uint32_t count = i_end - i_begin;
            for (uint32_t c = 0U; c < count; ++c) {
              const uint32_t i = i_begin + c;
              float acc = sanitize_finite_f32(y_latent_accum[i]);
              for (uint32_t e = 0; e < num_active; ++e) {
                const float route_w = active_experts_[e].route_weight;
                const float expert_val =
                    scratch_expert_out_[static_cast<size_t>(e) * static_cast<size_t>(latent_stride) +
                                        i];
                acc = sanitize_finite_f32(acc + route_w * expert_val);
              }
              acc_slot.tile_buf[c] = acc;
            }
            if (use_nt_store) {
              zen5_stream_store_f32(y_latent_accum + i_begin, acc_slot.tile_buf,
                                    static_cast<size_t>(count));
            } else {
              std::memcpy(y_latent_accum + i_begin, acc_slot.tile_buf,
                          static_cast<size_t>(count) * sizeof(float));
            }
            acc_slot.tiles_processed.fetch_add(1ULL, std::memory_order_relaxed);
          }
        });

    ++dispatch_count_;
    return true;
  }

  // Full end-to-end NemoChonk-Nano cold-expert MoE layer execution:
  //   dim=3072 -> expert_latent=768 -> top-10 cold experts (expert_hidden=4096) -> dim=3072
  // Bit-identical across any thread count (1..16).
  bool execute_cold_experts_full(const ExpertDequantDotRegistry& registry,
                                 std::string_view codec_name,
                                 const FullMoeProjectionWeights& proj_weights,
                                 const RoutedExpertPick* picks,
                                 uint32_t num_picks,
                                 const BottleneckExpertWeights* expert_weights_table,
                                 uint32_t num_experts_in_table,
                                 const float* x_model,
                                 float* y_model_out,
                                 const FullMoeColdExpertDims& dims = FullMoeColdExpertDims{}) {
    return execute_cold_experts_full_resolved(
        num_picks ? registry.find(codec_name) : nullptr, proj_weights, picks,
        num_picks, expert_weights_table, num_experts_in_table, x_model, y_model_out, dims);
  }

  bool execute_cold_experts_full_resolved(const DotKernelEntry* entry,
                                 const FullMoeProjectionWeights& proj_weights,
                                 const RoutedExpertPick* picks,
                                 uint32_t num_picks,
                                 const BottleneckExpertWeights* expert_weights_table,
                                 uint32_t num_experts_in_table,
                                 const float* x_model,
                                 float* y_model_out,
                                 const FullMoeColdExpertDims& dims) {
    if (!x_model || !y_model_out || !proj_weights.w_in_proj || !proj_weights.w_out_proj) {
      return false;
    }
    if (dims.model_dim == 0U || dims.latent_dim == 0U || dims.hidden_dim == 0U) {
      return false;
    }
    if (num_picks == 0U) {
      std::fill_n(y_model_out, dims.model_dim, 0.0f);
      ++dispatch_count_;
      return true;
    }

    if (!entry || !entry->dot_row) return false;
    if (scratch_latent_in_.size() < dims.latent_dim) {
      scratch_latent_in_.resize(dims.latent_dim, 0.0f);
    }
    if (scratch_latent_out_.size() < dims.latent_dim) {
      scratch_latent_out_.resize(dims.latent_dim, 0.0f);
    }

    // 1. Model dim (3072) -> Bottleneck latent dim (768)
    if (!gemv_tiled_resolved(entry, proj_weights.w_in_proj,
                    proj_weights.in_proj_row_stride_bytes, x_model, scratch_latent_in_.data(),
                    dims.latent_dim, dims.model_dim)) {
      return false;
    }

    // 2. Top-10 cold experts in bottleneck space (768 -> 4096 -> 768) with fixed reduction order
    const BottleneckExpertDims bdims{dims.latent_dim, dims.hidden_dim};
    if (!execute_cold_experts_latent_resolved(entry, picks, num_picks, expert_weights_table,
                                     num_experts_in_table, scratch_latent_in_.data(),
                                     scratch_latent_out_.data(), bdims, true)) {
      return false;
    }

    // 3. Bottleneck latent dim (768) -> Model dim (3072)
    if (!gemv_tiled_resolved(entry, proj_weights.w_out_proj,
                    proj_weights.out_proj_row_stride_bytes, scratch_latent_out_.data(), y_model_out,
                    dims.model_dim, dims.latent_dim)) {
      return false;
    }

    return true;
  }

 private:
  struct ActiveExpertJob {
    const uint8_t* w_up = nullptr;
    const uint8_t* w_down = nullptr;
    uint64_t up_stride = 0ULL;
    uint64_t down_stride = 0ULL;
    float route_weight = 0.0f;
  };

  Zen5ThreadPool pool_;
  Zen5TilingConfig tiling_;
  std::unique_ptr<Zen5WorkerAccumulator[]> worker_accumulators_;
  uint64_t dispatch_count_ = 0ULL;

  std::vector<ActiveExpertJob> active_experts_;
  std::vector<float> scratch_hidden_;
  std::vector<float> scratch_expert_out_;
  std::vector<float> scratch_latent_in_;
  std::vector<float> scratch_latent_out_;
};

} // namespace strata::nemochonk::cpu

#endif // STRATA_NEMOCHONK_CPU_ZEN5_THREADPOOL_HPP
