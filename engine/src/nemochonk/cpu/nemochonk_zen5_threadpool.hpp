#ifndef STRATA_NEMOCHONK_CPU_ZEN5_THREADPOOL_HPP
#define STRATA_NEMOCHONK_CPU_ZEN5_THREADPOOL_HPP

#include "nemochonk_avx512_expert_dispatch.hpp"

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
inline constexpr uint32_t kZen5CacheLineBytes = 64U;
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
  return ((count + kZen5CacheLineFloats - 1U) / kZen5CacheLineFloats) * kZen5CacheLineFloats;
}

inline void zen5_cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

inline void prefetch_ddr5_stream(const void* ptr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  // Read-only prefetch with low temporal locality (locality=1) so streaming cold
  // DDR5-5600 weights into L2/L3 does not evict hot activation vectors in L1.
  __builtin_prefetch(ptr, 0, 1);
#else
  (void)ptr;
#endif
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

// Per-worker 64-byte cache-line-isolated state for Zen5ThreadPool.
// Guarantees strictly zero false sharing across the 8 physical Zen 5 cores.
struct alignas(kZen5CacheLineBytes) Zen5WorkerSlot {
  std::atomic<uint64_t> done_generation{0ULL};
  uint64_t seen_generation = 0ULL;
  std::atomic<uint64_t> jobs_executed{0ULL};
  uint32_t worker_id = 0U;
  uint32_t reserved_ = 0U;
};
static_assert(alignof(Zen5WorkerSlot) == kZen5CacheLineBytes,
              "Zen5WorkerSlot must be 64-byte cache-line aligned");
static_assert((sizeof(Zen5WorkerSlot) % kZen5CacheLineBytes) == 0U,
              "Zen5WorkerSlot size must be a multiple of 64 bytes");

// Per-worker 64-byte cache-line-isolated tile accumulator (64 floats = 256 B).
// Prevents cross-core cache-line bouncing during parallel GEMV/reduction tiles
// and enables aligned non-temporal flushes via zen5_stream_store_f32().
struct alignas(kZen5CacheLineBytes) Zen5WorkerAccumulator {
  static constexpr uint32_t kTileFloats = kZen5CacheLineFloats * 4U; // 64 floats (256 B)
  alignas(kZen5CacheLineBytes) float tile_buf[kTileFloats]{};
  double scalar_acc = 0.0;
  std::atomic<uint64_t> tiles_processed{0ULL};
};
static_assert(alignof(Zen5WorkerAccumulator) == kZen5CacheLineBytes,
              "Zen5WorkerAccumulator must be 64-byte cache-line aligned");
static_assert((sizeof(Zen5WorkerAccumulator) % kZen5CacheLineBytes) == 0U,
              "Zen5WorkerAccumulator size must be a multiple of 64 bytes");

struct Zen5TilingConfig {
  uint64_t l3_cache_bytes = kZen5L3CacheBytes;
  uint32_t min_tile_rows = kZen5MinTileRows;
  uint32_t max_tile_rows = kZen5MaxTileRows;
  uint32_t prefetch_distance_rows = kZen5DefaultPrefetchDistanceRows;
};

// Computes an L3-cache-aware row tile size so each core's active weight tile fits
// comfortably inside its share of the 32 MiB shared L3 cache while remaining aligned
// to 64-byte output cache lines (16 floats).
inline uint32_t compute_l3_row_tile(uint64_t row_stride_bytes,
                                    uint64_t activation_bytes,
                                    uint32_t num_threads,
                                    const Zen5TilingConfig& cfg = Zen5TilingConfig{}) noexcept {
  const uint32_t threads = clamp_zen5_thread_count(num_threads);
  const uint32_t min_rows = std::max<uint32_t>(kZen5CacheLineFloats, cfg.min_tile_rows);
  const uint32_t max_rows = std::max<uint32_t>(min_rows, cfg.max_tile_rows);
  if (row_stride_bytes == 0ULL) return min_rows;

  // Allocate 1/8 of per-core L3 share to each tile's streaming weight footprint
  // (for 8 cores on 32 MiB L3: 4 MiB/core -> 512 KiB/tile budget), leaving ample
  // headroom for shared activation vectors and concurrent sibling cores.
  const uint64_t per_core_l3 = cfg.l3_cache_bytes / static_cast<uint64_t>(threads);
  const uint64_t raw_budget = per_core_l3 / 8ULL;
  const uint64_t weight_budget =
      (raw_budget > activation_bytes) ? (raw_budget - activation_bytes) : (raw_budget / 2ULL);

  uint64_t rows = weight_budget / row_stride_bytes;
  // Align down to 16-row (64-byte float output) boundary to avoid false sharing.
  rows = (rows / static_cast<uint64_t>(kZen5CacheLineFloats)) *
         static_cast<uint64_t>(kZen5CacheLineFloats);

  if (rows < static_cast<uint64_t>(min_rows)) return min_rows;
  if (rows > static_cast<uint64_t>(max_rows)) return max_rows;
  return static_cast<uint32_t>(rows);
}

inline void static_partition_range(uint32_t total_items,
                                   uint32_t num_workers,
                                   uint32_t worker_id,
                                   uint32_t& begin_out,
                                   uint32_t& end_out) noexcept {
  const uint32_t base = total_items / num_workers;
  const uint32_t rem = total_items % num_workers;
  begin_out = worker_id * base + std::min(worker_id, rem);
  end_out = begin_out + base + (worker_id < rem ? 1U : 0U);
}

// ============================================================================
// Persistent RAII Zen 5 Threadpool (Hybrid Spin-Pause Barrier + 64B Isolation)
// ============================================================================

class Zen5ThreadPool {
 public:
  // Explicit thread count configuration (1..16, default 8 for Ryzen 7 9700X).
  // Calling thread participates as worker 0; spawns (num_threads - 1) persistent workers.
  explicit Zen5ThreadPool(uint32_t num_threads = kZen5DefaultThreads,
                          uint32_t spin_pause_iters = kZen5DefaultSpinPauseIters)
      : num_threads_(clamp_zen5_thread_count(num_threads)),
        spin_pause_iters_(spin_pause_iters),
        worker_slots_(std::make_unique<Zen5WorkerSlot[]>(num_threads_)) {
    for (uint32_t w = 0U; w < num_threads_; ++w) {
      worker_slots_[w].worker_id = w;
    }
    const uint32_t bg_workers = num_threads_ - 1U;
    workers_.reserve(bg_workers);
    try {
      for (uint32_t i = 0U; i < bg_workers; ++i) {
        const uint32_t worker_id = i + 1U;
        workers_.emplace_back([this, worker_id]() { worker_loop(worker_id); });
      }
    } catch (...) {
      stop_and_join_workers();
      throw;
    }
  }

  Zen5ThreadPool(const Zen5ThreadPool&) = delete;
  Zen5ThreadPool& operator=(const Zen5ThreadPool&) = delete;
  Zen5ThreadPool(Zen5ThreadPool&&) = delete;
  Zen5ThreadPool& operator=(Zen5ThreadPool&&) = delete;

  ~Zen5ThreadPool() {
    stop_and_join_workers();
  }

  uint32_t num_threads() const noexcept { return num_threads_; }
  uint32_t background_worker_count() const noexcept { return num_threads_ - 1U; }
  uint32_t spin_pause_iters() const noexcept { return spin_pause_iters_; }

  const Zen5WorkerSlot& worker_slot(uint32_t worker_id) const noexcept {
    return worker_slots_[worker_id];
  }

  // Executes fn(worker_id, begin, end) over [0, total_items) partitioned deterministically
  // across all threads. Blocks via low-latency hybrid spin-pause barrier until all workers
  // complete the current generation.
  template <typename Fn>
  void parallel_for_static_with_worker(uint32_t total_items, Fn&& fn) {
    if (total_items == 0U) return;
    if (num_threads_ == 1U || total_items == 1U) {
      fn(0U, 0U, total_items);
      worker_slots_[0].jobs_executed.fetch_add(1ULL, std::memory_order_relaxed);
      return;
    }

    using FnDecayed = std::remove_reference_t<Fn>;
    JobThunk thunk = [](void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end) {
      (*static_cast<FnDecayed*>(ctx))(worker_id, begin, end);
    };
    void* ctx = static_cast<void*>(&fn);

    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    pending_exception_ = nullptr;
    const uint64_t next_gen = dispatch_.generation.load(std::memory_order_relaxed) + 1ULL;
    dispatch_.active_thunk = thunk;
    dispatch_.active_ctx = ctx;
    dispatch_.active_total_items = total_items;

    // RAII guard ensures all background workers finish before `fn` on the stack unwinds.
    struct WaitGuard {
      Zen5ThreadPool* self;
      uint64_t gen;
      ~WaitGuard() {
        self->wait_all_workers_done(gen);
        self->dispatch_.active_thunk = nullptr;
        self->dispatch_.active_ctx = nullptr;
        self->dispatch_.active_total_items = 0U;
      }
    } guard{this, next_gen};

    // Publish generation with seq_cst so any worker entering condvar sleep either
    // observes next_gen or has already incremented sleeping_workers before our load.
    dispatch_.generation.store(next_gen, std::memory_order_seq_cst);
    if (dispatch_.sleeping_workers.load(std::memory_order_seq_cst) > 0U) {
      std::lock_guard<std::mutex> state_lock(state_mutex_);
      cv_start_.notify_all();
    }

    // Calling thread executes worker 0's deterministic slice.
    uint32_t begin0 = 0U;
    uint32_t end0 = 0U;
    static_partition_range(total_items, num_threads_, 0U, begin0, end0);
    if (begin0 < end0) {
      try {
        thunk(ctx, 0U, begin0, end0);
      } catch (...) {
        capture_exception(std::current_exception());
      }
    }
    worker_slots_[0].jobs_executed.fetch_add(1ULL, std::memory_order_relaxed);
    worker_slots_[0].done_generation.store(next_gen, std::memory_order_release);

    // Wait for all background workers before inspecting/rethrowing any exception.
    wait_all_workers_done(next_gen);
    if (pending_exception_) {
      std::exception_ptr ex = pending_exception_;
      pending_exception_ = nullptr;
      std::rethrow_exception(ex);
    }
  }

  // Executes fn(begin, end) over [0, total_items) partitioned deterministically across
  // all threads. Blocks until all workers complete the current generation.
  template <typename Fn>
  void parallel_for_static(uint32_t total_items, Fn&& fn) {
    parallel_for_static_with_worker(
        total_items, [&](uint32_t /*worker_id*/, uint32_t begin, uint32_t end) {
          fn(begin, end);
        });
  }

 private:
  using JobThunk = void (*)(void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end);

  struct alignas(kZen5CacheLineBytes) DispatchState {
    JobThunk active_thunk = nullptr;
    void* active_ctx = nullptr;
    uint32_t active_total_items = 0U;
    std::atomic<uint64_t> generation{0ULL};
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> sleeping_workers{0U};
  };

  struct alignas(kZen5CacheLineBytes) CompletionWakeState {
    std::atomic<bool> dispatcher_sleeping{false};
  };

  bool all_workers_done(uint64_t target_gen) const noexcept {
    for (uint32_t w = 1U; w < num_threads_; ++w) {
      if (worker_slots_[w].done_generation.load(std::memory_order_seq_cst) < target_gen) {
        return false;
      }
    }
    return true;
  }

  void wait_all_workers_done(uint64_t target_gen) {
    uint32_t spins = 0U;
    while (!all_workers_done(target_gen) && spins < spin_pause_iters_) {
      zen5_cpu_pause();
      ++spins;
    }
    if (!all_workers_done(target_gen)) {
      std::unique_lock<std::mutex> lock(done_mutex_);
      completion_.dispatcher_sleeping.store(true, std::memory_order_seq_cst);
      cv_done_.wait(lock, [this, target_gen]() { return all_workers_done(target_gen); });
      completion_.dispatcher_sleeping.store(false, std::memory_order_seq_cst);
    }
  }

  void worker_loop(uint32_t worker_id) {
    Zen5WorkerSlot& slot = worker_slots_[worker_id];
    for (;;) {
      uint64_t gen = dispatch_.generation.load(std::memory_order_acquire);
      if (gen == slot.seen_generation && !dispatch_.stop.load(std::memory_order_acquire)) {
        // Phase A: Low-latency spin-pause (_mm_pause on x86_64) before futex/condvar sleep.
        uint32_t spins = 0U;
        while (gen == slot.seen_generation &&
               !dispatch_.stop.load(std::memory_order_acquire) &&
               spins < spin_pause_iters_) {
          zen5_cpu_pause();
          ++spins;
          gen = dispatch_.generation.load(std::memory_order_acquire);
        }

        // Phase B: Condvar sleep fallback if idle beyond spin budget.
        if (gen == slot.seen_generation && !dispatch_.stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lock(state_mutex_);
          dispatch_.sleeping_workers.fetch_add(1U, std::memory_order_seq_cst);
          cv_start_.wait(lock, [this, seen = slot.seen_generation]() {
            return dispatch_.stop.load(std::memory_order_seq_cst) ||
                   dispatch_.generation.load(std::memory_order_seq_cst) != seen;
          });
          dispatch_.sleeping_workers.fetch_sub(1U, std::memory_order_seq_cst);
          gen = dispatch_.generation.load(std::memory_order_acquire);
        }
      }

      if (dispatch_.stop.load(std::memory_order_acquire)) {
        return;
      }

      slot.seen_generation = gen;
      const JobThunk thunk = dispatch_.active_thunk;
      void* const ctx = dispatch_.active_ctx;
      const uint32_t total_items = dispatch_.active_total_items;

      if (thunk != nullptr && total_items > 0U) {
        uint32_t begin = 0U;
        uint32_t end = 0U;
        static_partition_range(total_items, num_threads_, worker_id, begin, end);
        if (begin < end) {
          try {
            thunk(ctx, worker_id, begin, end);
          } catch (...) {
            capture_exception(std::current_exception());
          }
        }
      }

      slot.jobs_executed.fetch_add(1ULL, std::memory_order_relaxed);
      slot.done_generation.store(gen, std::memory_order_seq_cst);
      if (completion_.dispatcher_sleeping.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(done_mutex_);
        cv_done_.notify_one();
      }
    }
  }

  void stop_and_join_workers() noexcept {
    dispatch_.stop.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) {
        t.join();
      }
    }
  }

  void capture_exception(std::exception_ptr ex) noexcept {
    std::lock_guard<std::mutex> lock(exception_mutex_);
    if (!pending_exception_) {
      pending_exception_ = std::move(ex);
    }
  }

  uint32_t num_threads_ = kZen5DefaultThreads;
  uint32_t spin_pause_iters_ = kZen5DefaultSpinPauseIters;
  std::unique_ptr<Zen5WorkerSlot[]> worker_slots_;

  std::mutex dispatch_mutex_;
  std::mutex state_mutex_;
  std::condition_variable cv_start_;
  std::mutex done_mutex_;
  std::condition_variable cv_done_;
  std::mutex exception_mutex_;
  std::exception_ptr pending_exception_{};

  DispatchState dispatch_;
  CompletionWakeState completion_;

  // Declared last so threads are always stopped/joined before any member is destroyed.
  std::vector<std::thread> workers_;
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
    const auto* entry = registry.find(codec_name);
    if (!entry || !entry->dot_row || !matrix_weights || !act || !out) return false;
    if (rows == 0U) return true;
    const uint64_t stride = (row_stride_bytes_override != 0ULL)
                                ? row_stride_bytes_override
                                : registry.row_stride_bytes(codec_name, k);
    if (k > 0U && stride == 0ULL) return false;

    const DotRowFn fn = entry->dot_row;
    const uint64_t act_bytes = static_cast<uint64_t>(k) * sizeof(float);
    const uint32_t tile_rows =
        compute_l3_row_tile(stride, act_bytes, pool_.num_threads(), tiling_);
    const uint32_t num_tiles = (rows + tile_rows - 1U) / tile_rows;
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
    if (!x_latent || !y_latent_accum || dims.latent_dim == 0U || dims.hidden_dim == 0U) {
      return false;
    }
    if (zero_init_output) {
      std::fill_n(y_latent_accum, dims.latent_dim, 0.0f);
    }
    if (num_picks == 0U) {
      ++dispatch_count_;
      return true;
    }
    if (!picks || !expert_weights_table) return false;

    const auto* entry = registry.find(codec_name);
    if (!entry || !entry->dot_row) return false;
    const DotRowFn fn = entry->dot_row;

    const uint64_t default_up_stride = registry.row_stride_bytes(codec_name, dims.latent_dim);
    const uint64_t default_down_stride = registry.row_stride_bytes(codec_name, dims.hidden_dim);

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
      const uint64_t up_s =
          (ew.up_row_stride_bytes != 0ULL) ? ew.up_row_stride_bytes : default_up_stride;
      const uint64_t down_s =
          (ew.down_row_stride_bytes != 0ULL) ? ew.down_row_stride_bytes : default_down_stride;
      if (up_s == 0ULL || down_s == 0ULL) return false;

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
      const uint32_t tiles_per_expert = (dims.hidden_dim + up_tile_rows - 1U) / up_tile_rows;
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
      const uint32_t tiles_per_expert = (dims.latent_dim + down_tile_rows - 1U) / down_tile_rows;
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
    const uint32_t num_reduce_tiles = (dims.latent_dim + reduce_tile - 1U) / reduce_tile;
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
              float acc = y_latent_accum[i];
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

    if (scratch_latent_in_.size() < dims.latent_dim) {
      scratch_latent_in_.resize(dims.latent_dim, 0.0f);
    }
    if (scratch_latent_out_.size() < dims.latent_dim) {
      scratch_latent_out_.resize(dims.latent_dim, 0.0f);
    }

    // 1. Model dim (3072) -> Bottleneck latent dim (768)
    if (!gemv_tiled(registry, codec_name, proj_weights.w_in_proj,
                    proj_weights.in_proj_row_stride_bytes, x_model, scratch_latent_in_.data(),
                    dims.latent_dim, dims.model_dim)) {
      return false;
    }

    // 2. Top-10 cold experts in bottleneck space (768 -> 4096 -> 768) with fixed reduction order
    const BottleneckExpertDims bdims{dims.latent_dim, dims.hidden_dim};
    if (!execute_cold_experts_latent(registry, codec_name, picks, num_picks, expert_weights_table,
                                     num_experts_in_table, scratch_latent_in_.data(),
                                     scratch_latent_out_.data(), bdims, true)) {
      return false;
    }

    // 3. Bottleneck latent dim (768) -> Model dim (3072)
    if (!gemv_tiled(registry, codec_name, proj_weights.w_out_proj,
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
