// engine/include/strata/common/static_thread_pool.hpp
// Exception-safe, deterministic RAII static thread pool with 64-byte cache-line isolation
// and L3-aware row tiling helpers.
#pragma once

#include "cpu_simd_utils.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::common {

inline constexpr uint32_t kDefaultPoolThreads = 8u;
inline constexpr uint32_t kMinPoolThreads = 1u;
inline constexpr uint32_t kMaxPoolThreads = 64u;

inline constexpr uint64_t kDefaultL3CacheBytes = 32ull * 1024ull * 1024ull;
inline constexpr uint32_t kCacheLineFloats = static_cast<uint32_t>(kCacheLineBytes / sizeof(float));
inline constexpr uint32_t kDefaultMinTileRows = 16u;
inline constexpr uint32_t kDefaultMaxTileRows = 256u;
inline constexpr uint32_t kDefaultPrefetchDistanceRows = 2u;
inline constexpr uint32_t kDefaultSpinPauseIters = 2048u;

inline constexpr uint32_t clamp_pool_thread_count(uint32_t requested_threads,
                                                  uint32_t max_threads = kMaxPoolThreads) noexcept {
  const uint32_t upper = (max_threads < kMinPoolThreads) ? kMinPoolThreads : max_threads;
  if (requested_threads < kMinPoolThreads) return kMinPoolThreads;
  if (requested_threads > upper) return upper;
  return requested_threads;
}

/// Per-worker 64-byte cache-line-isolated state (zero false sharing across cores).
struct alignas(kCacheLineBytes) WorkerSlot {
  std::atomic<uint64_t> done_generation{0ull};
  uint64_t seen_generation = 0ull;
  std::atomic<uint64_t> jobs_executed{0ull};
  uint32_t worker_id = 0u;
  uint32_t reserved_ = 0u;
};
static_assert(alignof(WorkerSlot) == kCacheLineBytes,
              "WorkerSlot must be 64-byte cache-line aligned");
static_assert((sizeof(WorkerSlot) % kCacheLineBytes) == 0u,
              "WorkerSlot size must be a multiple of 64 bytes");

/// Per-worker 64-byte cache-line-isolated tile accumulator (64 floats = 256 B).
struct alignas(kCacheLineBytes) WorkerAccumulator {
  static constexpr uint32_t kTileFloats = kCacheLineFloats * 4u;
  alignas(kCacheLineBytes) float tile_buf[kTileFloats]{};
  double scalar_acc = 0.0;
  std::atomic<uint64_t> tiles_processed{0ull};
};
static_assert(alignof(WorkerAccumulator) == kCacheLineBytes,
              "WorkerAccumulator must be 64-byte cache-line aligned");
static_assert((sizeof(WorkerAccumulator) % kCacheLineBytes) == 0u,
              "WorkerAccumulator size must be a multiple of 64 bytes");

struct L3TilingConfig {
  uint64_t l3_cache_bytes = kDefaultL3CacheBytes;
  uint32_t min_tile_rows = kDefaultMinTileRows;
  uint32_t max_tile_rows = kDefaultMaxTileRows;
  uint32_t prefetch_distance_rows = kDefaultPrefetchDistanceRows;
};

/// Computes an L3-cache-aware row tile size aligned to 64-byte float output cache lines (16 rows).
inline uint32_t compute_l3_row_tile(uint64_t row_stride_bytes,
                                    uint64_t activation_bytes,
                                    uint32_t num_threads,
                                    const L3TilingConfig& cfg = L3TilingConfig{}) noexcept {
  const uint32_t threads = std::max<uint32_t>(1u, num_threads);
  const uint32_t min_rows = std::max<uint32_t>(kCacheLineFloats, cfg.min_tile_rows);
  const uint32_t max_rows = std::max<uint32_t>(min_rows, cfg.max_tile_rows);
  if (row_stride_bytes == 0ull) return min_rows;

  const uint64_t per_core_l3 = cfg.l3_cache_bytes / static_cast<uint64_t>(threads);
  const uint64_t raw_budget = per_core_l3 / 8ull;
  const uint64_t weight_budget =
      (raw_budget > activation_bytes) ? (raw_budget - activation_bytes) : (raw_budget / 2ull);

  uint64_t rows = weight_budget / row_stride_bytes;
  rows = (rows / static_cast<uint64_t>(kCacheLineFloats)) *
         static_cast<uint64_t>(kCacheLineFloats);

  if (rows < static_cast<uint64_t>(min_rows)) return min_rows;
  if (rows > static_cast<uint64_t>(max_rows)) return max_rows;
  return static_cast<uint32_t>(rows);
}

inline void static_partition_range(uint32_t total_items,
                                   uint32_t num_workers,
                                   uint32_t worker_id,
                                   uint32_t& begin_out,
                                   uint32_t& end_out) noexcept {
  if (num_workers == 0u || worker_id >= num_workers) {
    begin_out = total_items;
    end_out = total_items;
    return;
  }
  const uint32_t base = total_items / num_workers;
  const uint32_t rem = total_items % num_workers;
  begin_out = worker_id * base + std::min(worker_id, rem);
  end_out = begin_out + base + (worker_id < rem ? 1u : 0u);
}

/// Persistent RAII static thread pool with hybrid spin-pause barrier, 64B worker isolation,
/// deterministic partitioning, and exception propagation back to the calling thread.
class StaticThreadPool {
 public:
  explicit StaticThreadPool(uint32_t num_threads = kDefaultPoolThreads,
                            uint32_t spin_pause_iters = kDefaultSpinPauseIters)
      : num_threads_(clamp_pool_thread_count(num_threads)),
        spin_pause_iters_(spin_pause_iters),
        worker_slots_(std::make_unique<WorkerSlot[]>(num_threads_)) {
    for (uint32_t w = 0u; w < num_threads_; ++w) {
      worker_slots_[w].worker_id = w;
    }
    const uint32_t bg_workers = num_threads_ - 1u;
    workers_.reserve(bg_workers);
    try {
      for (uint32_t i = 0u; i < bg_workers; ++i) {
        const uint32_t worker_id = i + 1u;
        workers_.emplace_back([this, worker_id]() { worker_loop(worker_id); });
      }
    } catch (...) {
      stop_and_join_workers();
      throw;
    }
  }

  StaticThreadPool(const StaticThreadPool&) = delete;
  StaticThreadPool& operator=(const StaticThreadPool&) = delete;
  StaticThreadPool(StaticThreadPool&&) = delete;
  StaticThreadPool& operator=(StaticThreadPool&&) = delete;

  ~StaticThreadPool() {
    stop_and_join_workers();
  }

  uint32_t num_threads() const noexcept { return num_threads_; }
  uint32_t background_worker_count() const noexcept { return num_threads_ - 1u; }
  uint32_t spin_pause_iters() const noexcept { return spin_pause_iters_; }

  const WorkerSlot& worker_slot(uint32_t worker_id) const noexcept {
    assert(worker_id < num_threads_);
    return worker_slots_[worker_id];
  }

  /// Executes fn(worker_id, begin, end) over [0, total_items) partitioned deterministically.
  template <typename Fn>
  void parallel_for_static_with_worker(uint32_t total_items, Fn&& fn) {
    if (total_items == 0u) return;
    if (num_threads_ == 1u || total_items == 1u) {
      // A one-item job on a multiworker pool still owns worker 0 for
      // its whole callback. Serialize it with the ordinary dispatcher.
      // Preserve the direct, reentrant one-thread pool behavior.
      std::unique_lock<std::mutex> dispatch_lock(dispatch_mutex_, std::defer_lock);
      if (num_threads_ > 1u) dispatch_lock.lock();
      struct CountGuard {
        std::atomic<uint64_t>* counter;
        ~CountGuard() noexcept { counter->fetch_add(1ull, std::memory_order_relaxed); }
      } cg{&worker_slots_[0].jobs_executed};
      fn(0u, 0u, total_items);
      return;
    }

    using FnDecayed = std::remove_reference_t<Fn>;
    JobThunk thunk = [](void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end) {
      (*static_cast<FnDecayed*>(ctx))(worker_id, begin, end);
    };
    void* ctx = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));

    std::lock_guard<std::mutex> dispatch_lock(dispatch_mutex_);
    pending_exception_ = nullptr;
    const uint64_t next_gen = dispatch_.generation.load(std::memory_order_relaxed) + 1ull;
    dispatch_.active_thunk = thunk;
    dispatch_.active_ctx = ctx;
    dispatch_.active_total_items = total_items;

    // RAII guard ensures all background workers finish before `fn` on the stack unwinds.
    struct WaitGuard {
      StaticThreadPool* self;
      uint64_t gen;
      bool published = false;
      bool finished = false;
      void finish() {
        if (published && !finished) {
          self->wait_all_workers_done(gen);
          finished = true;
        }
      }
      ~WaitGuard() {
        // A normally completed generation needs no second barrier scan.
        // If publication failed before the generation store, no worker
        // can ever see gen; waiting for it would deadlock during unwind.
        finish();
        self->dispatch_.active_thunk = nullptr;
        self->dispatch_.active_ctx = nullptr;
        self->dispatch_.active_total_items = 0u;
      }
    } guard{this, next_gen};

    {
      // Lock state_mutex_ before bumping generation so a throwing lock cannot
      // leave sleeping workers un-notified while WaitGuard waits on next_gen.
      if (dispatch_.sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> state_lock(state_mutex_);
        dispatch_.generation.store(next_gen, std::memory_order_seq_cst);
        guard.published = true;
        cv_start_.notify_all();
      } else {
        dispatch_.generation.store(next_gen, std::memory_order_seq_cst);
        guard.published = true;
        if (dispatch_.sleeping_workers.load(std::memory_order_seq_cst) > 0u) {
          std::lock_guard<std::mutex> state_lock(state_mutex_);
          cv_start_.notify_all();
        }
      }
    }

    uint32_t begin0 = 0u;
    uint32_t end0 = 0u;
    static_partition_range(total_items, num_threads_, 0u, begin0, end0);
    if (begin0 < end0) {
      try {
        thunk(ctx, 0u, begin0, end0);
      } catch (...) {
        capture_exception(std::current_exception());
      }
    }
    worker_slots_[0].jobs_executed.fetch_add(1ull, std::memory_order_relaxed);
    worker_slots_[0].done_generation.store(next_gen, std::memory_order_release);

    guard.finish();
    if (pending_exception_) {
      std::exception_ptr ex = pending_exception_;
      pending_exception_ = nullptr;
      std::rethrow_exception(ex);
    }
  }

  /// Executes fn(begin, end) over [0, total_items) partitioned deterministically.
  template <typename Fn>
  void parallel_for_static(uint32_t total_items, Fn&& fn) {
    parallel_for_static_with_worker(
        total_items, [&](uint32_t /*worker_id*/, uint32_t begin, uint32_t end) {
          fn(begin, end);
        });
  }

 private:
  using JobThunk = void (*)(void* ctx, uint32_t worker_id, uint32_t begin, uint32_t end);

  struct alignas(kCacheLineBytes) DispatchState {
    JobThunk active_thunk = nullptr;
    void* active_ctx = nullptr;
    uint32_t active_total_items = 0u;
    std::atomic<uint64_t> generation{0ull};
    std::atomic<bool> stop{false};
    std::atomic<uint32_t> sleeping_workers{0u};
  };

  struct alignas(kCacheLineBytes) CompletionWakeState {
    std::atomic<bool> dispatcher_sleeping{false};
  };

  bool all_workers_done(uint64_t target_gen) const noexcept {
    for (uint32_t w = 1u; w < num_threads_; ++w) {
      // Dispatches are serialized, so a later generation cannot finish
      // while waiting for this one. Equality also survives uint64 wrap.
      if (worker_slots_[w].done_generation.load(std::memory_order_seq_cst) != target_gen) {
        return false;
      }
    }
    return true;
  }

  void wait_all_workers_done(uint64_t target_gen) {
    uint32_t spins = 0u;
    for (;;) {
      // No repeated full-worker scan once completion was observed.
      if (all_workers_done(target_gen)) return;
      if (spins == spin_pause_iters_) break;
      cpu_relax_pause();
      ++spins;
    }
    std::unique_lock<std::mutex> lock(done_mutex_);
    completion_.dispatcher_sleeping.store(true, std::memory_order_seq_cst);
    cv_done_.wait(lock, [this, target_gen]() { return all_workers_done(target_gen); });
    completion_.dispatcher_sleeping.store(false, std::memory_order_seq_cst);
  }

  void worker_loop(uint32_t worker_id) {
    WorkerSlot& slot = worker_slots_[worker_id];
    for (;;) {
      uint64_t gen = dispatch_.generation.load(std::memory_order_acquire);
      if (gen == slot.seen_generation && !dispatch_.stop.load(std::memory_order_acquire)) {
        uint32_t spins = 0u;
        while (gen == slot.seen_generation &&
               !dispatch_.stop.load(std::memory_order_acquire) &&
               spins < spin_pause_iters_) {
          cpu_relax_pause();
          ++spins;
          gen = dispatch_.generation.load(std::memory_order_acquire);
        }

        if (gen == slot.seen_generation && !dispatch_.stop.load(std::memory_order_acquire)) {
          std::unique_lock<std::mutex> lock(state_mutex_);
          dispatch_.sleeping_workers.fetch_add(1u, std::memory_order_seq_cst);
          cv_start_.wait(lock, [this, seen = slot.seen_generation]() {
            return dispatch_.stop.load(std::memory_order_seq_cst) ||
                   dispatch_.generation.load(std::memory_order_seq_cst) != seen;
          });
          dispatch_.sleeping_workers.fetch_sub(1u, std::memory_order_seq_cst);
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

      if (thunk != nullptr && total_items > 0u) {
        uint32_t begin = 0u;
        uint32_t end = 0u;
        static_partition_range(total_items, num_threads_, worker_id, begin, end);
        if (begin < end) {
          try {
            thunk(ctx, worker_id, begin, end);
          } catch (...) {
            capture_exception(std::current_exception());
          }
        }
      }

      slot.jobs_executed.fetch_add(1ull, std::memory_order_relaxed);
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
    try {
      std::lock_guard<std::mutex> lock(exception_mutex_);
      if (!pending_exception_) {
        pending_exception_ = std::move(ex);
      }
    } catch (...) {
      // Never call std::terminate() from noexcept exception capture.
    }
  }

  uint32_t num_threads_ = kDefaultPoolThreads;
  uint32_t spin_pause_iters_ = kDefaultSpinPauseIters;
  std::unique_ptr<WorkerSlot[]> worker_slots_;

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

}  // namespace strata::common
