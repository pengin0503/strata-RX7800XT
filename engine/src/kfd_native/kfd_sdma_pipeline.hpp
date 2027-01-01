#pragma once

#include "sdma_v6_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <charconv>
#include <cstddef>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>
#include <type_traits>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::kfd {

// A REPACK16 tile covers 16 complete rows in both layouts. Never split
// a tile across copy-back commands or allocate a full vocabulary matrix.
inline constexpr uint64_t kRepackBytes = 128ull << 20;

// Two command/weight slots share one ordered compute queue and one monotonic
// EOP fence. The newest confirmed fence retires both slots. A failed submit
// never creates a receipt; a failed wait never releases storage.
class OrderedRepackSlots {
    std::array<uint32_t,2> pending_{};
    unsigned latest_{};
public:
    template<class Wait> bool acquire(unsigned slot,Wait&& wait) {
        if(slot>=pending_.size())return false;
        if(!pending_[slot])return true;
        if(!wait(pending_[slot]))return false;
        if(slot==latest_)pending_={};
        else pending_[slot]=0;
        return true;
    }
    template<class Submit> bool submit(unsigned slot,uint32_t seq,Submit&& issue) {
        if(slot>=pending_.size()||!seq||pending_[slot]||!issue())return false;
        pending_[slot]=seq;latest_=slot;return true;
    }
    template<class Wait> bool drain(Wait&& wait){return acquire(latest_,wait);}
};

// Default-OFF load-time experiment: upload each source tile chunk into one
// of two small VRAM slots, then run the tile-SOA repack kernel directly into
// the final weight slab. Removes the temporary-to-weight SDMA copy-back and
// the initial final-slab upload for every repacked matrix.
inline constexpr uint64_t kRepackStreamSlotBytes = 32ull << 20;
inline constexpr uint64_t kRepackStreamBytes = 2ull * kRepackStreamSlotBytes;

// Default-OFF load-time experiment: override the per-slot streaming repack
// slice size. Larger slices cut repack dispatches/waits; smaller slices keep
// upload and repack overlap finer. Unset or empty keeps 2 x 32 MiB.
inline constexpr uint64_t kMinRepackStreamSlotBytes = 8ull << 20;
inline constexpr uint64_t kMaxRepackStreamSlotBytes = 128ull << 20;

[[nodiscard]] inline std::optional<uint64_t> repack_stream_slot_bytes_from_env(
    const char* setting) noexcept {
    if (setting == nullptr || setting[0] == '\0') return kRepackStreamSlotBytes;
    const std::string_view text(setting);
    uint64_t mib = 0ull;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), mib);
    if (ec != std::errc{} || end != text.data() + text.size() || mib == 0ull ||
        (mib & (mib - 1ull)) != 0ull) {
        return std::nullopt;
    }
    const uint64_t bytes = mib << 20;
    if (bytes < kMinRepackStreamSlotBytes || bytes > kMaxRepackStreamSlotBytes) {
        return std::nullopt;
    }
    return bytes;
}

[[nodiscard]] inline bool repack_stream_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

// Default-OFF load-time experiment: write target/head slabs and drafter bytes
// straight through their CPU-mapped VRAM (Resizable BAR) instead of copying
// into GTT staging and issuing SDMA. With STRATA_KFD_STREAM_REPACK=1 the
// streaming repack slots are written the same way and the repack kernel still
// writes the final weight slab. The resulting bytes are identical when the
// writes are visible.
[[nodiscard]] inline bool direct_vram_load_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

// Direct CPU-mapped VRAM writes apply to the default target slabs as well as
// the streaming repack slots. The trailing stream_repack argument is retained
// for call-site compatibility; the default path maps its own layer/head slabs.
[[nodiscard]] constexpr bool direct_vram_load_active(bool requested,
                                                     bool /*stream_repack*/) noexcept {
    return requested;
}

// Publish host writes into a CPU-mapped VRAM range before a GPU dispatch.
// sfence drains x86 write-combining buffers; the ordering fence and volatile
// probe mirror the StaticIB publication sequence in the runtime.
inline void flush_cpu_vram_writes(const void* addr) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_sfence();
    std::atomic_signal_fence(std::memory_order_acq_rel);
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    if (addr != nullptr) {
        (void)*static_cast<const volatile uint8_t*>(addr);
    }
}

// Default-OFF load-time experiment: use non-temporal streaming stores for the
// host copy into the GTT staging slots instead of a cached memcpy, avoiding
// cache pollution/RFO for large one-use weight chunks. Output bytes match
// memcpy exactly for any alignment and length.
[[nodiscard]] inline bool staging_stream_copy_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define STRATA_KFD_X86_TARGET_ATTRS 1
#endif

enum class StreamCopyBackend : uint8_t { Scalar = 0, Sse2 = 1, Avx2 = 2, Avx512 = 3 };

// ISA choice within the optional streaming-copy path: prefer AVX-512 when
// supported; STRATA_KFD_STREAM_COPY_AVX512=0 selects the lower-ISA path.
[[nodiscard]] inline bool stream_copy_avx512_preferred(const char* setting) noexcept {
    return !setting || setting[0] != '0';
}

#if defined(STRATA_KFD_X86_TARGET_ATTRS)
// Non-temporal streaming stores avoid read-for-ownership cache pollution for
// large one-use upload chunks. These helpers are byte-identical to memcpy for
// every alignment/length and are only selected after a runtime CPU check.
__attribute__((target("avx512f")))
inline void stream_copy_bytes_avx512(uint8_t* out, const uint8_t* in,
                                     size_t bytes) noexcept {
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(out) & 63u;
    if (misalign) {
        const size_t head = std::min(bytes, static_cast<size_t>(64u - misalign));
        std::memcpy(out, in, head);
        out += head;
        in += head;
        bytes -= head;
    }
    while (bytes >= 256u) {
        const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(in));
        const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(in + 64));
        const __m512i c = _mm512_loadu_si512(reinterpret_cast<const void*>(in + 128));
        const __m512i d = _mm512_loadu_si512(reinterpret_cast<const void*>(in + 192));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out), a);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + 64), b);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + 128), c);
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out + 192), d);
        in += 256;
        out += 256;
        bytes -= 256;
    }
    while (bytes >= 64u) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(in));
        _mm512_stream_si512(reinterpret_cast<__m512i*>(out), v);
        in += 64;
        out += 64;
        bytes -= 64;
    }
    if (bytes) std::memcpy(out, in, bytes);
}

__attribute__((target("avx2")))
inline void stream_copy_bytes_avx2(uint8_t* out, const uint8_t* in,
                                   size_t bytes) noexcept {
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(out) & 31u;
    if (misalign) {
        const size_t head = std::min(bytes, static_cast<size_t>(32u - misalign));
        std::memcpy(out, in, head);
        out += head;
        in += head;
        bytes -= head;
    }
    while (bytes >= 128u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 32));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 64));
        const __m256i d = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + 96));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out), a);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 32), b);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 64), c);
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out + 96), d);
        in += 128;
        out += 128;
        bytes -= 128;
    }
    while (bytes >= 32u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in));
        _mm256_stream_si256(reinterpret_cast<__m256i*>(out), v);
        in += 32;
        out += 32;
        bytes -= 32;
    }
    if (bytes) std::memcpy(out, in, bytes);
}
#endif

[[nodiscard]] inline StreamCopyBackend staging_stream_copy_backend() noexcept {
#if defined(STRATA_KFD_X86_TARGET_ATTRS)
    static const StreamCopyBackend backend = []() noexcept {
        __builtin_cpu_init();
        // Zen 5 (Ryzen 7 9700X) has native full-rate 512-bit AVX-512 NT stores.
        const char* env = std::getenv("STRATA_KFD_STREAM_COPY_AVX512");
        if (stream_copy_avx512_preferred(env) && __builtin_cpu_supports("avx512f")) {
            return StreamCopyBackend::Avx512;
        }
        if (__builtin_cpu_supports("avx2")) return StreamCopyBackend::Avx2;
        return StreamCopyBackend::Sse2;
    }();
    return backend;
#else
    return StreamCopyBackend::Scalar;
#endif
}

inline constexpr uint32_t kMaxStagingCopyThreads = 8u;
inline constexpr size_t kMinThreadedStageCopyBytes = 1ull << 20;

// Default-OFF load-time experiment: continue a staged upload run across the
// small 256-byte slab alignment gaps between consecutive tensors, writing
// zeros into the unused padding instead of flushing a partial staging slot.
// Existing callers pass max_gap=0 and keep the original packet boundaries.
inline constexpr uint64_t kStagingGapFillMaxBytes = 256ull;

[[nodiscard]] inline bool staging_gap_fill_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

// Default-OFF load-time experiment: split large host staging copies across
// up to 8 host threads. Unset or empty keeps the original single-thread copy.
[[nodiscard]] inline std::optional<uint32_t> staging_copy_threads_from_env(
    const char* setting) noexcept {
    if (setting == nullptr || setting[0] == '\0') return 1u;
    const std::string_view text(setting);
    uint32_t threads = 0u;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), threads);
    if (ec != std::errc{} || end != text.data() + text.size() ||
        threads < 1u || threads > kMaxStagingCopyThreads) {
        return std::nullopt;
    }
    return threads;
}

inline void stage_copy_bytes_body(void* dst, const void* src, size_t bytes,
                                  bool stream_copy, bool fence = true) noexcept {
    if (!bytes || dst == nullptr || src == nullptr) return;
    if (!stream_copy || bytes < 256u) {
        std::memcpy(dst, src, bytes);
        return;
    }
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
#if defined(__x86_64__) || defined(_M_X64)
#if defined(STRATA_KFD_X86_TARGET_ATTRS)
    const StreamCopyBackend backend = staging_stream_copy_backend();
    if (backend == StreamCopyBackend::Avx512) {
        stream_copy_bytes_avx512(out, in, bytes);
        if (fence) _mm_sfence();
        return;
    }
    if (backend == StreamCopyBackend::Avx2) {
        stream_copy_bytes_avx2(out, in, bytes);
        if (fence) _mm_sfence();
        return;
    }
#endif
    const uintptr_t misalign = reinterpret_cast<uintptr_t>(out) & 15u;
    if (misalign) {
        const size_t head = std::min(bytes, static_cast<size_t>(16u - misalign));
        std::memcpy(out, in, head);
        out += head;
        in += head;
        bytes -= head;
    }
    while (bytes >= 64u) {
        const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in));
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 16));
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 32));
        const __m128i d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + 48));
        _mm_stream_si128(reinterpret_cast<__m128i*>(out), a);
        _mm_stream_si128(reinterpret_cast<__m128i*>(out + 16), b);
        _mm_stream_si128(reinterpret_cast<__m128i*>(out + 32), c);
        _mm_stream_si128(reinterpret_cast<__m128i*>(out + 48), d);
        in += 64;
        out += 64;
        bytes -= 64;
    }
    while (bytes >= 16u) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in));
        _mm_stream_si128(reinterpret_cast<__m128i*>(out), v);
        in += 16;
        out += 16;
        bytes -= 16;
    }
    if (bytes) std::memcpy(out, in, bytes);
    if (fence) _mm_sfence();
#else
    std::memcpy(dst, src, bytes);
#endif
}

inline void stage_copy_bytes_single(void* dst, const void* src, size_t bytes,
                                    bool stream_copy) noexcept {
    if (!bytes || dst == nullptr || src == nullptr) return;
    stage_copy_bytes_body(dst, src, bytes, stream_copy, /*fence=*/false);
#if defined(__x86_64__) || defined(_M_X64)
    if (stream_copy && bytes >= 256u) _mm_sfence();
#endif
}

[[nodiscard]] constexpr bool valid_strided_host_span(uint64_t rows,uint64_t row_bytes,uint64_t stride) noexcept {
    constexpr uint64_t limit=uint64_t(PTRDIFF_MAX);
    return rows&&row_bytes&&stride>=row_bytes&&row_bytes<=limit&&
        rows<=limit/row_bytes&&rows-1<=(limit-row_bytes)/stride;
}

// Copy `rows` contiguous destination rows from strided source rows. The
// source round-trips through an active repack/direct-VRAM slice when the
// destination is the packed AMD half of a row-strided GGUF matrix.
inline void stage_copy_rows_raw(void* dst, const void* src, size_t rows,
                                size_t row_bytes, size_t src_stride,
                                bool stream_copy) noexcept {
    if (!rows || !row_bytes || dst == nullptr || src == nullptr ||
        src_stride < row_bytes) return;
    if(!valid_strided_host_span(rows,row_bytes,src_stride))return;
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
    if (src_stride==row_bytes) {
        stage_copy_bytes_single(out,in,rows*row_bytes,stream_copy);
        return;
    }
    if (!stream_copy||row_bytes<256u) {
        for(size_t r=0;r<rows;++r)std::memcpy(out+r*row_bytes,in+r*src_stride,row_bytes);
        return;
    }
#if defined(STRATA_KFD_X86_TARGET_ATTRS)
    // Hardware capability is invariant throughout a tensor's row slice.
    // Choose the copy ISA once, rather than checking it for every row.
    const auto backend=staging_stream_copy_backend();
    if(backend==StreamCopyBackend::Avx512) {
        for(size_t r=0;r<rows;++r)stream_copy_bytes_avx512(out+r*row_bytes,in+r*src_stride,row_bytes);
        _mm_sfence();return;
    }
    if(backend==StreamCopyBackend::Avx2) {
        for(size_t r=0;r<rows;++r)stream_copy_bytes_avx2(out+r*row_bytes,in+r*src_stride,row_bytes);
        _mm_sfence();return;
    }
#endif
    for (size_t r = 0u; r < rows; ++r) {
        stage_copy_bytes_body(out + r * row_bytes, in + r * src_stride, row_bytes,
                              stream_copy, /*fence=*/false);
    }
#if defined(__x86_64__) || defined(_M_X64)
    _mm_sfence();
#endif
}

// Reusable worker set for the opt-in multi-threaded host staging copy. A
// caller thread keeps one pool alive so repeated 16 MiB upload chunks do not
// create and join up to seven threads for every chunk. Workers sleep on their
// own condition variable between chunks.
class StageCopyPool {
public:
    StageCopyPool() = default;
    ~StageCopyPool() { shutdown(); }

    StageCopyPool(const StageCopyPool&) = delete;
    StageCopyPool& operator=(const StageCopyPool&) = delete;

    [[nodiscard]] size_t ensure_workers(size_t wanted) noexcept {
        while (workers_.size() < wanted) {
            try {
                auto worker = std::make_unique<Worker>();
                Worker* raw = worker.get();
                worker->thread = std::thread([raw]() noexcept { worker_loop(*raw); });
                workers_.push_back(std::move(worker));
            } catch (...) {
                break;
            }
        }
        return workers_.size();
    }

    // Workers take partitions [1, parts); the caller runs partition 0.
    void dispatch(uint8_t* out, const uint8_t* in,
                  const std::array<size_t, kMaxStagingCopyThreads + 1u>& bounds,
                  size_t parts, bool stream_copy) noexcept {
        std::array<uint64_t, kMaxStagingCopyThreads> targets{};
        const size_t workers = parts > 0u ? parts - 1u : 0u;
        for (size_t i = 0u; i < workers; ++i) {
            Worker& w = *workers_[i];
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.kind = CopyKind::Bytes;
                w.dst = out + bounds[i + 1u];
                w.src = in + bounds[i + 1u];
                w.bytes = bounds[i + 2u] - bounds[i + 1u];
                w.stream = stream_copy;
                w.seq += 1u;
                targets[i] = w.seq;
            }
            w.cv.notify_one();
        }
        stage_copy_bytes_single(out + bounds[0], in + bounds[0], bounds[1] - bounds[0],
                                stream_copy);
        for (size_t i = 0u; i < workers; ++i) {
            Worker& w = *workers_[i];
            while (w.completed.load(std::memory_order_acquire) != targets[i]) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    // Row-strided variant: workers take row ranges [1, parts). Bounds are
    // row indices; destination rows are contiguous, source rows use stride.
    void dispatch_rows(uint8_t* out, const uint8_t* in,
                       const std::array<size_t, kMaxStagingCopyThreads + 1u>& row_bounds,
                       size_t parts, size_t row_bytes, size_t src_stride,
                       bool stream_copy) noexcept {
        std::array<uint64_t, kMaxStagingCopyThreads> targets{};
        const size_t workers = parts > 0u ? parts - 1u : 0u;
        for (size_t i = 0u; i < workers; ++i) {
            Worker& w = *workers_[i];
            {
                std::lock_guard<std::mutex> lk(w.mu);
                w.kind = CopyKind::Rows;
                w.dst = out + row_bounds[i + 1u] * row_bytes;
                w.src = in + row_bounds[i + 1u] * src_stride;
                w.rows = row_bounds[i + 2u] - row_bounds[i + 1u];
                w.row_bytes = row_bytes;
                w.src_stride = src_stride;
                w.stream = stream_copy;
                w.seq += 1u;
                targets[i] = w.seq;
            }
            w.cv.notify_one();
        }
        stage_copy_rows_raw(out + row_bounds[0] * row_bytes,
                            in + row_bounds[0] * src_stride,
                            row_bounds[1] - row_bounds[0], row_bytes, src_stride,
                            stream_copy);
        for (size_t i = 0u; i < workers; ++i) {
            Worker& w = *workers_[i];
            while (w.completed.load(std::memory_order_acquire) != targets[i]) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void shutdown() noexcept {
        for (auto& w : workers_) {
            {
                std::lock_guard<std::mutex> lk(w->mu);
                w->stop = true;
            }
            w->cv.notify_one();
        }
        for (auto& w : workers_) {
            if (w->thread.joinable()) w->thread.join();
        }
        workers_.clear();
    }

private:
    enum class CopyKind : uint8_t { Bytes = 0, Rows = 1 };

    struct Worker {
        std::mutex mu;
        std::condition_variable cv;
        std::thread thread;
        CopyKind kind{CopyKind::Bytes};
        uint8_t* dst{nullptr};
        const uint8_t* src{nullptr};
        size_t bytes{0};
        size_t rows{0};
        size_t row_bytes{0};
        size_t src_stride{0};
        bool stream{false};
        bool stop{false};
        uint64_t seq{0};
        std::atomic<uint64_t> completed{0};
    };

    static void worker_loop(Worker& w) noexcept {
        uint64_t seen = 0u;
        while (true) {
            uint8_t* dst = nullptr;
            const uint8_t* src = nullptr;
            size_t bytes = 0u;
            size_t rows = 0u;
            size_t row_bytes = 0u;
            size_t src_stride = 0u;
            CopyKind kind = CopyKind::Bytes;
            bool stream = false;
            {
                std::unique_lock<std::mutex> lk(w.mu);
                w.cv.wait(lk, [&] { return w.stop || w.seq != seen; });
                if (w.seq == seen) break;
                seen = w.seq;
                kind = w.kind;
                dst = w.dst;
                src = w.src;
                bytes = w.bytes;
                rows = w.rows;
                row_bytes = w.row_bytes;
                src_stride = w.src_stride;
                stream = w.stream;
            }
            if (kind == CopyKind::Rows) {
                stage_copy_rows_raw(dst, src, rows, row_bytes, src_stride, stream);
            } else {
                stage_copy_bytes_single(dst, src, bytes, stream);
            }
            w.completed.store(seen, std::memory_order_release);
        }
    }

    std::vector<std::unique_ptr<Worker>> workers_;
};

inline StageCopyPool& stage_copy_pool_for_thread() {
    thread_local StageCopyPool pool;
    return pool;
}

inline void stage_copy_bytes(void* dst, const void* src, size_t bytes,
                             bool stream_copy, uint32_t threads = 1u) noexcept {
    if (!bytes || dst == nullptr || src == nullptr) return;
    if (threads <= 1u || bytes < kMinThreadedStageCopyBytes ||
        (reinterpret_cast<uintptr_t>(dst) & 63u) != 0u) {
        stage_copy_bytes_single(dst, src, bytes, stream_copy);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    const size_t wanted_parts = std::min<size_t>(
        static_cast<size_t>(std::min<uint32_t>(threads, kMaxStagingCopyThreads)),
        bytes / 256u);
    if (wanted_parts <= 1u) {
        stage_copy_bytes_single(dst, src, bytes, stream_copy);
        return;
    }
    StageCopyPool& pool = stage_copy_pool_for_thread();
    const size_t workers = pool.ensure_workers(wanted_parts - 1u);
    const size_t parts = std::min(wanted_parts, workers + 1u);
    if (parts <= 1u) {
        stage_copy_bytes_single(dst, src, bytes, stream_copy);
        return;
    }
    std::array<size_t, kMaxStagingCopyThreads + 1u> bounds{};
    for (size_t i = 0u; i <= parts; ++i) {
        bounds[i] = (i == parts) ? bytes : (((bytes/parts)*i+(bytes%parts)*i/parts) & ~size_t{63u});
    }
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
    pool.dispatch(out, in, bounds, parts, stream_copy);
#else
    (void)stream_copy;
    (void)threads;
    stage_copy_bytes_single(dst, src, bytes, stream_copy);
#endif
}

inline void stage_copy_rows(void* dst, const void* src, size_t rows, size_t row_bytes,
                            size_t src_stride, bool stream_copy,
                            uint32_t threads = 1u) noexcept {
    if (dst==nullptr||src==nullptr||!valid_strided_host_span(rows,row_bytes,src_stride))return;
    auto* out = static_cast<uint8_t*>(dst);
    const auto* in = static_cast<const uint8_t*>(src);
    if (src_stride == row_bytes && rows <= (std::numeric_limits<size_t>::max() / row_bytes)) {
        stage_copy_bytes(out, in, rows * row_bytes, stream_copy, threads);
        return;
    }
    if (rows > (std::numeric_limits<size_t>::max() / row_bytes) ||
        rows > (std::numeric_limits<size_t>::max() / src_stride)) {
        return;
    }
    const size_t total_bytes = rows * row_bytes;
    if (threads <= 1u || total_bytes < kMinThreadedStageCopyBytes ||
        rows < 2u) {
        stage_copy_rows_raw(out, in, rows, row_bytes, src_stride, stream_copy);
        return;
    }
#if defined(__x86_64__) || defined(_M_X64)
    const size_t wanted_parts = std::min<size_t>(
        static_cast<size_t>(std::min<uint32_t>(threads, kMaxStagingCopyThreads)), rows);
    if (wanted_parts <= 1u) {
        stage_copy_rows_raw(out, in, rows, row_bytes, src_stride, stream_copy);
        return;
    }
    StageCopyPool& pool = stage_copy_pool_for_thread();
    const size_t workers = pool.ensure_workers(wanted_parts - 1u);
    const size_t parts = std::min(wanted_parts, workers + 1u);
    if (parts <= 1u) {
        stage_copy_rows_raw(out, in, rows, row_bytes, src_stride, stream_copy);
        return;
    }
    std::array<size_t, kMaxStagingCopyThreads + 1u> row_bounds{};
    for (size_t i = 0u; i <= parts; ++i) {
        row_bounds[i] = (i == parts) ? rows : ((rows/parts)*i+(rows%parts)*i/parts);
    }
    pool.dispatch_rows(out, in, row_bounds, parts, row_bytes, src_stride, stream_copy);
#else
    (void)threads;
    stage_copy_rows_raw(out, in, rows, row_bytes, src_stride, stream_copy);
#endif
}

// Copy a contiguous range into CPU-mapped VRAM and publish it before the GPU
// queue consumes the destination. Returns false for invalid arguments.
[[nodiscard]] inline bool direct_copy_bytes_to_vram(
    void* dst, const void* src, uint64_t bytes, bool stream_copy,
    uint32_t threads, bool publish = true) noexcept {
    if (bytes && (dst == nullptr || src == nullptr)) return false;
    if (bytes > uint64_t(PTRDIFF_MAX)) return false;
    if (!bytes) return true;
    stage_copy_bytes(dst, src, static_cast<size_t>(bytes), stream_copy, threads);
    if (publish) flush_cpu_vram_writes(dst);
    return true;
}

// Row-strided variant for packed hetero slices written through their CPU
// mapping. The destination rows are contiguous, matching SDMA upload_rows.
[[nodiscard]] inline bool direct_copy_rows_to_vram(
    void* dst, const void* src, uint64_t rows, uint64_t row_bytes,
    uint64_t src_stride, bool stream_copy, uint32_t threads,
    bool publish = true) noexcept {
    if (!rows || !row_bytes) return true;
    if (dst == nullptr || src == nullptr || !valid_strided_host_span(rows,row_bytes,src_stride)) {
        return false;
    }
    stage_copy_rows(dst, src, static_cast<size_t>(rows),
                    static_cast<size_t>(row_bytes),
                    static_cast<size_t>(src_stride), stream_copy, threads);
    if (publish) flush_cpu_vram_writes(dst);
    return true;
}

// Copy a byte range out of a row-strided source into a contiguous
// destination. Full rows inside the range use the row copy helper (and the
// persistent worker pool when enabled); only a leading/trailing partial row
// uses the single-byte-range path. One fence is emitted per range, not per
// row, for the non-temporal streaming mode.
inline void stage_copy_strided_bytes(void* dst, const uint8_t* src_base,
                                     size_t byte_offset, size_t row_bytes,
                                     size_t src_stride, size_t bytes,
                                     bool stream_copy, uint32_t threads) noexcept {
    if (!bytes || dst == nullptr || src_base == nullptr || row_bytes == 0u ||
        src_stride < row_bytes) return;
    auto* out = static_cast<uint8_t*>(dst);
    size_t row = byte_offset / row_bytes;
    const size_t in_row = byte_offset % row_bytes;
    if (in_row) {
        const size_t first = std::min(bytes, row_bytes - in_row);
        stage_copy_bytes_single(out, src_base + row * src_stride + in_row, first,
                                stream_copy);
        out += first;
        bytes -= first;
        if (!bytes) return;
        ++row;
    }
    const size_t full_rows = bytes / row_bytes;
    if (full_rows == 1u) {
        stage_copy_bytes_single(out, src_base + row * src_stride, row_bytes,
                                stream_copy);
    } else if (full_rows > 1u) {
        stage_copy_rows(out, src_base + row * src_stride, full_rows, row_bytes,
                        src_stride, stream_copy, threads);
    }
    out += full_rows * row_bytes;
    row += full_rows;
    const size_t tail = bytes % row_bytes;
    if (tail) {
        stage_copy_bytes_single(out, src_base + row * src_stride, tail,
                                stream_copy);
    }
}

constexpr uint32_t repack_batch_rows_cap(uint64_t bytes, uint32_t rows,
                                         uint64_t limit) noexcept {
    if (!bytes || !rows || rows % 16 || bytes % rows || !limit) return 0;
    const uint64_t row_bytes = bytes / rows;
    if (!row_bytes) return 0;
    const uint64_t fit = limit / row_bytes;
    return static_cast<uint32_t>(std::min<uint64_t>(fit, rows)) & ~15u;
}

constexpr uint32_t repack_batch_rows(uint64_t bytes, uint32_t rows) noexcept {
    return repack_batch_rows_cap(bytes, rows, kRepackBytes);
}

// Number of repack calls for one tensor under the chosen chunk limit.
constexpr uint32_t repack_chunk_count(uint64_t bytes, uint32_t rows,
                                      uint64_t limit) noexcept {
    const uint32_t batch = repack_batch_rows_cap(bytes, rows, limit);
    if (!batch) return 0;
    return rows / batch + (rows % batch != 0u);
}

struct SdmaTelemetrySnapshot {
    uint64_t bytes_copied{0};
    uint64_t copy_packets{0};
    uint64_t chunks_submitted{0};
    uint64_t ring_stalls{0};
    uint64_t peak_staging_bytes{0};
    uint64_t copyback_bytes_completed{0},copyback_packets_completed{0};
};

// Zero-copy atomic counters safe for concurrent reader/telemetry polling.
struct SdmaTelemetryCounters {
    std::atomic<uint64_t> bytes_copied{0};
    std::atomic<uint64_t> copy_packets{0};
    std::atomic<uint64_t> ring_stalls{0};
    std::atomic<uint64_t> peak_staging_bytes{0};
    std::atomic<uint64_t> copyback_bytes_completed{0},copyback_packets_completed{0};

    void record_copy(uint64_t bytes, uint64_t staging_in_flight_bytes) noexcept {
        bytes_copied.fetch_add(bytes, std::memory_order_relaxed);
        copy_packets.fetch_add(1ull, std::memory_order_relaxed);

        uint64_t prev = peak_staging_bytes.load(std::memory_order_relaxed);
        while (staging_in_flight_bytes > prev &&
               !peak_staging_bytes.compare_exchange_weak(
                   prev, staging_in_flight_bytes, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
    }

    void record_copyback(uint64_t bytes) noexcept {
        copyback_bytes_completed.fetch_add(bytes,std::memory_order_relaxed);
        copyback_packets_completed.fetch_add(1u,std::memory_order_relaxed);
    }
    void record_stall() noexcept {
        ring_stalls.fetch_add(1ull, std::memory_order_relaxed);
    }

    void reset() noexcept {
        bytes_copied.store(0ull, std::memory_order_relaxed);
        copy_packets.store(0ull, std::memory_order_relaxed);
        ring_stalls.store(0ull, std::memory_order_relaxed);
        peak_staging_bytes.store(0ull,std::memory_order_relaxed);
        copyback_bytes_completed.store(0u,std::memory_order_relaxed);
        copyback_packets_completed.store(0u,std::memory_order_relaxed);
    }

    [[nodiscard]] SdmaTelemetrySnapshot snapshot() const noexcept {
        const auto packets=copy_packets.load(std::memory_order_relaxed);
        return SdmaTelemetrySnapshot{
            .bytes_copied       = bytes_copied.load(std::memory_order_relaxed),
            .copy_packets       = packets,
            .chunks_submitted   = packets,
            .ring_stalls        = ring_stalls.load(std::memory_order_relaxed),
            .peak_staging_bytes = peak_staging_bytes.load(std::memory_order_relaxed),
            .copyback_bytes_completed=copyback_bytes_completed.load(std::memory_order_relaxed),
            .copyback_packets_completed=copyback_packets_completed.load(std::memory_order_relaxed),
        };
    }
};

struct SdmaChunkDescriptor {
    uint32_t slot{0};
    uint64_t src_host_offset{0};
    uint64_t dst_va{0};
    uint32_t bytes{0};
    uint32_t fence_seq{0};
    bool     wraps_slot{false};
};

// Pure constexpr/ioctl-free double-buffered GTT staging planner.
// Default: 2 x 16 MiB = 32 MiB cap, bounded by SDMA v6 COPY_LINEAR 1 GiB HW max.
struct SdmaDoubleBufferPlan {
    static constexpr uint32_t kSlotCount     = 2u;
    static constexpr uint64_t kSlotBytes     = 16ull << 20; // 16 MiB
    static constexpr uint64_t kTotalCapBytes = kSlotBytes * kSlotCount; // 32 MiB
    static constexpr uint64_t kSdmaMaxCopy   = 1ull << 30;  // sdma6::CommandWriter limit

    uint64_t slot_bytes{kSlotBytes};
    uint32_t current_slot{0};
    uint32_t next_seq{0};
    std::array<uint32_t, kSlotCount> slot_fence{};
    std::array<uint64_t, kSlotCount> slot_live_bytes{};

    constexpr explicit SdmaDoubleBufferPlan(uint64_t per_slot_bytes = kSlotBytes) noexcept
        : slot_bytes(per_slot_bytes < kSdmaMaxCopy ? per_slot_bytes : kSdmaMaxCopy) {
        assert(slot_bytes > 0ull);
    }

    [[nodiscard]] constexpr uint64_t max_chunk_bytes() const noexcept {
        return slot_bytes < kSdmaMaxCopy ? slot_bytes : kSdmaMaxCopy;
    }

    [[nodiscard]] constexpr uint64_t in_flight_bytes(uint32_t completed_seq) const noexcept {
        uint64_t live = 0ull;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (slot_fence[s] != 0u && !seq_reached(completed_seq, slot_fence[s])) {
                live += slot_live_bytes[s];
            }
        }
        return live;
    }

    // Wrap-safe unsigned 32-bit sequence comparison.
    [[nodiscard]] static constexpr bool seq_reached(uint32_t observed, uint32_t target) noexcept {
        return static_cast<int32_t>(observed - target) >= 0;
    }

    [[nodiscard]] constexpr bool slot_needs_wait(uint32_t slot, uint32_t observed_seq) const noexcept {
        const uint32_t f = slot_fence[slot];
        return f != 0u && !seq_reached(observed_seq, f);
    }

    [[nodiscard]] constexpr uint32_t issue_fence() noexcept {
        if (++next_seq == 0) ++next_seq; // Zero denotes an idle slot.
        return next_seq;
    }

    [[nodiscard]] constexpr SdmaChunkDescriptor next_chunk(
        uint64_t src_host_offset, uint64_t dst_va, uint64_t remaining_bytes) noexcept {
        assert(remaining_bytes > 0ull);
        const uint64_t cap   = max_chunk_bytes();
        const uint32_t chunk = static_cast<uint32_t>(remaining_bytes < cap ? remaining_bytes : cap);
        const uint32_t slot  = current_slot;
        const uint32_t actual_seq = issue_fence();
        const bool wraps = (slot == kSlotCount - 1u);

        slot_fence[slot]      = actual_seq;
        slot_live_bytes[slot] = chunk;
        current_slot          = (slot + 1u) % kSlotCount;

        return SdmaChunkDescriptor{
            .slot            = slot,
            .src_host_offset = src_host_offset,
            .dst_va          = dst_va,
            .bytes           = chunk,
            .fence_seq       = actual_seq,
            .wraps_slot      = wraps,
        };
    }

    constexpr void mark_completed(uint32_t observed_seq) noexcept {
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (slot_fence[s] != 0u && seq_reached(observed_seq, slot_fence[s])) {
                slot_fence[s]      = 0u;
                slot_live_bytes[s] = 0ull;
            }
        }
    }
};

// Default-OFF load-time experiment: enlarge the two GTT staging slots so
// fewer SDMA packets/fences are needed and adjacent weight uploads coalesce
// across more tensors. Unset or empty keeps the original 2 x 16 MiB layout.
inline constexpr uint64_t kMinStagingSlotBytes = 4ull << 20;
inline constexpr uint64_t kMaxStagingSlotBytes = 128ull << 20;

[[nodiscard]] inline std::optional<uint64_t> sdma_staging_slot_bytes_from_env(
    const char* setting) noexcept {
    if (setting == nullptr || setting[0] == '\0') return SdmaDoubleBufferPlan::kSlotBytes;
    const std::string_view text(setting);
    uint64_t mib = 0ull;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), mib);
    if (ec != std::errc{} || end != text.data() + text.size() || mib == 0ull ||
        (mib & (mib - 1ull)) != 0ull) {
        return std::nullopt;
    }
    const uint64_t bytes = mib << 20;
    if (bytes < kMinStagingSlotBytes || bytes > kMaxStagingSlotBytes) return std::nullopt;
    return bytes;
}

struct SdmaStagingSlot {
    void*    host_ptr{nullptr};
    uint64_t gpu_va{0};
    uint64_t size_bytes{0};
};

// Ioctl-free double-buffered GTT -> VRAM staging executor.
template <typename SubmitFn, typename WaitFn>
class SdmaStagingRing {
public:
    static constexpr uint32_t kMaxPacketDwords = 16u; // 7 (COPY_LINEAR) + 4 (FENCE32) = 11 DW

    SdmaStagingRing(std::array<SdmaStagingSlot, SdmaDoubleBufferPlan::kSlotCount> slots,
                    volatile uint32_t* fence_ptr,
                    uint64_t fence_gpu_va,
                    SubmitFn submit_fn,
                    WaitFn wait_fn,
                    SdmaTelemetryCounters* telemetry = nullptr,
                    bool stream_copy = false,
                    uint32_t copy_threads = 1u) noexcept
        : slots_(slots),
          fence_ptr_(fence_ptr),
          fence_gpu_va_(fence_gpu_va),
          submit_fn_(std::move(submit_fn)),
          wait_fn_(std::move(wait_fn)),
          telemetry_(telemetry),
          stream_copy_(stream_copy),
          copy_threads_(std::min<uint32_t>(copy_threads, kMaxStagingCopyThreads)),
          plan_(std::max<uint64_t>(1,std::min(slots[0].size_bytes,slots[1].size_bytes))) {
        const auto a=uint64_t(reinterpret_cast<uintptr_t>(slots_[0].host_ptr));
        const auto b=uint64_t(reinterpret_cast<uintptr_t>(slots_[1].host_ptr));
        const auto f=uint64_t(reinterpret_cast<uintptr_t>(const_cast<uint32_t*>(fence_ptr_)));
        const uint64_t na=slots_[0].size_bytes,nb=slots_[1].size_bytes;
        valid_=valid_span(a,na)&&valid_span(b,nb)&&
            valid_span(slots_[0].gpu_va,na)&&valid_span(slots_[1].gpu_va,nb)&&
            valid_span(f,4)&&!(f&3u)&&valid_span(fence_gpu_va_,4)&&!(fence_gpu_va_&3u)&&
            !overlap(a,na,b,nb)&&!overlap(slots_[0].gpu_va,na,slots_[1].gpu_va,nb)&&
            !overlap(a,na,f,4)&&!overlap(b,nb,f,4)&&
            !overlap(slots_[0].gpu_va,na,fence_gpu_va_,4)&&
            !overlap(slots_[1].gpu_va,nb,fence_gpu_va_,4);
        if(valid_)plan_.next_seq=*fence_ptr_;
    }

    // Copy the source immediately. Adjacent layer weights can share the last
    // partial slot until a gap, repack or explicit flush ends the run.
    [[nodiscard]] bool upload_tensor(const void* src, uint64_t dst_vram_va, uint64_t bytes,
                                     uint64_t max_gap = 0) {
        if (!bytes) return true;
        const auto cap = plan_.max_chunk_bytes();
        if(!valid_||!cap||bytes>uint64_t(PTRDIFF_MAX)||!source_safe(reinterpret_cast<uintptr_t>(src),bytes)||
           !destination_safe(dst_vram_va,bytes)||!drain_copyback())return false;
        if (pending_bytes_ && dst_vram_va != pending_dst_ + pending_bytes_) {
            const uint64_t pending_end = pending_dst_ + pending_bytes_;
            if (max_gap && dst_vram_va > pending_end &&
                dst_vram_va-pending_end<=max_gap&&destination_safe(pending_end,dst_vram_va-pending_end)) {
                if (!stage_span(pending_end, nullptr, dst_vram_va - pending_end,
                                /*zero=*/true)) return false;
            } else {
                if(!submit_pending())return false;
            }
        }
        return stage_span(dst_vram_va, static_cast<const uint8_t*>(src), bytes, /*zero=*/false);
    }

    // Row-strided source -> contiguous VRAM destination. The staged byte
    // stream and slot boundaries match repeated upload_tensor() calls for
    // each destination row, while the host copy uses the threaded/strided
    // helpers (and one fence per staged chunk instead of one per row).
    [[nodiscard]] bool upload_rows(const void* src, uint64_t dst_vram_va, uint64_t rows,
                                   uint64_t row_bytes, uint64_t src_stride) {
        if (!rows || !row_bytes) return true;
        if (!valid_ || !src || !valid_strided_host_span(rows,row_bytes,src_stride)) return false;
        const uint64_t total=rows*row_bytes;
        if(src_stride==row_bytes)return upload_tensor(src,dst_vram_va,total);
        if(!source_safe(reinterpret_cast<uintptr_t>(src),(rows-1)*src_stride+row_bytes)||
           !destination_safe(dst_vram_va,total)||!drain_copyback())return false;
        const auto cap = plan_.max_chunk_bytes();
        if (!cap) return false;
        const auto* base = static_cast<const uint8_t*>(src);
        uint64_t copied = 0;
        while (copied < total) {
            if (pending_bytes_ && dst_vram_va + copied != pending_dst_ + pending_bytes_) {
                if(!submit_pending())return false;
            }
            const auto target = plan_.current_slot;
            if (!pending_bytes_) {
                if(!begin_slot(dst_vram_va+copied))return false;
            }
            const uint64_t chunk = std::min(total - copied, cap - pending_bytes_);
            auto* host = static_cast<uint8_t*>(slots_[target].host_ptr);
            stage_copy_strided_bytes(host + pending_bytes_, base,
                                     static_cast<size_t>(copied),
                                     static_cast<size_t>(row_bytes),
                                     static_cast<size_t>(src_stride),
                                     static_cast<size_t>(chunk),
                                     stream_copy_, copy_threads_);
            pending_bytes_ += chunk;
            if(pending_bytes_==cap&&!submit_pending())return false;
            copied += chunk;
        }
        return true;
    }

    // Generate complete wire units into the currently owned GTT slot.
    // The producer may write only its supplied span and cannot retain it.
    // Flushing a partial slot when needed preserves unit alignment and
    // avoids a host intermediate + second copy before the SDMA transfer.
    template<class Produce>
    [[nodiscard]] bool upload_generated(uint64_t dst_va,uint64_t units,uint64_t unit_bytes,
                                         uint32_t alignment,Produce&& produce) {
        if(!units)return true;
        if(!valid_||!unit_bytes||!alignment||(alignment&(alignment-1u))||
           unit_bytes%alignment||dst_va%alignment||units>UINT64_MAX/unit_bytes||
           unit_bytes>plan_.max_chunk_bytes()||
           !destination_safe(dst_va,units*unit_bytes)||!drain_copyback())return false;
        const auto cap=plan_.max_chunk_bytes();
        uint64_t offset=0;
        while(offset<units){
            auto* host=static_cast<uint8_t*>(slots_[plan_.current_slot].host_ptr);
            if(pending_bytes_&&(dst_va+offset*unit_bytes!=pending_dst_+pending_bytes_||
               (reinterpret_cast<uintptr_t>(host+pending_bytes_)&(alignment-1u))||
               cap-pending_bytes_<unit_bytes)){
                if(!submit_pending())return false;
                host=static_cast<uint8_t*>(slots_[plan_.current_slot].host_ptr);
            }
            if(!pending_bytes_){
                if(reinterpret_cast<uintptr_t>(host)&(alignment-1u))return false;
                if(!begin_slot(dst_va+offset*unit_bytes))return false;
            }
            const uint64_t n=std::min(units-offset,(cap-pending_bytes_)/unit_bytes);
            if(!n||!produce(host+pending_bytes_,offset,n))return false;
            pending_bytes_+=n*unit_bytes;
            offset+=n;
            if(pending_bytes_==cap&&!submit_pending())return false;
        }
        return true;
    }

    // Repack copies run on the upload queue between target and draft uploads.
    // They consume sequence numbers but neither a staging slot nor host traffic.
    [[nodiscard]] bool copy_back(uint64_t src, uint64_t dst, uint64_t bytes) {
        if(!valid_||bytes>SdmaDoubleBufferPlan::kSdmaMaxCopy||
           !valid_span(src,bytes)||!valid_span(dst,bytes)||overlap(src,bytes,dst,bytes)||
           overlap(src,bytes,fence_gpu_va_,4)||overlap(dst,bytes,fence_gpu_va_,4)||
           !drain_copyback())return false;
        if(!submit_pending())return false;
        auto next=plan_;
        const auto seq=next.issue_fence();
        if(!submit_copy(src,dst,static_cast<uint32_t>(bytes),seq))return false;
        plan_=next;
        copyback_pending_=seq;
        copyback_pending_bytes_=bytes;
        return drain_copyback();
    }

    [[nodiscard]] bool flush_all() {
        if(!valid_||!drain_copyback())return false;
        if(!submit_pending())return false;
        const uint32_t observed=*fence_ptr_;
        std::atomic_thread_fence(std::memory_order_acquire);
        plan_.mark_completed(observed);
        uint32_t max_pending = 0u;
        bool has_pending = false;
        for (uint32_t s = 0; s < SdmaDoubleBufferPlan::kSlotCount; ++s) {
            const uint32_t f = plan_.slot_fence[s];
            if (f != 0u && !SdmaDoubleBufferPlan::seq_reached(observed, f)) {
                if (!has_pending || !SdmaDoubleBufferPlan::seq_reached(max_pending, f)) {
                    max_pending = f;
                    has_pending = true;
                }
            }
        }
        if (!has_pending) return true;
        return wait_confirm(max_pending);
    }

    [[nodiscard]] const SdmaDoubleBufferPlan& plan() const noexcept { return plan_; }
    [[nodiscard]] uint32_t last_submitted_seq() const noexcept { return plan_.next_seq; }

private:
    [[nodiscard]] static constexpr bool valid_span(uint64_t base,uint64_t bytes) noexcept {
        return base&&bytes&&bytes<=UINT64_MAX-base;
    }
    [[nodiscard]] static constexpr bool overlap(uint64_t a,uint64_t na,uint64_t b,uint64_t nb) noexcept {
        return a<=b?b-a<na:a-b<nb;
    }
    [[nodiscard]] bool source_safe(uint64_t base,uint64_t bytes) const noexcept {
        if(!valid_span(base,bytes)||overlap(base,bytes,
            reinterpret_cast<uintptr_t>(const_cast<uint32_t*>(fence_ptr_)),4))return false;
        for(const auto& slot:slots_)
            if(overlap(base,bytes,reinterpret_cast<uintptr_t>(slot.host_ptr),slot.size_bytes))return false;
        return true;
    }
    [[nodiscard]] bool destination_safe(uint64_t base,uint64_t bytes) const noexcept {
        if(!valid_span(base,bytes)||overlap(base,bytes,fence_gpu_va_,4))return false;
        for(const auto& slot:slots_)
            if(overlap(base,bytes,slot.gpu_va,slot.size_bytes))return false;
        return true;
    }
    // The wait callback may time out or erroneously report success before a
    // DMA fence is visible. Only the observed fence retires staging storage.
    [[nodiscard]] bool wait_confirm(uint32_t target) {
        // A completed command need not enter a wait callback. Conversely
        // a timeout racing a real observed completion may retire safely.
        if(!SdmaDoubleBufferPlan::seq_reached(*fence_ptr_,target))(void)wait_fn_(target);
        const uint32_t observed=*fence_ptr_;
        std::atomic_thread_fence(std::memory_order_acquire);
        if(!SdmaDoubleBufferPlan::seq_reached(observed,target))return false;
        plan_.mark_completed(observed);
        return true;
    }
    [[nodiscard]] bool drain_copyback() {
        if(!copyback_pending_)return true;
        const uint32_t observed=*fence_ptr_;
        std::atomic_thread_fence(std::memory_order_acquire);
        if(SdmaDoubleBufferPlan::seq_reached(observed,copyback_pending_))
            plan_.mark_completed(observed);
        else if(!wait_confirm(copyback_pending_))return false;
        if(telemetry_)telemetry_->record_copyback(copyback_pending_bytes_);
        copyback_pending_=0;
        copyback_pending_bytes_=0;
        return true;
    }

    [[nodiscard]] bool begin_slot(uint64_t destination) {
        const uint32_t observed=*fence_ptr_;
        std::atomic_thread_fence(std::memory_order_acquire);
        plan_.mark_completed(observed);
        const auto slot=plan_.current_slot;
        if(plan_.slot_needs_wait(slot,observed)){
            if(telemetry_)telemetry_->record_stall();
            if(!wait_confirm(plan_.slot_fence[slot]))return false;
        }
        pending_dst_=destination;
        return true;
    }
    // Stage a contiguous destination span into the double-buffered slots.
    // `zero` fills the span with zeroes (slab alignment padding) without
    // touching the source.
    [[nodiscard]] bool stage_span(uint64_t dst_vram_va, const uint8_t* data,
                                  uint64_t bytes, bool zero) {
        const auto cap = plan_.max_chunk_bytes();
        while (bytes) {
            if (pending_bytes_ && dst_vram_va != pending_dst_ + pending_bytes_) {
                if(!submit_pending())return false;
            }
            const auto target = plan_.current_slot;
            if (!pending_bytes_) {
                if(!begin_slot(dst_vram_va))return false;
            }
            const uint64_t chunk = std::min(bytes, cap - pending_bytes_);
            auto* host = static_cast<uint8_t*>(slots_[target].host_ptr);
            if (zero) {
                std::memset(host + pending_bytes_, 0, static_cast<size_t>(chunk));
            } else {
                stage_copy_bytes(host + pending_bytes_, data, static_cast<size_t>(chunk),
                                 stream_copy_, copy_threads_);
                data += chunk;
            }
            pending_bytes_ += chunk;
            if(pending_bytes_==cap&&!submit_pending())return false;
            dst_vram_va += chunk;
            bytes -= chunk;
        }
        return true;
    }

    [[nodiscard]] bool submit_pending() {
        if(!pending_bytes_)return true;
        // Build the prospective ownership state, but publish it only after
        // the physical queue accepted the complete COPY/FENCE packet.
        auto next=plan_;
        const auto desc=next.next_chunk(0,pending_dst_,pending_bytes_);
        const auto inflight=next.in_flight_bytes(*fence_ptr_);
        if(!submit_copy(slots_[desc.slot].gpu_va,desc.dst_va,desc.bytes,desc.fence_seq))return false;
        if(telemetry_)telemetry_->record_copy(desc.bytes,inflight);
        plan_=next;
        pending_bytes_=0;
        return true;
    }

    [[nodiscard]] bool submit_copy(uint64_t src,uint64_t dst,uint32_t bytes,uint32_t seq) {
        uint32_t pkt[kMaxPacketDwords]{};
        sdma6::CommandWriter w{pkt,kMaxPacketDwords,0u};
        w.copy_linear(src,dst,bytes);
        w.fence32(fence_gpu_va_,seq,sdma6::MTYPE_UC,/*sys=*/true,/*snp=*/true);
        if(!w.valid())return false;
        if constexpr(std::is_void_v<std::invoke_result_t<SubmitFn&,const uint32_t*,uint32_t>>) {
            submit_fn_(pkt,w.count_dw);
            return true; // legacy host fixtures with synchronous void submit
        }else return static_cast<bool>(submit_fn_(pkt,w.count_dw));
    }

    std::array<SdmaStagingSlot, SdmaDoubleBufferPlan::kSlotCount> slots_{};
    volatile uint32_t*     fence_ptr_{nullptr};
    uint64_t               fence_gpu_va_{0};
    SubmitFn               submit_fn_;
    WaitFn                 wait_fn_;
    SdmaTelemetryCounters* telemetry_{nullptr};
    bool                   stream_copy_{false};
    uint32_t               copy_threads_{1u};
    SdmaDoubleBufferPlan   plan_;
    uint64_t               pending_dst_{0};
    uint64_t               pending_bytes_{0};
    uint32_t               copyback_pending_{0};
    uint64_t               copyback_pending_bytes_{0};
    bool                   valid_{false};
};

// Citri 314a07eb port: single-staging-slot ownership state machine for async
// background host snapshots with foreground fallback when a drafter shares
// prefill staging. Failed is terminal so a timed-out DMA can never recycle staging.
enum class StagingOwner : uint8_t {
    Idle = 0,
    GpuWriting = 1,
    HostCopying = 2,
    Failed = 3,
};

[[nodiscard]] constexpr bool can_transition_staging(StagingOwner from, StagingOwner to) noexcept {
    if (from == StagingOwner::Failed) return to == StagingOwner::Failed;
    switch (from) {
    case StagingOwner::Idle:        return to == StagingOwner::GpuWriting || to == StagingOwner::Failed;
    case StagingOwner::GpuWriting:  return to == StagingOwner::HostCopying || to == StagingOwner::Idle || to == StagingOwner::Failed;
    case StagingOwner::HostCopying: return to == StagingOwner::Idle || to == StagingOwner::Failed;
    case StagingOwner::Failed:      return to == StagingOwner::Failed;
    }
    return false;
}

class BackgroundSnapshotWorker {
public:
    BackgroundSnapshotWorker() = default;
    ~BackgroundSnapshotWorker() { (void)wait_idle(); }

    BackgroundSnapshotWorker(const BackgroundSnapshotWorker&) = delete;
    BackgroundSnapshotWorker& operator=(const BackgroundSnapshotWorker&) = delete;

    [[nodiscard]] StagingOwner state() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return state_;
    }

    [[nodiscard]] uint64_t async_snapshots() const noexcept {
        return async_snapshots_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t foreground_fallbacks() const noexcept {
        return foreground_fallbacks_.load(std::memory_order_relaxed);
    }

    // Waits until any in-flight worker fully exits and is joined.
    // Returns false iff terminal state is Failed.
    [[nodiscard]] bool wait_idle() noexcept {
        std::lock_guard<std::mutex> op_lk(op_mu_);
        return wait_idle_locked();
    }

    // Terminal failure transition (e.g. SDMA fence timeout).
    // Does not wake wait_idle() until the active worker finishes touching shared state.
    void mark_failed() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = StagingOwner::Failed;
        cv_.notify_all();
    }

    // Begins a host copy from the GTT staging slot after the GPU SDMA D2H transfer
    // has landed. If foreground_fallback is true (e.g. shared drafter staging),
    // executes inline before returning.
    [[nodiscard]] bool begin_snapshot_copy(
            std::function<void()> copy_fn,
            bool foreground_fallback = false) {
        if (!copy_fn) return false;
        std::lock_guard<std::mutex> op_lk(op_mu_);
        if (!wait_idle_locked()) return false;

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_ != StagingOwner::Idle) return false;
            state_ = StagingOwner::GpuWriting;
            running_ = true;
        }

        if (foreground_fallback) {
            foreground_fallbacks_.fetch_add(1ull, std::memory_order_relaxed);
            bool ok = true;
            try {
                copy_fn();
            } catch (...) {
                ok = false;
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                running_ = false;
                if (!ok || state_ == StagingOwner::Failed) {
                    state_ = StagingOwner::Failed;
                    ok = false;
                } else {
                    state_ = StagingOwner::Idle;
                }
                cv_.notify_all();
            }
            return ok;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            if (state_ != StagingOwner::GpuWriting) {
                running_ = false;
                cv_.notify_all();
                return false;
            }
            state_ = StagingOwner::HostCopying;
        }

        try {
            std::jthread t([this, fn = std::move(copy_fn)]() mutable {
                bool ok = true;
                struct FinishGuard {
                    BackgroundSnapshotWorker* self;
                    bool* ok_ptr;
                    ~FinishGuard() {
                        std::lock_guard<std::mutex> lk(self->mu_);
                        self->running_ = false;
                        self->state_ = (*ok_ptr && self->state_ != StagingOwner::Failed)
                                           ? StagingOwner::Idle
                                           : StagingOwner::Failed;
                        self->cv_.notify_all();
                    }
                } guard{this, &ok};
                try {
                    fn();
                } catch (...) {
                    ok = false;
                }
            });
            std::lock_guard<std::mutex> lk(mu_);
            worker_ = std::move(t);
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            running_ = false;
            state_ = StagingOwner::Failed;
            cv_.notify_all();
            return false;
        }
        async_snapshots_.fetch_add(1ull, std::memory_order_relaxed);
        return true;
    }

private:
    [[nodiscard]] bool wait_idle_locked() noexcept {
        std::jthread to_join;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return !running_; });
            if (worker_.joinable()) {
                to_join = std::move(worker_);
            }
        }
        if (to_join.joinable()) {
            to_join.join();
        }
        std::lock_guard<std::mutex> lk(mu_);
        return state_ != StagingOwner::Failed;
    }

    mutable std::mutex op_mu_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    StagingOwner state_{StagingOwner::Idle};
    bool running_{false};
    std::jthread worker_;
    std::atomic<uint64_t> async_snapshots_{0};
    std::atomic<uint64_t> foreground_fallbacks_{0};
};

} // namespace strata::kfd
