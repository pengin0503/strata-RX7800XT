#pragma once

#include "strata/core/conversation_cache.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/platform/home_cpus.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace strata::core {
void conversation_checkpoint_join(const void* only);
/// Tests only (#6075): `hook(point)` runs at fixed points of an asynchronous checkpoint save (STRATA_CKPT_ASYNC), so a
/// test can force two savers on two threads into one order: 1 = the save is about to take the staging buffer, 2 = a
/// background copy is about to read it, 3 = the save has filled it and is about to start that copy.  nullptr (the
/// default, and always outside tests): nothing runs.
void conversation_checkpoint_test_hook(void (*hook)(int point));
}
namespace strata::core::conversation_detail {

/// The private copy streams (below) belong to a thread, but a thread can be short-lived: the layer
/// split's later stages run each prompt chunk on a fresh std::async thread, and a checkpoint part is saved on it.  The
/// handles used to be created per thread and never destroyed, so every such thread left a stream per
/// device behind - a few MiB of VRAM per long cold prompt on the later cards, until a stream could not be created any
/// more and the copy failed with "out of memory" (#3350, #3470).  Now a thread hands its handles back to a process-wide
/// pool when it ends and the next thread takes them: the number of handles is the number of threads copying at once.
/// The pool is leaked on purpose (a thread may end after the statics are gone).
struct CopyHandlePool {
    std::mutex mu;
    std::vector<std::vector<cudaStream_t>> streams;   // free ones, by device
#if defined(STRATA_USE_HIP)
    std::vector<void*> hip_bounces;                   // pooled 2 MiB pinned bounce buffers for pageable host <-> GPU copies (v0.2.37 #10402)
#endif
    long streams_created = 0;
};
inline CopyHandlePool& copy_handle_pool() {
    static CopyHandlePool* p = new CopyHandlePool;
    return *p;
}
/// How many streams the process has created for these copies (tests: it stays at the peak number of threads
/// copying at once, not at the number of threads that ever copied).
inline long copy_streams_created() {
    CopyHandlePool& p = copy_handle_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return p.streams_created;
}
struct ThreadCopyHandles {
    std::vector<cudaStream_t> streams;   // by device, nullptr = none yet
#if defined(STRATA_USE_HIP)
    void* hip_bounce = nullptr;
#endif
    ThreadCopyHandles() = default;
    ThreadCopyHandles(const ThreadCopyHandles&) = delete;
    ThreadCopyHandles& operator=(const ThreadCopyHandles&) = delete;
    ~ThreadCopyHandles() {
        CopyHandlePool& p = copy_handle_pool();
        std::lock_guard<std::mutex> lk(p.mu);
        if (p.streams.size() < streams.size()) p.streams.resize(streams.size());
        for (size_t d = 0; d < streams.size(); ++d)
            if (streams[d]) p.streams[d].push_back(streams[d]);
#if defined(STRATA_USE_HIP)
        if (hip_bounce) p.hip_bounces.push_back(hip_bounce);
#endif
    }
};
inline ThreadCopyHandles& thread_copy_handles() {
    thread_local ThreadCopyHandles t;
    return t;
}

/// Conversation snapshot / checkpoint copies go through a private non-blocking stream of the current device
/// instead of the legacy (null) stream.  A plain cudaMemcpy is ordered against every blocking stream of the
/// device, and while another thread captures a graph on one (a drafter or a stage worker), HIP refuses it with
/// "operation would make the legacy stream depend on a capturing blocking stream".  The caller's contract is
/// unchanged: the device was synchronized before the copy (the copy itself is complete on return).
/// private_stream: this thread's stream on the current device: one a finished thread handed back, else a new one on
/// first use.
inline cudaError_t private_stream_for_dev(int dev, cudaStream_t& s) {
    std::vector<cudaStream_t>& streams = thread_copy_handles().streams;
    if (dev < 0) return cudaErrorInvalidDevice;
    if ((size_t) dev >= streams.size()) streams.resize((size_t) dev + 1, nullptr);
    if (!streams[(size_t) dev]) {
        CopyHandlePool& p = copy_handle_pool();
        std::unique_lock<std::mutex> lk(p.mu);
        if ((size_t) dev < p.streams.size() && !p.streams[(size_t) dev].empty()) {
            streams[(size_t) dev] = p.streams[(size_t) dev].back();
            p.streams[(size_t) dev].pop_back();
        } else {
            // #9114 / #11313: create the handle with the pool's lock released: on HIP under Windows a create can wait
            // for other threads' queued copies while those threads wait for this lock, deadlocking the pool.
            lk.unlock();
            cudaError_t e = cudaStreamCreateWithFlags(&streams[(size_t) dev], cudaStreamNonBlocking);
            if (e != cudaSuccess || !streams[(size_t)dev]) {
                streams[(size_t)dev]=nullptr;
                return e==cudaSuccess?cudaErrorInvalidValue:e;
            }
            lk.lock();
            ++p.streams_created;
        }
    }
    s = streams[(size_t) dev];
    return cudaSuccess;
}

inline cudaError_t private_stream(cudaStream_t& s) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) return e;
    return private_stream_for_dev(dev, s);
}

/// Error cleanup must never allocate a fresh stream as a substitute for
/// the receipt of a previously queued DMA. No handle means no work was
/// submitted by this thread/device in this private copy path.
inline cudaError_t existing_private_stream(cudaStream_t& out) {
    out=nullptr;
    int dev=-1;
    const auto e=cudaGetDevice(&dev);
    if(e!=cudaSuccess) return e;
    if(dev<0) return cudaErrorInvalidDevice;
    const auto& streams=thread_copy_handles().streams;
    if(size_t(dev)<streams.size()) out=streams[size_t(dev)];
    return cudaSuccess;
}

// Returning a recoverable copy error is safe only after DMA completion
// has been positively established. The caller may free its source/dst,
// or the next thread may reuse our pinned bounce from the pool.
inline void require_copy_stream_complete(cudaStream_t s,const char* where) {
    if(!s) return;
    const auto e=cudaStreamSynchronize(s);
    if(e!=cudaSuccess) core::exit_device_error(where,cudaGetErrorString(e));
}
inline void drain_existing_copy_stream(const char* where) {
    cudaStream_t s=nullptr;
    const auto e=existing_private_stream(s);
    if(e!=cudaSuccess) core::exit_device_error(where,cudaGetErrorString(e));
    require_copy_stream_complete(s,where);
}

/// #2409: true when a copy on `dev` from this thread needs no new stream: the thread has one, or a thread that ended left
/// one in the pool. false: the next copy creates one (a small device allocation, which can fail on a full card).
inline bool copy_stream_ready(int dev) {
    if (dev < 0) dev = 0;
    const std::vector<cudaStream_t>& streams = thread_copy_handles().streams;
    if ((size_t) dev < streams.size() && streams[(size_t) dev]) return true;
    CopyHandlePool& p = copy_handle_pool();
    std::lock_guard<std::mutex> lk(p.mu);
    return (size_t) dev < p.streams.size() && !p.streams[(size_t) dev].empty();
}

/// STRATA_TEST_COPY_FAIL_AT=N (tests only, #3350): the N-th snapshot / checkpoint copy of the process fails with
/// cudaErrorMemoryAllocation, as when a card has no memory left for the copy.  Unset: nothing.
inline long test_copy_fail_at() {
    const long cached = []() noexcept -> long {
        const char* e = std::getenv("STRATA_TEST_COPY_FAIL_AT");
        if (e == nullptr || e[0] == '\0') return 0L;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(e, &end, 10);
        return (errno != ERANGE && end != e && *end == '\0') ? v : 0L;
    }();
    return cached;
}

/// First thing a background copy thread does (STRATA_CKPT_ASYNC, STRATA_PARK_ASYNC): a thread the host creates
/// inherits the host's one CPU (strata/platform/aux_cpus.hpp), where its memcpys would take turns with the decode.
/// Wide first: the mask the aux placement keeps as this thread's own is the one restore() puts back (a request with
/// aux_cpus=0), and the host's one CPU must not be it.  Wide means the process's own CPU set from the start-up
/// (strata/platform/home_cpus.hpp: every CPU unless the engine placed itself on the card's NUMA node).  No output
/// depends on where a thread runs.
inline void background_thread_placement() {
#if defined(__linux__)
    strata::platform::widen_to_home();               // the kernel keeps the CPUs the cgroup allows
    strata::aux_cpus::pin_current_thread();          // (a no-op while the feature is off)
#endif
}

#if defined(STRATA_USE_HIP)
/// v0.2.37 #10402: ROCm 7.x+ SDMA1 faults (PERMISSION_FAULTS: 0x3) when hipMemcpyAsync(..., hipMemcpyDefault)
/// copies directly between unregistered pageable host memory and a GPU (or across 2 MiB VMM elastic KV chunks).
/// Stage pageable host <-> device transfers through a pooled 2 MiB pinned bounce buffer split at 2 MiB boundaries.
inline cudaError_t hip_bounce_buffer(void*& out) {
    constexpr size_t kHipBounceBytes = 2u << 20;
    void*& slot = thread_copy_handles().hip_bounce;
    if (!slot) {
        CopyHandlePool& p = copy_handle_pool();
        std::unique_lock<std::mutex> lk(p.mu);
        if (!p.hip_bounces.empty()) {
            slot = p.hip_bounces.back();
            p.hip_bounces.pop_back();
        } else {
            lk.unlock();   // allocate outside the pool's lock, as stream creation (#9114 / #11313)
            const hipError_t e = hipHostMalloc(&slot, kHipBounceBytes, hipHostMallocDefault);
            if (e != hipSuccess) { slot = nullptr; return e; }
        }
    }
    out = slot;
    return cudaSuccess;
}
#endif

/// `queued`: the copy is only queued on the private stream, and the caller synchronizes the device (or orders a
/// subsequent work on this same private stream) before anything reads the target or writes the source.
inline cudaError_t copy_nonblocking(void* dst, const void* src, size_t bytes, bool queued = false) {
    if (const long at = test_copy_fail_at(); at > 0) {
        static std::atomic<long> copies{0};
        if (++copies == at) return cudaErrorMemoryAllocation;
    }
    cudaStream_t s = nullptr;
    cudaError_t e = private_stream(s);
    if (e != cudaSuccess) return e;
#if defined(STRATA_USE_HIP)
    if (bytes > 0) {
        hipPointerAttribute_t da{}, sa{};
        const hipError_t drc = hipPointerGetAttributes(&da, dst);
        if (drc != hipSuccess) (void) hipGetLastError();
        const hipError_t src_rc = hipPointerGetAttributes(&sa, src);
        if (src_rc != hipSuccess) (void) hipGetLastError();
        const bool dst_dev = (drc == hipSuccess && da.type == hipMemoryTypeDevice);
        const bool src_dev = (src_rc == hipSuccess && sa.type == hipMemoryTypeDevice);
        const bool dst_pageable = (drc != hipSuccess || da.type == hipMemoryTypeUnregistered);
        const bool src_pageable = (src_rc != hipSuccess || sa.type == hipMemoryTypeUnregistered);
        if ((dst_dev && src_pageable) || (src_dev && dst_pageable)) {
            void* bounce = nullptr;
            const cudaError_t be = hip_bounce_buffer(bounce);
            if (be != cudaSuccess || bounce == nullptr) {
                return (be != cudaSuccess) ? be : cudaErrorMemoryAllocation;
            }
            {
                constexpr size_t kStep = 2u << 20;
                auto* dp = static_cast<uint8_t*>(dst);
                auto* sp = static_cast<const uint8_t*>(src);
                size_t rem = bytes;
                while (rem > 0) {
                    const uintptr_t dev_addr = reinterpret_cast<uintptr_t>(dst_dev ? static_cast<const void*>(dp) : static_cast<const void*>(sp));
                    const size_t vmm_room = kStep - static_cast<size_t>(dev_addr & (kStep - 1u));
                    const size_t n = (std::min)(rem, (std::min)(kStep, vmm_room));
                    if (dst_dev) {
                        std::memcpy(bounce, sp, n);
                        e = hipMemcpyAsync(dp, bounce, n, hipMemcpyHostToDevice, s);
                        if (e != hipSuccess) {
                            require_copy_stream_complete(s,"conversation HIP bounce submit failure");
                            return e;
                        }
                        require_copy_stream_complete(s,"conversation HIP bounce completion");
                    } else {
                        e = hipMemcpyAsync(bounce, sp, n, hipMemcpyDeviceToHost, s);
                        if (e != hipSuccess) {
                            require_copy_stream_complete(s,"conversation HIP bounce submit failure");
                            return e;
                        }
                        require_copy_stream_complete(s,"conversation HIP bounce completion");
                        std::memcpy(dp, bounce, n);
                    }
                    dp += n;
                    sp += n;
                    rem -= n;
                    core::progress_beat();
                }
                return cudaSuccess;
            }
        }
    }
#endif
    e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDefault, s);
    if (e != cudaSuccess) {
        require_copy_stream_complete(s,"conversation copy submit failure");
        return e;
    }
    if (queued) return e;
    require_copy_stream_complete(s,"conversation copy completion");
    core::progress_beat();   // #2049: a parked conversation is many of these; each one that lands is progress
    return cudaSuccess;
}

/// #2049 #2065 #1971: a host-to-host copy that tells the watchdog it is moving.  Parked state (the running
/// checkpoints, the K/V segments) sits in ordinary pageable memory for the whole session; when the OS has written
/// it to the pagefile, copying it back runs at the drive's page-in speed (measured in the reports: ~190 hard faults
/// a second, under 1 MB/s) and one memcpy of it stays silent past the 60 s limit, so the watchdog ended an engine
/// that was only slow.  One beat per 1 MiB slice keeps a copy that moves alive and still lets a real stall show.
/// STRATA_TEST_SLOW_COPY_US=N (tests only): every 1 MiB slice of a checkpoint copy takes N microseconds more, as when
/// the OS has paged the checkpoints out and each slice is read back from the drive.  Unset: no delay.
inline long test_slow_copy_us() {
    const long cached = []() noexcept -> long {
        const char* e = std::getenv("STRATA_TEST_SLOW_COPY_US");
        if (e == nullptr || e[0] == '\0') return 0L;
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(e, &end, 10);
        return (errno != ERANGE && end != e && *end == '\0') ? v : 0L;
    }();
    return cached;
}

/// copy_beating into `out`'s storage (its capacity kept: a vector whose pages are in takes the copy without faults)
template<class V>
inline void assign_beating(V& out, const V& src) {
    using T = typename V::value_type;
    if (&out == &src) return;
    if (src.empty()) { out.clear(); return; }
    const size_t step = (std::max<size_t>)(1, ((size_t) 1 << 20) / sizeof(T));
    const long slow_us = test_slow_copy_us();
    // The large byte and token vectors can be constructed directly by range
    // insert. resize would zero-touch the entire new extent before the first
    // watchdog beat. Preserve padding for trivially copyable record types.
    if constexpr (std::is_trivially_copyable_v<T> && !std::is_integral_v<T>) {
        out.resize(src.size());
        for (size_t at = 0; at < src.size(); at += step) {
            const size_t cnt = (std::min)(src.size() - at, step);
            std::memcpy(out.data() + at, src.data() + at, cnt * sizeof(T));
            if (slow_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(slow_us));
            core::progress_beat();
        }
    } else {
        out.clear();
        out.reserve(src.size());
        for (size_t at = 0; at < src.size(); at += step) {
            out.insert(out.end(), src.begin() + (std::ptrdiff_t) at,
                       src.begin() + (std::ptrdiff_t) (std::min)(src.size(), at + step));
            if (slow_us > 0) std::this_thread::sleep_for(std::chrono::microseconds(slow_us));
            core::progress_beat();
        }
    }
}

template<class T>
inline std::vector<T> copy_beating(const std::vector<T>& src) {
    std::vector<T> out;
    assign_beating(out, src);
    return out;
}

inline ConversationCheckpoint copy_checkpoint_beating(const ConversationCheckpoint& c) {
    c.wait_gdn();
    ConversationCheckpoint o;
    o.ids = copy_beating(c.ids);
    o.imgs = copy_beating(c.imgs);
    o.gdn = copy_beating(c.gdn);
    o.dev_tag = c.dev_tag;   // the same bytes
    o.ple = copy_beating(c.ple);
    o.tails = copy_beating(c.tails);
    o.dead = copy_beating(c.dead);
    o.block_pos = copy_beating(c.block_pos);
    o.used = c.used;
    o.pinned = c.pinned;
    o.plan = c.plan;
    o.stage_parts.reserve(c.stage_parts.size());
    for (const auto& part : c.stage_parts) o.stage_parts.push_back(copy_checkpoint_beating(part));
    return o;
}

/// copy_checkpoint_beating into `o`, a dropped checkpoint's storage (STRATA_CKPT_POOL): the same bytes
inline void copy_checkpoint_into(ConversationCheckpoint& o, const ConversationCheckpoint& c) {
    o.wait_gdn();c.wait_gdn();o.gdn_completion=nullptr;
    assign_beating(o.ids, c.ids);
    assign_beating(o.imgs, c.imgs);
    assign_beating(o.gdn, c.gdn);
    o.dev_tag = c.dev_tag;
    assign_beating(o.ple, c.ple);
    assign_beating(o.tails, c.tails);
    assign_beating(o.dead, c.dead);
    assign_beating(o.block_pos, c.block_pos);
    o.used = c.used;
    o.pinned = c.pinned;
    o.plan = c.plan;
    o.stage_parts.resize(c.stage_parts.size());
    for (size_t i = 0; i < c.stage_parts.size(); ++i) copy_checkpoint_into(o.stage_parts[i], c.stage_parts[i]);
}

/// `storage` (optional): dropped checkpoints whose vectors the copies go into, taken from its back while it lasts
inline std::vector<ConversationCheckpoint> copy_checkpoints_beating(const std::vector<ConversationCheckpoint>& cs,
                                                                    std::vector<ConversationCheckpoint>* storage = nullptr,
                                                                    size_t additional = 0) {
    // Both copy paths wait for the exact checkpoint (including nested
    // stages) before reading its GDN bytes. Do not pre-wait for the
    // newest pending image before copying earlier completed checkpoints.
    std::vector<ConversationCheckpoint> out;
    if (additional > out.max_size() - cs.size()) throw std::length_error("checkpoint directory overflow");
    out.reserve(cs.size()+additional);
    for (const auto& c : cs) {
        if (storage != nullptr && !storage->empty()) {
            out.push_back(std::move(storage->back()));
            storage->pop_back();
            copy_checkpoint_into(out.back(), c);
        } else {
            out.push_back(copy_checkpoint_beating(c));
        }
    }
    return out;
}

} // namespace strata::core::conversation_detail
