// #1996 (0.1.43.1): host-to-device uploads whose host side is pageable go up through pinned bounce slots.
//
// A cudaMemcpyAsync from pageable memory is staged by the runtime, and the staging is not ordered the way a pinned copy
// is.  On gfx1100 (ROCm 7.2.4) a text prompt after a picture one read stale bytes that way (#1712, fixed for the step
// records and the token ids in 0.1.43); a 4-hour multi-slot load (#1996) still faulted after 31 minutes, with the
// image rows, the draft tokens and bounds and the non-mapped routing tables still going up from caller memory.  The
// analysis of which copies those are, and the idea of a ring of pinned slots with one event each, are
// mantovaniluca91's (patch C on #1712); this is our own form of it.
//
// A PinnedRing owns a few pinned slots, each with an event.  h2d() copies the bytes into the next slot (after the copy
// that last read that slot is done), queues the DMA from the slot and records the slot's event.  So the caller may
// overwrite or free its source the moment the call returns, as a pageable copy allowed.  With no pinned RAM (or
// STRATA_TEST_PAGEABLE=1) the copy is made from the caller's memory and the stream is waited for, so the source is
// free on return all the same.  A ring belongs to ONE device (the one current when it is first used) and is used by one
// thread at a time.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {

class PinnedRing {
public:
    static constexpr int kSlots = 4;

    // New policy is selected once per ring, retaining the ordinary
    // round-robin fast path without another getenv per tiny DMA.
    PinnedRing() : best_fit_(best_fit_requested()) {}
    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;
    ~PinnedRing() { release(); }

    // dst (device) <- bytes from src (host, any kind of memory); src is free to change when this returns
    cudaError_t h2d(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        if (dst == nullptr || src == nullptr || acquired_ != nullptr) return cudaErrorInvalidValue;
        void* stage = acquire(bytes);
        if (stage == nullptr) return direct(dst, src, bytes, s);
        std::memcpy(stage, src, bytes);
        return submit_acquired(dst,stage,bytes,s,false);
    }

    // For a caller that gathers many small pieces into one upload: acquire() hands out a pinned slot of at least
    // `bytes` (nullptr: none could be had - use direct()), the caller fills it, then submit() queues the copy and
    // guards the slot.  An acquired slot must be submitted before the next acquire().
    void* acquire(size_t bytes) {
        if (bytes == 0 || pageable_forced() || acquired_ != nullptr) return nullptr;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); return nullptr; }
        if (dev_ < 0) dev_ = cur;
        if (cur != dev_) return nullptr;   // a ring is for one device
        const int chosen = choose_slot(bytes);
        Slot& sl = slots_[chosen];
        next_ = (chosen + 1) % kSlots;
        if (!wait_slot(sl) || !ensure_slot(sl, bytes)) return nullptr;
        acquired_ = &sl;
        return sl.p;
    }

    cudaError_t submit(void* dst, const void* stage, size_t bytes, cudaStream_t s) {
        return submit_acquired(dst,stage,bytes,s,true);
    }

private:
    cudaError_t submit_acquired(void* dst, const void* stage, size_t bytes, cudaStream_t s, bool check_device) {
        Slot* sl = (acquired_ != nullptr && stage == acquired_->p) ? acquired_ : nullptr;
        if (sl != nullptr) {
            if(check_device){
                int cur=-1;
                const auto d=cudaGetDevice(&cur);
                if(d!=cudaSuccess)return d;
                if(cur!=dev_)return cudaErrorInvalidValue;
            }
            if(bytes>sl->cap || (bytes && !dst))return cudaErrorInvalidValue;
            acquired_=nullptr;
        } else {
            // The current borrowed slot may not be silently lost by
            // submitting an unrelated address. A released slot's pointer
            // also cannot bypass its completion receipt.
            if(acquired_ != nullptr)return cudaErrorInvalidValue;
            for(const auto& candidate:slots_)if(stage && stage==candidate.p)return cudaErrorInvalidValue;
        }
        if(!bytes)return cudaSuccess;
        if(!stage || !dst)return cudaErrorInvalidValue;
        cudaError_t e = cudaMemcpyAsync(dst, stage, bytes, cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) {
            // A failed runtime call can surface earlier asynchronous errors.
            // Retain the staging allocation until its device can be fenced.
            if (sl != nullptr) sl->pending = Pending::Device;
            std::fprintf(stderr, "strata: pinned upload of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
            return e;
        }
        if (sl != nullptr && cudaEventRecord(sl->ev, s) == cudaSuccess) {
            sl->pending = Pending::Event;
            return cudaSuccess;
        }
        cudaGetLastError();
        if (sl != nullptr) sl->pending = Pending::Device;
        e = cudaStreamSynchronize(s);
        if (e == cudaSuccess && sl != nullptr) sl->pending = Pending::None;
        return e;
    }

public:
    // the same copy without a pinned slot: from the caller's memory, the stream waited for
    static cudaError_t direct(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) std::fprintf(stderr, "strata: upload of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
        return e;
    }

    // dst (pageable host) <- device bytes; the stream is drained and the bytes are in dst on return
    cudaError_t d2h_sync(void* dst, const void* src, size_t bytes, cudaStream_t s) {
        if (bytes == 0) return cudaSuccess;
        if (dst == nullptr || src == nullptr || acquired_ != nullptr) return cudaErrorInvalidValue;
        void* stage = acquire(bytes);
        Slot* sl = stage != nullptr ? acquired_ : nullptr;
        if (sl != nullptr) {
            acquired_ = nullptr;
            sl->pending = Pending::Device;
        }
        cudaError_t e = cudaMemcpyAsync(stage != nullptr ? stage : dst, src, bytes, cudaMemcpyDeviceToHost, s);
        if (e == cudaSuccess) e = cudaStreamSynchronize(s);
        if (e == cudaSuccess && sl != nullptr) {
            sl->pending = Pending::None;
            std::memcpy(dst, stage, bytes);
        }
        if (e != cudaSuccess) std::fprintf(stderr, "strata: download of %zu bytes failed: %s\n", bytes, cudaGetErrorString(e));
        return e;
    }

    // Every slot holds at least `bytes` from here on: grown now, by a caller that must not allocate later (a pinned
    // allocation or free takes the driver's lock and can wait for the device: STRATA_PIPED_CONCURRENT grows the rings
    // before a read whose windows run beside it).  On the device that is current, as acquire().  False: a slot could
    // not be had (its uploads then grow it, or go up from the caller's memory, as before).
    bool reserve(size_t bytes) {
        if (bytes == 0 || pageable_forced()) return true;
        if(acquired_)return false;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); return false; }
        if (dev_ < 0) dev_ = cur;
        if (cur != dev_) return false;
        for (Slot& sl : slots_) {
            if (sl.cap >= bytes && sl.ev != nullptr) continue;
            if (!wait_slot(sl) || !ensure_slot(sl, bytes)) return false;
        }
        return true;
    }

    void release() {
        if (dev_ < 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) { cudaGetLastError(); return; }
        if (cur != dev_ && cudaSetDevice(dev_) != cudaSuccess) { cudaGetLastError(); return; }
        acquired_ = nullptr;
        bool complete = true;
        for (Slot& sl : slots_) {
            // A failed fence is not evidence that the DMA is done. Keep the
            // resources for a later release; destruction may leak rather than
            // free memory that the GPU can still access.
            if (!wait_slot(sl)) { complete = false; continue; }
            if (sl.ev && cudaEventDestroy(sl.ev) != cudaSuccess) {
                cudaGetLastError(); complete = false; continue;
            }
            sl.ev = nullptr;
            if (!free_slot(sl)) { complete = false; continue; }
            sl = Slot{};
        }
        if (cur != dev_) (void) cudaSetDevice(cur);
        if (complete) { dev_ = -1; next_ = 0; }
    }

private:
    static constexpr size_t kMinCap = 64 * 1024;
    enum class Pending { None, Event, Device };
    struct Slot {
        void* p = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
        Pending pending = Pending::None;
    };
    static bool wait_slot(Slot& sl) {
        if (sl.pending == Pending::None) return true;
        // Without a recorded event, the original stream may already be
        // destroyed. Recover only with a device-wide fence on the owner.
        const auto e = sl.pending == Pending::Event ? cudaEventSynchronize(sl.ev)
                                                    : cudaDeviceSynchronize();
        if (e != cudaSuccess) { cudaGetLastError(); return false; }
        sl.pending = Pending::None;
        return true;
    }
    static bool free_slot(Slot& sl) {
        if (!sl.p) return true;
        if (cudaFreeHost(sl.p) != cudaSuccess) { cudaGetLastError(); return false; }
        sl.p = nullptr;
        sl.cap = 0;
        return true;
    }
    static bool ensure_slot(Slot& sl, size_t bytes) {
        if (sl.cap < bytes) {
            if (!free_slot(sl)) return false;
            const size_t cap = bytes < kMinCap ? kMinCap : bytes;
            if (cudaHostAlloc(&sl.p, cap, cudaHostAllocPortable) != cudaSuccess) {
                cudaGetLastError(); sl.p = nullptr; return false;
            }
            sl.cap = cap;
        }
        if (sl.ev == nullptr && cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError(); sl.ev = nullptr; return false;
        }
        return true;
    }
    static bool ready(Slot& sl, size_t bytes) {
        if (sl.cap < bytes || !sl.ev) return false;
        if (sl.pending == Pending::None) return true;
        if (sl.pending != Pending::Event) return false;
        const auto e = cudaEventQuery(sl.ev);
        if (e == cudaSuccess) { sl.pending = Pending::None; return true; }
        // HIP can latch NotReady; do not leak a polling status into a
        // later kernel launch check. No non-success status clears pending.
        cudaGetLastError();
        return false;
    }
    int choose_slot(size_t bytes) {
        const bool best=best_fit_;
        const auto& nominal = slots_[next_];
        if (!best && nominal.pending == Pending::None && nominal.cap >= bytes && nominal.ev) return next_;
        const char* e = std::getenv("STRATA_PINNED_RING_READY_SLOT");
        if (!best && (e == nullptr || std::strcmp(e, "1") != 0)) return next_;
        // Optional best-fit avoids consuming the only large reusable slot
        // with a small packet, and grows a free slot instead of waiting on
        // an unrelated asynchronous stream when no existing slot fits.
        int fit=-1, idle=-1;
        for (int i = 0; i < kSlots; ++i) {
            const int at = (next_ + i) % kSlots;
            auto& slot=slots_[at];
            if(best && slot.pending==Pending::None && slot.cap<bytes && idle<0) idle=at;
            if (fit>=0 && slot.cap>=slots_[fit].cap) continue;
            if (ready(slot,bytes)) {
                if(!best || slot.cap==bytes)return at;
                fit=at;
            }
        }
        return fit>=0?fit:(best && idle>=0?idle:next_);
    }
    static bool best_fit_requested() noexcept {
        const char* e=std::getenv("STRATA_PINNED_RING_BEST_FIT");
        return e && std::strcmp(e,"1")==0;
    }
    static bool pageable_forced() noexcept {
        const char* e = std::getenv("STRATA_TEST_PAGEABLE");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }
    const bool best_fit_;
    Slot slots_[kSlots];
    Slot* acquired_ = nullptr;
    int next_ = 0;
    int dev_ = -1;
};

}  // namespace strata::core
