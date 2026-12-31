// ExpertCache's HIP pinned staging ring. A slot owns only payload bytes;
// tail scrubbing is device-local. A rejected fence retains all allocations
// and requires a successful retry before any staging overwrite or teardown.
#if defined(STRATA_USE_HIP)
bool ExpertCache::prepare_pipelined_fill(size_t payload, std::string& err) {
    if (payload > (std::numeric_limits<size_t>::max)() - 63u) {
        err = "ExpertCache: pipeline payload overflow";
        return false;
    }
    const size_t want_bytes = (payload + 63u) & ~size_t{63u};
    if (pipe_needs_drain_ && !drain_pipelined_fills(err)) return false;
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current < 0 ||
        (pipe_stream_ && current != pipe_device_)) {
        err = "ExpertCache: pipeline device mismatch";
        return false;
    }
    if (!pipe_stream_) {
        cudaStream_t st = nullptr;
        cudaError_t e = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            err = std::string("ExpertCache: pipeline stream create: ") + cudaGetErrorString(e);
            return false;
        }
        pipe_stream_ = st;
        pipe_device_ = current;
        for (int k = 0; k < kPipeRing; ++k) {
            cudaEvent_t ev = nullptr;
            e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                pipe_needs_drain_ = true;
                std::string ignored;
                (void) drain_pipelined_fills(ignored);
                err = std::string("ExpertCache: pipeline event create: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_ev_[k] = ev;
            pipe_armed_[k] = false;
        }
    }
    if (want_bytes > pipe_buf_bytes_) {
        const cudaError_t fence = cudaStreamSynchronize((cudaStream_t) pipe_stream_);
        if (fence != cudaSuccess) {
            pipe_needs_drain_ = true;
            err = std::string("ExpertCache: pipeline sync before grow: ") + cudaGetErrorString(fence);
            return false;
        }
        // All DMA retired. Clear size before partial growth so a failed
        // allocation cannot leave a valid-looking ring with null slots.
        pipe_buf_bytes_ = 0;
        for (int k = 0; k < kPipeRing; ++k) {
            if (pipe_buf_[k]) { (void) cudaFreeHost(pipe_buf_[k]); pipe_buf_[k] = nullptr; }
            pipe_armed_[k] = false;
            void* p = nullptr;
            const auto e = cudaHostAlloc(&p, want_bytes, cudaHostAllocDefault);
            if (e != cudaSuccess) {
                pipe_needs_drain_ = true;
                std::string ignored;
                (void) drain_pipelined_fills(ignored);
                err = std::string("ExpertCache: pipeline pinned alloc: ") + cudaGetErrorString(e);
                return false;
            }
            pipe_buf_[k] = static_cast<uint8_t*>(p);
        }
        pipe_buf_bytes_ = want_bytes;
    }
    return true;
}

bool ExpertCache::submit_pipelined_fill(uint8_t* dst, size_t cap, const BlobPart* parts, int n,
                                       size_t payload, size_t end, bool adjacent, std::string& err) {
    if (!backed_parts(vmm_.get(), dst, parts, n, end, cap, err)) return false;
    if (!prepare_pipelined_fill(payload, err)) return false;
    const int b = pipe_idx_;
    auto st = (cudaStream_t) pipe_stream_;
    if (pipe_armed_[b]) {
        const auto e = cudaEventSynchronize((cudaEvent_t) pipe_ev_[b]);
        if (e != cudaSuccess) {
            pipe_needs_drain_ = true;
            err = std::string("ExpertCache: pipeline event sync: ") + cudaGetErrorString(e);
            return false;
        }
        pipe_armed_[b] = false;
    }
    size_t packed = 0;
    for (int i = 0; i < n; ++i) {
        if (!parts[i].n) continue;
        std::memcpy(pipe_buf_[b] + packed, parts[i].p, (size_t) parts[i].n);
        packed += (size_t) parts[i].n;
    }
    // Dense expert tensors still issue a single copy. Sparse, out-of-order
    // or overlapping pieces preserve ordered writes without transferring
    // uninitialised/stale staging bytes into their destination holes.
    cudaError_t e = cudaSuccess;
    pipe_needs_drain_ = true; // an error may follow actual submission
    if (adjacent) e = cudaMemcpyAsync(dst, pipe_buf_[b], payload, cudaMemcpyHostToDevice, st);
    else {
        packed = 0;
        // Every source part is packed consecutively. Merge only adjacent
        // destination runs, leaving holes and overlapping writes untouched.
        for (int i = 0; i < n && e == cudaSuccess;) {
            if (!parts[i].n) { ++i; continue; }
            size_t run = (size_t) parts[i].n;
            const size_t at = (size_t) parts[i].at;
            int j = i + 1;
            for (; j < n; ++j) {
                if (!parts[j].n) continue;
                if (parts[j].at != at + run) break;
                run += (size_t) parts[j].n;
            }
            e = cudaMemcpyAsync(dst + at, pipe_buf_[b] + packed, run, cudaMemcpyHostToDevice, st);
            packed += run;
            i = j;
        }
    }
    if (e == cudaSuccess && end < cap)
        e = cudaMemsetAsync(dst + end, 0, std::min<size_t>(512, cap - end), st);
    if (e == cudaSuccess) e = cudaEventRecord((cudaEvent_t) pipe_ev_[b], st);
    if (e != cudaSuccess) {
        std::string ignored;
        (void) drain_pipelined_fills(ignored);
        err = std::string("ExpertCache: pipeline copy: ") + cudaGetErrorString(e);
        return false;
    }
    pipe_armed_[b] = true;
    pipe_needs_drain_ = false;
    pipe_idx_ = (b + 1) & (kPipeRing - 1);
    ++fills_;
    return true;
}
#endif

bool ExpertCache::fill_slot_pipelined(int32_t slot, const uint8_t* host_blob, std::string& err, int64_t bytes) {
#if !defined(STRATA_USE_HIP)
    return fill_slot_blocking(slot, host_blob, err, bytes);
#else
    if (sealed_) sealed_write("fill_slot_pipelined", slot);
    uint8_t* dst = nullptr;
    size_t cap = 0, n = 0;
    (void) resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap);
    if (!validate_slot_fill(dst, cap, slot, slots_, host_blob, bytes, "fill_slot_pipelined", n, err)) return false;
    if (!n) return true;
    const BlobPart part{host_blob, n, 0};
    return submit_pipelined_fill(dst, cap, &part, 1, n, n, true, err);
#endif
}

bool ExpertCache::fill_slot_pipelined_parts(int32_t slot, const BlobPart* parts, int n, std::string& err) {
#if !defined(STRATA_USE_HIP)
    return fill_slot_queued_parts(slot, parts, n, err);
#else
    if (sealed_) sealed_write("fill_slot_pipelined_parts", slot);
    uint8_t* dst = nullptr;
    size_t cap = 0;
    if (!resolve_slot(base_, live_slots_, blob_, off_, slot, dst, cap) || !parts || n <= 0) {
        err = "ExpertCache::fill_slot_pipelined_parts: slot outside the arena or no pieces";
        return false;
    }
    size_t payload = 0, end = 0;
    bool adjacent = true;
    for (int i = 0; i < n; ++i) {
        if (!parts[i].n) continue;
        if (!parts[i].p || parts[i].at > cap || parts[i].n > cap - parts[i].at ||
            parts[i].n > cap - payload) {
            err = "ExpertCache::fill_slot_pipelined_parts: piece outside slot";
            return false;
        }
        adjacent = adjacent && parts[i].at == payload;
        payload += (size_t) parts[i].n;
        end = std::max<size_t>(end, (size_t)(parts[i].at + parts[i].n));
    }
    if (!payload) return true;
    return submit_pipelined_fill(dst, cap, parts, n, payload, end, adjacent, err);
#endif
}

bool ExpertCache::drain_pipelined_fills(std::string& err) {
#if !defined(STRATA_USE_HIP)
    (void) err;
    return true;
#else
    const OnDevice on(pipe_device_);
    if (pipe_stream_) {
        if (!on.ok()) {
            pipe_needs_drain_ = true;
            err = "ExpertCache: can't select pipeline owner for drain";
            return false;
        }
        const auto e = cudaStreamSynchronize((cudaStream_t) pipe_stream_);
        if (e != cudaSuccess) {
            pipe_needs_drain_ = true;
            err = std::string("ExpertCache::drain_pipelined_fills: ") + cudaGetErrorString(e);
            return false; // DO NOT destroy outstanding borrows
        }
    }
    for (int k = 0; k < kPipeRing; ++k) {
        if (pipe_ev_[k]) { (void) cudaEventDestroy((cudaEvent_t) pipe_ev_[k]); pipe_ev_[k] = nullptr; }
        if (pipe_buf_[k]) { (void) cudaFreeHost(pipe_buf_[k]); pipe_buf_[k] = nullptr; }
        pipe_armed_[k] = false;
    }
    if (pipe_stream_) { (void) cudaStreamDestroy((cudaStream_t) pipe_stream_); pipe_stream_ = nullptr; }
    pipe_buf_bytes_ = 0;
    pipe_idx_ = 0;
    pipe_device_ = -1;
    pipe_needs_drain_ = false;
    return true;
#endif
}
