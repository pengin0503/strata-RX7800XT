// Lane 5: Quantization-agnostic & model-agnostic Zen 5 64-byte aligned double-buffered
// async H2D copy-stream staging with event handoff. Guarded by dynamic
// STRATA_UNIVERSAL_ASYNC_PREFETCH (default OFF; zero static const env caching).
// Enforces 0-SSD PASS (RAM/VRAM only), <= 52 MiB MALL cap, and CUDA sm_86 / HIP gfx1101 parity.
constexpr size_t kZen5CacheLineBytes = 64;
constexpr size_t kMallCapTotalStagingBytes = 52ULL * 1024ULL * 1024ULL;
constexpr size_t kMallCapHalfBufferBytes = kMallCapTotalStagingBytes / 2ULL;  // 26 MiB per ring buffer

inline bool universal_async_prefetch_enabled() {
    const char* v = std::getenv("STRATA_UNIVERSAL_ASYNC_PREFETCH");
    if (!v || !*v) return false;
    return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
            std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
            std::strcmp(v, "ON") == 0);
}

inline size_t align_up_zen5_cl(size_t bytes) {
    if (bytes == 0) return kZen5CacheLineBytes;
    const size_t rem = bytes % kZen5CacheLineBytes;
    if (rem == 0) return bytes;
    return bytes + (kZen5CacheLineBytes - rem);
}

struct UniversalDoubleBufH2D {
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t buf_ready[2] = {nullptr, nullptr};
    cudaEvent_t handoff_ev = nullptr;
    uint8_t* raw = nullptr;
    size_t buf_cap = 0, reserved = 0;
    uint8_t* aligned = nullptr;
    int next_buf = 0, owner = -1;
    bool pending[2] = {};
    bool must_drain = false;
    std::atomic<bool> active{false};
    std::mutex mu;

    void reset() {
        if (copy_stream) cudaStreamDestroy(copy_stream);
        copy_stream = nullptr;
        for (auto& event : buf_ready) {
            if (event) cudaEventDestroy(event);
            event = nullptr;
        }
        if (handoff_ev) cudaEventDestroy(handoff_ev);
        handoff_ev = nullptr;
        if (raw) cudaFreeHost(raw);
        raw = aligned = nullptr;
        reserved = buf_cap = 0;
        owner = -1;
    }

    ~UniversalDoubleBufH2D() {
        const OnDevice on(owner);
        if (active && cudaStreamSynchronize(copy_stream) != cudaSuccess) return;
        reset();
    }

    void completed_batch() {
        pending[0] = pending[1] = must_drain = false;
        active = false;
    }

    // On a failed fence, neither overwrite nor free staging memory until a successful retry.
    bool drain(std::string& err) {
        if (!active) return true;
        const auto e = cudaStreamSynchronize(copy_stream);
        if (e != cudaSuccess) {
            must_drain = true;
            err = std::string("UniversalDoubleBufH2D: stream sync failed: ") + cudaGetErrorString(e);
            return false;
        }
        completed_batch();
        return true;
    }

    bool fail(const char* where, cudaError_t e, std::string& err) {
        err = std::string("UniversalDoubleBufH2D: ") + where + ": " + cudaGetErrorString(e);
        std::string detail;
        if (!drain(detail)) err += "; " + detail;
        return false;
    }

    bool ensure_capacity(size_t want_bytes, int device, std::string& err) {
        const size_t target = align_up_zen5_cl(std::min(want_bytes, kMallCapHalfBufferBytes));
        if (must_drain && !drain(err)) return false;
        if (reserved >= target) return true;
        if (!copy_stream) {
            auto e = cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&buf_ready[0], cudaEventDisableTiming);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&buf_ready[1], cudaEventDisableTiming);
            if (e == cudaSuccess) e = cudaEventCreateWithFlags(&handoff_ev, cudaEventDisableTiming);
            if (e != cudaSuccess) {
                reset();
                return fail("stream/event creation", e, err);
            }
            owner = device;
        }
        if (!drain(err)) return false;
        if (raw) {
            const auto e = cudaFreeHost(raw);
            reserved = buf_cap = 0;
            if (e != cudaSuccess) return fail("pinned free", e, err);
            raw = aligned = nullptr;
        }
        // A single allocation including alignment slack. Even if the base is misaligned at
        // the limit, reduce stride by one line rather than exceeding the global 52 MiB budget.
        constexpr size_t mask = kZen5CacheLineBytes - 1;
        const size_t bytes = std::min(2 * target + mask, kMallCapTotalStagingBytes);
        void* allocation = nullptr;
        const auto e = cudaHostAlloc(&allocation, bytes, cudaHostAllocDefault);
        if (e != cudaSuccess) return fail("pinned alloc", e, err);
        raw = static_cast<uint8_t*>(allocation);
        const size_t skip = (kZen5CacheLineBytes - (reinterpret_cast<uintptr_t>(raw) & mask)) & mask;
        aligned = raw + skip;
        buf_cap = ((bytes - skip) / 2) & ~mask;
        reserved = target;
        return true;
    }

    // Inputs already range-checked by ExpertCache. One process-wide ring, not one
    // per device: use the existing legacy-stream path on other split participants.
    bool try_submit(uint8_t* dst, const BlobPart* parts, int count, size_t end, size_t cap,
                    bool& staged, std::string& err, bool enabled = universal_async_prefetch_enabled()) {
        staged = false;
        // Close a pending staged batch before switching back to legacy copies.
        if (!enabled) return sync_and_handoff(err);
        std::lock_guard<std::mutex> lock(mu);
        int device = -1;
        auto e = cudaGetDevice(&device);
        if (e != cudaSuccess) {
            err = std::string("UniversalDoubleBufH2D: current device: ") + cudaGetErrorString(e);
            return false;
        }
        if (owner >= 0 && owner != device) return true;

        size_t largest = 0;
        for (int i = 0; i < count; ++i) largest = std::max(largest, (size_t) parts[i].n);
        if (!ensure_capacity(largest, device, err)) return false;
        if (!active) {
            // Respect earlier legacy-stream writes (e.g. loan boundary scrub) before the batch.
            e = cudaEventRecord(handoff_ev, (cudaStream_t) 0);
            if (e == cudaSuccess) e = cudaStreamWaitEvent(copy_stream, handoff_ev, 0);
            if (e != cudaSuccess) return fail("batch start", e, err);
        }
        for (int i = 0; i < count; ++i) {
            const auto& part = parts[i];
            for (size_t off = 0; off < part.n;) {
                const size_t step = std::min((size_t) part.n - off, buf_cap);
                const int b = next_buf;
                uint8_t* slot = aligned + b * buf_cap;
                if (pending[b]) {
                    e = cudaEventSynchronize(buf_ready[b]);
                    if (e != cudaSuccess) return fail("slot reuse", e, err);
                }
                std::memcpy(slot, part.p + off, step);
                e = cudaMemcpyAsync(dst + part.at + off, slot, step, cudaMemcpyHostToDevice, copy_stream);
                if (e != cudaSuccess) return fail("copy", e, err);
                active = true; // even a failed event recording now requires a drain
                e = cudaEventRecord(buf_ready[b], copy_stream);
                if (e != cudaSuccess) return fail("slot record", e, err);
                pending[b] = true;
                next_buf ^= 1;
                off += step;
            }
        }
        if (end < cap) {
            e = cudaMemsetAsync(dst + end, 0, std::min<size_t>(512, cap - end), copy_stream);
            if (e != cudaSuccess) return fail("tail clear", e, err);
            active = true;
        }
        staged = true;
        return true;
    }

    bool sync_and_handoff(std::string& err, bool* legacy_fenced = nullptr) {
        if (legacy_fenced) *legacy_fenced = false;
        if (!active) return true;
        std::lock_guard<std::mutex> lock(mu);
        if (!active) return true;
        int device = -1;
        auto e = cudaGetDevice(&device);
        if (e != cudaSuccess) {
            err = std::string("UniversalDoubleBufH2D: current device: ") + cudaGetErrorString(e);
            return false;
        }
        if (owner != device) return true;
        e = cudaEventRecord(handoff_ev, copy_stream);
        if (e == cudaSuccess) e = cudaStreamWaitEvent((cudaStream_t) 0, handoff_ev, 0);
        if (e != cudaSuccess) return fail("handoff", e, err);
        // The legacy fence includes the handoff event and hence every staged
        // copy. Holding mu through it prevents new submissions between the
        // event and clearing pending[]. A separate copy-stream fence is redundant.
        e = cudaStreamSynchronize((cudaStream_t) 0);
        if (e != cudaSuccess) return fail("legacy fence", e, err);
        completed_batch();
        if (legacy_fenced) *legacy_fenced = true;
        return true;
    }
};

inline UniversalDoubleBufH2D& universal_h2d_pool() {
    static UniversalDoubleBufH2D pool;
    return pool;
}
