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

enum class H2DStagingGrowth { Environment, Exact, Geometric };

inline bool universal_h2d_growth_enabled() {
    const char* v = std::getenv("STRATA_UNIVERSAL_H2D_GROWTH");
    return v && std::strcmp(v, "1") == 0;
}

inline bool universal_h2d_pack_enabled() {
    const char* v = std::getenv("STRATA_UNIVERSAL_H2D_PACK");
    return v && std::strcmp(v, "1") == 0;
}

inline size_t align_up_zen5_cl(size_t bytes) {
    if (bytes == 0) return kZen5CacheLineBytes;
    const size_t rem = bytes % kZen5CacheLineBytes;
    if (rem == 0) return bytes;
    return bytes + (kZen5CacheLineBytes - rem);
}

// Direct DMA is valid for the queued API's stable blobs/mapped pieces.
// The owner may recycle a pinned source as soon as its *legacy-stream*
// note_async_read event completes. Publish the borrowed read there before
// returning (including for a multi-part request). Ordinary memory is copied.
inline bool is_pinned_host_ptr(const void* ptr) noexcept {
    if (!ptr) return false;
#if defined(STRATA_USE_HIP)
    hipPointerAttribute_t attr{};
    const auto e = hipPointerGetAttributes(&attr, ptr);
    if (e == hipErrorInvalidValue) (void) hipGetLastError();  // ordinary unregistered host memory
    return e == hipSuccess && attr.type == hipMemoryTypeHost;
#elif defined(CUDART_VERSION) && CUDART_VERSION >= 10000
    cudaPointerAttributes attr{};
    const auto e = cudaPointerGetAttributes(&attr, ptr);
    if (e == cudaErrorInvalidValue) (void) cudaGetLastError();
    return e == cudaSuccess && attr.type == cudaMemoryTypeHost;
#else
    (void) ptr;
    return false;
#endif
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
    bool must_drain = false, legacy_published = false;
    std::atomic<bool> active{false};
    std::atomic<bool> poisoned_{false};
    std::mutex mu;

    bool poisoned() const noexcept { return poisoned_.load(std::memory_order_acquire); }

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
        next_buf = 0;
        completed_batch();
    }

    ~UniversalDoubleBufH2D() {
        std::lock_guard<std::mutex> lock(mu);
        if (owner < 0 || poisoned_.load(std::memory_order_acquire)) return;
        // Process exit may run after HIP runtime teardown. Never issue
        // destroy calls without a functioning context on the owning device.
        const OnDevice on(owner);
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current != owner) return;
        if (active.load(std::memory_order_acquire) && cudaStreamSynchronize(copy_stream) != cudaSuccess) return;
        reset();
    }

    void completed_batch() {
        pending[0] = pending[1] = must_drain = legacy_published = false;
        active.store(false, std::memory_order_release);
    }

    // On a failed fence, neither overwrite nor free staging memory until a successful retry.
    bool drain(std::string& err) {
        if (!active.load(std::memory_order_acquire)) return true;
        const auto e = cudaStreamSynchronize(copy_stream);
        if (e != cudaSuccess) {
            must_drain = true;
            err = std::string("UniversalDoubleBufH2D: stream sync failed: ") + cudaGetErrorString(e);
            return false;
        }
        completed_batch();
        return true;
    }

    bool fail(const char* where, cudaError_t e, std::string& err, bool borrowed = false) {
        // Resolve ownership before constructing error messages, which can throw.
        cudaError_t fence = cudaSuccess;
        if (active.load(std::memory_order_acquire)) {
            fence = cudaStreamSynchronize(copy_stream);
            if (fence == cudaSuccess) completed_batch();
            else {
                must_drain = true;
                if (borrowed) poisoned_.store(true, std::memory_order_release);
            }
        }
        err = std::string("UniversalDoubleBufH2D: ") + where + ": " + cudaGetErrorString(e);
        if (fence != cudaSuccess) err += std::string("; stream sync failed: ") + cudaGetErrorString(fence);
        return false;
    }

    bool ensure_capacity(size_t want_bytes, int device, std::string& err,
                         H2DStagingGrowth growth = H2DStagingGrowth::Environment,
                         size_t preferred_bytes = 0) {
        if (poisoned_.load(std::memory_order_acquire)) {
            err = "UniversalDoubleBufH2D: ring is poisoned after an unfenced pinned DMA failure";
            return false;
        }
        const size_t exact = want_bytes ? align_up_zen5_cl((std::min)(want_bytes, kMallCapHalfBufferBytes)) : 0;
        if (must_drain && !drain(err)) return false;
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
        if (reserved >= exact) return true;
        // Amortize reallocations for varying blob sizes. Read the flag only
        // when growth is needed; keep exact allocation as the default.
        const bool geometric = growth == H2DStagingGrowth::Geometric ||
            (growth == H2DStagingGrowth::Environment && universal_h2d_growth_enabled());
        size_t target = exact;
        if (geometric && reserved != 0) {
            target = (std::max)(exact, align_up_zen5_cl((std::min)(
                reserved + reserved / 2, kMallCapHalfBufferBytes)));
        }
        if (preferred_bytes > target) {
            target = align_up_zen5_cl((std::min)(preferred_bytes, kMallCapHalfBufferBytes));
        }
        if (!drain(err)) return false;
        if (raw) {
            // The runtime can report a previous async error. Do not retry a
            // potentially completed free or reuse storage with unknown ownership.
            const auto e = cudaFreeHost(raw);
            raw = aligned = nullptr;
            reserved = buf_cap = 0;
            if (e != cudaSuccess) return fail("pinned free", e, err);
        }
        // A single allocation including alignment slack. Even if the base is misaligned at
        // the limit, reduce stride by one line rather than exceeding the global 52 MiB budget.
        constexpr size_t mask = kZen5CacheLineBytes - 1;
        size_t bytes = (std::min)(2 * target + mask, kMallCapTotalStagingBytes);
        void* allocation = nullptr;
        auto e = cudaHostAlloc(&allocation, bytes, cudaHostAllocDefault);
        if (e == cudaErrorMemoryAllocation && target != exact) {
            // Extra pinned RAM is optional. Retry the required size only on
            // OOM, without leaving the recoverable allocation error latched.
            (void) cudaGetLastError();
            target = exact;
            bytes = (std::min)(2 * target + mask, kMallCapTotalStagingBytes);
            allocation = nullptr;
            e = cudaHostAlloc(&allocation, bytes, cudaHostAllocDefault);
        }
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
                    bool& staged, std::string& err, bool enabled = universal_async_prefetch_enabled(),
                    H2DStagingGrowth growth = H2DStagingGrowth::Environment) {
        staged = false;
        if (poisoned_.load(std::memory_order_acquire)) {
            err = "UniversalDoubleBufH2D: ring is poisoned after an unfenced pinned DMA failure";
            return false;
        }
        // Close a pending staged batch before switching back to legacy copies.
        if (!enabled) return sync_and_handoff(err, nullptr, true);
        std::lock_guard<std::mutex> lock(mu);
        if (poisoned_.load(std::memory_order_acquire)) {
            err = "UniversalDoubleBufH2D: ring is poisoned after an unfenced pinned DMA failure";
            return false;
        }
        int device = -1;
        auto e = cudaGetDevice(&device);
        if (e != cudaSuccess) {
            err = std::string("UniversalDoubleBufH2D: current device: ") + cudaGetErrorString(e);
            return false;
        }
        if (owner >= 0 && owner != device) return true;

        size_t largest = 0;
        bool direct = true;
        const void* prev_pinned_ptr = nullptr;
        for (int i = 0; i < count; ++i) {
            if (!parts[i].n) continue;
            largest = (std::max)(largest, (size_t) parts[i].n);
            if (direct && parts[i].p != prev_pinned_ptr) {
                direct = is_pinned_host_ptr(parts[i].p);
                if (direct) prev_pinned_ptr = parts[i].p;
            }
        }
        // Zero-byte / no-op guard: skip stream/event creation and handoff launches when nothing is copied or cleared.
        if (largest == 0 && end >= cap) {
            if (must_drain && !drain(err)) return false;
            staged = true;
            return true;
        }
        direct = direct && largest > 0;
        const bool pack_flag = count > 1 && universal_h2d_pack_enabled();
        const bool pack = !direct && pack_flag;
        const bool direct_pack = direct && pack_flag;
        size_t preferred = 0;
        if (pack && largest > reserved) {
            // When an allocation is already necessary, size for a contiguous
            // run rather than just the largest individual piece. Bound this
            // optional increase to 256 KiB per slot; never grow a usable ring
            // solely for packing. Existing OOM retry uses the required size.
            constexpr size_t kPackPreferredCap = 256u * 1024u;
            size_t run = 0;
            uint64_t prev_end = 0;
            for (int i = 0; i < count; ++i) {
                const auto& p = parts[i];
                if (!p.n) continue;
                if (p.at != prev_end) run = 0;
                run += static_cast<size_t>(std::min<uint64_t>(p.n, kPackPreferredCap - run));
                preferred = (std::max)(preferred, run);
                prev_end = p.at + p.n;
                if (preferred == kPackPreferredCap) break;
            }
        }
        if (!ensure_capacity(direct ? 0 : largest, device, err, growth, preferred)) return false;
        if (!active.load(std::memory_order_acquire) || legacy_published) {
            // Respect earlier legacy-stream writes (e.g. loan boundary scrub) before the batch.
            e = cudaEventRecord(handoff_ev, (cudaStream_t) 0);
            if (e == cudaSuccess) e = cudaStreamWaitEvent(copy_stream, handoff_ev, 0);
            if (e != cudaSuccess) return fail("batch start", e, err);
            legacy_published = false;
        }
        bool borrowed = false;
        const auto reject = [&](const char* where, cudaError_t code) {
            return fail(where, code, err, borrowed);
        };
        for (int i = 0; i < count; ++i) {
            const auto& part = parts[i];
            if (!part.n) continue;
            if (direct) {
                if (dst + part.at == part.p) continue;  // skip redundant self-copy
                size_t run_len = (size_t) part.n;
                if (direct_pack) {
                    while (i + 1 < count) {
                        const auto& next = parts[i + 1];
                        if (!next.n) { ++i; continue; }
                        if (next.at != part.at + run_len || next.p != part.p + run_len) break;
                        run_len += (size_t) next.n;
                        ++i;
                    }
                }
                // Publish the possibly-borrowed range BEFORE calling the
                // runtime; a reported error is not a positive DMA receipt.
                borrowed = true;
                active.store(true, std::memory_order_release);
                e = cudaMemcpyAsync(dst + part.at, part.p, run_len, cudaMemcpyHostToDevice, copy_stream);
                if (e != cudaSuccess) return reject("pinned copy", e);
                continue;
            }
            for (size_t off = 0; off < part.n;) {
                const size_t step = (std::min)((size_t) part.n - off, buf_cap);
                const int b = next_buf;
                uint8_t* slot = aligned + b * buf_cap;
                if (pending[b]) {
                    e = cudaEventSynchronize(buf_ready[b]);
                    if (e != cudaSuccess) return fail("slot reuse", e, err);
                }
                std::memcpy(slot, part.p + off, step);
                size_t queued = step;
                // Consume only whole, immediately adjacent subsequent pieces.
                // Gaps, overlaps, out-of-order writes and capacity boundaries
                // preserve the original ordered DMA sequence. The caller has
                // already checked destination offsets and lengths against cap.
                if (pack && step == part.n - off) {
                    while (i + 1 < count && queued < buf_cap) {
                        const auto& next = parts[i + 1];
                        if (!next.n) { ++i; continue; }
                        if (next.at != part.at + off + queued || next.n > buf_cap - queued) break;
                        std::memcpy(slot + queued, next.p, (size_t) next.n);
                        queued += (size_t) next.n;
                        ++i;
                    }
                }
                active.store(true, std::memory_order_release);
                e = cudaMemcpyAsync(dst + part.at + off, slot, queued, cudaMemcpyHostToDevice, copy_stream);
                if (e != cudaSuccess) return fail("copy", e, err);
                e = cudaEventRecord(buf_ready[b], copy_stream);
                if (e != cudaSuccess) return fail("slot record", e, err);
                pending[b] = true;
                next_buf ^= 1;
                off += step;
            }
        }
        if (end < cap) {
            active.store(true, std::memory_order_release);
            e = cudaMemsetAsync(dst + end, 0, (std::min)(size_t{512}, cap - end), copy_stream);
            if (e != cudaSuccess) return reject("tail clear", e);
        }
        if (direct && (borrowed || end < cap)) {
            e = cudaEventRecord(handoff_ev, copy_stream);
            if (e == cudaSuccess) e = cudaStreamWaitEvent((cudaStream_t) 0, handoff_ev, 0);
            if (e != cudaSuccess) return reject("pinned handoff", e);
            legacy_published = true;
        }
        staged = true;
        return true;
    }

    bool sync_and_handoff(std::string& err, bool* legacy_fenced = nullptr, bool drain_owner = false) {
        if (legacy_fenced) *legacy_fenced = false;
        if (poisoned_.load(std::memory_order_acquire)) {
            err = "UniversalDoubleBufH2D: ring is poisoned after an unfenced pinned DMA failure";
            return false;
        }
        if (!active.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lock(mu);
        if (poisoned_.load(std::memory_order_acquire)) {
            err = "UniversalDoubleBufH2D: ring is poisoned after an unfenced pinned DMA failure";
            return false;
        }
        if (!active.load(std::memory_order_acquire)) return true;
        int device = -1;
        auto e = cudaGetDevice(&device);
        if (e != cudaSuccess) {
            err = std::string("UniversalDoubleBufH2D: current device: ") + cudaGetErrorString(e);
            return false;
        }
        if (owner != device && !drain_owner) return true;
        const OnDevice on(owner == device ? -1 : owner);
        if (owner != device) {
            int current = -1;
            if (cudaGetDevice(&current) != cudaSuccess || current != owner) {
                err = "UniversalDoubleBufH2D: cannot drain on owner device";
                return false;
            }
        }
        // A successful direct pinned submission already published all prior
        // copy-stream work to the legacy stream. New submissions invalidate
        // that publication; failed drains require a fresh handoff as well.
        if (!legacy_published || must_drain) {
            e = cudaEventRecord(handoff_ev, copy_stream);
            if (e == cudaSuccess) e = cudaStreamWaitEvent((cudaStream_t) 0, handoff_ev, 0);
            if (e != cudaSuccess) return fail("handoff", e, err);
        }
        // The legacy fence includes the handoff event and hence every staged
        // copy. Holding mu through it prevents new submissions between the
        // event and clearing pending[]. A separate copy-stream fence is redundant.
        e = cudaStreamSynchronize((cudaStream_t) 0);
        if (e != cudaSuccess) return fail("legacy fence", e, err);
        completed_batch();
        if (legacy_fenced) *legacy_fenced = owner == device;
        return true;
    }
};

inline UniversalDoubleBufH2D& universal_h2d_pool() {
    static UniversalDoubleBufH2D pool;
    return pool;
}
