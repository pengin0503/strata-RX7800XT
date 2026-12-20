// engine/src/prefill/prefill_staging.inl - Stager, PeerPrefill, PinnedUpload, PrefillWarmer, and Prefill::Impl state.
namespace pf_env {
inline int parse_int(const char* v, int fallback) {
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    if (x < (long) std::numeric_limits<int>::min()) return std::numeric_limits<int>::min();
    if (x > (long) std::numeric_limits<int>::max()) return std::numeric_limits<int>::max();
    return (int) x;
}
inline int64_t parse_i64(const char* v, int64_t fallback) {
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long long x = std::strtoll(v, &end, 10);
    return end == v ? fallback : (int64_t) x;
}
inline double parse_double(const char* v, double fallback) {
    if (v == nullptr || v[0] == '\0') return fallback;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    return (end == v || !std::isfinite(x)) ? fallback : x;
}
inline bool cached_bool(std::atomic<int>& cache, const char* name, bool default_val) {
    const int v = cache.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    const bool res = (e == nullptr || e[0] == '\0') ? default_val : (parse_int(e, default_val ? 1 : 0) != 0);
    cache.store(res ? 1 : 0, std::memory_order_release);
    return res;
}
inline bool cached_set(std::atomic<int>& cache, const char* name) {
    const int v = cache.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const bool res = std::getenv(name) != nullptr;
    cache.store(res ? 1 : 0, std::memory_order_release);
    return res;
}
inline bool cached_eq1(std::atomic<int>& cache, const char* name) {
    const int v = cache.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    const bool res = (e != nullptr && e[0] == '1');
    cache.store(res ? 1 : 0, std::memory_order_release);
    return res;
}
inline bool cached_not0(std::atomic<int>& cache, const char* name, bool default_val) {
    const int v = cache.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    const bool res = (e == nullptr || e[0] == '\0') ? default_val : (e[0] != '0');
    cache.store(res ? 1 : 0, std::memory_order_release);
    return res;
}
inline cudaError_t sync_stream_fast(cudaStream_t s) {
    if (!s) return cudaSuccess;
    const cudaError_t q = cudaStreamQuery(s);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(s);
}
}  // namespace pf_env

struct Stager {
    // D-5: the pinned ring's depth (STRATA_STAGER_RING, default 16) - how far the host copies can run ahead of the
    // DMAs of the unpinned experts' blobs
    int kRing = 16;
    // pp-opt: the jobs a thread claims at once (STRATA_STAGER_BATCH; set by init's caller, at most kMaxBatch and kRing)
    static constexpr int kMaxBatch = 32;
    int batch = 1;
    // `from` set: the blob is copied by the source itself (CS-T: a GGUF read in place assembles it from its three
    // role slices; a pointer to it would not live as long as the queue)
    struct Job { const uint8_t* src; size_t bytes; core::ExpertSource* from = nullptr; int32_t l = 0, e = 0; };
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    // layer-major prefill: a job the routing turned out not to need (`skip`) is not read once nobody has claimed it
    std::unique_ptr<std::atomic<char>[]> skipped;
    size_t ready_cap = 0;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one - the expert pool's issue #29 lesson)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    // A worker must never overwrite a host ring slot whose previous DMA may
    // still read it. Keep failed device/event state closed until re-init.
    std::atomic<bool> failed{false};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = 0;
    bool initialized = false;
    bool sleep_wait = false;
    size_t deferred_blob_bytes = 0;
    int deferred_nthreads = 1;

    bool init(size_t blob_bytes, int nthreads, bool defer = false) {
        if (const char* v = env_cfg::stager_ring_raw()) kRing = std::clamp(pf_env::parse_int(v, kRing), 2, 256);
        deferred_blob_bytes = blob_bytes;
        deferred_nthreads = (std::max)(1, nthreads);
        if (defer) return true;
        return ensure_init();
    }
    bool ensure_init() {
        if (initialized) return true;
        if (kRing <= 0 || deferred_blob_bytes == 0) return false;
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize((size_t) kRing);
        auto rollback = [&] {
            for (size_t i = 0; i < dma_done.size(); ++i) {
                if (dma_done[i]) (void) cudaEventDestroy(dma_done[i]);
            }
            for (size_t i = 0; i < buf.size(); ++i) {
                if (buf[i] && i < pinned.size() && pinned[i]) (void) cudaFreeHost(buf[i]);
            }
            dma_done.clear(); dma_done.shrink_to_fit();
            buf.clear(); buf.shrink_to_fit();
            pinned.clear(); pinned.shrink_to_fit();
            pageable.clear(); pageable.shrink_to_fit();
            (void) cudaGetLastError();
        };
        const bool sleep_ev = stager_sleep();
        sleep_wait = sleep_ev;
        const bool force_pg = force_pageable();
        for (int i = 0; i < kRing; ++i) {
            pinned[(size_t) i] = !force_pg && cudaHostAlloc((void**) &buf[(size_t) i], deferred_blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[(size_t) i]) {
                (void) cudaGetLastError();
                pageable[(size_t) i].resize(deferred_blob_bytes);
                buf[(size_t) i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[(size_t) i], sleep_ev ? (cudaEventDisableTiming | cudaEventBlockingSync)
                                                                         : cudaEventDisableTiming) != cudaSuccess) {
                rollback();
                return false;
            }
        }
        if (cudaGetDevice(&device) != cudaSuccess) {
            rollback();
            return false;
        }
        // Dynamically read once per Stager lifetime (zero static env caching).
        const bool keep = pf_env::parse_int(std::getenv("STRATA_AUX_STAGER"), 1) == 0;
        const int n_workers = (std::max)(1, deferred_nthreads);
        threads.reserve((size_t) n_workers);
        for (int t = 0; t < n_workers; ++t)
            threads.emplace_back([this, keep] {
                // --aux-cpus: the copy threads go to the spare CPUs with the other helpers; STRATA_AUX_STAGER=0 leaves them where
                // they were created (a small spare set would then hold all of them: it limits the copy rate of a long read)
                strata::platform::name_this_thread("strata-stage");
                if (keep) strata::aux_cpus::note_owned_thread();
                else strata::aux_cpus::pin_current_thread();
                work();
            });
        initialized = true;
        return true;
    }
    ~Stager() {
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        for (size_t i = 0; i < dma_done.size(); ++i) {
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
        }
        for (size_t i = 0; i < buf.size(); ++i) {
            if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
        }
    }
    void work() {
        if (cudaSetDevice(device) != cudaSuccess) failed.store(true, std::memory_order_release);
        uint32_t seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                // pp-opt: a run of up to `batch` consecutive jobs (batch <= kRing, so the earliest unfinished run
                // never waits for a buffer of its own)
                int k = 1;
                const int want = std::clamp(batch, 1, (std::min)(kMaxBatch, kRing));
                const int j = claim(seen, want, k);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                for (int i = j; i < j + k; ++i) {
                    // The copies run ahead of the DMAs, so most of these threads spend most of a prompt waiting here: sleep
                    // (atomic wait, and a blocking-sync event below), not a yield spin - 32 spinners took every core
                    // (Linux; see stager_sleep for Windows).
                    if (i >= kRing) {   // job i - kRing's DMA from this buffer is queued
#if defined(STRATA_ATOMIC_WAIT)
                        if (sleep_wait)
                            for (int x; (x = issued.load(std::memory_order_acquire)) <= i - kRing;) issued.wait(x);
                        else
#endif
                            while (issued.load(std::memory_order_acquire) <= i - kRing) std::this_thread::yield();
                        // ...and its own copy into the buffer is done: `issued` is a watermark, so a job nobody waits for
                        // (the layer-major prefetch reads experts the routing may skip) can be passed while its thread still
                        // writes the buffer this job is about to fill
                        while (!ready[(size_t) (i - kRing)].load(std::memory_order_acquire)) std::this_thread::yield();
                    }
                    // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                    // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                    // was a ring entry the routing skipped (an event never recorded returns at once).
                    // Non-blocking query fast path avoids blocking sync overhead on already-completed/unrecorded slots.
                    const cudaError_t dq = cudaEventQuery(dma_done[i % kRing]);
                    if (dq == cudaErrorNotReady) {
                        if (cudaEventSynchronize(dma_done[i % kRing]) != cudaSuccess)
                            failed.store(true, std::memory_order_release);
                    } else if (dq != cudaSuccess) {
                        failed.store(true, std::memory_order_release);
                    }
                }
                int32_t rl[kMaxBatch], re[kMaxBatch];
                uint8_t* rd[kMaxBatch];
                size_t nr = 0;
                core::ExpertSource* from = nullptr;
                auto flush_blobs = [&] {
                    if (nr > 0 && !from->copy_blobs(rl, re, rd, nr)) {
                        std::fprintf(stderr, "prefill: the expert source could not copy experts %d.. of layer %d\n", re[0], rl[0]);
                        std::abort();
                    }
                    nr = 0;
                };
                for (int i = j; i < j + k; ++i) {
                    if (failed.load(std::memory_order_acquire) || skipped[(size_t) i].load(std::memory_order_acquire)) continue;   // nothing will read it: no copy
                    const Job& jb = jobs[(size_t) i];
                    if (jb.from == nullptr) {
                        if (jb.bytes > deferred_blob_bytes) {
                            failed.store(true, std::memory_order_release);
                            continue;
                        }
                        if (jb.src && jb.bytes > 0) std::memcpy(buf[i % kRing], jb.src, jb.bytes);
                        continue;
                    }
                    if (nr > 0 && jb.from != from) flush_blobs();
                    from = jb.from;
                    rl[nr] = jb.l; re[nr] = jb.e; rd[nr] = buf[i % kRing]; ++nr;
                }
                flush_blobs();
                for (int i = j; i < j + k; ++i) ready[(size_t) i].store(1, std::memory_order_release);
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    int claim(uint32_t g, int want, int& k) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            k = (std::min)(want, n - j);
            if (head.compare_exchange_weak(cur, cur + (uint64_t) k, std::memory_order_acq_rel, std::memory_order_acquire))
                return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js) {
        if (js.empty()) return;
        if (js.size() > 0xffffu) {
            std::fprintf(stderr, "prefill: stager job count %zu exceeds 65535\n", js.size());
            std::abort();
        }
        if (!initialized && !ensure_init()) {
            std::fprintf(stderr, "prefill: deferred stager init failed\n");
            std::abort();
        }
        std::lock_guard<std::mutex> lk(mu);
        // Swap buffers so persistent caller scratch vectors (e.g. stager_jobs) retain capacity across chunks/turns.
        jobs.swap(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
            skipped.reset(new std::atomic<char>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) {
            ready[i].store(0, std::memory_order_relaxed);
            skipped[i].store(0, std::memory_order_relaxed);
        }
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
    }
    /// Layer-major prefill: job j's bytes are not needed after all (the routing skipped the expert) - a thread that has not
    /// started it yet marks it ready without reading.  Never waited for, so its buffer's content does not matter.
    void skip(int j) { if (j >= 0 && (size_t) j < ready_cap) skipped[(size_t) j].store(1, std::memory_order_release); }
    /// Layer-major prefill, before wait(j): the launching thread stages its jobs in increasing order, so a job below j
    /// it has not issued was skipped and never gets a DMA - the watermark moves to j.  A skipped job is never issued,
    /// so without this a routed job after about a ring's depth of skipped ones waits for `issued` forever.
    void pass(int j) {
        if (issued.load(std::memory_order_relaxed) < j) {
            issued.store(j, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
            issued.notify_all();
#endif
        }
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy).
    const uint8_t* wait(int j) {
        while (!ready[(size_t) j].load(std::memory_order_acquire)) std::this_thread::yield();
        return failed.load(std::memory_order_acquire) ? nullptr : buf[j % kRing];
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    cudaError_t issued_one(int j, cudaStream_t copy) {
        const cudaError_t rc = cudaEventRecord(dma_done[j % kRing], copy);
        if (rc != cudaSuccess) {
            // finish() wakes every worker, even on early return. Drain or
            // quarantine the buffer *before* that happens.
            if (pf_env::sync_stream_fast(copy) != cudaSuccess) failed.store(true, std::memory_order_release);
            return rc;
        }
        issued.store(j + 1, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        return cudaSuccess;
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        head.store((uint64_t) gen << 32, std::memory_order_release);   // n = 0: nothing more to claim
        issued.store(1 << 30, std::memory_order_release);
#if defined(STRATA_ATOMIC_WAIT)
        issued.notify_all();
#endif
        while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    }
};

// multi-GPU: the peer GPU's share of a prompt chunk's experts.  Per MoE layer the primary copies its normed
// activations over P2P, the peer quantizes the rows routed to the experts it holds, runs the same MMQ products the
// primary would (gathered from its own slots), and copies the result rows back into the primary's Dm rows - the rows
// are laid out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    cudaStream_t s = nullptr;
    cudaEvent_t ev_in = nullptr;    // on the primary: the activations and the row tables are ready
    cudaEvent_t ev_done = nullptr;  // on the peer: its rows have landed in the primary's Dm
    // multi-GPU: the result rows go back group by group on a second stream while the next group computes
    cudaStream_t s_out = nullptr;
    static constexpr int kGrpEv = NE / 16 + 2;
    cudaEvent_t ev_grp[kGrpEv] = {};
    bool out_pending = false;       // s_out may still read Dm (the next layer's products wait for it)
    bool out_pipe = true;
    // multi-GPU COMPACT: the peer's per-row buffers hold one GROUP's rows instead of the layer's (a group
    // = up to 16 experts and at most G rows), the result rows double-buffered: ~0.9 GB -> ~0.26 GB on the helper
    // card at 8192-token chunks, and no row cap (every peer-held expert's rows go to the peer).
    // STRATA_PF_PEER_COMPACT=0: the layer-sized buffers (the A/B).
    bool compact = true;
    int64_t G = 0;
    void *Xq_g = nullptr, *Hq_g = nullptr;
    void* fr_xq = nullptr;                // OWN-I8: peer's per-token q8_1 activations (T_max * (N/32) * 36)
    uint8_t* i8_rec = nullptr;            // OWN-I8: device launch record (i8grp::kRecBytes)
    float *GU_g = nullptr, *H_g = nullptr, *Dm_b[2] = {};
    cudaEvent_t ev_dm[2] = {};
    bool dm_live[2] = {};
    std::vector<std::pair<size_t, size_t>> groups;
    // multi-GPU PEER STREAMING: a share of the experts the primary would stream over ITS PCIe link in a
    // big chunk is streamed by the peer over its own link instead (into its own ring) and computed there - it halves
    // the primary's copy load and moves expert work to the card that idles through most of the MoE half.
    // STRATA_PF_PEER_STREAM = the share (0 = off), STRATA_PF_PEER_RING = its ring slots.
    double ps_frac = 0.0;
    int RP = 0;
    std::vector<uint8_t*> pstage;
    std::vector<cudaEvent_t> pcopied, pused;
    std::vector<char> plive;
    cudaStream_t s_cp = nullptr;
    struct PsEntry { int32_t l, e; const uint8_t* blob; };
    std::vector<PsEntry> pseq;            // this chunk's peer-streamed experts, layer by layer in id order
    std::vector<size_t> pseq_start;
    std::vector<char> ps_flag;            // [layer * NE + e]: streamed by the peer in this chunk
    size_t p_issued = 0, pk = 0;
    int64_t ps_experts = 0;
    float *mixed = nullptr, *GU = nullptr, *H = nullptr, *Dm = nullptr;
    void *Xq = nullptr, *Hq = nullptr;
    int32_t *src = nullptr, *bounds = nullptr, *ident = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    std::unique_ptr<mmq::Context> ctx;
    mmq::Context* run_ctx = nullptr;      // the context its products run in: ctx, or a layer split helper stage's
    // Without P2P (a layer split's helper) the activations and the result rows go through MAPPED pinned host buffers: the device that needs them reads them with a copy kernel.  A copy-engine
    // upload would queue behind the expert blobs that device's streams already hold (up to a ring of them, ~70 us
    // each - the grouping tables' reason for mapped memory too), and cudaMemcpyPeerAsync would be staged by the
    // driver.  `back_at` / `back_rows`: the rows this layer sends back.
    bool p2p = true;
    // The row table and the group bounds go the same way: the primary's are pinned for its own device only (or
    // pageable), and a copy from them on the peer's stream would hold up the host until that stream is idle.
    float* host_x = nullptr;              // T x N activations (mapped, portable)
    float* host_rows = nullptr;           // the peer's result rows (mapped, portable)
    int32_t* host_src = nullptr;          // the peer's rows' tokens (mapped, portable)
    int32_t* host_bounds = nullptr;       // its group bounds (mapped, portable)
    size_t host_x_cap = 0, host_rows_cap = 0, host_src_cap = 0;   // elements
    static constexpr size_t kHostBounds = 2 * (NE + NE / 16 + 2) + 64;
    int64_t back_at = 0, back_rows = 0;
    // SUMS (the host route's default, STRATA_PF_PEER_SUMS=0: rows): the peer adds its rows into one weighted sum per
    // token (`sum`, from the routing weights `wk` and each row's routed pair `pair`) and sends that back (`host_sum`,
    // T x N) instead of its rows (rows_peer x N, up to K times more over the primary's link); the primary's combine
    // adds it to its own experts' rows (eddoursul/Strata's second-GPU prompt path, f8de703).
    bool sums = false;
    cudaStream_t x_stream = nullptr;      // primary: the host route's copies beside its compute stream
    cudaEvent_t ev_x = nullptr;
    bool f16 = false;                     // the sums mode's transfers in FP16 (STRATA_PF_PEER_F16=0: FP32)
    // the sums in one launch per group (STRATA_PF_PEER_GATHER=0: per expert): per group [tokens | starts | rows] at
    // adds_at[g], built on the host from the rows' pairs, uploaded once per layer
    bool gather = false;
    int32_t *adds = nullptr, *host_adds = nullptr;
    size_t adds_cap = 0;
    std::vector<size_t> adds_at;
    std::vector<int32_t> ntok, tcur, touched;
    uint16_t *sum16 = nullptr, *host_x16 = nullptr, *host_sum16 = nullptr;
    float *sum = nullptr, *wk = nullptr;
    int32_t* pair = nullptr;
    float *host_w = nullptr, *host_sum = nullptr;
    int32_t* host_pair = nullptr;
    std::vector<int32_t> bounds_host;
    size_t bounds_capacity = 0;   // int32 words on device, including a borrowed helper
    core::PinnedRing up_ring;             // #1996: this device's pageable uploads (bounds, routed rows) go up from pinned slots
    // APR (prism.hadamard): per layer, this device's copy of the down projection's sign vector (nullptr: identity or
    // not folded).  The gate/up input arrives already rotated (the primary sends its rotated copy, m.Xr).
    std::vector<const float*> had_sh;
    std::vector<void*> owned;
    int64_t layers = 0, experts = 0, rows = 0, over_cap = 0;   // stats
    ~PeerPrefill() {
        if (dev < 0) return;
        int prev = 0;
        const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
        if (cudaSetDevice(dev) == cudaSuccess) {
            if (s) (void) pf_env::sync_stream_fast(s);
            if (s_out) (void) pf_env::sync_stream_fast(s_out);
            if (s_cp) (void) pf_env::sync_stream_fast(s_cp);
            ctx.reset();
            up_ring.release();
            for (void* p : owned) (void) cudaFree(p);
            if (ev_done) (void) cudaEventDestroy(ev_done);
            for (cudaEvent_t e : ev_grp) if (e) (void) cudaEventDestroy(e);
            for (cudaEvent_t e : ev_dm) if (e) (void) cudaEventDestroy(e);
            for (cudaEvent_t e : pcopied) if (e) (void) cudaEventDestroy(e);
            for (cudaEvent_t e : pused) if (e) (void) cudaEventDestroy(e);
            if (s_cp) (void) cudaStreamDestroy(s_cp);
            if (s_out) (void) cudaStreamDestroy(s_out);
            if (s) (void) cudaStreamDestroy(s);
        }
        if (have_prev) (void) cudaSetDevice(prev);
        if (ev_in) cudaEventDestroy(ev_in);
        if (x_stream) { (void) pf_env::sync_stream_fast(x_stream); cudaStreamDestroy(x_stream); }
        if (ev_x) cudaEventDestroy(ev_x);
        if (host_x) cudaFreeHost(host_x);
        if (host_rows) cudaFreeHost(host_rows);
        if (host_src) cudaFreeHost(host_src);
        if (host_bounds) cudaFreeHost(host_bounds);
        if (host_w) cudaFreeHost(host_w);
        if (host_sum) cudaFreeHost(host_sum);
        if (host_pair) cudaFreeHost(host_pair);
        if (host_x16) cudaFreeHost(host_x16);
        if (host_sum16) cudaFreeHost(host_sum16);
        if (host_adds) cudaFreeHost(host_adds);
    }
};

// #1712: a chunk's small int32 tables (the QSA step records, the token ids) go up from a pinned buffer.  A cudaMemcpyAsync
// from pageable memory is staged by the runtime; on gfx1100 the first text prompt after a picture one was seen to read stale
// step records that way.  The event holds the next upload back until the last one has left the buffer.  No pinned RAM:
// the copy is made from the caller's memory, as before.
struct PinnedUpload {
    static constexpr int kSlots = 2;
    int32_t* p = nullptr;
    size_t n = 0;
    int n_slots = 0;
    int slot = 0;
    cudaEvent_t ev[kSlots] = {};
    bool armed[kSlots] = {};
    void init(size_t count) {
        if (p || count == 0 || count > SIZE_MAX / sizeof(int32_t) || force_pageable()) return;
        int want_slots = (count <= SIZE_MAX / (sizeof(int32_t) * (size_t) kSlots)) ? kSlots : 1;
        if (want_slots == kSlots &&
            cudaHostAlloc((void**) &p, count * sizeof(int32_t) * (size_t) kSlots, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
            want_slots = 1;
        }
        if (!p && cudaHostAlloc((void**) &p, count * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            p = nullptr;
            return;
        }
        for (int i = 0; i < want_slots; ++i) {
            if (cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                release();
                return;
            }
            armed[i] = false;
        }
        n = count;
        n_slots = want_slots;
        slot = 0;
    }
    bool upload(void* dst, const int32_t* src, size_t count, cudaStream_t s) {
        if (count == 0) return true;
        if (!dst || !src || count > SIZE_MAX / sizeof(int32_t)) return false;
        const size_t bytes = count * sizeof(int32_t);
        if (!p || count > n || n_slots <= 0) return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, s) == cudaSuccess;
        const int cur = slot;
        if (armed[cur]) {
            const cudaError_t q = cudaEventQuery(ev[cur]);
            if (q == cudaErrorNotReady) {
                if (cudaEventSynchronize(ev[cur]) != cudaSuccess) return false;   // the previous upload is out of the buffer
            } else if (q != cudaSuccess) {
                return false;
            }
        }
        int32_t* const dst_host = p + (size_t) cur * n;
        std::memcpy(dst_host, src, bytes);
        if (cudaMemcpyAsync(dst, dst_host, bytes, cudaMemcpyHostToDevice, s) != cudaSuccess) return false;
        if (cudaEventRecord(ev[cur], s) == cudaSuccess) {
            armed[cur] = true;
            slot = (cur + 1) % n_slots;
            return true;
        }
        // Without a fence the next upload would wait on the old generation.
        if (pf_env::sync_stream_fast(s) != cudaSuccess) n = 0;   // quarantine until release
        armed[cur] = false;
        return false;
    }
    void release() {
        for (int i = 0; i < kSlots; ++i) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            ev[i] = nullptr;
            armed[i] = false;
        }
        if (p) cudaFreeHost(p);
        p = nullptr;
        n = 0;
        n_slots = 0;
        slot = 0;
    }
};

// STRATA_PREFILL_WARM=1: chunks below stream_all_min() take the per-layer walk, where each layer's file-tier
// experts are page faults of the stager's few threads (128 KiB of read-ahead each).  This thread hands the source a
// layer's whole list at once (madvise(WILLNEED) - the drive sees one deep queue), and the next layer's list from
// the previous chunk while this layer computes.  Only warms pages: what the stager copies is unchanged.
struct PrefillWarmer {
    core::ExpertSource* src = nullptr;
    struct Job { int64_t layer; std::vector<int64_t> experts; };
    std::deque<Job> queue;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::thread thread;
    std::atomic<int64_t> warmed{0}, dropped{0};

    explicit PrefillWarmer(core::ExpertSource* s) : src(s) {
        thread = std::thread([this] {
            strata::aux_cpus::pin_current_thread();
            for (;;) {
                Job j;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return quit || !queue.empty(); });
                    if (quit) return;
                    j = std::move(queue.front());
                    queue.pop_front();
                }
                if (src) src->warm(j.layer, j.experts.data(), (int64_t) j.experts.size());
                warmed.fetch_add((int64_t) j.experts.size(), std::memory_order_relaxed);
            }
        });
    }
    ~PrefillWarmer() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
    void submit(int64_t layer, std::vector<int64_t> experts) {
        if (experts.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            while (queue.size() >= 4) {   // behind: the oldest layer is done or nearly so
                dropped.fetch_add((int64_t) queue.front().experts.size(), std::memory_order_relaxed);
                queue.pop_front();
            }
            queue.push_back({layer, std::move(experts)});
        }
        cv.notify_one();
    }
};

struct Prefill::Impl {
    const core::WeightTable* wt = nullptr;
    const core::ModelGeometry* g = nullptr;
    core::SessionState* ss = nullptr;
    core::ExpertSource* src = nullptr;
    const core::ExpertCache* cache = nullptr;
    const int32_t* host_res = nullptr;
    int64_t T = 0, T_max = 0;
    bool borrowed = false, borrow_spill = false;
    cudaStream_t cs = nullptr, copy = nullptr;
    Gemm gemm;
    std::vector<void*> owned;
    // chunk buffers
    float *emb = nullptr, *R = nullptr, *xn = nullptr, *lo = nullptr, *gated = nullptr, *inj = nullptr;
    float* grs = nullptr;                    // F-1: the hyper-connection read's row scales (T x 4)
    uint16_t *xn16 = nullptr, *lo16 = nullptr;
    uint16_t* hc_fp16_up = nullptr;           // one Up matrix on cs, only when needed
    float* mixed = nullptr;
    uint16_t *mixed_bf = nullptr, *mixed_h = nullptr;
    bool f16_io = false;   // HIP, STRATA_HIP_PROMPT_F16=1: this stage's 16-bit GEMMs run FP16 in and out (set in init)
    bool xn_f16 = false;   // Turing, BF16 on FP16 tensor cores: xn16 written as the FP16 values the GEMM would convert
    uint16_t *xn16_lo = nullptr, *lo16_lo = nullptr, *mixed_bf_lo = nullptr;   // bf16x2(): the BF16 GEMMs' low parts
    float* bo = nullptr;
    // GDN
    float *qkv = nullptr, *z = nullptr, *ab = nullptr, *gate = nullptr, *beta = nullptr, *hbuf = nullptr, *y = nullptr;
    uint16_t* y_h = nullptr;
    // QSA
    float *Kc = nullptr, *Vc = nullptr, *Qf = nullptr, *q = nullptr, *idx_raw = nullptr, *q_idx = nullptr, *attn = nullptr;
    uint16_t* attn_h = nullptr;
    int32_t* steps_dev = nullptr;
    std::vector<int32_t> steps_host;
    PinnedUpload steps_up;
    int32_t* sel_ids = nullptr;
    float* sel_scores = nullptr;          // score_slab.cells, reused between query tiles
    float* tp_ref_sc = nullptr;           // STRATA_SELECT_TWO_PASS_CHECK=1 when m.attn is too small: today's row and ids
    int32_t* tp_ref_ids = nullptr;
    size_t tp_ref_sc_n = 0, tp_ref_ids_n = 0;
    int64_t sel_batch = 256, max_blocks = 0;
    QsaScoreSlab score_slab;
    float* attn_scratch = nullptr;
    int64_t attn_batch = 32, cap = 0;
    bool kv_paged = false; // do not materialize a full per-layer KV prefix in the prompt arena
    bool kv_strict_pages = false;
    bool kv_strict_pages_reported = false;
    bool kv_causal_group_reported = false;
    // MoE
    float *logits = nullptr, *w = nullptr, *GU = nullptr, *Dm = nullptr, *sgate = nullptr, *sup = nullptr,
          *shared = nullptr, *sg = nullptr;
    int32_t *ids = nullptr, *slot_dev = nullptr, *src_dev = nullptr;
    uint16_t *Xs = nullptr, *Hh = nullptr, *sh_h = nullptr;
    float* Xr = nullptr;   // APR: Hadamard-rotated copy of `mixed` for the MMQ path
    // step 2b (MMQ): the activations quantized per layer, H in FP32 and its group's quantized rows, the identity
    // row map, the group bounds, the group buffers of gathered experts
    void *Xq = nullptr, *Hq = nullptr;
    float* H = nullptr;
    size_t H_bytes = 0;   // H's size (STRATA_PF_P1A: FP16 H rows must fit)
    int32_t *ids_identity = nullptr, *bounds_dev = nullptr;
    uint8_t *grp_gu = nullptr, *grp_d = nullptr;
    float *Xscale = nullptr, *Hscale = nullptr, *grp_tail = nullptr;   // NVFP4: activation scales, expert tails
    float* row_sd = nullptr;          // NVFP4 in MMQ: each Dm row's s_down, applied by the combine as it reads the row
    std::vector<int32_t> bounds_host;
    // STRATA_MMQ_WS=1 (moe_ws.hpp): a layer whose experts are all resident - their byte offsets from the expert cache's
    // base in MMQ order and the CTAs' chunks, built on the host per layer and uploaded with the bounds (the device
    // buffers exist only where ws::mode() != 0; the host copies are the unmapped path's)
    int64_t* xoff_dev = nullptr;
    std::vector<int64_t> xoff_host;
    ws::Chunk* ws_chunks = nullptr;
    std::vector<ws::Chunk> ws_chunks_host;
    // STRATA_PF_GROUP_SCRATCH: per group, its first entry in sub (-1: the group fits the scratch); a sub-range is
    // experts [a, b) of `order` and the offset of its relative bounds in bounds_host / bounds_dev
    struct SubRange { int32_t a, b, rel; };
    std::vector<int32_t> sub_first;
    std::vector<SubRange> sub;
    int64_t group_cap = 0;
    std::unique_ptr<mmq::Context> mmq_ctx;
    std::vector<int32_t> ids_host, slot_host, src_host, cnt, off;
    // set_cpu_pool: a small chunk's CPU experts. The layer's MoE input (T x N, from `mixed`), the rows the pool writes
    // (Dm's tail, in Dm's row order), ones for row_sd (the CPU's rows carry s_down already), all pinned; and the
    // pool's per-token activations and jobs.
    float *cpu_x = nullptr, *cpu_rows = nullptr, *cpu_ones = nullptr;
    size_t cpu_x_n = 0, cpu_rows_n = 0, cpu_ones_n = 0;
    cudaStream_t cpu_x_stream = nullptr;
    cudaEvent_t cpu_x_ready = nullptr, cpu_x_done = nullptr;
    bool cpu_dead = false;   // a pinned buffer of the share could not be had (host memory is short): the GPU does it all
    std::vector<uint8_t> cpu_nact;
    std::vector<kernels::cpu::ActQ> cpu_actq;   // a Q2_0 layer's activations (the pool's Q2_0 kernels read ActQ)
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    // the measured share: running means of the CPU's ms per expert and the GPU's per streamed expert, and the share
    // they balance at (cpu_share_env)
    double cpu_c_ms = 0, cpu_g_ms = 0, cpu_share_now = 0.5;
    cudaEvent_t cpu_ev[2] = {};   // the GPU's expert work of the last CPU-sharing layer, read once the stream is done
    bool cpu_pend = false;
    double pend_cpu_ms = 0;
    int64_t pend_n_cpu = 0, pend_n_gpu = 0;
    // ... and whether sharing pays at all (auto): an eligible layer's wall time per non-resident expert, from before
    // its routing sync to its combine (CUDA events, two sets: a layer's start is recorded before the last one's is
    // read); two adjacent layers of the two arms give a ratio (with / without), and the median of the last
    // CPU_RATIOS decides.  Layers differ up to 8x in that cost, the same in every run, which is why adjacent layers
    // are compared rather than a running mean per arm.
    static constexpr int CPU_RATIOS = 5;
    int64_t cpu_layers = 0;   // the eligible layers so far (the arms' schedule)
    int64_t cpu_first_l = -1;   // the model's first eligible layer: 2x the others' cost in both arms, never read
    cudaEvent_t cpu_wall[4] = {};
    int pend_wall = 0, pend_set = 0, pend_l = 0;   // pend_wall 1: the last eligible layer ran without the share, 2: with
    int64_t pend_wall_n = 0;
    int last_arm = 0, last_l = 0;
    double last_w = 0;
    double cpu_ratio[CPU_RATIOS] = {};
    int cpu_nratio = 0;
    bool cpu_gate = false;   // the median ratio is below 1: the layers that share are the cheaper ones
    // The grouping tables in mapped pinned memory, [ids | slot | src] of T_max * K each, then the MMQ bounds: kernels
    // read and write them in place.  A cudaMemcpyAsync of them queues behind the expert blobs the copy stream already
    // holds (up to `ring` of them, ~70 us each), and the GPU idles meanwhile - measured 4.2 s of a 128K prompt's
    // 70 s at the default ring, 0.7 s with a 16-slot one.  STRATA_GROUP_COPY=1: the copies (the A/B arm).
    int32_t* grp_host = nullptr;
    int32_t* grp_dev = nullptr;          // its device alias
    size_t grp_n = 0, grp_tk = 0;        // int32s allocated; T_max * K (the offset of slot, and of src past it)
    uint16_t* dq_gu[DQ] = {};
    uint16_t* dq_d[DQ] = {};
    // Few-row experts on the FP16 path (fewrows.hpp, STRATA_PF_FEWROWS): fr_xq: the layer's T rows as q8_1 (the grouped
    // kernels' activations); fr_rec: one plan record per expert position of the layer; fr_scr: the grouped kernels' scratch.
    void* fr_xq = nullptr;
    uint8_t* fr_rec = nullptr;
    void* fr_scr = nullptr;
    int64_t fr_xq_rows = 0;
    // OWN-I8 (STRATA_EXPERT_I8=1, native_expert_i8): kI8RecBytes of device memory - the group tables of one launch (blob pointers, row bounds, the
    // group count); the layer's tokens as q8_1 rows live in fr_xq (the same rows the few-row path quantizes), its scratch is the group's GU rows
    uint8_t* i8_rec = nullptr;
    uint8_t* stage_dev[RING_MAX] = {};
    int ring = STAGE;                        // the slots of this layout's ring (ring_slots)
    // THE PROMPT ROOM's resolved counts for this layout (carve): the rule's ring, the room's first slot (past the
    // staging buffers this layout holds), and the lender's slots on top of them.  `ring` is `room_at` + `room` while
    // a roomed prompt runs and `rule` alone otherwise (set_ring_room_active).
    int ring_rule = 0, ring_room = 0, ring_room_at = 0;
    // this layout's GU, H and Xq are the fused path's (moe_bufs' `fused`), so a layer that runs MMQ or the FP16 path may
    // only write stream_all_min() - 1 of its rows into them; fused_layout() keeps the two in step (#583, #954)
    bool fused_bufs = false;
    int64_t tail_req = -1;   // the MMQ tail (tokens) the fused layout was carved for: -1 = stream_all_min() - 1 (start-up, the way back); relayout's `tail`
    std::unique_ptr<Stager> stager;         // the unpinned experts' host copies (step 4)
    std::unique_ptr<PrefillWarmer> warmer;   // STRATA_PREFILL_WARM=1: the per-layer walk's page warming
    std::vector<std::vector<int64_t>> warm_prev;   // per layer: the file-tier experts of the previous chunk
    cudaEvent_t copied[RING_MAX] = {}, used[RING_MAX] = {};
    bool stage_live[RING_MAX] = {};
    // the event that releases each ring slot: its own `used`, or - when an MMQ group is gathered in one launch - the
    // `used` of the last slot gathered with it, recorded once for all of them (a later record only waits longer)
    int used_of[RING_MAX] = {};
    // PLE
    float* ple_emb = nullptr;
    std::vector<float> ple_pageable[2];      // the fallback when no more RAM can be pinned
    float* ple_emb_host[2] = {};             // pinned, double-buffered: the next chunk's rows are read while this
    cudaEvent_t ple_copied[2] = {};          // one runs; the event marks that buffer's upload done
    std::vector<uint32_t> ple_rows[2];
    bool ple_compact[2] = {false, false};    // STRATA_PLE_COMPACT: the pinned buffer holds raw IQ4_NL rows
    uint8_t* ple_raw_dev = nullptr;          // their device copy (cudaMalloc'd, the chunk's 16 rows a token)
    cudaStream_t ple_copy = nullptr;         // STRATA_PLE_COPY_STREAM: the raw rows' upload stream (null: on cs)
    cudaEvent_t ple_raw_free = nullptr;      // cs has dequantized ple_raw_dev: the next chunk's upload may overwrite it
    float* ple_norm = nullptr;
    uint8_t* region = nullptr;               // the attention/MoE scratch region (idle while the PLE block runs)
    uint64_t region_bytes = 0;
    PrefillStats* stats = nullptr;
    // KV streaming: one layer's whole K/V, staged from the host copy per layer and chunk (identity layout)
    strata::kernels::KvHostPools stage;
    int32_t* ident_table = nullptr;
    int64_t ident_pages = 0;  // full-prefix staging image and identity table extent, fixed at init
    cudaStream_t kv_copy = nullptr;
    cudaEvent_t kv_released = nullptr, kv_ready = nullptr;
    // layer split: the device, and the hand-off to the next stage (two pinned chunk buffers, used in turn)
    int device = -1;
    float* hand[2] = {};
    // STRATA_HANDOFF_PIPE: per hand-off buffer, "the chunk's work is done" and one "landed" event per piece
    int hand_pieces = 0;
    cudaEvent_t hand_done[2] = {};
    cudaEvent_t hand_ev[2][kHandPiecesMax] = {};
    cudaEvent_t p2p_ev = nullptr;         // layer split: async NVLink P2P hand-off completion event
    std::unique_ptr<HandWorker> hand_worker;   // STRATA_HANDOFF_PIPE: the next stage's chunks' thread (lazily)
    // C-4: the chunk's token ids on the device, for one batched embedding gather
    int32_t* tok_dev = nullptr;
    std::vector<int32_t> tok_host;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    std::vector<int32_t> swift_embed_hash;   // mode 2 only; reused across chunks
#endif
    PinnedUpload tok_up;
    core::PinnedRing up_ring;                // #1996: every other upload of the prompt path whose host side is pageable
    // APR (prism.hadamard): per layer, this device's copies of the gate/up (n_embd) and down (n_ff) sign vectors
    // (nullptr: identity signs or not folded), resolved once in init so a prompt chunk reads a pointer
    std::vector<const float*> had_sx, had_sh;
    std::unique_ptr<PeerPrefill> pp;         // multi-GPU: the peer GPU's expert share (set_peer)
    // layer split: the next stage's GPU as a stream-only peer (set_stage_helper); its buffers are that stage's own
    // prompt buffers, bound per prompt, and it takes the place of `pp` for a run it helps
    std::unique_ptr<PeerPrefill> help_pp;
    // layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): a super-chunk's state between a layer's attention halves
    // and its experts - device buffers per prompt (lm_prepare / lm_release), pinned host buffers kept
    struct LmBufs {
        int64_t S = 0;                       // tokens of a super-chunk (0: not allocated)
        int32_t* qsa_steps = nullptr;       // immutable for a super-chunk's layer visits
        bool qsa_steps_probe = false;
        QsaRopePair* qsa_rope_angles = nullptr;
        int qsa_rope_mode = -1;
        uint16_t* hc_ffn_up = nullptr;      // second exact compact Up view; attention uses the chunk's existing view
        int hc_up_views_mode = -1;          // explicit 0/1: measure stock restorations or request reuse
        bool r_dev = false;                  // its complete residual arena in VRAM
        int residual_slots_mode = -1;        // compare reusing the existing ping-pong for <=2 sub-chunks
        bool no_residual_host = false;       // matched layout fits permanently in the two existing device slots
        void* dev = nullptr;                 // the one device allocation the pointers below are carved from
        float *mixed = nullptr, *acc = nullptr, *inj = nullptr, *R = nullptr, *w = nullptr;
        uint16_t* mixed_h = nullptr;         // the FFN half's FP16 rows (the FP16 path's inputs, port 2026-10-24)
        uint8_t* xa = nullptr;               // the FFN half's int8 rows per token (fused::quantize_act_native), when a layer's groups run fused
        int32_t *ids = nullptr, *tab = nullptr;
        size_t tab_n = 0;
        float* R_host = nullptr;
        size_t R_host_n = 0;
        int32_t* tab_host = nullptr;
        size_t tab_host_n = 0;
        int32_t* idsw_host = nullptr;
        size_t idsw_host_n = 0;
        int64_t free_mib = 0;                // VRAM free when the buffers were sized (the log line)
        // host mode: the residual rows of two sub-chunks on the device in turn (the chunk's R and R2), so the copy
        // stream uploads the next one and downloads the last one while the compute stream works on this one
        float* R2 = nullptr;
        cudaEvent_t ev_in[2] = {}, ev_done[2] = {}, ev_out[2] = {};
    } lm;
    // Persistent per-run / per-chunk host scratch reused across turns and chunks (zero steady-state heap churn).
    struct StreamEntry { int32_t l, e; const uint8_t* blob; int job; };
    struct RunScratch {
        std::string ple_next_err;
        std::vector<int> tap_slot;
        std::vector<char> on_cpu;
        std::vector<const uint8_t*> cpu_blob;
        std::vector<std::pair<int32_t, int32_t>> cand;
        std::vector<char> on_peer;
        std::vector<int32_t> order_peer_res;
        std::vector<int32_t> fill;
        std::vector<int32_t> order;
        std::vector<int32_t> order_peer;
        std::vector<char> layer_pin;
        std::vector<int> stage_of;
        std::vector<int> job_of;
        std::vector<StreamEntry> seq;
        std::vector<size_t> seq_start;
        std::vector<Stager::Job> stager_jobs;
        std::vector<int64_t> kv_chunk_shape;
        void release_memory() {
            auto drop = [](auto& v) { v.clear(); v.shrink_to_fit(); };
            drop(ple_next_err); drop(tap_slot); drop(on_cpu); drop(cpu_blob);
            drop(cand); drop(on_peer); drop(order_peer_res); drop(fill);
            drop(order); drop(order_peer); drop(layer_pin); drop(stage_of);
            drop(job_of); drop(seq); drop(seq_start); drop(stager_jobs);
            drop(kv_chunk_shape);
        }
    } run_scratch;
};

