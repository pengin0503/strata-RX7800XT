namespace {

// Persistent worker pool for FileExpertSource::prefetch_begin/prefetch_end and fill_many.
// Keeps worker threads alive across layers so Linux thread_local aio_context_t
// (SYS_io_setup(256)) and aligned O_DIRECT bounce buffers in read_direct() are
// initialized once per worker instead of torn down and recreated every layer.
class FetchWorkerPool {
public:
    struct Batch {
        std::function<void()> fn;
        size_t to_claim = 0;
        alignas(64) std::atomic<size_t> remaining{0};
        std::mutex done_mu;
        std::condition_variable done_cv;
    };

    ~FetchWorkerPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    std::shared_ptr<Batch> submit(size_t count, std::function<void()> fn) {
        if (count == 0) return nullptr;
        auto b = std::make_shared<Batch>();
        b->fn = std::move(fn);
        b->to_claim = count;
        b->remaining.store(count, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu_);
            ensure_workers_locked(count);
            queue_.push_back(b);
        }
        if (count == 1) cv_.notify_one();
        else cv_.notify_all();
        return b;
    }

    static void wait(const std::shared_ptr<Batch>& b) {
        if (!b) return;
        if (b->remaining.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> lk(b->done_mu);
        b->done_cv.wait(lk, [&] { return b->remaining.load(std::memory_order_acquire) == 0; });
    }

    void start_async(const FileExpertSource* owner, size_t count, std::function<void()> fn) {
        auto b = submit(count, std::move(fn));
        std::lock_guard<std::mutex> lk(async_mu_);
        for (auto& kv : active_async_) {
            if (kv.first == owner) { kv.second = std::move(b); return; }
        }
        active_async_.emplace_back(owner, std::move(b));
        has_async_.store(true, std::memory_order_release);
    }

    bool wait_async(const FileExpertSource* owner) {
        if (!has_async_.load(std::memory_order_acquire)) return false;
        std::shared_ptr<Batch> b;
        {
            std::lock_guard<std::mutex> lk(async_mu_);
            for (auto it = active_async_.begin(); it != active_async_.end(); ++it) {
                if (it->first == owner) {
                    b = std::move(it->second);
                    active_async_.erase(it);
                    if (active_async_.empty()) has_async_.store(false, std::memory_order_release);
                    break;
                }
            }
        }
        if (!b) return false;
        wait(b);
        return true;
    }

private:
    void ensure_workers_locked(size_t need) {
        const size_t target = std::min<size_t>(need, 64);
        while (workers_.size() < target) {
            workers_.emplace_back([this] { worker_loop(); });
        }
    }

    void worker_loop() {
        for (;;) {
            std::shared_ptr<Batch> b;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this] { return quit_ || !queue_.empty(); });
                if (quit_ && queue_.empty()) return;
                b = queue_.front();
                if (--b->to_claim == 0) queue_.pop_front();
            }
            struct DoneGuard {
                Batch* b;
                ~DoneGuard() {
                    if (b->remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(b->done_mu);
                        b->done_cv.notify_all();
                    }
                }
            } done_guard{b.get()};
            b->fn();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Batch>> queue_;
    std::vector<std::thread> workers_;
    bool quit_ = false;

    std::mutex async_mu_;
    std::vector<std::pair<const FileExpertSource*, std::shared_ptr<Batch>>> active_async_;
    std::atomic<bool> has_async_{false};
};

FetchWorkerPool& fetch_worker_pool() {
    static FetchWorkerPool pool;
    return pool;
}

}  // namespace

void FileExpertSource::prefetch(int64_t layer, const int64_t* experts, int64_t n) {
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // hand the layer's uncached blobs to the workers and go on: the kernels
        for (int64_t i = 0; i < n; ++i) {          // that reach one before it lands wait on its pages, the rest compute
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (pf_mark_ && pf_mark_[index].exchange(0, std::memory_order_relaxed)) {   // 149-prefetch: read ahead, now asked for
                io_pf_used_.fetch_add(1, std::memory_order_relaxed);
                io_pf_used_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
            }
            if (complement_ready_ && resident_blob(index) != nullptr) continue;
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            if (cached_bytes(layer, e, total, false) >= total) continue;
            io_pf_demand_.fetch_add(1, std::memory_order_relaxed);
            io_enqueue(layer, e);
        }
        return;
    }
    thread_local std::vector<Fill> todo;
    todo.clear();
    const auto t0 = std::chrono::steady_clock::now();
    claim_todo(layer, experts, n, todo, nullptr);
    fill_many(todo);
    if (io_pf_ && !todo.empty()) {
        io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
}

void FileExpertSource::claim_todo(int64_t layer, const int64_t* experts, int64_t n, std::vector<Fill>& todo, uint8_t* pending,
                                  bool zc) {
    // 149-cold mode 3: the GGUF in place, mapped and buffered: an expert the page cache holds whole is computed from
    // the mapping (its three tensors' rows), not assembled into a stage buffer first.  Decided here, before the lock.
    zc_keys_.clear();
    thread_local std::vector<char> zc_ok;
    zc_ok.clear();
    if (zc && !role_ptr_.empty() && !unmapped_ && direct_.empty() && strata::kernels::cpu::expert_layout().native &&
        strata::kernels::cpu::expert_layout().fmt[(size_t) layer].tail_off == 0) {
        zc_ok.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy: no residency query
            if (!override_.empty() && override_[index] != nullptr) continue;
            uint64_t total = 0;
            const uint64_t c = cached_bytes(layer, e, total, true);
            zc_ok[(size_t) i] = total > 0 && c >= total ? 1 : 0;   // no residency query (not Linux): never
        }
    }
    // experts.bin with io prefetch: a blob whose pages are cached is handed out as the mapping (io_blob); only the
    // uncached ones are read here, together, on the fetch threads
    const bool only_uncached = io_pf_ && role_ptr_.empty() && direct_.empty();
    thread_local std::vector<char> cold;
    cold.clear();
    if (only_uncached) {
        cold.assign((size_t) n, 0);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            uint64_t total = 0;
            cold[(size_t) i] = cached_bytes(layer, e, total, false) < total ? 1 : 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < n; ++i) {
            const int64_t e = experts[i];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) e;
            if (complement_ready_ && resident_blob(index) != nullptr)
                continue;                                     // in the RAM copy
            if (!override_.empty() && override_[index] != nullptr) continue;
            if (only_uncached && !cold[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) continue;
            if (!zc_ok.empty() && zc_ok[(size_t) i] && stage_of_.find(layer * n_expert_ + e) == stage_of_.end()) {
                zc_keys_.push_back(layer * n_expert_ + e);   // read from the mapping by the kernels themselves
                continue;
            }
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(layer * n_expert_ + e, v, fill) && fill) {
                todo.push_back({v, layer, e, stage_buf_[v].get()});
                if (pending != nullptr) pending[i] = 1;
                if (warm_stamp_) {
                    const uint32_t s = warm_stamp_[index].load(std::memory_order_relaxed);
                    if (s != 0 && (uint64_t) s + 3 >= epoch_ + 1) warm_hits_.fetch_add(1, std::memory_order_relaxed);
                }
            } else if (pending != nullptr && fill == false) {
                // being filled by another thread (a read ahead, the adaptive tier): not ready yet either
                const auto it = stage_of_.find(layer * n_expert_ + e);
                if (it != stage_of_.end() && stage_busy_[it->second]) pending[i] = 1;
            }
        }
    }
}

// 149-cold STRATA_COLD_OVERLAP=1: the claimed blobs are read on background threads (the decode thread computes the
// ready experts meanwhile); the same reads as fill_many, on as many threads, each blob published as it lands.
int64_t FileExpertSource::prefetch_begin(int64_t layer, const int64_t* experts, int64_t n, uint8_t* pending) {
    for (int64_t i = 0; i < n; ++i) pending[i] = 0;
    if (!staged() || n <= 0 || layer < 0 || layer >= n_layers_) return 0;
    if (io_fill_ && io_pf_ && direct_.empty()) {   // the page-fill mode: nothing is staged here, the kernels wait on pages
        prefetch(layer, experts, n);
        return 0;
    }
    prefetch_end();
    async_todo_.clear();
    async_fill_us_ = 0;
    const int mode_env = [] {   // as the dispatch reads it (0.2.0: unset = 4 for the GGUF read in place on Linux)
        const char* v = std::getenv("STRATA_COLD_OVERLAP");
        return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v);
    }();
    const int mode = mode_env >= 0 ? mode_env : (linux_file_defaults() ? 4 : 0);
    claim_todo(layer, experts, n, async_todo_, pending, mode >= 3);
    if (mode == 4) {   // zero-copy only: the blobs that must be read are read here, as `prefetch` reads them
        if (!async_todo_.empty()) {
            const auto t0 = std::chrono::steady_clock::now();
            fill_many(async_todo_);
            if (io_pf_) {
                io_crit_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                      std::memory_order_relaxed);
                io_crit_n_.fetch_add(1, std::memory_order_relaxed);
            }
            async_todo_.clear();
        }
        for (int64_t i = 0; i < n; ++i) pending[i] = 0;   // one another thread still fills: `blob` waits for it
        return 0;
    }
    int64_t np = 0;
    for (int64_t i = 0; i < n; ++i) np += pending[i] ? 1 : 0;
    if (async_todo_.empty()) return np;
    async_t0_ = std::chrono::steady_clock::now();
    async_next_.store(0, std::memory_order_relaxed);
    async_end_ns_.store(0, std::memory_order_relaxed);
    const bool direct = !direct_.empty();
    const bool dec = tl_decode;
    auto work = [this, direct, dec] {
        tl_decode = dec;
        const std::vector<Fill>& todo = async_todo_;
        if (direct) {
            for (size_t at; (at = async_next_.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                if (ok)
                    for (size_t j = at; j < at + k; ++j) verify_blob(todo[j].layer, todo[j].e, todo[j].dst);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        } else {
            for (size_t i; (i = async_next_.fetch_add(1)) < todo.size();)
                (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
        }
        const int64_t ns = (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - async_t0_).count();
        int64_t cur = async_end_ns_.load(std::memory_order_relaxed);
        while (ns > cur && !async_end_ns_.compare_exchange_weak(cur, ns, std::memory_order_relaxed)) {}
    };
    const size_t nt = direct ? std::min<size_t>(4, (async_todo_.size() + 15) / 16)
                             : std::min<size_t>(async_todo_.size(), (size_t) std::max(1, fetch_threads_));
    fetch_worker_pool().start_async(this, nt, std::move(work));
    return np;
}

int64_t FileExpertSource::wait_landed(int64_t layer, const int64_t* experts, int64_t n, uint8_t* state) {
    std::unique_lock<std::mutex> lk(stage_mu_);
    int64_t got = 0;
    stage_cv_.wait(lk, [&] {
        bool left = false;
        for (int64_t i = 0; i < n; ++i) {
            if (state[i] != 1) continue;
            const auto it = stage_of_.find(layer * n_expert_ + experts[i]);
            // published (or failed: then `blob` reads it again on this thread, as before)
            if (it == stage_of_.end() || !stage_busy_[it->second]) { state[i] = 2; ++got; }
            else left = true;
        }
        return got > 0 || !left;
    });
    return got;
}

bool FileExpertSource::zc_roles(int64_t layer, int64_t expert, const uint8_t** p) {
    if (zc_keys_.empty()) return false;
    const int64_t key = layer * n_expert_ + expert;
    if (std::find(zc_keys_.begin(), zc_keys_.end(), key) == zc_keys_.end()) return false;
    for (int r = 0; r < 3; ++r) {
        const size_t i = (size_t) (3 * layer + r);
        p[r] = role_ptr_[i] + (size_t) ((uint64_t) expert * role_bytes_[i]);
    }
    file_read_bytes_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (complement_ready_) file_reads_.fetch_add(1, std::memory_order_relaxed);
    reads_.fetch_add(1, std::memory_order_relaxed);
    if (io_stats_) io_cached_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    if (gate_on_ && tl_decode) gate_c_.fetch_add(layer_blob_bytes_[(size_t) layer], std::memory_order_relaxed);
    return true;
}

void FileExpertSource::prefetch_end() {
    if (!fetch_worker_pool().wait_async(this)) return;
    async_fill_us_ = (double) async_end_ns_.load(std::memory_order_relaxed) / 1e3;
    if (io_pf_ && !async_todo_.empty()) {   // the reads' wall time, as the synchronous fill counts it
        io_crit_us_.fetch_add((uint64_t) async_fill_us_, std::memory_order_relaxed);
        io_crit_n_.fetch_add(1, std::memory_order_relaxed);
    }
    async_todo_.clear();
}

void FileExpertSource::prefetch_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) {
    if (direct_.empty() || pairs == nullptr || n <= 0) return;   // unbuffered only: the mapped fill stays as it was
    thread_local std::vector<Fill> todo;
    todo.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (int64_t i = 0; i < std::min<int64_t>(n, 64); ++i) {
            const int64_t l = pairs[i].first, e = pairs[i].second;
            if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
            size_t v = 0;
            bool fill = false;
            if (!claim_stage(l * n_expert_ + e, v, fill) && fill) todo.push_back({v, l, e, stage_buf_[v].get()});
        }
    }
    fill_many(todo);
}

bool FileExpertSource::advise_pairs(const std::pair<int32_t, int32_t>* pairs, int64_t n) const {
    if (base_ == nullptr || unmapped_ || !direct_.empty() || !strata::platform::read_ahead_enabled()) return false;
#if defined(__linux__)
    if (pairs == nullptr || n <= 0) return true;
    static const uintptr_t pg = [] {
        const long s = sysconf(_SC_PAGESIZE);
        return s > 0 ? (uintptr_t) s : (uintptr_t) 4096;
    }();
    constexpr uintptr_t kMergeGap = 64ull << 10;
    thread_local std::vector<std::pair<uintptr_t, uintptr_t>> spans;
    spans.clear();
    spans.reserve((size_t) n * (role_ptr_.empty() ? 1u : 3u));
    for (int64_t i = 0; i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e)) {
                const uint64_t len = layer_blob_bytes_[(size_t) l];
                if (len > 0) {
                    const uintptr_t p = (uintptr_t) b;
                    if (p <= std::numeric_limits<uintptr_t>::max() - (pg - 1) && len <= (uint64_t) (std::numeric_limits<uintptr_t>::max() - (pg - 1) - p)) {
                        const uintptr_t a0 = p & ~(pg - 1);
                        const uintptr_t a1 = (p + (uintptr_t) len + pg - 1) & ~(pg - 1);
                        if (a1 > a0) spans.emplace_back(a0, a1);
                    }
                }
            }
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            const uint64_t len = role_bytes_[k];
            if (len == 0) continue;
            const uintptr_t p = (uintptr_t) (role_ptr_[k] + (size_t) ((uint64_t) e * len));
            if (p <= std::numeric_limits<uintptr_t>::max() - (pg - 1) && len <= (uint64_t) (std::numeric_limits<uintptr_t>::max() - (pg - 1) - p)) {
                const uintptr_t a0 = p & ~(pg - 1);
                const uintptr_t a1 = (p + (uintptr_t) len + pg - 1) & ~(pg - 1);
                if (a1 > a0) spans.emplace_back(a0, a1);
            }
        }
    }
    if (!spans.empty()) {
        std::sort(spans.begin(), spans.end());
        uintptr_t cur_a0 = spans[0].first;
        uintptr_t cur_a1 = spans[0].second;
        for (size_t i = 1; i < spans.size(); ++i) {
            if (spans[i].first <= cur_a1 || spans[i].first - cur_a1 <= kMergeGap) {
                if (spans[i].second > cur_a1) cur_a1 = spans[i].second;
            } else {
                (void) madvise((void*) cur_a0, (size_t) (cur_a1 - cur_a0), MADV_WILLNEED);
                cur_a0 = spans[i].first;
                cur_a1 = spans[i].second;
            }
        }
        (void) madvise((void*) cur_a0, (size_t) (cur_a1 - cur_a0), MADV_WILLNEED);
    }
    return true;
#else
    for (int64_t i = 0; pairs != nullptr && i < n; ++i) {
        const int64_t l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || e < 0 || l >= n_layers_ || e >= n_expert_) continue;
        if (role_ptr_.empty()) {   // experts.bin: the blob is one contiguous range
            if (const uint8_t* b = mapped_blob(l, e)) strata::platform::advise_willneed(b, layer_blob_bytes_[(size_t) l]);
            continue;
        }
        for (int r = 0; r < 3; ++r) {
            const size_t k = (size_t) (3 * l + r);
            strata::platform::advise_willneed(role_ptr_[k] + (size_t) ((uint64_t) e * role_bytes_[k]), role_bytes_[k]);
        }
    }
    return true;
#endif
}

void FileExpertSource::fill_many(const std::vector<Fill>& todo) {
    if (todo.empty()) return;
    if (!direct_.empty()) {
        // #286: overlapped batches - every role window of 16 blobs in flight at once; a big batch (the profile
        // fill) on up to 4 threads, a decode layer's few misses on this one
        std::atomic<size_t> next{0};
        auto work = [&] {
            for (size_t at; (at = next.fetch_add(16)) < todo.size();) {
                const size_t k = std::min<size_t>(16, todo.size() - at);
                const auto t0 = std::chrono::steady_clock::now();
                const bool ok = read_direct(todo.data() + at, k);
                if (ok)
                    for (size_t j = at; j < at + k; ++j) verify_blob(todo[j].layer, todo[j].e, todo[j].dst);
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                for (size_t i = at; i < at + k; ++i) {
                    const Fill& f = todo[i];
                    // a failed batch: each blob again on its own (copy_from_files falls back to the mapping)
                    if (ok) publish_stage(f.v, f.layer, true, us / (double) k);
                    else (void) fill_stage(f.v, f.layer, f.e, f.dst);
                }
            }
        };
        const size_t nt = std::min<size_t>(4, (todo.size() + 15) / 16);
        if (nt > 1) {
            auto batch = fetch_worker_pool().submit(nt - 1, work);
            work();
            FetchWorkerPool::wait(batch);
        } else {
            work();
        }
        return;
    }
#if defined(_WIN32)
    // One PrefetchVirtualMemory call for every slice about to be copied: the memory manager reads them in large
    // requests, all queued at once, where the copies' page faults would read a few clusters each.  The copies below
    // then find the pages resident (or in flight).  STRATA_FETCH_PVM=0 is the A/B arm.
    {
        using Pvm = BOOL(WINAPI*)(HANDLE, ULONG_PTR, PWIN32_MEMORY_RANGE_ENTRY, ULONG);
        static const Pvm pvm = [] {
            const char* v = std::getenv("STRATA_FETCH_PVM");
            if (v != nullptr && std::atoi(v) == 0) return (Pvm) nullptr;
            return (Pvm) (void*) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory");
        }();
        if (pvm != nullptr) {
            std::vector<WIN32_MEMORY_RANGE_ENTRY> ranges;
            ranges.reserve(todo.size() * 3);
            for (const Fill& f : todo)
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * f.layer + r);
                    ranges.push_back({(PVOID) (role_ptr_[i] + (size_t) ((uint64_t) f.e * role_bytes_[i])),
                                      (SIZE_T) role_bytes_[i]});
                }
            (void) pvm(GetCurrentProcess(), (ULONG_PTR) ranges.size(), ranges.data(), 0);
        }
    }
#else
    // Linux/POSIX parity with Windows PrefetchVirtualMemory: coalesce page-aligned slices and advise MADV_WILLNEED
    // so the kernel queues large contiguous readahead before the worker threads touch the mapped pages.
    if (!unmapped_) {
        const bool madv_on = [] {
            const char* v = std::getenv("STRATA_FETCH_PVM");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (madv_on) {
            static const uintptr_t pg = [] {
                const long s = sysconf(_SC_PAGESIZE);
                return s > 0 ? (uintptr_t) s : (uintptr_t) 4096;
            }();
            thread_local std::vector<std::pair<uintptr_t, uintptr_t>> slices;
            slices.clear();
            if (!role_ptr_.empty()) {
                slices.reserve(todo.size() * 3);
                for (const Fill& f : todo) {
                    for (int r = 0; r < 3; ++r) {
                        const size_t i = (size_t) (3 * f.layer + r);
                        const uint64_t len = role_bytes_[i];
                        if (len == 0) continue;
                        const uintptr_t p = (uintptr_t) (role_ptr_[i] + (size_t) ((uint64_t) f.e * len));
                        if (p <= std::numeric_limits<uintptr_t>::max() - (pg - 1) && len <= (uint64_t) (std::numeric_limits<uintptr_t>::max() - (pg - 1) - p)) {
                            const uintptr_t a0 = p & ~(pg - 1);
                            const uintptr_t a1 = (p + (uintptr_t) len + pg - 1) & ~(pg - 1);
                            if (a1 > a0) slices.emplace_back(a0, a1);
                        }
                    }
                }
            } else if (base_ != nullptr) {
                slices.reserve(todo.size());
                for (const Fill& f : todo) {
                    const uint8_t* ptr = mapped_blob(f.layer, f.e);
                    if (ptr == nullptr) continue;
                    const uint64_t len = layer_blob_bytes_[(size_t) f.layer];
                    if (len == 0) continue;
                    const uintptr_t p = (uintptr_t) ptr;
                    if (p <= std::numeric_limits<uintptr_t>::max() - (pg - 1) && len <= (uint64_t) (std::numeric_limits<uintptr_t>::max() - (pg - 1) - p)) {
                        const uintptr_t a0 = p & ~(pg - 1);
                        const uintptr_t a1 = (p + (uintptr_t) len + pg - 1) & ~(pg - 1);
                        if (a1 > a0) slices.emplace_back(a0, a1);
                    }
                }
            }
            if (!slices.empty()) {
                constexpr uintptr_t kMergeGap = 64ull << 10;
                std::sort(slices.begin(), slices.end());
                uintptr_t cur_a0 = slices[0].first;
                uintptr_t cur_a1 = slices[0].second;
                for (size_t i = 1; i < slices.size(); ++i) {
                    if (slices[i].first <= cur_a1 || slices[i].first - cur_a1 <= kMergeGap) {
                        if (slices[i].second > cur_a1) cur_a1 = slices[i].second;
                    } else {
                        (void) madvise((void*) cur_a0, (size_t) (cur_a1 - cur_a0), MADV_WILLNEED);
                        cur_a0 = slices[i].first;
                        cur_a1 = slices[i].second;
                    }
                }
                (void) madvise((void*) cur_a0, (size_t) (cur_a1 - cur_a0), MADV_WILLNEED);
            }
        }
    }
#endif
    // the page faults of a mapped read are one outstanding request each: several threads keep the SSD's queue full
    std::atomic<size_t> next{0};
    const bool dec = tl_decode;
    auto work = [&] {
        tl_decode = dec;
        for (size_t i; (i = next.fetch_add(1)) < todo.size();)
            (void) fill_stage(todo[i].v, todo[i].layer, todo[i].e, todo[i].dst);
    };
    const size_t nt = std::min<size_t>(todo.size(), (size_t) std::max(1, fetch_threads_));
    if (nt > 1) {
        auto batch = fetch_worker_pool().submit(nt - 1, work);
        work();
        FetchWorkerPool::wait(batch);
    } else {
        work();
    }
}

uint64_t FileExpertSource::expert_bytes() const {
    uint64_t total = 0;
    for (uint64_t b : layer_blob_bytes_) total += b * (uint64_t) n_expert_;
    return total;
}

bool FileExpertSource::open_direct(std::string& why) {
#if defined(_WIN32)
    direct_sector_ = 4096;
    for (const std::string& path : paths_) {
        const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::vector<wchar_t> w((size_t) (wide > 0 ? wide : 1), L'\0');
        if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), wide);
        HANDLE h = CreateFileW(w.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            why += "; cannot open " + path + " unbuffered (error " + std::to_string((unsigned long long) GetLastError()) +
                   "), read through the file cache";
            for (void* d : direct_) CloseHandle((HANDLE) d);
            direct_.clear();
            return false;
        }
        FILE_STORAGE_INFO fsi{};
        if (GetFileInformationByHandleEx(h, FileStorageInfo, &fsi, sizeof(fsi))) {
            uint64_t need = std::max<uint64_t>({4096ull, fsi.LogicalBytesPerSector, fsi.PhysicalBytesPerSectorForAtomicity});
            if (need > (1ull << 20)) need = (1ull << 20);
            uint64_t p2 = 4096ull;
            while (p2 < need) p2 <<= 1;
            direct_sector_ = std::max(direct_sector_, p2);
        }
        direct_.push_back(h);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#elif defined(__linux__)
    // O_DIRECT: the reads bypass the page cache, as FILE_FLAG_NO_BUFFERING does (4 KiB-aligned windows, read_direct)
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why += "; cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + "), read through the file cache";
            for (void* d : direct_) close_direct(d);
            direct_.clear();
            return false;
        }
        direct_.push_back((void*) (intptr_t) fd);
    }
    if (role_ptr_.empty()) {   // experts.bin: blob() now assembles into the stage buffers, sized for the largest blob
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    return true;
#else
    (void) why;
    return false;
#endif
}

bool FileExpertSource::open_prompt_direct(std::string& why) {
#if defined(__linux__)
    if (base_ == nullptr || paths_.empty()) { why = "no expert files open"; return false; }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    if (!pdirect_.empty()) return true;
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (fd < 0) {
            why = "cannot open " + path + " with O_DIRECT (" + std::strerror(errno) + ")";
            for (void* d : pdirect_) close_direct(d);
            pdirect_.clear();
            return false;
        }
        pdirect_.push_back((void*) (intptr_t) fd);
    }
    return true;
#else
    why = "Linux only (NTFS serves unbuffered reads of a mapped file one at a time)";
    return false;
#endif
}

bool FileExpertSource::set_unbuffered(uint64_t ram_bytes, std::string& why, bool force) {
#if defined(_WIN32) || defined(__linux__)
    if (base_ == nullptr || paths_.empty() || !direct_.empty()) {
        why = !direct_.empty() ? "already unbuffered" : "no expert files open";
        return !direct_.empty();
    }
    if (force) {
        if (!open_direct(why)) return false;
        why = "--ssd-experts / bounded GPU+SSD or CPU+SSD direct NVMe streaming";
        return true;
    }
    // #577: the file tier reads the experts outside the RAM copy, not every byte of the shards (dense weights, the
    // PLE table), and the copy holds at most every expert - the budget asked for can be more than that
    const uint64_t experts = expert_bytes();
    const uint64_t arena = std::min(ram_bytes, experts);
    if (!file_tier_unbuffered(paths_, arena, experts - arena, why)) return false;
    return open_direct(why);
#else
    (void) ram_bytes;
    (void) force;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::recheck_unbuffered(std::string& why) {
#if defined(_WIN32) || defined(__linux__)
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return !direct_.empty();
    }
    if (base_ == nullptr || paths_.empty()) {
        why = "no expert files open";
        return false;
    }
    // #577: the RAM copy is built (and already out of the available RAM), so what the file cache would have to keep
    // is exactly the experts outside it - the GPU cache's (refilled after a prompt borrowed their slots) and the
    // ones neither holds
    const uint64_t experts = expert_bytes();
    const uint64_t read = experts > complement_bytes_ ? experts - complement_bytes_ : 0;
    std::string w;
    const bool ub = file_tier_unbuffered(paths_, 0, read, w);
    char head[96];
    std::snprintf(head, sizeof head, "re-checked with the RAM copy built (%.2f GiB): ",
                  (double) complement_bytes_ / 1073741824.0);
    why = head + w;
    if (ub == !direct_.empty()) return ub;
    if (ub) return open_direct(why);
#if defined(_WIN32)
    // If drop_mapping_verified closed the view early so startup fills ran at unmapped NVMe speed, remap before closing direct_.
    if (unmapped_) {
        std::string remap_why;
        if (!map_view(remap_why)) {
            why += " (stays unbuffered: " + remap_why + ")";
            return true;
        }
    }
#endif
    // through the file cache after all: the mapped reads take over (staged() stays true for the GGUF in place)
    for (void* d : direct_) close_direct(d);
    direct_.clear();
#if defined(__linux__)
    // Multi-hundred-KiB contiguous expert blobs benefit from doubled Linux sequential readahead on buffered fds.
    if (!maps_.empty()) {
        for (const Map& m : maps_)
            if (!m.closed && m.fd >= 0) (void) posix_fadvise(m.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    } else if (fd_ >= 0) {
        (void) posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
#endif
    return false;
#else
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

bool FileExpertSource::drop_mapping(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (!role_ptr_.empty() || !maps_.empty()) {
        // the GGUF in place: nothing in the engine reads the shards through these views any more (the token embedding is
        // copied into pinned host memory at load, the dense weights and the head into VRAM, the PLE table has its own
        // reader), so every shard goes: with one mapped, NTFS runs the unbuffered reads of that file one at a time
        if (unmapped_) { why = "already closed"; return true; }
        for (Map& m : maps_) {
            if (m.closed) continue;
            if (m.base != nullptr && !UnmapViewOfFile((LPCVOID) m.base)) { why = "UnmapViewOfFile failed"; return false; }
            m.closed = true;   // m.base stays: the read offsets are taken from it
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
        unmapped_ = true;
        char note[160];
        std::snprintf(note, sizeof note, "%zu GGUF shard%s unmapped; every expert outside RAM and VRAM is read unbuffered",
                      maps_.size(), maps_.size() == 1 ? "" : "s");
        why = note;
        return true;
    }
    if (base_ == nullptr || unmapped_) { why = base_ == nullptr ? "not open" : "already closed"; return unmapped_; }
    if (!UnmapViewOfFile((LPCVOID) base_)) { why = "UnmapViewOfFile failed"; return false; }
    unmapped_ = true;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    mapping_ = nullptr;
    // the cached handle too: only the unbuffered handles (direct_) read the file from here on
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    file_ = nullptr;
    why = "every expert outside RAM and VRAM is read unbuffered";
    return true;
#else
    // Linux's page cache has no such lock: only the tests close the GGUF views (STRATA_TEST_UNMAP_GGUF=1), to run the
    // unmapped path the Windows file tier takes
    const char* t = std::getenv("STRATA_TEST_UNMAP_GGUF");
    if (t == nullptr || t[0] == '\0' || std::atoi(t) == 0 || role_ptr_.empty()) { why = "not Windows"; return false; }
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    for (Map& m : maps_) {
        if (m.closed) continue;
        if (m.base != nullptr && munmap((void*) m.base, (size_t) m.bytes) != 0) { why = "munmap failed"; return false; }
        m.closed = true;
        if (m.fd >= 0) ::close(m.fd);
        m.fd = -1;
    }
    unmapped_ = true;
    why = std::to_string(maps_.size()) + " GGUF shard(s) unmapped (STRATA_TEST_UNMAP_GGUF); every expert outside RAM and VRAM is read unbuffered";
    return true;
#endif
}

uint64_t FileExpertSource::drop_cached_pages(const std::function<bool(int64_t, int64_t)>& keep) {
#if defined(__linux__)
    if (unmapped_) return 0;
    const long ps = sysconf(_SC_PAGESIZE);
    const uint64_t page = ps > 0 ? (uint64_t) ps : 4096ull;
    struct DropSpan {
        int fd;
        uint64_t a;
        uint64_t b;
        uint64_t foff;
    };
    thread_local std::vector<DropSpan> spans;
    spans.clear();
    // the whole pages of [p, p + n): a page that also holds a neighbouring blob stays (that neighbour may be kept)
    auto enqueue = [&](const uint8_t* p, uint64_t n, int fd, uint64_t off) {
        if (p == nullptr || n == 0) return;
        const uint64_t base_addr = (uint64_t) (uintptr_t) p;
        if (base_addr > std::numeric_limits<uint64_t>::max() - (page - 1) ||
            n > std::numeric_limits<uint64_t>::max() - base_addr) return;
        const uint64_t a = (base_addr + page - 1) & ~(page - 1);
        const uint64_t b = (base_addr + n) & ~(page - 1);
        if (b <= a) return;
        spans.push_back({fd, a, b, off + (a - base_addr)});
    };
    for (int64_t l = 0; l < n_layers_; ++l)
        for (int64_t e = 0; e < n_expert_; ++e) {
            if (keep && keep(l, e)) continue;
            if (!role_ptr_.empty()) {
                for (int r = 0; r < 3; ++r) {
                    const size_t i = (size_t) (3 * l + r);
                    const uint64_t per = role_bytes_[i];
                    const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) e * per);
                    const size_t f = (size_t) role_file_[i];
                    if (f >= maps_.size() || maps_[f].closed) continue;
                    enqueue(p, per, maps_[f].fd, (uint64_t) (p - maps_[f].base));
                }
            } else if (const uint8_t* b = mapped_blob(l, e)) {
                enqueue(b, layer_blob_bytes_[(size_t) l], fd_, (uint64_t) (b - base_));
            }
        }
    if (spans.empty()) return 0;
    std::sort(spans.begin(), spans.end(), [](const DropSpan& x, const DropSpan& y) {
        return x.fd != y.fd ? x.fd < y.fd : x.a < y.a;
    });
    uint64_t released = 0;
    auto flush_span = [&](const DropSpan& s) {
        const uint64_t len = s.b - s.a;
        if (madvise((void*) (uintptr_t) s.a, (size_t) len, MADV_DONTNEED) != 0) return;
        if (s.fd >= 0) (void) posix_fadvise(s.fd, (off_t) s.foff, (off_t) len, POSIX_FADV_DONTNEED);
        released += len;
    };
    DropSpan cur = spans[0];
    for (size_t i = 1; i < spans.size(); ++i) {
        const DropSpan& nxt = spans[i];
        if (nxt.fd == cur.fd && nxt.a <= cur.b && nxt.foff >= cur.foff &&
            (nxt.a - cur.a) == (nxt.foff - cur.foff)) {
            if (nxt.b > cur.b) cur.b = nxt.b;
        } else {
            flush_span(cur);
            cur = nxt;
        }
    }
    flush_span(cur);
    return released;
#else
    (void) keep;
    return 0;
#endif
}

bool FileExpertSource::drop_mapping_verified(std::string& why) {
#if defined(_WIN32)
    if (direct_.empty()) { why = "the reads are not unbuffered"; return false; }
    if (unmapped_) { why = "already closed"; return true; }
    if (layer_blob_bytes_.empty() || n_layers_ <= 0 || n_expert_ <= 0) return drop_mapping(why);
    std::vector<uint8_t> ref((size_t) layer_blob_bytes_[0]);
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) r;
            const uint64_t per = role_bytes_[i];
            std::memcpy(ref.data() + at, role_ptr_[i], (size_t) per);
            at += per;
        }
    } else {
        const uint8_t* m = mapped_blob(0, 0);
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        std::memcpy(ref.data(), m, ref.size());
    }
    std::vector<uint8_t> probe(ref.size());
    const Fill f{0, 0, 0, probe.data()};
    if (!read_direct(&f, 1) || std::memcmp(probe.data(), ref.data(), ref.size()) != 0) {
        why = "unbuffered probe of blob (0, 0) failed or differed; keeping mapped fallback";
        return false;
    }
    return drop_mapping(why);
#else
    return drop_mapping(why);
#endif
}

bool FileExpertSource::begin_startup_unbuffered(std::string& why) {
#if defined(_WIN32)
    if (const char* v = std::getenv("STRATA_STARTUP_UNBUFFERED"); v != nullptr && v[0] != '\0' && std::atoi(v) == 0) {
        why = "STRATA_STARTUP_UNBUFFERED=0";
        return false;
    }
    if (base_ == nullptr || unmapped_ || startup_ub_ || paths_.empty() || layer_blob_bytes_.empty()) {
        why = "not open or already unmapped";
        return false;
    }
    if (!direct_.empty()) { why = "the file tier reads unbuffered already"; return false; }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> ref((size_t) layer_blob_bytes_[0]);
    if (!role_ptr_.empty()) {
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) r;
            const uint64_t per = role_bytes_[i];
            std::memcpy(ref.data() + at, role_ptr_[i], (size_t) per);
            at += per;
        }
    } else {
        const uint8_t* m = mapped_blob(0, 0);   // the first blob as the mapping reads it, for the check below
        if (m == nullptr) { why = "the first blob is not mapped"; return false; }
        std::memcpy(ref.data(), m, ref.size());
    }
    // NTFS runs the unbuffered reads of a file one at a time while it is mapped or open buffered (drop_mapping), so
    // the view(s), the section(s) and the handle(s) all go (both experts.bin and GGUF shards in place).
    if (!maps_.empty()) {
        for (Map& m : maps_) {
            if (!m.closed && m.base != nullptr) UnmapViewOfFile((LPCVOID) m.base);
            m.closed = true;   // m.base stays for offset arithmetic until map_view remaps
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            m.mapping = nullptr;
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
            m.file = nullptr;
        }
    } else {
        UnmapViewOfFile((LPCVOID) base_);
        if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
        mapping_ = nullptr;
        if (file_ != nullptr) CloseHandle((HANDLE) file_);
        file_ = nullptr;
    }
    unmapped_ = true;
    std::string fail;
    if (open_direct(fail)) {
        // the first blob both ways: a drive that does not read it unbuffered keeps the mapped copy
        std::vector<uint8_t> probe(ref.size());
        const Fill f{0, 0, 0, probe.data()};
        if (read_direct(&f, 1) && std::memcmp(probe.data(), ref.data(), ref.size()) == 0) {
            startup_ub_ = true;
            startup_blob_bytes_ = file_blob_bytes_.load();
            startup_us_ = file_us_.load();
            char note[96];
            std::snprintf(note, sizeof note, "the view closed until the RAM copy is built; %.0f ms",
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            why = note;
            return true;
        }
        fail = "an unbuffered read of the first blob failed or differed from the mapping";
        for (void* d : direct_) close_direct(d);
        direct_.clear();
        if (role_ptr_.empty()) {   // experts.bin: the buffers were the unbuffered reads' (open_direct); the GGUF in place keeps its pool size
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_blob_ = 0;
        }
    }
    std::string again;
    why = map_view(again) ? fail : fail + "; " + again;
    return false;
#else
    why = "Windows only";
    return false;
#endif
}

bool FileExpertSource::end_startup_unbuffered(std::string& why) {
    if (!startup_ub_) return true;
    startup_ub_ = false;
    // the view first: closing the unbuffered handles beside a buffered one purges nothing
    if (!map_view(why)) {
        why += ": the file tier reads it unbuffered";
        return false;   // as after drop_mapping: every read goes through read_direct
    }
    for (void* d : direct_) close_direct(d);
    direct_.clear();
    release_startup_stage();
    file_blob_bytes_.store(startup_blob_bytes_);
    file_us_.store(startup_us_);
    return true;
}

// The stage-pool step of end_startup_unbuffered.  experts.bin: the mapped tier hands out the mapping, so the startup's stage
// buffers go.  The GGUF in place (role_ptr_) keeps its pool: blob() assembles every expert the RAM copy lacks into a stage
// buffer for the rest of the run, and stage_blob_ is the size of a buffer.  Zeroing it here made the next claim_stage
// allocate a zero-byte buffer that fill_stage then copied a whole blob into (a heap overrun: the 0.1.67 Windows crash
// after the first window starts).
void FileExpertSource::release_startup_stage() {
    if (!role_ptr_.empty()) return;
    std::lock_guard<std::mutex> lk(stage_mu_);
    // Wait only on live per-buffer copy events instead of stalling all GPU streams with cudaDeviceSynchronize().
    for (size_t i = 0; i < stage_ev_.size(); ++i) {
        if (i < stage_ev_live_.size() && stage_ev_live_[i] && stage_ev_[i] != nullptr) {
            if (cudaEventQuery((cudaEvent_t) stage_ev_[i]) == cudaErrorNotReady)
                (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[i]);
            stage_ev_live_[i] = 0;
        }
    }
    stage_free_events();
    stage_buf_.clear();
    stage_key_.clear();
    stage_epoch_.clear();
    stage_used_.clear();
    stage_busy_.clear();
    stage_pf_.clear();
    stage_of_.clear();
    stage_blob_ = 0;
}

bool FileExpertSource::map_view(std::string& why) {
#if defined(_WIN32)
    if (!maps_.empty()) {
        for (size_t fi = 0; fi < maps_.size(); ++fi) {
            Map& gm = maps_[fi];
            if (!gm.closed) continue;
            const std::string& path = paths_[fi];
            const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
            std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
            if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
            HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_ATTRIBUTE_NORMAL, nullptr);
            LARGE_INTEGER sz{};
            const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == gm.bytes;
            HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
            void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
            if (view == nullptr) {
                why = f != INVALID_HANDLE_VALUE && !same
                          ? (path + " changed size since it was opened")
                          : (path + " could not be mapped again (error " +
                             std::to_string((unsigned long long) GetLastError()) + ")");
                if (m != nullptr) CloseHandle(m);
                if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
                return false;
            }
            const uint8_t* new_base = (const uint8_t*) view;
            for (size_t i = 0; i < role_file_.size(); ++i) {
                if ((size_t) role_file_[i] == fi) {
                    const uint64_t off = (uint64_t) (role_ptr_[i] - gm.base);
                    role_ptr_[i] = new_base + off;
                }
            }
            gm.base = new_base;
            gm.file = f;
            gm.mapping = m;
            gm.closed = false;
        }
        base_ = maps_.front().base;
        unmapped_ = false;
        return true;
    }
    // open's mapping of experts.bin, again
    const std::string& path = paths_.front();
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1), L'\0');
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                           nullptr);
    LARGE_INTEGER sz{};
    const bool same = f != INVALID_HANDLE_VALUE && GetFileSizeEx(f, &sz) && (uint64_t) sz.QuadPart == mapped_bytes_;
    HANDLE m = same ? CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
    void* view = m != nullptr ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (view == nullptr) {
        why = f != INVALID_HANDLE_VALUE && !same
                  ? std::string("experts.bin changed size since it was opened")
                  : "experts.bin could not be mapped again (error " + std::to_string((unsigned long long) GetLastError()) + ")";
        if (m != nullptr) CloseHandle(m);
        if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    unmapped_ = false;
    return true;
#else
    why = "Windows only";
    return false;
#endif
}

