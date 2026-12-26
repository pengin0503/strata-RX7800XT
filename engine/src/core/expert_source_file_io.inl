// ================================ THE FILE-BACKED SOURCE ================================

FileExpertSource::~FileExpertSource() {
#if defined(_WIN32)
    // The per-thread verify handles close with their threads; nothing to close here on purpose
    // (a destructor that touches many handles ran into an unrelated end-of-run crash once).
    if (verify_on_.load(std::memory_order_relaxed))
        std::fprintf(stderr, "strata nan879-verify: total blobs compared %llu, mismatches %llu, unstable channel reads %llu, mmap arbitrations %llu\n",
                     (unsigned long long) verify_blob_n_.load(), (unsigned long long) verify_bad_n_.load(),
                     (unsigned long long) verify_channel_n_.load(), (unsigned long long) verify_arb_n_.load());
#endif
    close();
}

#if !defined(_WIN32)
namespace {
// STRATA_EXPERTS_SEQ_READAHEAD=1 (Linux, opt-in, read once): the mapped expert files - a pack's experts.bin, or each
// GGUF shard in place - are marked MADV_SEQUENTIAL when they are mapped.  Seen on a 32 GB Linux PC whose experts do not
// fit the file cache (RX 6900 XT, Gyro-M's 29.9 GiB experts.bin on NVMe RAID0, kernel 7.2): with no hint the mapping's
// faults read one 4 KiB page each once the file cache thrashed - about 2 million major faults for a 700-token follow-up
// turn, the drive at a few hundred MB/s of the ~25 GB/s it can read - and with the hint each fault reads the device's
// read-ahead window.  Only the kernel's read-ahead changes: the bytes read, and so the products, are the same.  Set once
// here, not per prompt: switching the hint on for each prompt read and off after stalled the batched prompt path (#29)
// in 3 of 5 runs on that PC (with --adapt-swaps 0).  Unset: nothing here runs.
void advise_mapped_experts(void* view, size_t bytes, const std::string& path, int fd = -1) {
#if defined(__linux__)
    if (view == nullptr || bytes == 0) return;
    // Linux THP hint (MADV_HUGEPAGE) for multi-MiB mapped expert files: reduces Zen 5 dTLB misses on host expert reads
    // while honoring STRATA_NO_ARENA_THP=1 (e.g. iGPU UMA setups).
#if defined(MADV_HUGEPAGE)
    static const bool allow_thp = [] {
        const char* no_thp = std::getenv("STRATA_NO_ARENA_THP");
        return no_thp == nullptr || no_thp[0] != '1';
    }();
    if (allow_thp && bytes >= (2u << 20)) {
        (void) madvise(view, bytes, MADV_HUGEPAGE);
    }
#endif
#if defined(MADV_WILLNEED)
    static const bool willneed = [] {
        const char* wn = std::getenv("STRATA_EXPERTS_WILLNEED");
        return wn != nullptr && wn[0] == '1' && wn[1] == '\0';
    }();
    if (willneed) {
        (void) madvise(view, bytes, MADV_WILLNEED);
    }
#endif
    static const bool on = [] {
        const char* v = std::getenv("STRATA_EXPERTS_SEQ_READAHEAD");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (!on) return;
#if defined(POSIX_FADV_SEQUENTIAL)
    if (fd >= 0) (void) posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#else
    (void) fd;
#endif
    const int rc = madvise(view, bytes, MADV_SEQUENTIAL);
    std::fprintf(stderr, "FileExpertSource: STRATA_EXPERTS_SEQ_READAHEAD=1: %s is read with sequential read-ahead%s\n",
                 path.c_str(), rc == 0 ? "" : " (madvise failed: the default read-ahead stays)");
#else
    (void) view;
    (void) bytes;
    (void) path;
    (void) fd;
#endif
}
}   // namespace
#endif

#if defined(__linux__)
namespace {
/// Bytes of [p, p + n) whose pages are in the page cache (mincore, page-granular); 0 when the call fails.
uint64_t resident_in(const uint8_t* p, uint64_t n) {
    if (p == nullptr || n == 0) return 0;
    const uintptr_t base_addr = (uintptr_t) p;
    if (n > (uint64_t) (std::numeric_limits<uintptr_t>::max() - base_addr) ||
        base_addr + (uintptr_t) n > std::numeric_limits<uintptr_t>::max() - 4095u) return 0;
    const uintptr_t a = base_addr & ~(uintptr_t) 4095, e = (base_addr + (uintptr_t) n + 4095u) & ~(uintptr_t) 4095;
    if (e <= a) return 0;
    const size_t n_pages = (size_t) ((e - a) / 4096);
    unsigned char stack_vec[1024];
    unsigned char* vptr = stack_vec;
    if (n_pages > sizeof(stack_vec)) {
        static thread_local std::vector<unsigned char> vec;
        if (vec.size() < n_pages) vec.resize(n_pages);
        vptr = vec.data();
    }
    if (mincore((void*) a, (size_t) (e - a), vptr) != 0) return 0;
    uint64_t pages = 0;
    for (size_t i = 0; i < n_pages; ++i) pages += vptr[i] & 1;
    return std::min<uint64_t>(n, pages * 4096);
}
/// A cheap residency probe: the first, last and two inner pages; the bytes of the range when all four are cached, else 0.
uint64_t resident_sampled(const uint8_t* p, uint64_t n) {
    if (p == nullptr || n == 0) return 0;
    const uintptr_t base_addr = (uintptr_t) p;
    if (n - 1 > (uint64_t) (std::numeric_limits<uintptr_t>::max() - base_addr)) return 0;
    const uintptr_t a = base_addr & ~(uintptr_t) 4095, e = (base_addr + (uintptr_t) (n - 1)) & ~(uintptr_t) 4095;
    const uintptr_t pages = (e - a) / 4096;
    const uintptr_t at[4] = {a, a + (pages / 3) * 4096, a + (pages * 2 / 3) * 4096, e};
    uintptr_t prev = ~uintptr_t{0};
    for (uintptr_t x : at) {
        if (x == prev) continue;
        prev = x;
        unsigned char v = 0;
        if (mincore((void*) x, 4096, &v) != 0 || (v & 1) == 0) return 0;
    }
    return n;
}
bool resident_sampled_n(const uint8_t* p, uint64_t n) { return resident_sampled(p, n) >= n; }
/// The whole range with pread (a short read continues); false on an error or an end of file.
bool pread_full(int fd, uint8_t* dst, uint64_t n, uint64_t off) {
    if (n == 0) return fd >= 0;
    if (fd < 0 || dst == nullptr) return false;
    if (off > (uint64_t) std::numeric_limits<off_t>::max() ||
        n > (uint64_t) std::numeric_limits<off_t>::max() - off) return false;
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, dst + done, (size_t) (n - done), (off_t) (off + done));
        if (r < 0) { if (errno == EINTR) continue; return false; }
        if (r == 0) return false;
        done += (uint64_t) r;
    }
    return true;
}

}  // namespace
#endif

int FileExpertSource::spans(int64_t layer, int64_t expert, Span* out) const {
    if (out == nullptr || layer < 0 || expert < 0 || layer >= n_layers_ || expert >= n_expert_) return 0;
    if (!role_ptr_.empty()) {
        if (unmapped_) return 0;   // the GGUF views are closed (drop_mapping)
        uint64_t at = 0;
        for (int r = 0; r < 3; ++r) {
            const size_t i = (size_t) (3 * layer + r);
            if (i >= role_ptr_.size() || i >= role_bytes_.size() || i >= role_file_.size() || role_ptr_[i] == nullptr) return 0;
            const uint64_t per = role_bytes_[i];
            const uint8_t* p = role_ptr_[i] + (size_t) ((uint64_t) expert * per);
            if (role_file_[i] < 0) return 0;
            const size_t f = (size_t) role_file_[i];
            if (f >= maps_.size() || maps_[f].closed || p < maps_[f].base) return 0;
            out[r] = {p, per, f < io_fds_.size() ? io_fds_[f] : -1, (uint64_t) (p - maps_[f].base), at};
            at += per;
        }
        return 3;
    }
    if ((size_t) layer >= layer_blob_bytes_.size()) return 0;
    const uint8_t* b = mapped_blob(layer, expert);
    if (b == nullptr) return 0;
    out[0] = {b, layer_blob_bytes_[(size_t) layer], io_fds_.empty() ? -1 : io_fds_[0], (uint64_t) (b - base_), 0};
    return 1;
}

uint64_t FileExpertSource::cached_bytes(int64_t layer, int64_t expert, uint64_t& total, bool exact) const {
    total = 0;
#if defined(__linux__)
    Span sp[3];
    const int ns = spans(layer, expert, sp);
    uint64_t res = 0;
    for (int i = 0; i < ns; ++i) {
        total += sp[i].n;
        res += exact ? resident_in(sp[i].p, sp[i].n) : resident_sampled(sp[i].p, sp[i].n);
    }
    return res;
#else
    (void) layer; (void) expert;
    return 0;
#endif
}

FileExpertSource::IoCounters FileExpertSource::io_counters() const {
    IoCounters c;
    c.cached_bytes = io_cached_.load(std::memory_order_relaxed);
    c.uncached_bytes = io_uncached_.load(std::memory_order_relaxed);
    c.pread_bytes = io_pread_bytes_.load(std::memory_order_relaxed);
    c.pread_us = io_pread_us_.load(std::memory_order_relaxed);
    c.pread_n = io_pread_n_.load(std::memory_order_relaxed);
    c.pf_jobs = io_pf_jobs_.load(std::memory_order_relaxed);
    c.pf_demand = io_pf_demand_.load(std::memory_order_relaxed);
    c.pf_read_blobs = io_pf_blobs_.load(std::memory_order_relaxed);
    c.pf_resident_skips = io_pf_skips_.load(std::memory_order_relaxed);
    c.pf_dropped = io_pf_dropped_.load(std::memory_order_relaxed);
    c.pf_used = io_pf_used_.load(std::memory_order_relaxed);
    c.pf_unused = io_pf_unused_.load(std::memory_order_relaxed);
    c.crit_us = io_crit_us_.load(std::memory_order_relaxed);
    c.crit_n = io_crit_n_.load(std::memory_order_relaxed);
    c.pf_bytes = io_pf_bytes_.load(std::memory_order_relaxed);
    c.pf_used_bytes = io_pf_used_bytes_.load(std::memory_order_relaxed);
    c.pf_late = io_pf_late_.load(std::memory_order_relaxed);
    c.pf_rej_conf = io_pf_rej_conf_.load(std::memory_order_relaxed);
    c.pf_rej_budget = io_pf_rej_budget_.load(std::memory_order_relaxed);
    if (io_sched_) {
        std::lock_guard<std::mutex> lk(const_cast<std::mutex&>(io_mu_));
        c.pf_budget_bytes = io_budget_now();
    }
    return c;
}

// 149-prefetch: the speculative bytes a decode window may read ahead.  Fixed (STRATA_IO_PF_BUDGET_MB), or what the workers
// measured they can read in one window (one worker's rate x the workers x the window's time) times STRATA_IO_PF_BUDGET_FRAC;
// 256 MB until both rates are known.
uint64_t FileExpertSource::io_budget_now() const {
    if (io_budget_fixed_ > 0) return io_budget_fixed_;
    if (io_bw_ <= 0.0 || io_win_us_ <= 0.0) return 256ull << 20;
    const double b = io_bw_ * (double) std::max(1, io_threads_) * io_win_us_ * io_budget_frac_ * io_scale_;
    return (uint64_t) std::max(16.0 * 1048576.0, b);
}

namespace {
std::atomic<bool> g_io_pf_sort_conf{false};
std::atomic<size_t> g_io_enqueue_max_q{512u};

// Per-FileExpertSource O(1) dedup set for io_jobs_ (protected by each source's io_mu_,
// created in set_io_prefetch() and erased in io_stop() for leak-free teardown).
std::mutex g_io_dedup_mu;
std::unordered_map<const FileExpertSource*, std::shared_ptr<std::unordered_set<int64_t>>> g_io_dedup_map;

std::shared_ptr<std::unordered_set<int64_t>> io_dedup_get(const FileExpertSource* owner) {
    std::lock_guard<std::mutex> lk(g_io_dedup_mu);
    const auto it = g_io_dedup_map.find(owner);
    return it != g_io_dedup_map.end() ? it->second : nullptr;
}

std::shared_ptr<std::unordered_set<int64_t>> io_dedup_reset(const FileExpertSource* owner) {
    auto s = std::make_shared<std::unordered_set<int64_t>>();
    s->reserve(128);
    std::lock_guard<std::mutex> lk(g_io_dedup_mu);
    g_io_dedup_map[owner] = s;
    return s;
}

void io_dedup_erase(const FileExpertSource* owner) {
    std::lock_guard<std::mutex> lk(g_io_dedup_mu);
    g_io_dedup_map.erase(owner);
}

void refresh_io_pf_env_snapshots() noexcept {
    static const bool sort_conf = [] {
        const char* v = std::getenv("STRATA_IO_PF_SORT_CONF");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    g_io_pf_sort_conf.store(sort_conf, std::memory_order_relaxed);
    const size_t max_q = ple_predictive_prefetch_enabled()
                             ? static_cast<size_t>(ple_predictive_queue_depth(kPleDefaultQueueDepth, kPleMaxQueueDepth))
                             : 512u;
    g_io_enqueue_max_q.store(max_q, std::memory_order_relaxed);
}
}  // namespace

void FileExpertSource::io_window_tick() {
    refresh_io_pf_env_snapshots();
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(io_mu_);
    if (io_win_t0_.time_since_epoch().count() != 0) {
        const double us = std::chrono::duration<double, std::micro>(now - io_win_t0_).count();
        io_win_us_ = io_win_us_ <= 0.0 ? us : 0.8 * io_win_us_ + 0.2 * us;
    }
    io_win_t0_ = now;
    io_win_bytes_ = 0;
    // feedback: the share of the read-ahead bytes that a layer then used (the used count lags the reads by a window or
    // so; an EWMA over windows evens that out).  Below STRATA_IO_PF_TARGET the budget shrinks (x0.7 a window, to 1/20),
    // above it it grows back (x1.1, to 1): a box whose page cache cannot hold what is read ahead stops paying for it.
    const uint64_t pf = io_pf_bytes_.load(std::memory_order_relaxed), used = io_pf_used_bytes_.load(std::memory_order_relaxed);
    const uint64_t dpf = pf - io_prev_pf_, du = used - io_prev_used_;
    io_prev_pf_ = pf;
    io_prev_used_ = used;
    if (io_target_ > 0.0 && dpf > 0) {
        const double u = std::min(1.0, (double) du / (double) dpf);
        io_useful_ = io_useful_ < 0.0 ? u : 0.8 * io_useful_ + 0.2 * u;
        io_scale_ = io_useful_ < io_target_ ? std::max(0.05, io_scale_ * 0.7) : std::min(1.0, io_scale_ * 1.1);
    }
}

// 149-prefetch: admit the predicted experts that are not resident.  An expert's bar is the base confidence, raised with
// the queue's fill against the window budget (a busy drive takes only the surer guesses); the window's speculative bytes
// stay within the budget; each job carries the layer clock by which it must have started (else the worker drops it).
void FileExpertSource::warm_scored(int64_t layer, const int64_t* experts, const float* conf, int64_t n, int ahead) {
    if (!io_sched_ || !io_pf_ || !direct_.empty() || !io_ahead_ || !gate_open()) { warm(layer, experts, n); return; }
    if (experts == nullptr || n <= 0 || layer < 0 || layer >= n_layers_) return;
    const uint64_t bytes = layer_blob_bytes_[(size_t) layer];
    if (bytes == 0) return;
    // Pre-filter out-of-range and RAM-resident candidates and sort by confidence outside io_mu_
    // so the mutex is never acquired when all candidates are already resident.
    const bool sort_conf = g_io_pf_sort_conf.load(std::memory_order_relaxed);
    int cand_idx[64];
    int cand_n = 0;
    const bool use_stack_filter = (n <= 64);
    const int64_t layer_base = layer * n_expert_;
    if (use_stack_filter) {
        for (int64_t j = 0; j < n; ++j) {
            const int64_t e = experts[j];
            if (e < 0 || e >= n_expert_) continue;
            const size_t index = (size_t) (layer_base + e);
            if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy
            cand_idx[cand_n++] = (int) j;
        }
        if (cand_n == 0) return;
        // PR #11 Wave 3 (opt-in, default OFF): STRATA_IO_PF_SORT_CONF=1 sorts candidates by
        // descending router confidence so highest-value experts always win the NVMe I/O budget first.
        if (sort_conf && conf != nullptr && cand_n > 1) {
            std::sort(cand_idx, cand_idx + cand_n, [&](int a, int b) { return conf[a] > conf[b]; });
        }
    }
    const uint64_t deadline = io_epoch_.load(std::memory_order_relaxed) + (uint64_t) std::max(1, ahead);
    auto dedup = io_dedup_get(this);
    bool any = false;
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        const uint64_t budget = io_budget_now();
        const double inv_budget = 1.0 / (double) std::max<uint64_t>(1, budget);
        const double minconf = (double) io_minconf_;
        const double conf_span = 1.0 - minconf;
        const int64_t count = use_stack_filter ? (int64_t) cand_n : n;
        for (int64_t j_it = 0; j_it < count; ++j_it) {
            const int64_t j = use_stack_filter ? (int64_t) cand_idx[j_it] : j_it;
            const int64_t e = experts[j];
            if (!use_stack_filter) {
                if (e < 0 || e >= n_expert_) continue;
                const size_t index = (size_t) (layer_base + e);
                if (complement_ready_ && resident_blob(index) != nullptr) continue;   // in the RAM copy
            }
            warm_count_.fetch_add(1, std::memory_order_relaxed);
            const double pressure = std::min(1.0, (double) io_q_bytes_ * inv_budget);
            const double bar = minconf + conf_span * pressure;
            const float c = conf != nullptr ? conf[j] : 1.0f;
            if ((double) c < bar) { io_pf_rej_conf_.fetch_add(1, std::memory_order_relaxed); continue; }
            if (bytes > budget || io_win_bytes_ > budget - bytes) { io_pf_rej_budget_.fetch_add(1, std::memory_order_relaxed); continue; }
            const int64_t job_key = layer_base + e;
            if (dedup) {
                if (!dedup->insert(job_key).second) continue;
            } else {
                bool dup = false;
                for (const IoJob& q : io_jobs_)
                    if (q.layer == (int32_t) layer && q.expert == (int32_t) e) { dup = true; break; }
                if (dup) continue;
            }
            io_jobs_.push_back({(int32_t) layer, (int32_t) e, c, deadline, bytes});
            io_q_bytes_ += bytes;
            io_win_bytes_ += bytes;
            any = true;
        }
    }
    if (any) io_cv_.notify_all();
}

void FileExpertSource::set_io_prefetch(bool on, int threads) {
    io_stop();
    gate_on_ = false;   // the decode gate comes and goes with io prefetch
#if defined(__linux__)
    if (!on) return;
    if (base_ == nullptr || paths_.empty() || !direct_.empty() || n_layers_ <= 0 || n_expert_ <= 0) return;   // unbuffered readers batch their own reads
    std::vector<int> fds;
    fds.reserve(paths_.size());
    for (const std::string& path : paths_) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            for (int f : fds) ::close(f);
            return;
        }
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);   // read exactly the range asked for, no read-ahead beyond it
        fds.push_back(fd);
    }
    io_fds_ = std::move(fds);
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        for (uint64_t b : layer_blob_bytes_) stage_blob_ = std::max(stage_blob_, b);
    }
    if (!warm_stamp_) warm_stamp_.reset(new std::atomic<uint32_t>[(size_t) (n_layers_ * n_expert_)]());
    io_threads_ = threads > 0 ? threads : 8;
    io_ahead_ = expert_source_env_bool("STRATA_IO_PF_AHEAD", true);
    // experts.bin: fill the page cache from the workers and let the kernels read the mapping (STRATA_IO_PF_STAGE=1: stage)
    io_fill_ = role_ptr_.empty() && !expert_source_env_bool("STRATA_IO_PF_STAGE", false);
    refresh_io_pf_env_snapshots();
    io_pf_ = true;
    io_stats_ = true;
    io_quit_ = false;
    {   // 149-prefetch: STRATA_IO_PF_SCHED=1 - deadlines, confidence admission and a per-window byte budget (off: as before)
        io_sched_ = expert_source_env_bool("STRATA_IO_PF_SCHED", false);
        auto parse_finite = [](const char* s, double fallback) -> double {
            if (s == nullptr || s[0] == '\0') return fallback;
            char* end = nullptr;
            const double val = std::strtod(s, &end);
            return (end != s && std::isfinite(val)) ? val : fallback;
        };
        if (const char* m = std::getenv("STRATA_IO_PF_MINCONF")) io_minconf_ = (float) std::clamp(parse_finite(m, io_minconf_), 0.0, 1.0);
        if (const char* m = std::getenv("STRATA_IO_PF_BUDGET_MB")) {
            const double mb = parse_finite(m, 0.0);
            constexpr double kMaxMb = 17592186044415.0;   // < UINT64_MAX / 1048576
            io_budget_fixed_ = mb <= 0.0 ? 0ull : (mb >= kMaxMb ? (std::numeric_limits<uint64_t>::max)() : (uint64_t) (mb * 1048576.0));
        }
        if (const char* m = std::getenv("STRATA_IO_PF_BUDGET_FRAC")) io_budget_frac_ = std::clamp(parse_finite(m, io_budget_frac_), 0.01, 4.0);
        if (const char* m = std::getenv("STRATA_IO_PF_TARGET")) io_target_ = std::clamp(parse_finite(m, io_target_), 0.0, 1.0);
        // 0.2.0: the decode gate comes with io prefetch; STRATA_IO_PF_GATE=0 turns it off
        gate_on_ = expert_source_env_bool("STRATA_IO_PF_GATE", true);
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_LO")) gate_lo_ = std::clamp(parse_finite(m, gate_lo_), 0.0, 1.0);
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_HI")) gate_hi_ = std::clamp(parse_finite(m, gate_hi_), gate_lo_, 1.0);
        if (gate_hi_ < gate_lo_) gate_hi_ = gate_lo_;
        if (const char* m = std::getenv("STRATA_IO_PF_GATE_USEFUL")) gate_min_useful_ = std::clamp(parse_finite(m, gate_min_useful_), 0.0, 1.0);
    }
    if (!pf_mark_) {
        pf_mark_.reset(new std::atomic<uint8_t>[(size_t) (n_layers_ * n_expert_)]);
        for (int64_t i = 0; i < n_layers_ * n_expert_; ++i) pf_mark_[(size_t) i].store(0, std::memory_order_relaxed);
    }
    io_jobs_.reserve(128);
    (void) io_dedup_reset(this);
    io_workers_.reserve((size_t) io_threads_);
    for (int i = 0; i < io_threads_; ++i) io_workers_.emplace_back([this] { io_worker(); });
#else
    (void) on; (void) threads;
#endif
}

void FileExpertSource::io_stop() {
    auto dedup = io_dedup_get(this);
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        io_quit_ = true;
        io_q_.clear();
        io_q_.shrink_to_fit();
        io_jobs_.clear();
        io_jobs_.shrink_to_fit();
        if (dedup) dedup->clear();
        io_q_bytes_ = 0;
    }
    io_cv_.notify_all();
    for (std::thread& t : io_workers_)
        if (t.joinable()) t.join();
    io_workers_.clear();
    io_workers_.shrink_to_fit();
    io_dedup_erase(this);
#if defined(__linux__)
    for (int f : io_fds_) ::close(f);
#endif
    io_fds_.clear();
    io_fds_.shrink_to_fit();
    io_pf_ = false;
    io_quit_ = false;
}

void FileExpertSource::io_enqueue(int64_t layer, int64_t expert, bool ahead) {
    const size_t max_q = g_io_enqueue_max_q.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(io_mu_);
        while (io_q_.size() >= max_q) {   // the predictions run ahead of the reads: the oldest are the stalest
            io_q_.pop_front();
            io_pf_dropped_.fetch_add(1, std::memory_order_relaxed);
        }
        io_q_.emplace_back((int32_t) layer, (int32_t) expert | (ahead ? kIoAhead : 0));
    }
    io_cv_.notify_one();
}

// A read-ahead worker: takes a predicted (layer, expert), skips it when its pages are cached or it is already
// staged, and otherwise reads the whole blob into a staging buffer (copy_from_files preads what is not cached).
void FileExpertSource::io_worker() {
    strata::platform::name_this_thread("strata-io");
    const auto dedup = io_dedup_get(this);
    for (;;) {
        int32_t layer, expert;
        bool ahead = true;   // a prediction (marked for the used / unused count), not a layer's own demand read
        {
            std::unique_lock<std::mutex> lk(io_mu_);
            io_cv_.wait(lk, [&] { return io_quit_ || !io_q_.empty() || !io_jobs_.empty(); });
            if (io_quit_) return;
            if (io_sched_ && io_q_.empty() && !io_jobs_.empty()) {   // (the layers' own reads in io_q_ go first)
                // 149-prefetch: drop the jobs whose layer the decode has reached (its demand read covers them); then the
                // earliest deadline, the surest guess first among equals
                const uint64_t now = io_epoch_.load(std::memory_order_relaxed);
                size_t best = SIZE_MAX;
                for (size_t i = 0; i < io_jobs_.size();) {
                    if (io_jobs_[i].deadline <= now) {
                        if (dedup) dedup->erase((int64_t) io_jobs_[i].layer * n_expert_ + (int64_t) io_jobs_[i].expert);
                        io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[i].bytes);
                        io_jobs_[i] = io_jobs_.back();
                        io_jobs_.pop_back();
                        io_pf_late_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                    if (best == SIZE_MAX || io_jobs_[i].deadline < io_jobs_[best].deadline ||
                        (io_jobs_[i].deadline == io_jobs_[best].deadline && io_jobs_[i].conf > io_jobs_[best].conf))
                        best = i;
                    ++i;
                }
                if (best == SIZE_MAX) continue;   // all were late
                layer = io_jobs_[best].layer;
                expert = io_jobs_[best].expert;
                if (dedup) dedup->erase((int64_t) layer * n_expert_ + (int64_t) expert);
                io_q_bytes_ -= std::min(io_q_bytes_, io_jobs_[best].bytes);
                io_jobs_[best] = io_jobs_.back();
                io_jobs_.pop_back();
            } else {
                if (io_q_.empty()) continue;
                layer = io_q_.back().first;   // the newest prediction first: it is the layer that comes next
                expert = io_q_.back().second & ~kIoAhead;
                ahead = (io_q_.back().second & kIoAhead) != 0;
                io_q_.pop_back();
            }
        }
        if (layer < 0 || layer >= n_layers_ || expert < 0 || expert >= n_expert_ ||
            layer_blob_bytes_[(size_t) layer] == 0) continue;
        io_pf_jobs_.fetch_add(1, std::memory_order_relaxed);
        const size_t index = (size_t) layer * (size_t) n_expert_ + (size_t) expert;
        if (complement_ready_ && resident_blob(index) != nullptr) continue;
        if (!override_.empty() && override_[index] != nullptr) continue;
        const auto tjob = io_sched_ ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // 149-prefetch: one worker's read rate (bytes per microsecond), for the scheduler's window budget
        auto note_rate = [&](uint64_t b) {
            if (b == 0) return;
            io_pf_bytes_.fetch_add(b, std::memory_order_relaxed);
            if (!io_sched_) return;   // io_bw_ is only consumed when the deadline scheduler is active
            const double us = std::max(1.0, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tjob).count());
            std::lock_guard<std::mutex> lk(io_mu_);
            const double r = (double) b / us;
            io_bw_ = io_bw_ <= 0.0 ? r : 0.9 * io_bw_ + 0.1 * r;
        };
        if (io_fill_) {   // read what is not cached into a bounded L2-friendly aligned scratch buffer: pages stay in the page cache
#if defined(__linux__)
            static constexpr size_t kFillChunk = 512u << 10;   // 512 KiB: L2-friendly, eliminates multi-MiB per-thread bounce buffers
            struct IoScratch {
                uint8_t* ptr = nullptr;
                size_t cap = 0;
                ~IoScratch() { std::free(ptr); }
                bool ensure(size_t need) {
                    const size_t target = std::min(need, kFillChunk);
                    if (target <= cap) return true;
                    std::free(ptr);
                    ptr = nullptr;
                    cap = 0;
                    const size_t alloc_sz = (target + 4095u) & ~size_t(4095u);
                    void* p = nullptr;
                    if (posix_memalign(&p, 4096u, alloc_sz) != 0) return false;
                    ptr = static_cast<uint8_t*>(p);
                    cap = alloc_sz;
                    return true;
                }
            };
            static thread_local IoScratch scratch;
            Span sp[3];
            const int ns = spans(layer, expert, sp);
            bool any = false;
            uint64_t got = 0;
            for (int i = 0; i < ns; ++i) {
                if (sp[i].n == 0 || sp[i].fd < 0 || resident_sampled_n(sp[i].p, sp[i].n)) continue;
                if (!scratch.ensure((size_t) std::min<uint64_t>(sp[i].n, kFillChunk))) continue;
                const auto t0 = std::chrono::steady_clock::now();
                uint64_t done = 0;
                bool span_ok = true;
                while (done < sp[i].n) {
                    const uint64_t chunk = std::min<uint64_t>(sp[i].n - done, scratch.cap);
                    if (!pread_full(sp[i].fd, scratch.ptr, chunk, sp[i].off + done)) {
                        span_ok = false;
                        break;
                    }
                    done += chunk;
                }
                if (span_ok && done > 0) {
                    io_pread_bytes_.fetch_add(done, std::memory_order_relaxed);
                    io_pread_us_.fetch_add((uint64_t) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count(),
                                           std::memory_order_relaxed);
                    io_pread_n_.fetch_add(1, std::memory_order_relaxed);
                    any = true;
                    got += done;
                }
            }
            if (any) {
                io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
                if (pf_mark_ && ahead) pf_mark_[index].store(1, std::memory_order_relaxed);   // read ahead: scored at the demand
                note_rate(got);
            }
            else io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
#endif
            continue;
        }
        uint64_t total = 0;
        if (cached_bytes(layer, expert, total, false) >= total) {
            io_pf_skips_.fetch_add(1, std::memory_order_relaxed);
            continue;
        }
        size_t v = 0;
        bool fill = false;
        uint8_t* dst = nullptr;
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            if (stage_blob_ == 0) continue;
            const bool have = claim_stage((int64_t) index, v, fill, /*ahead=*/true);
            if (have || !fill) continue;   // already staged or being read, or no buffer
            stage_pf_[v] = 1;
            dst = stage_buf_[v].get();
        }
        const bool ok = copy_from_files(layer, expert, dst);
        io_pf_blobs_.fetch_add(1, std::memory_order_relaxed);
        if (ok) {
            const uint64_t b = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(b, std::memory_order_relaxed);
            note_rate(b);
        }
        {
            std::lock_guard<std::mutex> lk(stage_mu_);
            stage_busy_[v] = 0;
            if (!ok) {
                stage_of_.erase(stage_key_[v]);
                stage_key_[v] = -1;
                stage_pf_[v] = 0;
            }
        }
        stage_cv_.notify_all();
    }
}

// The decode's hand-out of a blob in the experts.bin file tier with io prefetch on: what a layer's prediction read
// ahead is staged; a blob whose pages are all cached is the mapping itself (no copy); the rest is read with one
// pread into a staging buffer, not faulted in by the kernels one small request at a time.
const uint8_t* FileExpertSource::io_blob(int64_t layer, int64_t expert) {
    const int64_t key = layer * n_expert_ + expert;
    if (io_fill_) {
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
        }
        return b;
    }
    bool have;
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        have = stage_of_.find(key) != stage_of_.end();
    }
    if (!have) {
        // prefetch() (every decode layer calls it first) staged what was not cached: what is not staged is cached
        const uint8_t* b = mapped_blob(layer, expert);
        if (b != nullptr) {
            const uint64_t total = layer_blob_bytes_[(size_t) layer];
            io_cached_.fetch_add(total, std::memory_order_relaxed);
            file_read_bytes_.fetch_add(total, std::memory_order_relaxed);
            return b;
        }
    }
    return staged_blob(layer, expert);
}

bool FileExpertSource::open(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    close();
    if (n_layers <= 0 || n_expert <= 0) { err = "FileExpertSource: the geometry is empty"; return false; }
    const auto& layout = strata::kernels::cpu::expert_layout();
    if (layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "FileExpertSource: the requested geometry does not match the loaded expert layout";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<int64_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }
    const uint64_t blob_count = (uint64_t) n_layers * (uint64_t) n_expert;
    if (blob_count > (uint64_t) std::numeric_limits<int64_t>::max() ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the expert count overflows";
        return false;
    }

    std::vector<uint64_t> layer_offsets((size_t) n_layers), layer_blob_bytes((size_t) n_layers);
    const uint64_t want = layout.total;
    if (want == 0 || want > (uint64_t) std::numeric_limits<size_t>::max()) {
        err = "FileExpertSource: the loaded expert layout has an invalid size";
        return false;
    }
    if (!layout.native) {
        if (blob_count > std::numeric_limits<uint64_t>::max() / (uint64_t) strata::kernels::cpu::BLOB) {
            err = "FileExpertSource: the canonical expert size overflows";
            return false;
        }
        const uint64_t canonical_size = blob_count * (uint64_t) strata::kernels::cpu::BLOB;
        if (want != canonical_size) {
            err = "FileExpertSource: the canonical expert layout has an inconsistent size";
            return false;
        }
        const uint64_t bytes = (uint64_t) strata::kernels::cpu::BLOB;
        const uint64_t layer_bytes = (uint64_t) n_expert * bytes;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            layer_offsets[(size_t) layer] = (uint64_t) layer * layer_bytes;
            layer_blob_bytes[(size_t) layer] = bytes;
        }
    } else {
        if (layout.offset.size() != (size_t) n_layers || layout.bytes.size() != (size_t) n_layers ||
            layout.fmt.size() != (size_t) n_layers) {
            err = "FileExpertSource: the native expert layout is incomplete";
            return false;
        }
        uint64_t at = 0;
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            const size_t i = (size_t) layer;
            const uint64_t bytes = (uint64_t) layout.fmt[i].bytes;
            if (layout.offset[i] != at || bytes == 0 || layout.bytes[i] != bytes ||
                bytes > std::numeric_limits<uint64_t>::max() / (uint64_t) n_expert) {
                err = "FileExpertSource: the native expert layout is invalid at layer " + std::to_string(layer);
                return false;
            }
            const uint64_t layer_bytes = bytes * (uint64_t) n_expert;
            if (at > want || layer_bytes > want - at) {
                err = "FileExpertSource: the native expert layout exceeds its declared size at layer " +
                      std::to_string(layer);
                return false;
            }
            layer_offsets[i] = layout.offset[i];
            layer_blob_bytes[i] = bytes;
            at += layer_bytes;
        }
        if (at != want) {
            err = "FileExpertSource: the native expert layout has an inconsistent size";
            return false;
        }
    }
    const std::string path = pack_dir + "/experts.bin";
    if (layout.native && !gguf_.empty() && !std::filesystem::exists(path)) {
        // CS-T: no experts.bin - the model's GGUF shards, read in place
        blobs_ = (int64_t) blob_count;
        n_layers_ = n_layers;
        n_expert_ = n_expert;
        layer_offsets_ = std::move(layer_offsets);
        layer_blob_bytes_ = std::move(layer_blob_bytes);
        if (!open_gguf(err)) { close(); return false; }
        record_inputs(path, gguf_, layout, true);
        return true;
    }

#if defined(_WIN32)
    // UTF-8 -> UTF-16: the pack may live under a path with non-ASCII characters, and `CreateFileA` would
    // silently mangle it into a file-not-found.
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    // **`FILE_FLAG_RANDOM_ACCESS` WAS HERE AND IT COST 14x.**
    //
    // The design depends on the OS page cache holding the whole 34 GB expert set, because this machine has
    // 64 GB of DDR5 and `L9` measured the CPU path at 44.14 GB/s from DRAM.  `FILE_FLAG_RANDOM_ACCESS` tells
    // the cache manager the opposite: it disables read-ahead AND it lets the manager drop the pages again
    // quickly, on the assumption that a large randomly-accessed file will not be re-read.  Measured, on
    // `strata generate --max-new 24`: **1.93 GB/s** - disk speed, 344 ms/token, and it never warmed up over 25
    // tokens, because the pages were being evicted as fast as they were faulted in.
    //
    // The correct flag is NO flag.  The access pattern IS random (10 of 512 experts per layer, a different 10
    // each layer), but every byte read is read again on the next token, so retention is the whole game.
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "FileExpertSource: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "FileExpertSource: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) want);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "FileExpertSource: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "FileExpertSource: MapViewOfFile failed on " + path;
        return false;
    }
    file_ = f;
    mapping_ = m;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) { err = "FileExpertSource: cannot open " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0) { ::close(fd); err = "FileExpertSource: cannot stat " + path; return false; }
    if (st.st_size < 0 || (uint64_t) st.st_size != want) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "FileExpertSource: %s is %llu B but the loaded expert layout requires %llu B - this is not "
                      "the pack this geometry came from",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) want);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) want, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) { ::close(fd); err = "FileExpertSource: mmap failed on " + path; return false; }
    advise_mapped_experts(view, (size_t) want, path, fd);
    fd_ = fd;
    base_ = (const uint8_t*) view;
    paths_.assign(1, path);   // #286: open_direct opens it again with O_DIRECT
#endif
    blobs_ = (int64_t) blob_count;
    n_layers_ = n_layers;
    n_expert_ = n_expert;
    mapped_bytes_ = want;
    layer_offsets_ = std::move(layer_offsets);
    layer_blob_bytes_ = std::move(layer_blob_bytes);
    record_inputs(path, gguf_, layout, false);
    return true;
}

void FileExpertSource::close() {
    prefetch_end();
    ram_stop();
    io_stop();
    inputs_.clear();
    if (complement_arena_ != nullptr) {
        if (complement_pinned_ && !complement_registered_) (void) cudaFreeHost(complement_arena_);
        else {
            if (complement_registered_) (void) cudaHostUnregister(complement_arena_);
            if (complement_locked_ > 0)
                strata::platform::unlock_resident((uint8_t*) complement_arena_ + complement_lock_off_, complement_locked_);
            std::free(complement_arena_);
        }
    }
    if (xstage_ != nullptr) {
        if (xstage_pinned_) (void) cudaFreeHost(xstage_);
        else std::free(xstage_);
    }
    xstage_ = nullptr;
    xstage_dev_ = nullptr;
    xstage_pinned_ = false;
    xstage_cap_ = 0;
    xstage_blob_ = 0;
    override_.clear();
    soft_in_.clear();
    staged_.clear();
    exchange_storage_.clear();
    exchanges_ = 0;
    file_reads_.store(0);
    complement_arena_ = nullptr;
    complement_host_ = nullptr;
    complement_device_ = nullptr;
    complement_bytes_ = 0;
    complement_offsets_.clear();
    complement_pinned_ = false;
    complement_partial_ = false;
    complement_registered_ = false;
    complement_pin_limit_ = 0;
    complement_lock_off_ = 0;
    complement_ready_ = false;
    complement_locked_ = 0;
    complement_lent_slots_ = 0;
    if (!maps_.empty()) {
        for (Map& m : maps_) {
#if defined(_WIN32)
            if (m.base != nullptr && !m.closed) UnmapViewOfFile((LPCVOID) m.base);
            if (m.mapping != nullptr) CloseHandle((HANDLE) m.mapping);
            if (m.file != nullptr) CloseHandle((HANDLE) m.file);
#else
            if (m.base != nullptr && !m.closed) munmap((void*) m.base, (size_t) m.bytes);
            if (m.fd >= 0) ::close(m.fd);
#endif
        }
        maps_.clear();
        base_ = nullptr;   // one of the views above
        unmapped_ = false;
    }
    role_ptr_.clear();
    role_bytes_.clear();
    role_file_.clear();
    paths_.clear();
    for (void* h : direct_) close_direct(h);
    direct_.clear();
    for (void* h : pdirect_) close_direct(h);
    pdirect_.clear();
    {
        std::lock_guard<std::mutex> lk(stage_mu_);
        // the buffers' last copies end before they are freed (#1237): wait only on live copy events when tracked
        if (!stage_ev_.empty()) {
            if (stage_ev_live_.size() == stage_ev_.size()) {
                for (size_t i = 0; i < stage_ev_.size(); ++i) {
                    if (stage_ev_live_[i] != 0 && stage_ev_[i] != nullptr) {
                        if (cudaEventQuery((cudaEvent_t) stage_ev_[i]) == cudaErrorNotReady) {
                            (void) cudaEventSynchronize((cudaEvent_t) stage_ev_[i]);
                            (void) cudaGetLastError();
                        }
                        stage_ev_live_[i] = 0;
                    }
                }
            } else {
                (void) cudaDeviceSynchronize();
            }
        }
        stage_free_events();
        stage_buf_.clear();
        stage_buf_.shrink_to_fit();
        stage_key_.clear();
        stage_key_.shrink_to_fit();
        stage_epoch_.clear();
        stage_epoch_.shrink_to_fit();
        stage_used_.clear();
        stage_used_.shrink_to_fit();
        stage_busy_.clear();
        stage_busy_.shrink_to_fit();
        stage_pf_.clear();
        stage_pf_.shrink_to_fit();
        std::unordered_map<int64_t, size_t>().swap(stage_of_);
        std::unordered_map<const uint8_t*, size_t>().swap(stage_idx_);
        zc_keys_.clear();
        zc_keys_.shrink_to_fit();
        async_todo_.clear();
        async_todo_.shrink_to_fit();
        stage_blob_ = 0;
        stage_seq_ = 0;
        epoch_ = 0;
        last_layer_ = -1;
        stage_grew_ = false;
    }
    ram_reads_.store(0);
    warm_stamp_.reset();
    warm_hits_.store(0);
    warm_count_.store(0);
    file_read_bytes_.store(0);
    file_blob_bytes_.store(0);
    file_us_.store(0);
    io_cached_.store(0); io_uncached_.store(0); io_pread_bytes_.store(0); io_pread_us_.store(0); io_pread_n_.store(0);
    io_pf_jobs_.store(0); io_pf_blobs_.store(0); io_pf_skips_.store(0); io_pf_dropped_.store(0);
    io_pf_used_.store(0); io_pf_unused_.store(0); io_crit_us_.store(0); io_crit_n_.store(0);
#if defined(_WIN32)
    if (base_ != nullptr && !unmapped_) UnmapViewOfFile((LPCVOID) base_);
    unmapped_ = false;
    if (mapping_ != nullptr) CloseHandle((HANDLE) mapping_);
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    mapping_ = nullptr;
    file_ = nullptr;
#else
    if (base_ != nullptr && !unmapped_) munmap((void*) base_, (size_t) mapped_bytes_);
    unmapped_ = false;
    if (fd_ >= 0) ::close(fd_);
    fd_ = -1;
#endif
    base_ = nullptr;
    blobs_ = 0;
    n_layers_ = 0;
    n_expert_ = 0;
    mapped_bytes_ = 0;
    layer_offsets_.clear();
    layer_blob_bytes_.clear();
    reads_ = 0;
}


bool ExpertSource::copy_blob(int64_t layer, int64_t expert, uint8_t* dst) {
    const uint8_t* b = blob(layer, expert);
    if (b == nullptr || dst == nullptr) return false;
    const size_t bytes = (size_t) strata::kernels::cpu::expert_layout().blob_bytes(layer);
    if (bytes == 0) return true;
    std::memcpy(dst, b, bytes);
    return true;
}

bool ExpertSource::copy_blobs(const int32_t* layers, const int32_t* experts, uint8_t* const* dst, size_t n) {
    if (n == 0) return true;
    if (layers == nullptr || experts == nullptr || dst == nullptr) return false;
    for (size_t i = 0; i < n; ++i)
        if (!copy_blob(layers[i], experts[i], dst[i])) return false;
    return true;
}

