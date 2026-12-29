// src/core/dflash2_ring.inl - included inside namespace strata::core by dflash2.cpp.
// ---- ring log -----------------------------------------------------------------------------------------------------------------------------------------
// The ring holds the last 2064 positions of the lineage it was filled for.  Resuming a prompt below the highest position written (a repeated or rewound
// prefix, a parked conversation brought back) leaves the part of the first draft's window [n - 2047, resume) either overwritten by the later positions
// (the slots are position % 2064) or never written for this lineage.  The drafts are then poor until the window refills, and the engine said nothing for the
// first kind.  The K/V rows are a function of the quantized hidden rows (codes and block scales after hidden_norm) alone, so those rows are logged as the
// updates make them (2.3 KB per Swift position, 2.9 KB for Flash-Next; the K/V is 40 KB and the taps 51 KB), per lineage, and a rebuild runs record_kv over them: the same kernels on the
// same bytes, so the rebuilt K/V rows are bitwise those of the original update.

uint64_t Dflash2Drafter::ring_log_bytes() const { return cur_.bytes(); }
uint64_t Dflash2Drafter::ring_stash_bytes() const { return stash_.bytes(); }

// The log is OFF until this has allocated its pinned staging: a drafter that never ran alloc() (a --parallel slot's clone) keeps the old behaviour instead of
// copying into a null staging buffer. Callable again by a clone's allocation, on the drafter's device.
void Dflash2Drafter::init_ring_log() {
    const OnDevice on_device(device_);
    for (int64_t& t : slot_pos_) t = -1;
    if (!::strata::platform::env_bool("STRATA_DF2_RING_LOG", true)) { log_on_ = false; return; }
    if (const char* e = std::getenv("STRATA_DF2_LOG_MIB"); e && e[0]) {
        char* end = nullptr;
        errno = 0;
        const long long mib = std::strtoll(e, &end, 10);
        if (end != e && *end == '\0' && errno != ERANGE) {
            constexpr uint64_t kMaxMib = (std::numeric_limits<uint64_t>::max)() >> 20;
            stash_budget_ = mib <= 0 ? 0ULL : (std::min<uint64_t>((uint64_t) mib, kMaxMib) << 20);
        }
    }
    if (N_ <= 0 || (N_ % 32) != 0) { log_on_ = false; return; }
    if (h_logq_ == nullptr && cudaHostAlloc((void**) &h_logq_, (size_t) kRows * (size_t) N_, cudaHostAllocDefault) != cudaSuccess) h_logq_ = nullptr;
    if (h_logd_ == nullptr && cudaHostAlloc((void**) &h_logd_, (size_t) kRows * (size_t) (N_ / 32) * sizeof(float), cudaHostAllocDefault) != cudaSuccess) h_logd_ = nullptr;
    log_on_ = h_logq_ != nullptr && h_logd_ != nullptr;
    if (!log_on_) {
        if (h_logq_ != nullptr) { (void) cudaFreeHost(h_logq_); h_logq_ = nullptr; }
        if (h_logd_ != nullptr) { (void) cudaFreeHost(h_logd_); h_logd_ = nullptr; }
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata dflash2: the ring log's staging does not fit in pinned memory: the log is off\n");
    }
}

void Dflash2Drafter::reset() {
    have_ctx_ = 0;
    pend_pos0_ = -1;
    pend_n_ = 0;
    cur_ = Lineage{};
    stash_.clear();
    invalidate_ring();
}

void Dflash2Drafter::copy_log_state_from(const Dflash2Drafter& src) {
    if (this != &src && log_on_ && !cur_.chunks.empty()) {
        stash_push(std::move(cur_));
    }
    pend_pos0_ = -1;
    pend_n_ = 0;
    cur_.hist = src.cur_.hist;
    cur_.chunks = src.cur_.chunks;
    std::memcpy(slot_pos_, src.slot_pos_, sizeof(slot_pos_));
    epoch_ = src.epoch_;
    ring_hi_ = src.ring_hi_;
    have_ctx_ = src.have_ctx_;
}

void Dflash2Drafter::invalidate_ring() {
    epoch_ = (epoch_ == (std::numeric_limits<int32_t>::max)()) ? 1 : (epoch_ + 1);
    ring_hi_ = 0;
    for (int64_t& t : slot_pos_) t = -1;
#if defined(__linux__)
    if (cuda_handle_ != nullptr && cuda_invalidate_ring_ != nullptr) {
        char cerr[256] = {};
        (void) cuda_invalidate_ring_(cuda_handle_, cerr, sizeof(cerr));
    }
#endif
}

void Dflash2Drafter::stash_push(Lineage&& l) {
    if (!log_on_ || stash_budget_ == 0 || l.hist.size() < 128 || l.chunks.empty()) return;
    ring_stats.stash_evictions += (int64_t) stash_.push(std::move(l), stash_budget_);
    ++ring_stats.stash_stores;
}

void Dflash2Drafter::log_stage(int64_t pos0, int n) {
    if (!log_on_ || pos0 < 0 || n <= 0) return;
    const int clamped = (std::min)(n, kRows);
    if (pos0 > (int64_t) (std::numeric_limits<int32_t>::max)() - clamped) return;
    pend_pos0_ = pos0;
    pend_n_ = clamped;
    const uint64_t ep = static_cast<uint64_t>(static_cast<uint32_t>(epoch_)) << 32;
    for (int i = 0; i < clamped; ++i) slot_pos_[(size_t) ((pos0 + i) % kRing)] = static_cast<int64_t>(ep | static_cast<uint32_t>(pos0 + i));
}

void Dflash2Drafter::log_flush() {
    if (!log_on_ || pend_pos0_ < 0 || pend_n_ <= 0 || h_logq_ == nullptr || h_logd_ == nullptr) {
        pend_pos0_ = -1;
        pend_n_ = 0;
        return;
    }
    const int clamped = (std::min)(pend_n_, kRows);
    // Failure is unreachable for a validated, same-geometry drafter.
    if (!cur_.store(pend_pos0_, clamped, N_, h_logq_, h_logd_)) invalidate_ring();
    pend_pos0_ = -1;
    pend_n_ = 0;
}

bool Dflash2Drafter::rebuild(int64_t lo, int64_t hi, int64_t* rebuilt, int64_t* missing, std::string& err) {
    if (rebuilt != nullptr) *rebuilt = 0;
    if (missing != nullptr) *missing = 0;
    if (lo < 0) lo = 0;
    const bool ring_stats_verbose = df2_ring_stats_enabled();
    if (!ctx_batch_) ctx_batch_ = new CtxBatch();
    std::vector<int32_t>& pos = ctx_batch_->rb_pos_scratch;
    pos.clear();
    const size_t est = hi > lo ? (size_t)(std::min<int64_t>)(hi - lo, kRing) : 0;
    int64_t n_missing = 0;
    const uint64_t ep_tag = static_cast<uint64_t>(static_cast<uint32_t>(epoch_)) << 32;
    for (int64_t p = lo; p < hi; ++p) {
        if (p > (int64_t) (std::numeric_limits<int32_t>::max)()) {
            err = "dflash2: ring position exceeds int32 tag range";
            return false;
        }
        if (slot_pos_[(size_t) (p % kRing)] == static_cast<int64_t>(ep_tag | static_cast<uint32_t>(p))) continue;   // the ring already holds this row
        if (cur_.logged(p)) {
            if (pos.empty() && pos.capacity() < est) pos.reserve(est);
            pos.push_back((int32_t) p);
        }
        else {
            if (++n_missing <= 8 && ring_stats_verbose) std::fprintf(stderr, "strata dflash2 ring: position %lld was never logged (hist %zu)\n", (long long) p, cur_.hist.size());
        }
    }
    if (missing != nullptr) *missing = n_missing;
    if (pos.empty()) return true;
    const OnDevice on_device(device_);
    const size_t rows = pos.size();
    const size_t cap = (size_t) kRing;   // a window is at most 2048 rows
    if (rows > cap + (size_t) kRows) {
        err = "dflash2: ring rebuild exceeds staging capacity";
        return false;
    }
    if (N_ <= 0 || (N_ % 32) != 0) {
        err = "dflash2: invalid hidden size for ring rebuild";
        return false;
    }
    const size_t n_b = (size_t) N_, nb32 = (size_t) (N_ / 32);
    if (rb_q_ == nullptr) {
        if (cudaMalloc((void**) &rb_q_, (cap + kRows) * n_b) != cudaSuccess || cudaMalloc((void**) &rb_d_, (cap + kRows) * nb32 * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &rb_pos_, (cap + kRows) * sizeof(int32_t)) != cudaSuccess ||
            cudaMemsetAsync(rb_q_, 0, (cap + kRows) * n_b, cs_) != cudaSuccess ||
            cudaMemsetAsync(rb_d_, 0, (cap + kRows) * nb32 * sizeof(float), cs_) != cudaSuccess) {
            (void) cudaStreamSynchronize(cs_);
            if (rb_q_) cudaFree(rb_q_);
            if (rb_d_) cudaFree(rb_d_);
            if (rb_pos_) cudaFree(rb_pos_);
            rb_q_ = nullptr; rb_d_ = nullptr; rb_pos_ = nullptr;
            (void) cudaGetLastError();
            err = "dflash2: the ring rebuild's scratch does not fit";
            return false;
        }
        rb_bytes_ = (cap + kRows) * (n_b + nb32 * sizeof(float) + sizeof(int32_t));
        vram_ += rb_bytes_;
    }
    auto* cb = ctx_batch_;
    if (!cb->ensure_rb_host((std::max)(cap, rows), n_b, nb32, err)) return false;
    if (!cur_.gather(pos, n_b, cb->rb_hq, cb->rb_hd)) {
        err = "dflash2: inconsistent ring log layout";
        return false;
    }
    std::memcpy(cb->rb_hpos, pos.data(), rows * sizeof(int32_t));
    h_meta_[18] = epoch_;
#if defined(__linux__) && defined(STRATA_USE_HIP)
    std::atomic_thread_fence(std::memory_order_release);
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    // Reusable pinned host staging buffers: stream-ordered async H2D without an intermediate cudaStreamSynchronize()
    cudaError_t up_e = cudaMemcpyAsync(rb_q_, cb->rb_hq, rows * n_b, cudaMemcpyHostToDevice, cs_);
    if (up_e == cudaSuccess) up_e = cudaMemcpyAsync(rb_d_, cb->rb_hd, rows * nb32 * sizeof(float), cudaMemcpyHostToDevice, cs_);
    if (up_e == cudaSuccess) up_e = cudaMemcpyAsync(rb_pos_, cb->rb_hpos, rows * sizeof(int32_t), cudaMemcpyHostToDevice, cs_);
    if (up_e != cudaSuccess) {
        err = std::string("dflash2: ring rebuild upload: ") + cudaGetErrorString(up_e);
        (void) cudaStreamSynchronize(cs_);
        (void) cudaGetLastError();
        return false;
    }
    const bool was_fork = fork_;
    fork_ = false;
    bool ok = true;
    const bool grid = swift_context_grid_enabled() && rows > kRows && cb->batch_ready && cb->ptrs_ready;
    const int batch = grid ? CtxBatch::kB : kRows;
    int grids = 0;
    for (size_t r0 = 0; ok && r0 < rows; r0 += batch) {
        const int m = (int) std::min<size_t>(batch, rows - r0);
        const auto* q = reinterpret_cast<const uint8_t*>(rb_q_) + r0 * n_b;
        try {
            kernels::df2_rope_table_inv(rb_pos_ + r0, m, rope_inv_, grid ? cb->rt : rt_ctx_, cs_);
            if (grid) grids += batch_context_kv(rb_pos_ + r0, m, q, rb_d_ + r0 * nb32, true);
            else ok = record_kv(m, cs_, q, rb_d_ + r0 * nb32, rb_pos_ + r0, err);
        } catch (const std::exception& e) { err = e.what(); ok = false; }
    }
    fork_ = was_fork;
    if (!ok) {
        (void) cudaStreamSynchronize(cs_);
        (void) cudaGetLastError();
        return false;
    }
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = std::string("dflash2: ring rebuild: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    for (int32_t p : pos) slot_pos_[(size_t) (p % kRing)] = static_cast<int64_t>(ep_tag | static_cast<uint32_t>(p));
    if (context_grid_probe_)
        std::fprintf(stderr, "strata dflash2: rebuild grid mode=%d rows=%zu tile=%d kv=%d\n",
                     context_grid_mode_, rows, batch, grids);
    if (rebuilt != nullptr) *rebuilt = (int64_t) rows;
    return true;
}

bool Dflash2Drafter::begin_request(const int32_t* ids, int64_t n, int64_t resume, bool* cold, std::string& err) {
    if (!context_wait(err)) return false;
    pend_pos0_ = -1;
    pend_n_ = 0;
    resume = ids != nullptr ? (std::max<int64_t>)(0, (std::min)(resume, n)) : 0;
    if (cold) *cold = false;
    ++ring_stats.requests;
    last_rebuilt = last_missing = 0;
    last_ms = 0;
    last_swapped = false;
    const Clock::time_point t0 = Clock::now();
    if (!log_on_) {
        // Old condition: lcp < ring_hi_ && lcp < resume. The exact
        // mismatch position does not matter, only this common prefix.
        const bool stale = !cur_.covers(ids, std::min(ring_hi_, resume));
        if (stale) { epoch_ = (epoch_ == (std::numeric_limits<int32_t>::max)()) ? 1 : (epoch_ + 1); ring_hi_ = 0; }
        if (cold) *cold = stale;
        if (!resume) cur_.hist.clear();
        else cur_.hist.assign(ids, ids + resume);
        return true;
    }
    bool covered = cur_.covers(ids, resume);
    bool swapped = false;
    if (!covered) {   // a parked lineage may be the one this request resumes
        for (size_t i = stash_.size(); i-- > 0;) {
            if (!stash_[i].covers(ids, resume)) continue;
            Lineage got = stash_.take(i);
            stash_push(std::move(cur_));
            cur_ = std::move(got);
            invalidate_ring();
            covered = swapped = true;
            ++ring_stats.stash_hits;
            break;
        }
    }
    if (!covered) {   // another conversation: the live lineage is parked, this one starts empty
        stash_push(std::move(cur_));
        cur_ = Lineage{};
        invalidate_ring();
        ++ring_stats.cold_starts;
    } else if (stash_budget_ && !cur_.chunks.empty() && (int64_t) cur_.hist.size() >= resume + 128) {
        // the rows past `resume` are about to be rewritten (a rewound or branching request): keep the old branch as it is, sharing the log's chunks
        Lineage copy;
        copy.hist = cur_.hist;
        copy.chunks = cur_.chunks;
        stash_push(std::move(copy));
    }
    if ((int64_t) cur_.hist.size() > resume) { cur_.hist.resize((size_t) resume); cur_.truncate(resume); }
    if (!covered) cur_.hist.assign(ids, ids + resume);
    // the window the first draft reads, below `resume` (the prompt's own taps cover [resume, n)): every slot that does not hold its row is rebuilt from the log
    int64_t rebuilt = 0, missing = 0;
    const int64_t lo = std::max<int64_t>(0, n - (window_ - 1)), hi = resume;
    if (hi > lo) {
        std::string rebuild_err;
        if (!rebuild(lo, hi, &rebuilt, &missing, rebuild_err)) {
            std::fprintf(stderr, "strata dflash2: %s: the ring starts over for this request\n", rebuild_err.c_str());
            invalidate_ring();
            missing = hi - lo;
            rebuilt = 0;
        }
    }
    if (df2_ring_stats_enabled())
        std::fprintf(stderr, "strata dflash2 ring: request %lld resume %lld of %lld: live log %.1f MiB (%lld positions), parked %zu lineages %.1f MiB, rebuilt %lld rows (missing %lld) in %.2f ms%s\n",
                     (long long) ring_stats.requests, (long long) resume, (long long) n, (double) cur_.bytes() / 1048576.0, (long long) cur_.hist.size(), stash_.size(),
                     (double) ring_stash_bytes() / 1048576.0, (long long) rebuilt, (long long) missing, ms_since(t0), swapped ? " (swapped in)" : "");
    ring_stats.rows_rebuilt += rebuilt;
    ring_stats.rows_missing += missing;
    if (rebuilt > 0) ++ring_stats.rebuilds;
    const double ms = ms_since(t0);
    if (rebuilt > 0) ring_stats.ms_rebuild += ms;
    if (swapped) ring_stats.ms_swap += ms;
    if (cold) *cold = missing > 0;
    last_rebuilt = rebuilt;
    last_missing = missing;
    last_ms = ms;
    last_swapped = swapped;
    return true;
}

void Dflash2Drafter::note_rows(const int32_t* toks, int64_t n, int64_t pos0) {
    if (pos0 < 0 || n <= 0 || toks == nullptr) return;
    if ((int64_t) cur_.hist.size() > pos0) { cur_.hist.resize((size_t) pos0); if (log_on_) cur_.truncate(pos0); }
    if ((int64_t) cur_.hist.size() < pos0) return;   // a gap: the history stops being a prefix, so it stays where it is (the next begin_request starts over)
    cur_.hist.insert(cur_.hist.end(), toks, toks + n);
}
