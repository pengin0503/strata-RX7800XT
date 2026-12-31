// Split from verify.cpp: Verifier lifecycle, diagnostics, taps, and init().
namespace {
inline long verify_init_parse_long(const char* s, long fallback = 0) noexcept {
    if (s == nullptr || s[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    return (end != s && *end == '\0' && errno == 0) ? v : fallback;
}

inline void verify_init_parse_tap_layers(const char* tl, int max_layer_excl, std::vector<int>& dst) {
    const char* p = (tl != nullptr && tl[0] != '\0') ? tl : "5,15,25,35,45";
    while (*p != '\0') {
        errno = 0;
        char* end = nullptr;
        const long l = std::strtol(p, &end, 10);
        if (end != p && errno != ERANGE && errno == 0 && l >= 0 && l < max_layer_excl) dst.push_back(static_cast<int>(l));
        const char* comma = std::strchr(end != p ? end : p, ',');
        if (comma == nullptr) break;
        p = comma + 1;
    }
}

inline cudaError_t verify_init_sync_stream(cudaStream_t cs) noexcept {
    const cudaError_t q = cudaStreamQuery(cs);
    const cudaError_t se = (q == cudaErrorNotReady) ? cudaStreamSynchronize(cs) : q;
    if (se != cudaSuccess) (void) cudaGetLastError();
    return se;
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
inline bool verify_init_piped_concurrent_prio() noexcept {
    return (::strata::platform::parse_env_int("STRATA_PIPED_CONCURRENT", 0) != 0) &&
           (::strata::platform::parse_env_int("STRATA_PIPED_CONCURRENT_PRIO", 1) != 0);
}
#endif

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
inline bool verify_init_copy_hip_prio() noexcept {
    return ::strata::platform::parse_env_int("STRATA_COPY_HIP_PRIO", 0) != 0;
}
#endif
}  // namespace

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    trace_ev("RELEASE", -1, -1, timeout_ms);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here
    // reaches them with no API call; UINT32_MAX is past every ring.  (E-6's skip words are device memory, but
    // wait_flag_ge_or also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_, hflag_in_h_})   // + an overlapped split's hand-off wait
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    const OnDevice on_device(device_);
    const int bound_ms = timeout_ms > 0 ? timeout_ms : 0;
    const Clock::time_point t0 = Clock::now();
    for (cudaStream_t s : {cs_, copy_}) {
        if (s == nullptr) continue;
        cudaError_t q = cudaStreamQuery(s);
        while (q == cudaErrorNotReady) {
            if (ms_since(t0) > bound_ms) {
                trace_ev("RELEASE-NOT-DRAINED", -1, -1, (int64_t) ms_since(t0));
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            q = cudaStreamQuery(s);
        }
        if (q != cudaSuccess) (void) cudaGetLastError();
    }
    trace_ev("RELEASE-DRAINED", -1, -1, (int64_t) ms_since(t0));   // aux: ms the GPU took to finish once released
    return true;
}

static std::mutex& verify_trace_mu() {
    static std::mutex mu;
    return mu;
}

void Verifier::trace_ev(const char* what, int64_t step, int64_t layer, int64_t aux) const {
    if (!g_trace) return;
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    const TraceEv ev{trace_now_ns(), this, windows, step, layer, aux, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_), what};
    std::lock_guard<std::mutex> lk(verify_trace_mu());
    g_trace_ring[g_trace_next.fetch_add(1) % kTraceN] = ev;
}

void Verifier::trace_dump(std::FILE* f) const {
    if (!g_trace || f == nullptr) return;
    static const char* names[kProfPer] = {"pre", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "kv-idx",
                                          "k/v rope", "kv append", "q", "scores+topk", "kv-resolve", "attention",
                                          "gate", "", "out-proj", "router+ring", "shared", "waitA", "VRAM hits", "waitB",
                                          "PCIe grp", "waitCPU", "combine", "", "head", "", "", "", "", "", "", "router done"};
    std::vector<TraceEv> snap;
    {
        std::lock_guard<std::mutex> lk(verify_trace_mu());
        const uint64_t end = g_trace_next.load();
        const uint64_t n = end < 160 ? end : 160;
        snap.reserve((size_t) n);
        for (uint64_t i = end - n; i < end; ++i) snap.push_back(g_trace_ring[i % kTraceN]);
    }
    std::fprintf(f, "strata verify trace (#649): the last %llu handshake events (host clock, us before the last; "
                    "words: seq = GPU rang, flag = CPU served, A = plan, B = copies)\n", (unsigned long long) snap.size());
    const int64_t t_last = snap.empty() ? 0 : snap.back().t_ns;
    for (const TraceEv& e : snap) {
        if (e.what == nullptr) continue;
        std::fprintf(f, "  %10.1f %-20s v%p window %lld step %lld layer %lld aux %lld | seq %u flag %u A %u B %u\n",
                     (double) (t_last - e.t_ns) / 1000.0, e.what, e.who, (long long) e.window, (long long) e.step,
                     (long long) e.layer, (long long) e.aux, e.seq, e.flag, e.a, e.b);
    }
    if (trace_h_ == nullptr || g_ == nullptr) return;
    // the breadcrumbs: every stamp point the GPU passed in this window (ns of the GPU clock after the window's first)
    unsigned long long t0 = ~0ull;
    for (size_t i = 0; i < trace_n_; ++i) {
        const unsigned long long t = *(const volatile unsigned long long*) (trace_h_ + i);
        if (t != 0 && t < t0) t0 = t;
    }
    if (t0 == ~0ull) {
        std::fprintf(f, "strata verify trace: no GPU breadcrumb in this window (the GPU never started it)\n");
        return;
    }
    int64_t last_l = -1;
    for (int64_t l = 0; l <= g_->n_layers; ++l)
        for (int i = 0; i < kProfPer; ++i)
            for (int grp = 0; grp < 2; ++grp)
                if (trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)] != 0) last_l = l;
    std::fprintf(f, "strata verify trace: GPU breadcrumbs (us after the window's first), the GPU got as far as layer "
                    "%lld:\n", (long long) last_l);
    for (int64_t l = std::max<int64_t>(0, last_l - 2); l <= std::min<int64_t>(g_->n_layers, last_l + 1); ++l) {
        std::string line;
        line.reserve(256);
        for (int grp = 0; grp < 2; ++grp) {
            line.clear();
            char b[64];
            for (int i = 0; i < kProfPer; ++i) {
                const unsigned long long t = trace_h_[(size_t) ((l * kProfPer + i) * 2 + grp)];
                if (t == 0) continue;
                std::snprintf(b, sizeof b, " %s(%d)=%.1f", names[i], i, (double) (t - t0) / 1000.0);
                line += b;
            }
            if (!line.empty())
                std::fprintf(f, "  layer %lld group %d:%s\n", (long long) l, grp, line.c_str());
        }
    }
    std::fflush(f);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // #251: outside a verify stage these are the LAST window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s: %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u\n", current ? "" : " (last window, not the current stage)",
                 last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_), rd(h_flagA_), rd(h_flagB_));
    trace_dump(f);   // #649: STRATA_VERIFY_TRACE=1 only
}


Verifier::~Verifier() {
#if defined(STRATA_GPU_METAL)
    strata::metal_engine::window_destroy(metal_);
    metal_ = nullptr;
#endif
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    const OnDevice on_device(device_);
    const bool main_ok = !cs_ || verify_init_sync_stream(cs_) == cudaSuccess;
    const bool side_ok = !sh_cs_ || verify_init_sync_stream(sh_cs_) == cudaSuccess;
    for (cudaStream_t s : {copy_, tap_cs_, side_, side2_})
        if (s) (void) verify_init_sync_stream(s);
    for (cudaStream_t s : df_side_)
        if (s) (void) verify_init_sync_stream(s);
    if (mall_stats_) {
        namespace mall = strata::kernels::swift_mall;
        unsigned long long counts[mall::count]{};
        if (main_ok && side_ok && cudaMemcpy(counts, mall_stats_, sizeof counts, cudaMemcpyDeviceToHost) == cudaSuccess)
            std::fprintf(stderr, "strata verify: Swift MALL 128B CTAs: touched=%llu all_hits=%llu ready=%llu invalid=%llu\n",
                         counts[mall::touched], counts[mall::resident], counts[mall::ready], counts[mall::invalid]);
        else {
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata verify: Swift MALL counters unavailable\n");
        }
        mall_stats_ = nullptr;
    }
    if (alesha_a_prelude_) { cudaFree(alesha_a_prelude_); alesha_a_prelude_ = nullptr; }
    if (alesha_s_prev_) { cudaFree(alesha_s_prev_); alesha_s_prev_ = nullptr; }
    for (auto& row : exec_)
        for (auto& e : row)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    if (commit_exec_) { cudaGraphExecDestroy(commit_exec_); commit_exec_ = nullptr; }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    commit_bm_.clear();
    bm_used_.clear();
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    if (h_commitb_) { strata::core::host_free_guarded(h_commitb_); h_commitb_ = nullptr; m_commitb_ = nullptr; }
    for (auto* m : {&save_bm_, &dcommit_bm_}) {
        for (auto& kv : *m)
            if (kv.second) cudaGraphExecDestroy(kv.second);
        m->clear();
    }
    if (dc_arena_) { cudaFree(dc_arena_); dc_arena_ = nullptr; }
    if (h_commitd_) { strata::core::host_free_guarded(h_commitd_); h_commitd_ = nullptr; m_commitd_ = nullptr; }
    qcnt_ = nullptr;   // carved in arena_
    if (d_spec_) { cudaFree(d_spec_); d_spec_ = nullptr; }
    if (tap_file_) { std::fclose(tap_file_); tap_file_ = nullptr; }
#if !defined(STRATA_GPU_METAL)   // (on Metal tap_dev_ is the window's unified-memory buffer, not an allocation of this object)
    if (tap_dev_) { cudaFree(tap_dev_); tap_dev_ = nullptr; }
#endif
    if (tap_scratch_) { cudaFree(tap_scratch_); tap_scratch_ = nullptr; }
    if (h_tap_) { strata::core::host_free_guarded(h_tap_); h_tap_ = nullptr; m_tap_ = nullptr; }
    if (logit_bias_device_) { cudaFree(logit_bias_device_); logit_bias_device_ = nullptr; }
    for (float*& b : slot_bias_dev_) { if (b) { cudaFree(b); b = nullptr; } }
    if (slot_hist_d_) { cudaFree(slot_hist_d_); slot_hist_d_ = nullptr; slot_hist_cap_ = 0; }
    if (cs_ && cs_ != ext_stream_) cudaStreamDestroy(cs_);   // set_stream: the stage's stream, shared, not ours
    cs_ = nullptr;
    if (sh_cs_) { cudaStreamDestroy(sh_cs_); sh_cs_ = nullptr; }
    if (copy_) { (void) verify_init_sync_stream(copy_); cudaStreamDestroy(copy_); copy_ = nullptr; }
    if (tap_cs_) { (void) verify_init_sync_stream(tap_cs_); cudaStreamDestroy(tap_cs_); tap_cs_ = nullptr; }
    if (tap_ev_) { cudaEventDestroy(tap_ev_); tap_ev_ = nullptr; }
    if (side_) { (void) verify_init_sync_stream(side_); cudaStreamDestroy(side_); side_ = nullptr; }
    if (side2_) { (void) verify_init_sync_stream(side2_); cudaStreamDestroy(side2_); side2_ = nullptr; }
    for (cudaEvent_t* ep : {&mfork_, &mjoin_, &pfork_, &pjoin_})
        if (*ep) { cudaEventDestroy(*ep); *ep = nullptr; }
    if (commit_done_) { cudaEventDestroy(commit_done_); commit_done_ = nullptr; }
    if (ev_done_) { cudaEventDestroy(ev_done_); ev_done_ = nullptr; }
    if (ev_commit_) { cudaEventDestroy(ev_commit_); ev_commit_ = nullptr; }
    if (prof_pin_) { cudaFreeHost(prof_pin_); prof_pin_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    for (cudaStream_t& s : df_side_)
        if (s) { (void) verify_init_sync_stream(s); cudaStreamDestroy(s); s = nullptr; }
    if (df_fork_) { cudaEventDestroy(df_fork_); df_fork_ = nullptr; }
    for (cudaEvent_t& e : df_join_)
        if (e) { cudaEventDestroy(e); e = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
    if (mk_counters_) { cudaFree(mk_counters_); mk_counters_ = nullptr; }
    hcount_d_ = nullptr;   // carved in arena_
    had_sx_ = nullptr;
    had_sh_ = nullptr;
    // h_tok_..h_ymiss_ (17 staging buffers) are coalesced into one mapped allocation rooted at h_tok_.
    void* hosts[] = {h_tok_, h_plan_, herr_h_, hdrop_h_, h_bal_, trace_h_};
    for (void* h : hosts)
        if (h) strata::core::host_free_guarded(h);
    h_tok_ = nullptr; m_tok_ = nullptr;
    h_plan_ = nullptr; m_plan_ = nullptr;
    herr_h_ = nullptr; herr_d_ = nullptr;
    hdrop_h_ = nullptr; hdrop_d_ = nullptr;
    h_bal_ = nullptr; m_bal_ = nullptr;
    trace_h_ = nullptr; trace_m_ = nullptr; trace_n_ = 0;
    // Release host scratch vector capacities cleanly on teardown.
    auto release_vec = [](auto& v) { v.clear(); v.shrink_to_fit(); };
    for (auto& tail : slot_tail_) release_vec(tail);
    release_vec(slot_tail_);
    release_vec(slots_);
    release_vec(slot_sp_);
    release_vec(slot_bias_dev_);
    release_vec(slot_hist_h_);
    release_vec(pl_ple_rows_);
    release_vec(logit_bias_host_);
    release_vec(prof_h_);
    release_vec(tap_req_);
    release_vec(tap_layers_);
    release_vec(tap_slot_);
    release_vec(tap_split_host_);
    release_vec(bal_p_);
    release_vec(bal_nc_);
    release_vec(bal_np_);
    release_vec(bal_ok_);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    release_vec(prio_forks_);
    release_vec(prio_tails_);
#endif
}

int Verifier::tap_total() const {
    int n = 0;
    if (g_ == nullptr) return 0;
    for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1) ++n;
    return n;
}

bool Verifier::tapping_chain() const {
    if (g_ == nullptr || tap_req_.empty()) return false;
    int have = 0;
    for (const Verifier* v = this; v != nullptr; v = v->next_) {
        have += (int) v->tap_layers_.size();
        if (v->tap_layers_.size() > 0 && !v->tap_on_) return false;
        if (v->le_ >= g_->n_layers) break;
    }
    return have == tap_total();
}

bool Verifier::gather_taps_host(float* dst, int row0, int rows, std::string& err) {
    if (rows <= 0) return true;
    if (dst == nullptr || g_ == nullptr || row0 < 0) {
        err = "verify: invalid tap host gather arguments";
        return false;
    }
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    if (nt_all <= 0 || N <= 0) return true;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const int64_t nv = (int64_t) v->tap_layers_.size();
            if (nv <= 0) {
                if (v->le_ >= g_->n_layers) break;
                continue;
            }
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                (void) cudaGetLastError();
                if (v->tap_cs_ != nullptr) { cudaStreamDestroy(v->tap_cs_); v->tap_cs_ = nullptr; }
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            if (v->tap_dev_ == nullptr || row0 > v->max_t_ || rows > v->max_t_ - row0 ||
                (size_t) nv > (std::numeric_limits<size_t>::max)() / ((size_t) N * sizeof(float)) ||
                (size_t) rows > (std::numeric_limits<size_t>::max)() / ((size_t) nv * (size_t) N * sizeof(float))) {
                err = "verify: tap gather host bounds/overflow";
                return false;
            }
            int slot0 = 0;
            for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1 && l < v->lb_) ++slot0;
            if (nv == nt_all && slot0 == 0) {
                const size_t total_bytes = (size_t) rows * (size_t) (nv * N) * sizeof(float);
                const cudaError_t ce = cudaMemcpyAsync(dst, v->tap_dev_ + (size_t) row0 * (size_t) (nv * N),
                                                       total_bytes, cudaMemcpyDeviceToHost, v->tap_cs_);
                if (ce != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
            } else {
                const size_t row_bytes = (size_t) (nv * N) * sizeof(float);
                for (int r = 0; r < rows; ++r) {
                    const cudaError_t ce = cudaMemcpyAsync(dst + ((size_t) r * (size_t) nt_all + (size_t) slot0) * (size_t) N,
                                                           v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N), row_bytes,
                                                           cudaMemcpyDeviceToHost, v->tap_cs_);
                    if (ce != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: the tap gather to the host: ") + cudaGetErrorString(ce); return false; }
                }
            }
            if (verify_init_sync_stream(v->tap_cs_) != cudaSuccess) { err = "verify: the tap gather to the host did not finish"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

bool Verifier::gather_taps(float* landing, int landing_device, int row0, int rows, int dst_row0, cudaStream_t wait_stream, std::string& err) {
    if (rows <= 0) return true;
    if (landing == nullptr || g_ == nullptr || row0 < 0 || dst_row0 < 0) {
        err = "verify: invalid tap gather arguments";
        return false;
    }
    const int64_t N = g_->n_embd;
    const int nt_all = tap_total();
    if (nt_all <= 0 || N <= 0) return true;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (!v->tap_layers_.empty() && v->tap_on_) {
            const int64_t nv = (int64_t) v->tap_layers_.size();
            if (nv <= 0) {
                if (v->le_ >= g_->n_layers) break;
                continue;
            }
            const OnDevice on_stage(v->device_);
            if (v->tap_cs_ == nullptr &&
                (cudaStreamCreateWithFlags(&v->tap_cs_, cudaStreamNonBlocking) != cudaSuccess ||
                 cudaEventCreateWithFlags(&v->tap_ev_, cudaEventDisableTiming) != cudaSuccess)) {
                (void) cudaGetLastError();
                if (v->tap_cs_ != nullptr) { cudaStreamDestroy(v->tap_cs_); v->tap_cs_ = nullptr; }
                err = "verify: the tap gather stream could not be created";
                return false;
            }
            // this stage's first tap among all of them: the requested layers below its first layer
            if (v->tap_dev_ == nullptr || row0 > v->max_t_ || rows > v->max_t_ - row0 ||
                dst_row0 > (std::numeric_limits<int>::max)() - rows ||
                (size_t) nv > (std::numeric_limits<size_t>::max)() / ((size_t) N * sizeof(float)) ||
                (size_t) rows > (std::numeric_limits<size_t>::max)() / ((size_t) nv * (size_t) N * sizeof(float))) {
                err = "verify: tap gather bounds/overflow";
                return false;
            }
            int slot0 = 0;
            for (int l : tap_req_) if (l >= 0 && l < g_->n_layers - 1 && l < v->lb_) ++slot0;
            if (nv == nt_all && slot0 == 0) {
                const float* src = v->tap_dev_ + (size_t) row0 * (size_t) (nv * N);
                float* dst = landing + (size_t) dst_row0 * (size_t) (nt_all * N);
                const size_t total_bytes = (size_t) rows * (size_t) (nv * N) * sizeof(float);
                const cudaError_t ce = v->device_ == landing_device
                    ? cudaMemcpyAsync(dst, src, total_bytes, cudaMemcpyDeviceToDevice, v->tap_cs_)
                    : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, total_bytes, v->tap_cs_);
                if (ce != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
            } else {
                const size_t row_bytes = (size_t) (nv * N) * sizeof(float);
                for (int r = 0; r < rows; ++r) {
                    const float* src = v->tap_dev_ + (size_t) (row0 + r) * (size_t) (nv * N);
                    float* dst = landing + ((size_t) (dst_row0 + r) * (size_t) nt_all + (size_t) slot0) * (size_t) N;
                    const cudaError_t ce = v->device_ == landing_device
                        ? cudaMemcpyAsync(dst, src, row_bytes, cudaMemcpyDeviceToDevice, v->tap_cs_)
                        : cudaMemcpyPeerAsync(dst, landing_device, src, v->device_, row_bytes, v->tap_cs_);
                    if (ce != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: the tap gather copy: ") + cudaGetErrorString(ce); return false; }
                }
            }
            if (cudaEventRecord(v->tap_ev_, v->tap_cs_) != cudaSuccess) { (void) cudaGetLastError(); err = "verify: the tap gather event"; return false; }
            const OnDevice on_dst(landing_device);
            if (cudaStreamWaitEvent(wait_stream, v->tap_ev_, 0) != cudaSuccess) { (void) cudaGetLastError(); err = "verify: the drafter stream cannot wait on a stage's taps"; return false; }
        }
        if (v->le_ >= g_->n_layers) break;
    }
    return true;
}

// STRATA_TAP_FILE: one record per row of the window: int32 position, int32 input token, then n_taps x n_embd floats
void Verifier::tap_write(int T, const int32_t* tokens, int64_t pos0) {
    if (tap_file_ == nullptr || g_ == nullptr || tokens == nullptr || T <= 0 || T > max_t_) return;
    const float* src = h_tap_;
    size_t per = tap_layers_.size() * (size_t) g_->n_embd;
    if (tap_split_) {   // a layer split - every stage's rows come to the host through the drafter's gather
        std::string gerr;
        if (!gather_taps_host(tap_split_host_.data(), 0, T, gerr)) { std::fprintf(stderr, "strata: STRATA_TAP_FILE (split): %s\n", gerr.c_str()); return; }
        src = tap_split_host_.data();
        per = (size_t) tap_total() * (size_t) g_->n_embd;
    }
    if (src == nullptr) return;
    for (int t = 0; t < T; ++t) {
        const int32_t hdr[2] = {(int32_t) (pos0 + t), tokens[t]};
        if (std::fwrite(hdr, sizeof hdr, 1, tap_file_) != 1 ||
            std::fwrite(src + (size_t) t * per, sizeof(float), per, tap_file_) != per) {
            std::fprintf(stderr, "strata: STRATA_TAP_FILE write failed\n");
            break;
        }
    }
    std::fflush(tap_file_);
}

bool Verifier::set_logit_bias(const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_logit_bias(bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;   // (the Metal window never sets le_: -1 = the last stage)
    const OnDevice on_device(device_);
    if (!bias.empty() && bias.size() != (size_t) n_vocab_) {
        err = "logit_bias vocabulary size mismatch"; return false;
    }
    if (bias != logit_bias_host_ && !bias.empty()) {
        const size_t bytes = bias.size() * sizeof(float);
        if (!logit_bias_device_ && cudaMalloc((void**) &logit_bias_device_, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "cannot upload logit_bias"; return false;
        }
        logit_bias_host_ = bias;
        cudaError_t ce = cs_ != nullptr
            ? cudaMemcpyAsync(logit_bias_device_, logit_bias_host_.data(), bytes, cudaMemcpyHostToDevice, cs_)
            : cudaMemcpy(logit_bias_device_, logit_bias_host_.data(), bytes, cudaMemcpyHostToDevice);
        if (ce == cudaSuccess && cs_ != nullptr) {
            ce = verify_init_sync_stream(cs_);
        }
        if (ce != cudaSuccess) {
            (void) cudaGetLastError();
            logit_bias_host_.clear();
            logit_bias_host_.shrink_to_fit();
            err = "cannot upload logit_bias"; return false;
        }
    } else if (bias.empty()) {
        logit_bias_host_.clear();
        logit_bias_host_.shrink_to_fit();
    }
    sampling_.logit_bias = bias.empty() ? nullptr : logit_bias_device_;
    return true;
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    release_gpu_within_fn().store(&release_live_verifiers_within);
    if (cudaGetDevice(&device_) != cudaSuccess) {   // a layer split's stage on another GPU: its streams, graphs and buffers live there
        (void) cudaGetLastError();
        err = "verify: no active GPU device";
        return false;
    }
    rr_stats_ = route_resident_cfg().stats_on(device_);   // STRATA_ROUTE_RESIDENT: this GPU's counters, outside graph capture
    strata::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    strata::kernels::fused_gr_persist_init();   // opt-in STRATA_HC_PERSIST=1 (HIP)
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
#if defined(STRATA_GPU_METAL)
    if (metal_ == nullptr) metal_ = strata::metal_engine::window_create();
    // #879: last_stage() reads le_, and its default is set below only where the CUDA prepare runs; this branch
    // returns before that line, so without it the #879 gates (note_nonfinite's, and the host row scan's
    // nan_guard_on() && last_stage()) never open on the Mac and the guard silently stays off (#3287).
    if (le_ < 0) le_ = g.n_layers;
    if (!strata::metal_engine::window_init(metal_, g, ss, max_t, ss.qsa_states[ss.qsa_primary()].max_cells, &n_vocab_, err)) return false;
    if (!tap_req_.empty()) {   // DFlash2: the Metal window writes the taps itself (metal/src/engine/dflash2.inc); tap_dev() is its unified-memory buffer
        const float* tp = nullptr;
        if (!strata::metal_engine::window_taps(metal_, tap_req_, &tp, err)) return false;
        tap_layers_ = tap_req_;
        tap_dev_ = const_cast<float*>(tp);
        tap_on_ = true;
    }
    return true;
#endif
    // a window past kVerifyMaxT tokens runs as two token groups of at most kVerifyMaxT (record_window): the CPU experts
    // see one group at a time (and take a wider group as jobs of at most cpu::MAXT tokens)
    if (max_t < 2 || max_t > strata::kernels::kVerifyLongT) {
        err = "verify: the window must hold 2.." + std::to_string(strata::kernels::kVerifyLongT) + " tokens";
        return false;
    }
    if (hits.d_res == nullptr || hits.blob <= 0 || (hits.n_slots > 0 && hits.cache_base == nullptr)) {
        err = "verify: needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, setup --draft-vocab en, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!strata::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != (int) strata::core::kCompiledGeometry.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const strata::kernels::QsaShapes s = shapes_of(g);
    cap_ = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

#if defined(STRATA_USE_HIP)
    cudaDeviceProp dev_props{};
    int dev_props_state = -1;   // -1 unqueried, 0 failed, 1 ok
    auto get_dev_props = [&]() -> const cudaDeviceProp* {
        if (dev_props_state < 0) {
            if (cudaGetDeviceProperties(&dev_props, device_) == cudaSuccess) {
                dev_props_state = 1;
            } else {
                (void) cudaGetLastError();
                dev_props_state = 0;
            }
        }
        return dev_props_state == 1 ? &dev_props : nullptr;
    };
    int gfx1101_cached = -1;
    auto is_gfx1101 = [&]() -> bool {
        if (gfx1101_cached < 0) {
            const cudaDeviceProp* props = get_dev_props();
            gfx1101_cached = (props != nullptr &&
                              strata::kernels::gfx_arch_is(props->gcnArchName, "gfx1101")) ? 1 : 0;
        }
        return gfx1101_cached != 0;
    };
#endif
    swift_sparse_page_resolve_ = false;
    swift_no_qsa_tail_ = false;
    swift_compact_positions_ = false;
    sparse_logit_readback_ = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (env_opt_bool("STRATA_SWIFT_SPARSE_LOGIT_READBACK") == 1 && head_ && head_->loaded() &&
        head_->type() == 14 && head_->n_in() == 2048 && head_->n_out() == 248320 && !head_->is_split() &&
        !head_->on_host() && strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        sparse_logit_readback_ = is_gfx1101();
        (void) cudaGetLastError();
    }
    if (env_opt_bool("STRATA_SWIFT_VERIFY_QSA_PAGE_SCAN") == 1 &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        const cudaDeviceProp* props = get_dev_props();
        swift_sparse_page_resolve_ = props && props->warpSize == 32 && is_gfx1101();
        (void) cudaGetLastError();
    }
    if (env_opt_bool("STRATA_SWIFT_QSA_SELF_NO_SNAPSHOT") == 1 &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        swift_no_qsa_tail_ = is_gfx1101();
        (void) cudaGetLastError();
    }
    if (env_opt_bool("STRATA_SWIFT_VERIFY_POS_COMPACT") == 1 && lb_ == 0 && le_ == g.n_layers &&
        !hand_in_ && !hand_out_ && T <= 32 && strata::kernels::SwiftVerifyPositions::matches(NH, NKV, IQ) &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        swift_compact_positions_ = is_gfx1101();
        (void) cudaGetLastError();
    }
#endif
    swift_verify_ple_q8_ = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (env_opt_bool("STRATA_SWIFT_VERIFY_PLE_Q8") == 1 && ss.ple.ready() &&
        ss.ple.table->verify_q8_eligible() && N == 2048 && lb_ == 0 && le_ == g.n_layers &&
        !hand_in_ && !hand_out_ && !next_ && !split_ &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        swift_verify_ple_q8_ = is_gfx1101();
        (void) cudaGetLastError();
    }
#endif
    ple_history_log_ = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (ss.ple.ready() && ple_stage() && env_opt_bool("STRATA_PLE_HISTORY_LOG") == 1) {
        ple_history_log_ = is_gfx1101();
        (void) cudaGetLastError();
        if (ple_history_log_) strata::dispatch::note("verify: compact PLE history eviction log enabled");
    }
#endif

    // ---- mapped staging: coalesce all 17 staging buffers into one 64-byte cache-line-aligned allocation
    // (saves 16 ROCm GPUVM mappings and keeps handshake flags on separate cache lines on Ryzen 7 9700X).
    {
        auto carve_mapped = [&](MappedBump& mb) {
            mb.take(T * 4, h_tok_, m_tok_);
            mb.take(T * strata::kernels::kStepCount * 4, h_step_, m_step_);
            if (!swift_compact_positions_) mb.take(T * (NH + NKV + IQ) * 4, h_pos_, m_pos_);
            else h_pos_ = m_pos_ = nullptr;
            mb.take(verify_commit_word_count(T, ple_history_log_) * 4 + 16, h_commit_, m_commit_);
            mb.take(T * N * 4, h_ple_, m_ple_);
            mb.take(T * 4 + 16, h_out_, m_out_);
            mb.take((size_t) strata::kernels::kVerifyLongT * strata::kernels::kNonfiniteBlocks * 4, h_nf_, m_nf_);
            mb.take(T * N * 4, h_x_, m_x_);
            mb.take(T * K * 4, h_ids_, m_ids_);
            mb.take(T * K * 4, h_w_, m_w_);
            mb.take(64, h_seq_, m_seq_);
            mb.take(64, h_flag_, m_flag_);
            mb.take(64, h_flagA_, m_flagA_);
            mb.take(64, h_flagB_, m_flagB_);
            mb.take(64, h_plan_err_, m_plan_err_);
            mb.take(64, h_mk_stall_, m_mk_stall_);
            mb.take(T * K * N * 4, h_ymiss_, m_ymiss_);
        };
        MappedBump mc;
        carve_mapped(mc);
        if (mc.overflow || mc.used == 0) {
            err = "verify: mapped staging size overflow";
            return false;
        }
        void* h_base = nullptr;
        void* m_base = nullptr;
        if (!mapped(mc.used, &h_base, &m_base)) {
            err = "verify: mapped staging allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        MappedBump mr;
        mr.h = static_cast<uint8_t*>(h_base);
        mr.m = static_cast<uint8_t*>(m_base);
        carve_mapped(mr);
    }
    if (h_mk_stall_ != nullptr) *h_mk_stall_ = 0u;
    if (g_megakernel() && mk_counters_ == nullptr) mk_counters_ = strata::kernels::mk_counters_alloc();
    // DFlash2 taps: set_taps (the drafter) or STRATA_TAP_FILE (the research dump); off, and nothing is allocated or captured, otherwise
    const char* tap_path = std::getenv("STRATA_TAP_FILE");
    if (tap_path != nullptr && tap_path[0] == '\0') tap_path = nullptr;
    // A layer split's stage taps the requested layers inside its own range [lb_, le_) into its own buffer [max_t][its taps][n_embd];
    // gather_taps() lands every stage's rows on the drafter's card.  The research dump (STRATA_TAP_FILE) needs the whole model in one verifier.
    const bool tap_whole = lb_ == 0 && le_ == g.n_layers;
    // on a layer split the research dump rides the drafter's mechanism - each stage keeps the requested layers of its
    // own range (tap_req_, as set_taps would), and the first stage owns the file and gathers the chain's rows to the host.
    // Not when a drafter already claimed the taps (tap_req_ set): its layers are its own.
    const char* tap_split_path = nullptr;
    if (!tap_whole) {
        if (tap_path != nullptr && tap_req_.empty()) {
            verify_init_parse_tap_layers(std::getenv("STRATA_TAP_LAYERS"), (int) g.n_layers - 1, tap_req_);
            std::sort(tap_req_.begin(), tap_req_.end());
            tap_req_.erase(std::unique(tap_req_.begin(), tap_req_.end()), tap_req_.end());
            if (lb_ == 0 && !tap_req_.empty()) tap_split_path = tap_path;
            if (lb_ == 0 && tap_req_.empty())
                std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: STRATA_TAP_LAYERS names no layer in 0..%lld\n",
                             (long long) g.n_layers - 2);
        } else if (tap_path != nullptr && lb_ == 0) {
            std::fprintf(stderr, "strata: STRATA_TAP_FILE ignored: the drafter owns this layer split's taps\n");
        }
        tap_path = nullptr;
    }
    if (tap_path != nullptr || !tap_req_.empty()) {
        tap_layers_.clear();
        if (tap_path == nullptr) {
            const auto style = tap_block_input_ ? tap_plan::Style::BlockInput : tap_plan::Style::Output;
            tap_layers_ = tap_plan::stage_layers(tap_req_, style, lb_, le_, g.n_layers);
        } else {
            verify_init_parse_tap_layers(std::getenv("STRATA_TAP_LAYERS"), (int) g.n_layers - 1, tap_layers_);
            std::sort(tap_layers_.begin(), tap_layers_.end());
            tap_layers_.erase(std::unique(tap_layers_.begin(), tap_layers_.end()), tap_layers_.end());
        }
        tap_slot_.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_layers_.size(); ++i) tap_slot_[(size_t) tap_layers_[i]] = (int) i;
        const size_t nt = tap_layers_.size();
        if (nt == 0 && tap_path == nullptr) {
            // a stage that holds none of the tapped layers: nothing to keep, nothing captured
        } else
        if (nt == 0 || cudaMalloc((void**) &tap_dev_, (size_t) T * nt * N * 4) != cudaSuccess ||
            (tap_path != nullptr && (cudaMalloc((void**) &tap_scratch_, (size_t) HC * N * 4) != cudaSuccess ||
                                     !mapped((size_t) T * nt * N * 4, (void**) &h_tap_, (void**) &m_tap_)))) {
            (void) cudaGetLastError();
            err = "verify: the DFlash2 tap buffers could not be allocated";
            return false;
        }
        if (tap_path != nullptr) {
            tap_file_ = std::fopen(tap_path, "wb");
            if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_path; return false; }
            const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt};
            bool hdr_ok = std::fwrite(hdr, sizeof hdr, 1, tap_file_) == 1;
            for (int l : tap_layers_) { const int32_t v = l; if (std::fwrite(&v, sizeof v, 1, tap_file_) != 1) hdr_ok = false; }
            if (!hdr_ok) { std::fclose(tap_file_); tap_file_ = nullptr; err = "verify: failed writing STRATA_TAP_FILE header"; return false; }
            std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row\n", tap_path, nt, (long long) N);
        }
        tap_on_ = true;
    }
    if (tap_split_path != nullptr) {
        const size_t nt_all = (size_t) tap_total();
        tap_file_ = std::fopen(tap_split_path, "wb");
        if (tap_file_ == nullptr) { err = std::string("verify: cannot write STRATA_TAP_FILE ") + tap_split_path; return false; }
        const int32_t hdr[4] = {0x50415453 /* 'STAP' */, 1, (int32_t) N, (int32_t) nt_all};
        bool hdr_ok = std::fwrite(hdr, sizeof hdr, 1, tap_file_) == 1;
        for (int l : tap_req_) { const int32_t v = l; if (std::fwrite(&v, sizeof v, 1, tap_file_) != 1) hdr_ok = false; }
        if (!hdr_ok) { std::fclose(tap_file_); tap_file_ = nullptr; err = "verify: failed writing STRATA_TAP_FILE header"; return false; }
        tap_split_host_.assign((size_t) T * nt_all * (size_t) N, 0.0f);
        tap_split_ = true;
        std::fprintf(stderr, "strata: STRATA_TAP_FILE %s: %zu taps of %lld floats per row (layer split: gathered from every stage)\n", tap_split_path, nt_all, (long long) N);
    }
    if (bal_ != nullptr) {   // set_pcie_balance: four stamp words per (layer, group)
        if (!mapped((size_t) g.n_layers * 2 * 4 * 8, (void**) &h_bal_, (void**) &m_bal_)) {
            err = "verify: mapped balance stamps allocation failed";
            return false;
        }
        bal_p_.assign((size_t) g.n_layers * 2, 0.0);
        bal_nc_.assign((size_t) g.n_layers * 2, 0);
        bal_np_.assign((size_t) g.n_layers * 2, 0);
        bal_ok_.assign((size_t) g.n_layers * 2, 0);
        bal_->on = true;
    }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    // | pad | dst2(kStagingBlobs u64)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        dst2_off_ = (ptr_off + 4 * cap + (cap + 1) + 1 + 1) & ~1ll;
        plan_i32_ = dst2_off_ + 2 * kStagingBlobs;
        if (!mapped((size_t) plan_i32_ * 4 * 2 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed " + strata::core::pin_exhausted_hint();
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.dst2 = (unsigned long long*) (h_plan_ + dst2_off_);
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.fetch = &Verifier::fetch_dma;
        sink_.ctx = this;
    }

    // APR: the rotated copy of the expert input (nat_xr_, T x N floats) and device Hadamard sign vectors
    // are only allocated/uploaded when a layer in [lb_, le_) actually uses Hadamard folding.
    const auto& exp_lay = strata::kernels::cpu::expert_layout();
    const bool native_exp = exp_lay.native;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // One capture marker must not certify a mixture of stock and tiled layers.
    const char* fetch_flag = std::getenv("STRATA_FETCH_REBASE");
    fetch_rebase_ = fetch_flag && std::strcmp(fetch_flag, "1") == 0 && is_gfx1101() &&
                    native_exp && le_ <= static_cast<int64_t>(exp_lay.bytes.size());
    for (int64_t l = lb_; fetch_rebase_ && l < le_; ++l)
        fetch_rebase_ = strata::kernels::fetch_tiles::blocks(exp_lay.blob_bytes(l)) > 0;
#endif
    bool had_gu_any = false;
    bool had_d_any = false;
    if (native_exp) {
        const size_t l0 = (size_t) lb_;
        const size_t l1 = std::min<size_t>((size_t) le_, exp_lay.fmt.size());
        for (size_t l = l0; l < l1; ++l) {
            had_gu_any = had_gu_any || exp_lay.fmt[l].had_gu;
            had_d_any = had_d_any || exp_lay.fmt[l].had_d;
        }
    }
    // ---- streams & events first so arena initialization and uploads run stream-asynchronously on cs_
    int gp_lo = 0, gp_hi = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool gprio = graph_prio_on() && cudaDeviceGetStreamPriorityRange(&gp_lo, &gp_hi) == cudaSuccess && gp_lo != gp_hi;
    if (graph_prio_on() && !gprio) (void) cudaGetLastError();
#else
    const bool gprio = false;
#endif
    const int gp_mid = gprio ? (gp_lo + gp_hi) / 2 : 0;
    if (gprio) std::fprintf(stderr, "strata verify: STRATA_GRAPH_PRIO: stream priorities side %d, cs / side2 %d, shared expert %d\n",
                            gp_hi, gp_mid, gp_lo);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool piped_hi_prio = verify_init_piped_concurrent_prio();
#endif
    auto make_stream = [&](cudaStream_t* s, int gp = 0) -> cudaError_t {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        int lo = 0, top = 0;
        if (piped_hi_prio) {
            if (cudaDeviceGetStreamPriorityRange(&lo, &top) == cudaSuccess &&
                cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, top) == cudaSuccess)
                return cudaSuccess;
            cudaGetLastError();
        }
        if (gprio) {
            if (cudaStreamCreateWithPriority(s, cudaStreamNonBlocking, gp) == cudaSuccess) return cudaSuccess;
            cudaGetLastError();
        }
#else
        (void) gp;
#endif
        return cudaStreamCreateWithFlags(s, cudaStreamNonBlocking);
    };
    bool copy_made = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_COPY_HIP_PRIO=1 (opt-in): the copy stream at high priority, so it gets a hardware queue of
    // its own (ROCm hands queues out per priority).  Sharing one with the window's stream, --pcie-mode dma's copies and
    // their host function queue behind the window's graph, which spins on the flag they raise (a timeout at layer 1).
    {
        const bool cp = verify_init_copy_hip_prio();
        int lo = 0, hi = 0;
        if (cp && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            copy_made = hipStreamCreateWithPriority(&copy_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!copy_made && make_stream(&copy_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: copy stream create failed";
        return false;
    }
    if (ext_stream_ != nullptr) cs_ = ext_stream_;   // set_stream (pipelined windows): the stage's shared stream
    else if (make_stream(&cs_, gp_mid) != cudaSuccess) { (void) cudaGetLastError(); cs_ = nullptr; }
    if (cs_ == nullptr || make_stream(&sh_cs_, gp_lo) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: stream create failed";
        return false;
    }
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: event create failed";
        return false;
    }
    {   // STRATA_DF_BRANCH=1 (opt-in): the mixer's side branches (read dynamically).
        const char* v = std::getenv("STRATA_DF_BRANCH");
        df_branch_ = verify_init_parse_long(v, 0) != 0;
        if (df_branch_ && df_fork_ == nullptr) {
            bool okb = cudaEventCreateWithFlags(&df_fork_, cudaEventDisableTiming) == cudaSuccess;
            for (int i = 0; i < 2 && okb; ++i)
                okb = cudaStreamCreateWithFlags(&df_side_[i], cudaStreamNonBlocking) == cudaSuccess &&
                      cudaEventCreateWithFlags(&df_join_[i], cudaEventDisableTiming) == cudaSuccess;
            if (!okb) { cudaGetLastError(); df_branch_ = false; }
        }
    }
    if (g_side_mixer() > 0 &&
        ((gprio ? make_stream(&side_, gp_hi) : cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&mfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&mjoin_, cudaEventDisableTiming) != cudaSuccess ||
        (gprio ? make_stream(&side2_, gp_mid) : cudaStreamCreateWithFlags(&side2_, cudaStreamNonBlocking)) != cudaSuccess ||
        cudaEventCreateWithFlags(&pfork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pjoin_, cudaEventDisableTiming) != cudaSuccess)) {
        (void) cudaGetLastError();
        err = "verify: the mixer branch's stream / events could not be created";
        return false;
    }

    // ---- compute arena-resident optional feature flags dynamically before carving so all scratch buffers coalesce into arena_
    prof_on_ = ::strata::platform::env_flag("STRATA_VERIFY_PROFILE");
    {
        const char* rs = std::getenv("STRATA_ROUTE_STATS");
        rs_on_ = rs != nullptr && rs[0] == '1';
    }
    const size_t nrs = rs_on_ ? (size_t) 17 * (size_t) g.n_layers * 16 : 0;
    const size_t np  = prof_on_ ? (size_t) g.n_layers * kProfPer + 4 : 0;

    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    all_resident_ = false;
    ar_off_ = false;
    h_res_ = hits.h_res;
    if (hits.h_res == nullptr || hits.d_res == nullptr || hits.cache_base == nullptr)
        strata::dispatch::note("init: all-resident graph declined: no expert table on this device (no cache, or no residency map)");
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        const char* v_ar = std::getenv("STRATA_VERIFY_ALL_RESIDENT");
        if (v_ar == nullptr || verify_init_parse_long(v_ar, 1) != 0) {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            all_resident_ = all_ok;
            if (all_ok) strata::dispatch::note("init: all-resident graph selected (every expert of this stage is in VRAM)");
            else strata::dispatch::note("init: all-resident graph declined: some expert is not resident (doorbell graph with CPU / PCIe experts)");
        } else
            strata::dispatch::note("init: all-resident graph declined: STRATA_VERIFY_ALL_RESIDENT=0");
    }
    // E-6: device-side planning / hit-group planning (read dynamically so tests can toggle env vars)
    const char* dh_env = std::getenv("STRATA_VERIFY_DEVICE_HITS");
    const bool dh_env_on = device_hits_env_on(dh_env);
    {
        const char* v = std::getenv("STRATA_VERIFY_DEVICE_PLAN");
        if (v == nullptr) v = dh_env;
        device_plan_ = !all_resident_ && !always_publish_ && (v != nullptr && verify_init_parse_long(v, 0) != 0);
        device_hits_ = !all_resident_ && !always_publish_ && hits.d_res != nullptr && hits.cache_base != nullptr &&
                       (dh_env_on || strata::core::is_zero_copy_moe_mailbox_enabled());
        if (device_hits_) device_plan_ = false;
    }
    bool mall_trace = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // A cold-only request must not silently fall back to the old unconditional arm.
    swift_mall_ = false;
    if (strata::kernels::swift_mall::enabled(std::getenv("STRATA_L2_PF"), std::getenv("STRATA_SWIFT_MALL_COLD")) &&
        device_hits_ && dh_env_on &&
        lb_ == 0 && le_ == g.n_layers &&
        SwiftMidTopK::geometry(g.n_layers, g.n_expert, ss.k, g.n_embd, g.n_ff) &&
        !ColdDynamicTopKConfig::from_env().enabled && tail_skip_rank() == 0 &&
        !::strata::platform::env_flag("STRATA_MOE_DECOUPLED_K1") && !::strata::platform::env_flag("STRATA_MOE_DECOUPLED_K2")) {
        swift_mall_ = is_gfx1101();
        const char* trace = std::getenv("STRATA_SWIFT_MALL_TRACE");
        mall_trace = swift_mall_ && trace && std::strcmp(trace, "1") == 0;
    }
#endif
    swift_router_t1_plan_ = false;
    swift_resident_plan_mask_ = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool t1_plan = env_opt_bool("STRATA_SWIFT_T1_ROUTER_PLAN") == 1;
    const bool mask_plan = env_opt_bool("STRATA_SWIFT_RESIDENT_PLAN_MASK") == 1;
    if ((t1_plan || mask_plan) && lb_ == 0 && le_ == g.n_layers &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        const bool eligible = is_gfx1101();
        swift_router_t1_plan_ = t1_plan && eligible;
        swift_resident_plan_mask_ = mask_plan && eligible;
        (void) cudaGetLastError();
    }
#endif
    const bool need_hcount   = (hflag_out_d_ != nullptr && hcount_d_ == nullptr);
    const bool need_qcnt     = (g_qfuse() || g_qfuse_hc());
    const bool need_skip     = device_plan_;
    const bool need_slot_off = (all_resident_ || device_plan_ || device_hits_) && hits.slot_off != nullptr && hits.n_slots > 0;
    const bool need_head     = (le_ == g.n_layers);
    const uint64_t hit_scratch_bytes = native_exp
        ? strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)
        : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff);

    bool record_gdn_commit = false;
    gdn_replay_prefix_ = false;
#if defined(__linux__) && defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (gdn_commit_log_allowed_ && env_opt_bool("STRATA_GDN_COMMIT_FACTORS") == 1 &&
        env_opt_bool("STRATA_GDN_ROLLING_COMMIT") == 1 && env_opt_bool("STRATA_GDN_FUSE_HISTORY") == 1 &&
        env_opt_bool("STRATA_COMMIT_BATCH") != 0 && !g_megakernel() && !env_nonzero("STRATA_DBG_GDN") &&
        (env_opt_bool("STRATA_GDN_COMMIT_SPLIT") != 0 || env_opt_bool("STRATA_GDN_SPLIT") == 1) &&
        g.ssm_state_size == kernels::gdn_commit_log::kState && g.ssm_d_conv == 4 &&
        ZV == HV * kernels::gdn_commit_log::kState && C <= 512 * HV) {
        const cudaDeviceProp* p = get_dev_props();
        record_gdn_commit = p != nullptr && std::strncmp(p->gcnArchName, "gfx1101", 7) == 0;
        // A replay receipt represents the 30 GDN layers once each. No
        // partial stage, repeated Alesha core, or alternate state shape.
        gdn_replay_prefix_ = record_gdn_commit && is_gfx1101() &&
            p->warpSize == 32 && ss.alesha_loop == nullptr && lb_ == 0 && le_ == g.n_layers &&
            N == 2048 && g.n_layers == 40 && nG == 30 && HV == 32 && g.ssm_k_heads == 16 &&
            C == 8192 && env_opt_bool("STRATA_GDN_REPLAY_PREFIX") == 1;
    }
#endif
    // ---- the device arena: the same sequence counted, then carved (coalescing all small scratch cudaMallocs)
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * strata::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(verify_commit_word_count(T, ple_history_log_));
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        // the q8_1 activations of one token group (or one column chunk of the head): at most kVerifyMaxT columns
        const int qcols = (int) std::min<uint64_t>(T, (uint64_t) strata::kernels::kVerifyMaxT);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        sh_xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes(max_in, qcols));
        xil_ = b.take<uint8_t>(strata::kernels::native_q8_1_il_bytes(max_in, (std::max)(4, qcols)));   // 147-verify: 5-8 columns too
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        gdn_commit_log_ = record_gdn_commit ? b.take<float>(nG * T * (ZV + HV)) : nullptr;
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); y_dummy_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        if (select_long_on() && !select_long_explicit_wide_masks() &&
            strata::kernels::qsa_topk_multi_scratch_ints(T) > 0)   // STRATA_SELECT_LONG only
            topk_scratch_ = b.take<int32_t>((uint64_t) strata::kernels::qsa_topk_multi_scratch_ints(T));
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = nullptr; hit_dst_ = nullptr; hit_count_ = nullptr;
        plan_ = b.take<int32_t>(2 * ((uint64_t) plan_i32_ + 16));
#if defined(STRATA_USE_HIP)
        router_plan_arrivals_ = strata::kernels::router_fuse_plan_enabled() ? b.take<uint32_t>(2) : nullptr;
#endif
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * exp_lay.max_blob);
        hit_xq_ = native_exp ? nullptr : b.take<uint8_t>(T * (N / 32) * 34);
        hit_xs_ = native_exp ? nullptr : b.take<float>(T * (N / 32));
        nat_xq_ = native_exp ? b.take<uint8_t>(T * (N / 32) * 36) : nullptr;
        nat_xr_ = had_gu_any ? b.take<float>(T * N) : nullptr;
        hit_scratch_ = b.take<uint8_t>(hit_scratch_bytes);
        head_mixed_ = need_head ? b.take<float>(T * N) : nullptr;
        head_inj_ = need_head ? b.take<float>(HC) : nullptr;
        sh_bf16_ = b.take<uint16_t>(T * N); sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = need_head ? b.take<float>(T * (uint64_t) n_vocab_) : nullptr;
        arg_scratch_ = need_head ? b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T)) : nullptr;
        one_ = b.take<int32_t>(4);
        hist_snap_ = b.take<float>(T * HS);
        ple_key_ = b.take<float>(T * (uint64_t) strata::kernels::NG_HC_DIM); ple_val_ = b.take<float>(T * N);
        if (need_hcount)   hcount_d_   = b.take<uint32_t>(16);
        if (rs_on_)        rs_dev_     = b.take<unsigned long long>(nrs);
        if (prof_on_)      prof_       = b.take<unsigned long long>(np);
        if (need_qcnt)     qcnt_       = b.take<unsigned>((uint64_t) (g.n_embd / 32));
        if (need_skip)     skip_       = b.take<uint32_t>(16);
        if (mall_trace) mall_stats_ = b.take<unsigned long long>(strata::kernels::swift_mall::count);
        if (need_slot_off) slot_off_d_ = b.take<unsigned long long>((uint64_t) hits.n_slots);
    };
    Bump count;
    carve(count);
    if (count.overflow || count.used == 0) {
        err = "verify: the device arena size overflowed";
        return false;
    }
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    if (cudaMemsetAsync(arena_, 0, count.used, cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: the device arena memset failed";
        return false;
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    if (prof_on_) prof_h_.assign(np, 0);
    if (need_hcount && !mapped(64, (void**) &hdrop_h_, (void**) &hdrop_d_)) {
        err = "verify: hand-off test word allocation failed";
        return false;
    }
    if (hflag_in_d_ != nullptr && herr_h_ == nullptr &&
        !mapped(64, (void**) &herr_h_, (void**) &herr_d_)) { err = "verify: hand-off error word allocation failed"; return false; }
    if (g_trace && trace_h_ == nullptr) {   // #649: the breadcrumbs, mapped so they read while the GPU hangs
        trace_n_ = (size_t) (g.n_layers + 1) * kProfPer * 2;
        if (!mapped(trace_n_ * 8, (void**) &trace_h_, (void**) &trace_m_)) {
            (void) cudaGetLastError();
            trace_h_ = trace_m_ = nullptr;
            trace_n_ = 0;
        }
#if defined(STRATA_USE_HIP)
        const char* env_coh = std::getenv("HIP_HOST_COHERENT");
        const char* env_sdma = std::getenv("HSA_ENABLE_SDMA");
        const char* env_hwq = std::getenv("GPU_MAX_HW_QUEUES");
        std::fprintf(stderr, "strata verify trace (#649): on; coherent words %s, doorbell %s, HIP_HOST_COHERENT=%s "
                             "HSA_ENABLE_SDMA=%s GPU_MAX_HW_QUEUES=%s\n", g_coherent ? "explicit" : "default",
                     g_doorbell_store ? "stored" : "incremented", env_coh ? env_coh : "-",
                     env_sdma ? env_sdma : "-", env_hwq ? env_hwq : "-");
#else
        std::fprintf(stderr, "strata verify trace (#649): on\n");
#endif
    }
    {
        static constexpr int32_t kOne = 1;
        if (cudaMemcpyAsync(one_, &kOne, sizeof kOne, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "verify: the arena could not be set";
            return false;
        }
    }
    if (need_slot_off) {
        if (cudaMemcpyAsync(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                            cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            cudaGetLastError();
            all_resident_ = false;
            device_plan_ = false;
            device_hits_ = false;
        }
    }
    if (verify_init_sync_stream(cs_) != cudaSuccess) {
        err = "verify: arena initialization sync failed";
        return false;
    }
    {   // APR (prism.hadamard, hadamard.txt): upload device sign vectors only when a layer in [lb_, le_) uses them
        had_sx_ = had_gu_any ? strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_embd), (int) g.n_embd) : nullptr;
        had_sh_ = had_d_any ? strata::kernels::hadamard_device_signs(strata::kernels::cpu::hadamard_signs((int) g.n_ff), (int) g.n_ff) : nullptr;
    }
#if defined(STRATA_USE_HIP)
    // Freeze the policy before any graph is captured. No per-step environment lookups;
    // device_hits_active() additionally enforces the single-GPU, zero-PCIe execution path.
    swift_topk_ = {};
    swift_resident_margin_ = 0.f;
    const auto requested = SwiftMidTopK::from_env();
    const float margin = SwiftResident::parse(std::getenv("STRATA_SWIFT_RESIDENT_MARGIN"));
    const bool conflict = requested.enabled() && margin > 0.f;
    if (conflict)
        std::fprintf(stderr, "strata verify: conflicting Swift top-k and resident switches; both disabled\n");
    if (!conflict && (requested.enabled() || margin > 0.f) && device_hits_ && lb_ == 0 && le_ == g.n_layers &&
        SwiftMidTopK::geometry(g.n_layers, g.n_expert, ss.k, g.n_embd, g.n_ff) &&
        !ColdDynamicTopKConfig::from_env().enabled && tail_skip_rank() == 0 &&
        !::strata::platform::env_flag("STRATA_MOE_DECOUPLED_K1") && !::strata::platform::env_flag("STRATA_MOE_DECOUPLED_K2")) {
        if (is_gfx1101()) {
            swift_topk_ = requested;
            if (!::strata::platform::env_flag("STRATA_REMOE_TRUSTKL_ROUTER")) swift_resident_margin_ = margin;
        }
    }
#endif
    sink_.staging = (unsigned long long) staging_;
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    std::fprintf(stderr, "strata verify: window up to %d tokens, %.1f MiB of device buffers%s\n", max_t,
                 (double) count.used / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }
