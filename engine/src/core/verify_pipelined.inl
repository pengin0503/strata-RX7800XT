// Split from verify.cpp: pipelined windows (capture_all, pl_stage, pl_launch, service, finish, commit).
// ================================ PIPELINED WINDOWS (see verify.hpp) ================================
//
// The window is run()'s, step for step: the same graph, the same staging, the same per-layer service (the PLE rows
// gathered while layer 0 is served, the zero-doorbell graph's one flag), the same commit graph.  Only the waits are
// split up: the host polls instead of spinning, so it can serve the other stage's window in between.

namespace {
double now_ms() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }
}  // namespace

void Verifier::diag_pipelined(std::FILE* f, const char* name) const {
    if (f == nullptr) return;
    const char* label = name != nullptr ? name : "(null)";
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    auto ev = [](cudaEvent_t e) {
        if (e == nullptr) return "none";
        const cudaError_t q = cudaEventQuery(e);
        return q == cudaSuccess ? "done" : q == cudaErrorNotReady ? "PENDING" : "error";
    };
    std::fprintf(f, "  %s: %s T=%d pos %lld served %lld/%lld; GPU rang %u, flags served %u A %u B %u; window event %s, "
                    "commit event %s (commit launched %d)\n", label, fl_active_ ? "IN FLIGHT" : "idle", last_t_,
                 (long long) last_pos0_, (long long) fl_k_, (long long) fl_total_, rd(h_seq_), rd(h_flag_), rd(h_flagA_),
                 rd(h_flagB_), ev(ev_done_), ev(ev_commit_), (int) commit_live_);
}

bool Verifier::capture_all(std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: capture_all before init"; return false; }
    if (remote_opt_ != nullptr) { err = "verify: pipelined windows do not serve --remote-expert-opt"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    struct NoEvict {   // every size is wanted at once here: a capture must not free another size's graph
        bool& f;
        explicit NoEvict(bool& flag) : f(flag) { f = true; }
        ~NoEvict() { f = false; }
    } no_evict(no_window_eviction_);
    // Both select variants (plus the dense identity variant): pl_launch takes the one its window's context
    // needs, and nothing can be captured once pipelined windows are in flight.
    struct ResetSel {
        bool& d; int& l;
        ~ResetSel() { d = false; l = 0; }
    } reset_sel{sel_dense_, sel_long_};
    const bool long_on = select_long_on();
    for (int mode = 0; mode < 3; ++mode) {
        if (mode == 1 && !long_on) continue;
        if (mode == 2 && (lb_ != 0 || next_ != nullptr || !verify_dense_qsa_candidate())) continue;
        sel_dense_ = mode == 2;
        sel_long_ = mode == 1;
        for (int T = 1; T <= max_t_; ++T)
            if (!capture(T, err)) return false;
    }
    sel_dense_ = false;
    sel_long_ = 0;
    if (!capture_commit(err)) return false;
    if ((ev_done_ == nullptr && cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming) != cudaSuccess) ||
        (ev_commit_ == nullptr && cudaEventCreateWithFlags(&ev_commit_, cudaEventDisableTiming) != cudaSuccess)) {
        const cudaError_t ee = cudaGetLastError();
        err = std::string("verify: event create failed: ") + cudaGetErrorString(ee);
        return false;
    }
    if (prof_on_ && prof_pin_ == nullptr && !prof_h_.empty() &&
        cudaHostAlloc((void**) &prof_pin_, prof_h_.size() * 8, cudaHostAllocDefault) != cudaSuccess) {
        prof_pin_ = nullptr;   // the pipelined windows go unprofiled
        cudaGetLastError();
    }
    const size_t ple_need = (size_t) strata::kernels::kVerifyMaxT * strata::kernels::PLE_N_HEADS;
    if (pl_ple_rows_.size() != ple_need) pl_ple_rows_.resize(ple_need);
    std::fill(pl_ple_rows_.begin(), pl_ple_rows_.end(), 0u);
    return true;
}

// The host staging of a pipelined window: run()'s (stage_inputs), and its PLE rows from `ple_prev` with their pages
// prefetched (they are gathered into the mapped rows when layer 0 is served, as run() does).
void Verifier::pl_stage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2]) {
    using namespace strata::kernels;
    stage_inputs(T, tokens, pos0);
    staged_ = false;   // a later run() stages its own window
    SessionState& ss = *ss_;
    fl_ple_ = ss.ple.ready() && ple_stage();
    if (fl_ple_) {
        ss.ple.table->prefetch_verify_window(tokens, (size_t) T, ple_prev, ss.ple.consts, pl_ple_rows_.data(),
                                              PlePredecessors::Chained, verify_env_flag_nonzero("STRATA_PLE_BATCH_PREFETCH"));
    }
    pl_prev_[0] = ple_prev[0];
    pl_prev_[1] = ple_prev[1];
}

bool Verifier::prestage(int T, const int32_t* tokens, int64_t pos0, const int32_t ple_prev[2], std::string& err) {
    if (fl_active_) { err = "verify: a window is in flight on this verifier"; return false; }
    if (ss_ == nullptr || tokens == nullptr || ple_prev == nullptr) { err = "verify: invalid prestage input"; return false; }
    if (T < 1 || T > max_t_ || T > strata::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    if (pl_ple_rows_.empty()) { err = "verify: pipelined window not prepared (capture_all)"; return false; }
    const Clock::time_point t0 = Clock::now();
    pl_stage(T, tokens, pos0, ple_prev);
    pl_prestaged_ = true;
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::pl_launch(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    const OnDevice on_device(device_);
    if (fl_active_) { err = "verify: a window is already in flight on this verifier"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (g_ == nullptr || ss_ == nullptr || tokens == nullptr) { err = "verify: invalid launch input"; return false; }
    if (T < 1 || T > max_t_ || T > strata::kernels::kVerifyMaxT) { err = "verify: window size out of range"; return false; }
    SessionState& ss = *ss_;
    const int64_t primary = ss.qsa_primary();
    if (pos0 < 0 || !owns_qsa(ss, primary, g_->n_qsa_layers()) ||
        pos0 > ss.qsa_states[(size_t) primary].max_cells - T) {
        err = "verify: the window runs past the context";
        return false;
    }
    const int sl = verify_select_variant(pos0, T, cap_, lb_ == 0 && next_ == nullptr && verify_dense_qsa_candidate());   // the variant this window's context pays off with
    sel_dense_ = sl == 2;
    sel_long_ = sl == 1;
    if (exec_[sl][T] == nullptr || commit_exec_ == nullptr || ev_done_ == nullptr || pl_ple_rows_.empty()) {
        err = "verify: pipelined window not prepared (capture_all)";
        return false;
    }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const Clock::time_point t0 = Clock::now();
    last_batch_ = false;
    begin_head_replay(exec_[sl][T]);
    bool staged = pl_prestaged_ && last_t_ == T && last_pos0_ == pos0;
    for (int t = 0; staged && t < T; ++t) staged = last_tokens_[t] == tokens[t];
    if (staged && ss.ple.ready() && ple_stage())
        staged = pl_prev_[0] == ss.ple_prev[0] && pl_prev_[1] == ss.ple_prev[1];
    pl_prestaged_ = false;
    if (!staged) pl_stage(T, tokens, pos0, ss.ple_prev);
    const int G = groups_[T] == 2 ? 2 : 1;
    fl_T_ = T;
    fl_k_ = 0;
    fl_total_ = (le_ - lb_) * G;
    fl_prof_ = prof_on_ && G == 1 && prof_pin_ != nullptr;
    refresh_p2p_scatter_env();
    if (G == 1) set_plan_slot(0);
    if (trace_h_ != nullptr) std::memset(trace_h_, 0, trace_n_ * 8);   // #649: this window's breadcrumbs only
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW (pipelined)", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    const cudaError_t le = cudaGraphLaunch(exec_[sl][T], cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: launch: ") + cudaGetErrorString(le); return false; }
    if (fl_prof_ && !prof_h_.empty() &&
        cudaMemcpyAsync(prof_pin_, prof_, prof_h_.size() * 8, cudaMemcpyDeviceToHost, cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        fl_prof_ = false;
    }
    const cudaError_t re = cudaEventRecord(ev_done_, cs_);
    if (re != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("verify: event record failed: ") + cudaGetErrorString(re) + released_note(release_gpu_waits(5000));
        return false;
    }
    fl_active_ = true;
    fl_since_ms_ = fl_flush_ms_ = fl_launch_ms_ = now_ms();
    return true;
}

int Verifier::service(PoolMultiFn pool, void* user, std::string& err) {
    if (!fl_active_) return 1;
    if (fl_k_ >= fl_total_) return 1;
    // Nothing rang yet and neither the WDDM flush nor the timeout below is due: return before any CUDA call.  The
    // pipelined loop asks both stages' windows this millions of times a second while they wait on their doorbells,
    // and the device switch (OnDevice: cudaGetDevice and two cudaSetDevice) made that a few driver calls each time:
    // 919 million passes before the host stalled inside one of those cudaSetDevice calls with both stages waiting
    // on it (0.1.41, Windows, an RTX 3060 + RTX 5070 Ti split).  The same answer as the loop below gives.
    if (g_ == nullptr || ss_ == nullptr || h_flag_ == nullptr || h_flagA_ == nullptr || (!ar_on() && h_seq_ == nullptr)) {
        err = "verify: pipelined service state is uninitialized";
        return -1;
    }
    if (!ar_on() && *(volatile uint32_t*) h_seq_ < (uint32_t) (fl_k_ + 1)) {
        const double now = now_ms();
        const double timeout_ms = static_cast<double>(verify_timeout_s().count()) * 1000.0;
        if (now - fl_flush_ms_ <= 2.0 && now - fl_since_ms_ <= timeout_ms) return 0;
    }
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_T_;
    // the PLE rows into the mapped staging (layer 1's pre() copies them once flag 1 is up), as run() does at k == 0
    auto gather_ple = [&]() -> bool {
        if (!fl_ple_) return true;
        const Clock::time_point tp = Clock::now();
        if (!gather_ple_window(pl_ple_rows_.data(), T, err)) {
            err += released_note(release_gpu_waits(5000));
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        ms_host += ms_since(tp);
        return true;
    };
    if (ar_on()) {   // the zero-doorbell graph never rings: it waits only for flag 1 (stage 0's PLE rows).
        // Per-window: with a loan in flight (ar_off_) the doorbell graph needs the per-layer service below.
        if (!gather_ple()) return -1;
        verify_write_doorbell((volatile uint32_t*) h_flag_, 1);
        fl_k_ = fl_total_;
        progress_tick();
        return 1;
    }
    const int G = groups_[T] == 2 ? 2 : 1;
    const int gtb[2] = {0, (T + 1) / 2}, gte[2] = {G == 2 ? (T + 1) / 2 : T, T};
    int strict_fence = -1;
    while (fl_k_ < fl_total_) {
        const int64_t l = lb_ + fl_k_ / G;
        const uint32_t want = (uint32_t) (fl_k_ + 1);
        if (*(volatile uint32_t*) h_seq_ < want) {
            const double now = now_ms();
            if (now - fl_flush_ms_ > 2.0) {   // flush WDDM and notice a dead graph, as run() does
                fl_flush_ms_ = now;
                const cudaError_t q = cudaEventQuery(ev_done_);
                if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < want) {
                    if (q != cudaSuccess) (void) cudaGetLastError();
                    trace_ev("NEVER-RANG", fl_k_, l, (int64_t) q);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return -1;
                }
            }
            const double timeout_ms = static_cast<double>(verify_timeout_s().count()) * 1000.0;
            if (now - fl_since_ms_ > timeout_ms) {   // #267: no spin kernel may outlive the engine
                trace_ev("TIMEOUT", fl_k_, l, 0);
                err = "verify: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return -1;
            }
            return 0;
        }
        if (strict_fence < 0) strict_fence = verify_strict_fence() ? 1 : 0;
        strata_load_fence();
        const Clock::time_point b = Clock::now();
        ms_wait += now_ms() - fl_since_ms_;
        const int grp = (int) (fl_k_ % G);
        cur_layer_ = want - 1;
        if (G > 1) set_plan_slot(grp);
        const int tb = gtb[grp], n = gte[grp] - gtb[grp];
        progress_at("verify window (pipelined): the CPU experts of layer", l);
        if (pool != nullptr)
            pool(user, h_x_ + (size_t) tb * g.n_embd, h_ids_ + (size_t) tb * ss.k, n, ss.k,
                 h_ymiss_ + (size_t) tb * ss.k * g.n_embd, l);
        if (g_trace) trace_ev(*(volatile uint32_t*) h_flagA_ == want ? "SERVED" : "SERVED-NO-PLAN-YET", fl_k_, l,
                              (int64_t) ms_since(b));
        progress_tick();
        verify_publish_store_fence(strict_fence != 0);
        if (!sink_.device_hits_only && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        const bool stage_ple = fl_k_ == 0 && fl_ple_;
        const double pool_ms = stage_ple ? ms_since(b) : 0.0;
        if (stage_ple && !gather_ple()) return -1;
        verify_write_doorbell((volatile uint32_t*) h_flag_, want);
        ++fl_k_;
        ms_pool += stage_ple ? pool_ms : ms_since(b);
        fl_since_ms_ = fl_flush_ms_ = now_ms();
    }
    return 1;
}

bool Verifier::done(std::string& err) {
    if (!fl_active_ || fl_k_ < fl_total_) return false;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_done_);
    if (q == cudaErrorNotReady) {
        const double now = now_ms();
        if (now - fl_flush_ms_ > 2.0) { fl_flush_ms_ = now; }
        const double timeout_ms = static_cast<double>(verify_timeout_s().count()) * 1000.0;
        if (now - fl_since_ms_ > timeout_ms) {   // every layer served, and the graph still runs: #267 as above
            err = "verify: the window never finished" + released_note(release_gpu_waits(5000));
        }
        return false;
    }
    if (q != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: ") + cudaGetErrorString(q); return false; }
    if (copy_used_) {   // no host function of this window may raise flag B in the next one
        const cudaError_t cq = cudaStreamQuery(copy_);
        if (cq == cudaErrorNotReady) return false;
        copy_used_ = false;
        if (cq != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("verify: copy stream: ") + cudaGetErrorString(cq);
            return false;
        }
    }
    return true;
}

bool Verifier::pl_finish(int32_t* out, std::string& err) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    if (g_ == nullptr || (out != nullptr && h_out_ == nullptr)) {
        err = "verify: pipelined finish state is uninitialized";
        return false;
    }
    const ModelGeometry& g = *g_;
    fl_active_ = false;
    if (fl_prof_) accumulate_profile(prof_pin_);
    ++windows;
    trace_ev("DONE (pipelined)", -1, -1, (int64_t) (now_ms() - fl_launch_ms_));
    if (le_ < g.n_layers) return true;   // an earlier stage: the hand-off is written
    const int T = fl_T_;
    const bool sampled = !sampling_.greedy && sampling_.temperature > 0.0f;
    bool lora_applied = false;
    if (lm_head_lora_runtime().ready) {
        if (!ensure_full_logits(err)) return false;
        if (!lm_head_lora_apply_device(lm_head_lora_runtime(), head_mixed_, head_logits_, T,
                                       g.n_embd, n_vocab_, cs_, lora_applied, err))
            return false;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || sampling_.logit_bias != nullptr || lora_applied)) {
        if (!ensure_full_logits(err)) return false;   // same order as run()
        SamplerParams sp = sampling_;
        sp.counter = (uint64_t) last_pos0_;
        sample_tokens(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, cs_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("verify: the head sampling failed: ") + cudaGetErrorString(se);
            return false;
        }
    }
    if (out != nullptr)
        for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(T, nullptr);
    report_qsa_page_wave(T);
    report_qsa_wide_masks(T);
    progress_beat();
    return true;
}

bool Verifier::pl_commit_async(int n_keep, std::string& err) {
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    if (commit_exec_ == nullptr || ev_commit_ == nullptr || h_commit_ == nullptr || ss_ == nullptr) {
        err = "verify: pipelined commit not prepared";
        return false;
    }
    const Clock::time_point t0 = Clock::now();
    if (commit_live_) {   // its graph reads the words below when it starts: the previous one has (a window ago)
        cudaError_t q = cudaEventQuery(ev_commit_);
        if (q == cudaErrorNotReady) q = cudaEventSynchronize(ev_commit_);
        if (q != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: commit: ") + cudaGetErrorString(q); return false; }
        commit_live_ = false;
    }
    if (!prepare_verify_commit_words(h_commit_, max_t_, n_keep, last_t_, last_pos0_, false, ple_history_log_)) {
        err = "verify: invalid pipelined commit descriptor state";
        return false;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    strata_store_fence();
#endif
    const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
    if (le != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
    const cudaError_t re = cudaEventRecord(ev_commit_, cs_);
    if (re != cudaSuccess) { (void) cudaGetLastError(); (void) cudaStreamSynchronize(cs_); err = std::string("verify: event record failed: ") + cudaGetErrorString(re); return false; }
    commit_live_ = true;
    if (ple_stage())
        advance_verify_ple_history(ss_->ple_prev, last_tokens_, n_keep);
    ms_commit += ms_since(t0);
    return true;
}

void Verifier::absorb_stats(Verifier& o) {
    ms_wait += o.ms_wait; ms_pool += o.ms_pool; ms_host += o.ms_host; ms_commit += o.ms_commit;
    windows += o.windows;
    o.ms_wait = o.ms_pool = o.ms_host = o.ms_commit = 0;
    o.windows = 0;
    for (int k = 0; k < 2; ++k)
        for (int i = 0; i < kProfPer; ++i) { prof_sum_[k][i] += o.prof_sum_[k][i]; o.prof_sum_[k][i] = 0; }
    prof_windows_ += o.prof_windows_;
    o.prof_windows_ = 0;
}
