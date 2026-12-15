// Split from verify.cpp: runtime helpers, DMA/plan publishing, logprobs, and commit.
bool Verifier::megakernel_stall_take() {
    if (h_mk_stall_ == nullptr) return false;
    const unsigned w = *(volatile unsigned*) h_mk_stall_;
    if (w == 0u) return false;
    std::fprintf(stderr, "strata verify: STRATA_MEGAKERNEL: phase %u stalled on CUDA%d (WDDM/occupancy guard); "
                         "disabling megakernel and replaying window with plain kernels\n", w - 1u, device_);
    *(volatile unsigned*) h_mk_stall_ = 0u;
    return true;
}

void Verifier::megakernel_off() {
    g_mk_off.store(true, std::memory_order_relaxed);
    const OnDevice on(device_);
    if (cs_) (void) cudaStreamSynchronize(cs_);
    mk_in_graph_ = false;
    for (auto& row : exec_)
        for (auto& e : row)
            if (e != nullptr) { replay_heads_.forget(e); (void) cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& row : exec_nr_)
        for (auto& e : row)
            if (e != nullptr) { replay_heads_.forget(e); (void) cudaGraphExecDestroy(e); e = nullptr; }
}

// set_pcie_balance: each stamped step's times into the model's fits (PcieModel::sample), solved once a window.
void Verifier::pcie_balance_window(int64_t steps, int G) {
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::refresh_p2p_scatter_env() {
    const char* p2p_scatter_env = std::getenv("STRATA_P2P_DECODE_SCATTER");
    p2p_scatter_ = (p2p_scatter_env != nullptr && p2p_scatter_env[0] != '\0' && p2p_scatter_env[0] != '0');
}

void Verifier::set_plan_slot(int grp) {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_ + (size_t) grp * (size_t) plan_i32_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.dst2 = (unsigned long long*) (base + dst2_off_);
    const int G = last_batch_ ? 1 : (groups_[last_t_] > 0 ? groups_[last_t_] : 1);
    const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
    sink_.staging = (unsigned long long) (staging_ + (size_t) (grp * per) * strata::kernels::cpu::expert_layout().max_blob);
    sink_.device_hits_only = !last_batch_ && device_hits_active();
    sink_.staging_cap = per;
    const int tb = G == 2 && grp == 1 ? (last_t_ + 1) / 2 : 0;
    // The host reads this only on layers where the graph publishes weights. The
    // same slot and device_hits_active() predicate select both sides of the ring.
    sink_.swift_weights = sink_.device_hits_only && swift_topk_.enabled() ? h_w_ + (size_t) tb * 8 : nullptr;
    // STRATA_P2P_DECODE_SCATTER=1 (opt-in; #6023 had it always on): refreshed once per window by refresh_p2p_scatter_env().
    sink_.hit_out_dev = (p2p_scatter_ && hit_out_ != nullptr && ss_ != nullptr && g_ != nullptr)
                            ? hit_out_ + (size_t) tb * ss_->k * g_->n_embd
                            : nullptr;
}

// Flag B only rises: a host function of an earlier layer may run after a later layer already raised it directly.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) { strata::core::flag_raise_max(flag, value); }

// Flag B for layer `want - 1`, behind every copy queued on the copy stream (PR #5096, @AlanJager).  The counter only
// rises and the graph waits for "flag B >= layer + 1", so raising it on the spot for a layer with nothing to copy
// releases an earlier layer (or the other token group of a split window) whose uploads are still in flight.
void Verifier::raise_flag_b_ordered(uint32_t want, bool new_upload) {
    FlagSet& fs = flag_sets_[(want - 1) % (sizeof flag_sets_ / sizeof flag_sets_[0])];
#if defined(__linux__) && defined(STRATA_USE_HIP)
    // Process lifetime setting: never mix tracked and untracked submissions.
    static std::atomic<int> fast_cached{-1};
    int fast_val = fast_cached.load(std::memory_order_acquire);
    if (fast_val < 0) {
        const int parsed = strata::core::parse_env_tristate_strtol("STRATA_FLAG_B_COMPLETION");
        fast_val = (parsed == 1) ? 1 : 0;
        fast_cached.store(fast_val, std::memory_order_release);
    }
    auto* completion = (fast_val != 0) ? &flag_completion_ : nullptr;
#else
    auto* completion = static_cast<strata::core::FlagCompletion*>(nullptr);
#endif
    const cudaError_t e = strata::core::raise_flag_b_ordered(copy_used_, copy_, &fs, h_flagB_, want,
                                                             completion, new_upload);
    if (e != cudaSuccess) {
        // The flag was not raised: the consumers must not be released to staging that is still being written.
        std::fprintf(stderr, "strata DMA: ordered flag B completion failed: %s\n", cudaGetErrorString(e));
        std::fflush(stderr);
        release_gpu_waits(5000);
        std::abort();
    }
}

// Plan v0.3 P6: the PCIe share by DMA.  The copy engine moves the blobs while the CPU computes its own share and the
// GPU its VRAM experts; a host function raises flag B when they have landed (the graph waits for it before the PCIe
// groups).  Staging is split between the two token groups of a split window.
void Verifier::fetch_dma(void* ctx, const uint8_t* const* src, int n, size_t bytes) {
    Verifier* v = (Verifier*) ctx;
    const uint32_t want = v->cur_layer_ + 1;
    if (n <= 0) { v->raise_flag_b_ordered(want); return; }   // an empty plan stays behind the copies already queued
    v->copy_used_ = true;
    uint8_t* stage = (uint8_t*) v->sink_.staging;                  // this group's half in a split window
    // A failed submission must not look like a completed upload. Check
    // the ordinary HIP / mode-0 loop just like the optional CUDA batch.
    const auto copied = strata::core::copy_expert_blobs(stage, src, n, bytes, v->copy_, strata::core::dma_batch_mode());
    if (copied != cudaSuccess) {
        std::fprintf(stderr, "strata DMA: expert upload failed: %s\n", cudaGetErrorString(copied));
        std::fflush(stderr);
        v->release_gpu_waits(5000);
        std::abort();
    }
    v->raise_flag_b_ordered(want, true);   // copy_used_ is set: the host function runs after this group's uploads
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    strata_store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

// One lazy-materialization path for sampling, copy_logits, logprobs, and LoRA.
// A prefix-only consumer must not mark the remaining rows as already materialized.
void Verifier::ensure_full_logits(int T, bool sync) const {
    if (!head_ || T <= 0) return;
    T = last_t_;
    if (!replay_heads_.pending()) {
        if (split_logits_materialized_ || !head_->is_split() || T > head_->max_split_t()) return;
        const OnDevice on_device(device_);
        head_->materialize_logits(head_logits_, T, cs_);
        if (sync) (void) cudaStreamSynchronize(cs_);
        split_logits_materialized_ = true;
        return;
    }
    const OnDevice on_device(device_);
    const int64_t N = g_->n_embd;
    for (int h0 = 0; h0 < T; h0 += strata::kernels::kFusedGrMaxT) {
        const int HT = std::min(T - h0, strata::kernels::kFusedGrMaxT);
        strata::kernels::native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs_);
        strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                                     head_logits_ + (size_t) h0 * (size_t) n_vocab_,
                                     (int) N, (int) n_vocab_, HT, cs_);
    }
    if (sync) (void) cudaStreamSynchronize(cs_);
    replay_heads_.materialized();
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
#if defined(STRATA_GPU_METAL)
    // the head logits are the Metal window's (window_copy_logits, row by row)
    if (n_vocab_ <= 0 || T <= 0 || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    std::vector<float> h((size_t) T * (size_t) n_vocab_);
    for (int t = 0; t < T; ++t)
        if (!strata::metal_engine::window_copy_logits(metal_, t, h.data() + (size_t) t * (size_t) n_vocab_)) {
            err = "window_logprobs: the head logits copy failed";
            return false;
        }
#else
    if (head_logits_ == nullptr || n_vocab_ <= 0 || T <= 0 || T > last_t_ || targets == nullptr || out == nullptr) {
        err = "window_logprobs: no head logits for this window";
        return false;
    }
    ensure_full_logits(T, false);
    // Copy on cs_ so it stays ordered behind any lazy projection without stalling other streams
    thread_local std::vector<float> h;
    h.resize((size_t) T * (size_t) n_vocab_);
    if (cudaMemcpyAsync(h.data(), head_logits_, h.size() * sizeof(float), cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) {
        err = "window_logprobs: the head logits copy failed";
        return false;
    }
#endif
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        const char* v = std::getenv("STRATA_FORCE_FAULT");
        long long m = 0;
        float b = 0.0f;
        if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) {
            const int64_t stride = (int64_t) m;
            for (int t = 0; t < T; ++t)
                for (int64_t vi = 0; vi < n_vocab_; vi += stride) h[(size_t) t * (size_t) n_vocab_ + (size_t) vi] += b;
        }
    }
    // Read once per window. K=1 can reuse the argmax without a vocabulary sort.
    const char* setting = std::getenv("STRATA_LOGPOS_TOPK");
    int topk = 0;
    if (setting != nullptr && setting[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(setting, &end, 10);
        if (end != setting) topk = (int) std::clamp(parsed, 0L, 256L);
    }
    return detail::write_logprob_rows(h.data(), n_vocab_, targets, T, pos0, extra_id, topk, out, err);
}

namespace { bool g_commit_async = false; }
void Verifier::set_commit_async(bool on) { g_commit_async = on && std::getenv("STRATA_COMMIT_SYNC") == nullptr; }

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
    const Clock::time_point t0 = Clock::now();
    const bool self = last_t_ == 1 && !always_publish_ && one_token_self_commit() && !g_qfuse();
    if (!prepare_verify_commit_words(h_commit_, max_t_, n_keep, last_pos0_, self)) {
        // a one-token window has advanced the state itself (record_window): no commit graph. (Not with STRATA_QFUSE: its windows
        // do not self-commit, see `self_commit` there - skipping the commit here left the GDN state and the indexer tail one token behind.)
    } else {
#if defined(__linux__) && defined(STRATA_USE_HIP)
        std::atomic_thread_fence(std::memory_order_release);
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        static struct CommitTiming {
            bool on = false, pending = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
            CommitTiming() { const char* v = std::getenv("STRATA_COMMIT_TIMING"); on = v != nullptr && v[0] == '1'; }
        } ct;
        if (ct.on && ct.b == nullptr &&
            (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) { ct.on = false; (void) cudaGetLastError(); }
        if (ct.on && ct.pending) {
            float ms = 0;
            if (cudaEventSynchronize(ct.e) == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
            ct.pending = false;
            if (ct.n > 0 && ct.n % 300 == 0)
                std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                             (long long) ct.n);
        }
        const bool use_dag = verify_commit_dag::device_commit_dag_active(device_);
        verify_commit_dag::Slot* dag_slot =
            use_dag ? verify_commit_dag::ensure_slot(this, device_, commit_, m_out_, tok_) : nullptr;
        if (dag_slot != nullptr && dag_slot->h_mailbox != nullptr) {
            dag_slot->h_mailbox->next_pos = last_pos0_ + (int64_t) n_keep;
            dag_slot->h_mailbox->next_slot_offset = (int32_t) (last_pos0_ + n_keep);
            (void) dag_slot->lifecycle.next_commit_epoch();
        }
        if (commit_exec_ == nullptr) {
            if (verify_commit_dag::graph_capture_disabled()) {
                // Safe non-graph fallback: update commit words and mailbox directly on cs_ with explicit host-visible fence.
                strata::kernels::copy_i32_from_mapped(commit_, m_commit_, 2 + max_t_, cs_);
                if (dag_slot != nullptr && dag_slot->d_mailbox != nullptr) {
                    strata::kernels::verify_commit_seed_mailbox(
                        dag_slot->d_mailbox, m_out_, commit_, n_keep, last_t_, last_pos0_,
                        (int32_t) last_pos0_, nullptr, tok_, /*host_visible_commit=*/true, cs_);
                }
                const cudaError_t se = cudaStreamSynchronize(cs_);
                if (se != cudaSuccess) { err = std::string("verify: commit fallback: ") + cudaGetErrorString(se); return false; }
            } else {
                err = "verify: commit graph not captured";
                return false;
            }
        } else {
            if (ct.on) cudaEventRecord(ct.b, cs_);
            const cudaError_t le = cudaGraphLaunch(commit_exec_, cs_);
            if (ct.on) { cudaEventRecord(ct.e, cs_); ct.pending = true; }
            if (le != cudaSuccess) { err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
            // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
            // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
            // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
            if (!g_commit_async || next_ != nullptr) {
                if (dag_slot != nullptr && dag_slot->d_mailbox != nullptr) {
                    // Explicit host-visible commit epoch: publish with __threadfence_system() before host sync.
                    strata::kernels::verify_commit_seed_mailbox(
                        dag_slot->d_mailbox, m_out_, commit_, n_keep, last_t_, last_pos0_,
                        (int32_t) last_pos0_, nullptr, tok_, /*host_visible_commit=*/true, cs_);
                }
                const cudaError_t se = cudaStreamSynchronize(cs_);
                if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
            } else {
                const cudaError_t re = cudaEventRecord(commit_done_, cs_);
                if (re != cudaSuccess) { err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
#if defined(_WIN32)
                (void) cudaStreamQuery(cs_);
#endif
                commit_pending_ = true;
            }
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        advance_verify_ple_history(ss_->ple_prev, last_tokens_, n_keep);
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::commit_deferred() const {
#if defined(STRATA_GPU_METAL)
    return false;   // the Metal window keeps its own bookkeeping: never dropped
#else
    if (last_t_ < 1) return false;
    const bool self = last_t_ == 1 && !always_publish_ && one_token_self_commit() && !g_qfuse();   // as commit() above
    return !self && (next_ == nullptr || next_->commit_deferred());
#endif
}

bool Verifier::wait_commit(std::string& err) {
#if defined(STRATA_GPU_METAL)
    (void) err;
    return true;
#endif
    if (commit_pending_) {
        const OnDevice on_device(device_);
        commit_pending_ = false;
        const cudaError_t se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
    }
    return next_ == nullptr || next_->wait_commit(err);
}


