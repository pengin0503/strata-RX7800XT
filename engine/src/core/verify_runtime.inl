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
    if (cs_ && cudaStreamSynchronize(cs_) != cudaSuccess) (void) cudaGetLastError();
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
    if (bal_ == nullptr || h_bal_ == nullptr || G <= 0 || steps <= 0) return;
    const volatile unsigned long long* st = h_bal_;
    PcieModel& M = *bal_;
    for (int64_t k = 0; k < steps; ++k) {
        const size_t i = (size_t) ((k / G) * 2 + k % G);
        if (i >= bal_ok_.size()) break;
        if (!bal_ok_[i]) continue;
        const unsigned long long ta = st[4 * i], tb = st[4 * i + 1], tw = st[4 * i + 2];
        if (ta == 0 || tb < ta || tw < tb || tw - ta > 1000000000ull) continue;   // not stamped in this window
        M.sample(bal_nc_[i], bal_np_[i], bal_p_[i], (double) (tw - ta) * 1e-6);
    }
    M.solve();
}

void Verifier::refresh_p2p_scatter_env() {
    p2p_scatter_ = ::strata::platform::env_bool("STRATA_P2P_DECODE_SCATTER", false);
}

void Verifier::set_plan_slot(int grp) {
    if (h_plan_ == nullptr || grp < 0 || grp > 1) return;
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
    static const bool fast = verify_env_eq_one("STRATA_FLAG_B_COMPLETION");
    auto* completion = fast ? &flag_completion_ : nullptr;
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

// A partial request keeps the original chunk width, launch order within each
// chunk and every vocabulary row. This can leave other chunks unmaterialized.
bool Verifier::ensure_logits(int first, int count, std::string& err, bool* partial) const {
    if (partial) *partial = false;
    if (logit_replay_.poisoned()) {
        err = "verify: this replay's logits are invalid after an earlier GPU failure";
        return false;
    }
    if (first < 0 || first >= last_t_ || count < 1 || count > last_t_ - first ||
        !head_logits_ || n_vocab_ <= 0) {
        err = "verify: invalid logit row range";
        return false;
    }
    if (!head_) return true;   // canonical graph already writes the logits
    const bool lazy = replay_heads_.pending();
    const bool split = head_->is_split() && last_t_ <= head_->max_split_t();
    if (!lazy && (!split || logit_replay_.split_ready())) return true;
    const OnDevice on_device(device_);
    auto fail = [&] {
        logit_replay_.poison();
        (void) cudaStreamSynchronize(cs_);   // drain any accepted prefix of the requests
        return false;
    };
    if (!lazy) {
        if (!logit_replay_.ensure_split([&] { return head_->materialize_logits(head_logits_, last_t_, cs_, err); }))
            return fail();
        return true;
    }
    const bool sparse = sparse_logit_readback_ && !last_batch_ && !always_publish_ &&
        lb_ == 0 && le_ == g_->n_layers && next_ == nullptr && last_t_ > strata::kernels::kFusedGrMaxT &&
        hand_in_ == nullptr && hand_out_ == nullptr && !lm_head_lora_runtime().ready;
    const int64_t N = g_->n_embd;
    const auto result = logit_replay_.ensure_chunks(last_t_, first, count, strata::kernels::kFusedGrMaxT, sparse,
        [&](int base, int rows) {
            try {
                strata::kernels::native_quantize_q8_1(head_mixed_ + (size_t) base * N, xq_, (int) N, rows, cs_);
                strata::kernels::native_mmvq(head_->type(), head_->weights(), xq_,
                    head_logits_ + (size_t) base * (size_t) n_vocab_, (int) N, (int) n_vocab_, rows, cs_);
            } catch (const std::exception& e) {
                err = std::string("verify lazy native head: ") + e.what();
                return false;
            }
            return true;
        });
    if (!result.ok) {
        if (err.empty()) err = "verify: failed to materialize lazy logits";
        return fail();
    }
    if (result.complete) replay_heads_.materialized();
    if (partial) *partial = sparse && !result.complete && result.submitted > 0;
    return true;
}

bool Verifier::read_logits_host(float* dst, int first, int count, std::string& err) const {
    if (!dst || !head_logits_ || n_vocab_ <= 0 || first < 0 || first >= last_t_ ||
        count <= 0 || count > last_t_ - first || logit_replay_.poisoned()) {
        err = "verify: no valid logit rows for readback";
        return false;
    }
    const OnDevice on_device(device_);
    bool partial = false;
    if (!ensure_logits(first, count, err, &partial)) return false;
    const cudaError_t copy = cudaMemcpyAsync(dst, head_logits_ + (size_t) first * (size_t) n_vocab_,
                                            (size_t) count * (size_t) n_vocab_ * sizeof(float),
                                            cudaMemcpyDeviceToHost, cs_);
    // Even a rejected readback may have earlier asynchronous copies into
    // caller-host storage. Always drain that stream before returning.
    const cudaError_t fence = cudaStreamSynchronize(cs_);
    if (copy != cudaSuccess || fence != cudaSuccess) {
        (void) cudaGetLastError();
        logit_replay_.poison();
        err = std::string("verify logit copy: ") + cudaGetErrorString(copy == cudaSuccess ? fence : copy);
        return false;
    }
    if (partial) {
        static std::atomic<bool> noted{false};
        if (!noted.load(std::memory_order_relaxed) && !noted.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata verify: Swift logit readback route=whole-chunks T=%d first=%d count=%d\n",
                        last_t_, first, count);
    }
    return true;
}

bool Verifier::window_logprobs(const int32_t* targets, int T, int64_t pos0, int32_t extra_id, std::FILE* out,
                               std::string& err) {
    if (next_ != nullptr) return next_->window_logprobs(targets, T, pos0, extra_id, out, err);
    const OnDevice on_device(device_);
    if (n_vocab_ <= 0 || T <= 0 || !targets || !out || pos0 > INT64_MAX - (T-1)
#if !defined(STRATA_GPU_METAL)
        || !head_logits_ || T > last_t_ || logit_replay_.poisoned()
#endif
    ) { err = "window_logprobs: no valid head logits for this window"; return false; }
    // Do not materialize, allocate, or transfer head rows whose targets the
    // scorer cannot consume. One contiguous read retains the existing fence.
    const auto span = detail::scored_window(targets, T, n_vocab_);
    if (span.first == span.end) {
        if (std::fflush(out) == 0 && !std::ferror(out)) return true;
        err = "window_logprobs: could not write diagnostics"; return false;
    }
    T = span.end - span.first; targets += span.first; pos0 += span.first;
    if (size_t(n_vocab_) > (size_t(PTRDIFF_MAX) / sizeof(float)) / size_t(T)) {
        err = "window_logprobs: diagnostic row size overflow"; return false;
    }
    float* const h = verify_scratch_logits_buf(size_t(T) * size_t(n_vocab_));
#if defined(STRATA_GPU_METAL)
    for (int t = 0; t < T; ++t)
        if (targets[t] >= 0 && targets[t] < n_vocab_ &&
            !strata::metal_engine::window_copy_logits(metal_, span.first + t, h + size_t(t) * size_t(n_vocab_))) {
            err = "window_logprobs: the head logits copy failed"; return false;
        }
#else
    if (!read_logits_host(h, span.first, T, err)) return false;
#endif
    // STRATA_FORCE_FAULT=<m>:<bias> (test only, off by default, no output): adds <bias> to the logit of every token id divisible by <m>
    // before the rows are scored, so the token-forcing checker (tools/force_check.py) can be shown to reject a faulty build
    {
        const std::pair<int64_t, float> fault = [] {
            const char* v = std::getenv("STRATA_FORCE_FAULT");
            long long m = 0;
            float b = 0.0f;
            if (v != nullptr && std::sscanf(v, "%lld:%f", &m, &b) == 2 && m > 0) return std::make_pair((int64_t) m, b);
            return std::make_pair((int64_t) 0, 0.0f);
        }();
        if (fault.first > 0)
            for (int t = 0; t < T; ++t) {
                if (targets[t] < 0 || targets[t] >= n_vocab_) continue;
                for (int64_t v = 0; v < n_vocab_;) {
                    h[(size_t) t * (size_t) n_vocab_ + (size_t) v] += fault.second;
                    if (v > n_vocab_ - fault.first) break;
                    v += fault.first;
                }
            }
    }
    // Read once per window. K=1 can reuse the argmax without a vocabulary sort.
    static const int topk = verify_env_int_clamped("STRATA_LOGPOS_TOPK", 0, 0, 256);
    return detail::write_logprob_rows(h, n_vocab_, targets, T, pos0, extra_id, topk, out, err);
}

namespace { std::atomic<bool> g_commit_async{false}; }
void Verifier::set_commit_async(bool on) { g_commit_async.store(on && !::strata::platform::env_flag("STRATA_COMMIT_SYNC"), std::memory_order_release); }

bool Verifier::commit(int n_keep, std::string& err) {
#if defined(STRATA_GPU_METAL)
    return strata::metal_engine::window_commit(metal_, n_keep, err);
#endif
    if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(ss_);
            backing != nullptr && backing->has_error()) {
            err = "verify: kv_disk failed (" + backing->last_error() + "); the window is discarded; restart the engine";
            return false;
        }
    }
    const OnDevice on_device(device_);
    if (n_keep < 1 || n_keep > last_t_) { err = "verify: commit count out of range"; return false; }
#if defined(STRATA_MIXED_SPLIT)
    MixedVerifyStep front_step(front_phase_);
    if (has_front()) {
        if (!front_.commit || n_keep != 1 || last_t_ != 1 || next_ != nullptr) {
            err = "verify mixed split: invalid serial commit";
            return false;
        }
        if (!front_step.begin(MixedVerifyPhase::Ready, err) ||
            !front_step.invoke([&] { return front_.commit(n_keep, err); }, "front commit", err)) return false;
    }
#endif
    const Clock::time_point t0 = Clock::now();
    // A captured graph can outlive a switch change. Its own replay plan
    // determines whether the live state was advanced, never today's env.
    const bool self = replay_heads_.self_committed();
    if (self && last_t_ == 1) {
        // a one-token window has advanced the state itself (record_window): no commit graph. (Not with STRATA_QFUSE: its windows
        // do not self-commit, see `self_commit` there - skipping the commit here left the GDN state and the indexer tail one token behind.)
    } else {
        if (!prepare_verify_commit_words(h_commit_, max_t_, n_keep, last_t_, last_pos0_, false, ple_history_log_)) {
            err = "verify: invalid commit descriptor state";
            return false;
        }
        const bool w5_commit_barrier =
            ::strata::gfx1101::ext_wave5::in_place_shift_requires_wg_barrier(
                ::strata::gfx1101::ext_wave5::MultiCtaVerifyConfig::kRdna3TreeThreads,
                ::strata::gfx1101::ext_wave5::kWaveSize);
#if defined(__linux__) && defined(STRATA_USE_HIP)
        if (w5_commit_barrier) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
        } else {
            std::atomic_thread_fence(std::memory_order_release);
        }
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        // STRATA_COMMIT_TIMING=1 (measurement only): the commit graph's GPU time, from an event pair around it (read at the
        // next commit, when the pair has long completed); printed every 300 commits
        struct CommitTiming {
            bool pending = false, failed = false;
            cudaEvent_t b = nullptr, e = nullptr;
            double ms = 0;
            int64_t n = 0;
        };
        static std::mutex ct_mu;
        static std::map<int, CommitTiming> ct_by_dev;
        static const bool commit_timing = verify_env_starts_with_one("STRATA_COMMIT_TIMING");
        cudaError_t le = cudaSuccess;
        if (!commit_timing) {
            if (commit_exec_ == nullptr) { err = "verify: commit graph not captured"; return false; }
            le = cudaGraphLaunch(commit_exec_, cs_);
        } else {
            std::lock_guard<std::mutex> ct_lk(ct_mu);
            CommitTiming& ct = ct_by_dev[device_];
            const bool timing_on = !ct.failed;
            if (timing_on && ct.b == nullptr &&
                (cudaEventCreate(&ct.b) != cudaSuccess || cudaEventCreate(&ct.e) != cudaSuccess)) {
                if (ct.b != nullptr) { (void) cudaEventDestroy(ct.b); ct.b = nullptr; }
                if (ct.e != nullptr) { (void) cudaEventDestroy(ct.e); ct.e = nullptr; }
                ct.failed = true;
                (void) cudaGetLastError();
            }
            const bool timing_active = timing_on && !ct.failed && ct.b != nullptr && ct.e != nullptr;
            if (timing_active && ct.pending) {
                float ms = 0;
                cudaError_t eq = cudaEventQuery(ct.e);
                if (eq == cudaErrorNotReady) eq = cudaEventSynchronize(ct.e);
                if (eq == cudaSuccess && cudaEventElapsedTime(&ms, ct.b, ct.e) == cudaSuccess) { ct.ms += ms; ++ct.n; }
                else (void) cudaGetLastError();
                ct.pending = false;
                if (ct.n > 0 && ct.n % 300 == 0)
                    std::fprintf(stderr, "strata verify: commit graph %.3f ms GPU on average over %lld commits\n", ct.ms / (double) ct.n,
                                 (long long) ct.n);
            }
            if (commit_exec_ == nullptr) { err = "verify: commit graph not captured"; return false; }
            bool b_ok = false;
            if (timing_active) {
                b_ok = cudaEventRecord(ct.b, cs_) == cudaSuccess;
                if (!b_ok) (void) cudaGetLastError();
            }
            le = cudaGraphLaunch(commit_exec_, cs_);
            if (timing_active && b_ok && le == cudaSuccess) {
                if (cudaEventRecord(ct.e, cs_) == cudaSuccess) ct.pending = true;
                else (void) cudaGetLastError();
            }
        }
        if (le != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: commit launch: ") + cudaGetErrorString(le); return false; }
        if (gdn_commit_log_used_ && last_t_ > 1) {
            ++recorded_gdn_commits_;
            // Count launched two-group windows, not candidate captures. A
            // rejected draft still cost its full group A in verification.
            const int rows = kernels::gdn_commit_log::prefix_rows(gdn_replay_prefix_, groups_[last_t_], last_t_);
            if (rows > 0) { ++gdn_replay_windows_; gdn_replay_rows_ += rows; }
        }
        // set_commit_async: no wait here - the next window runs on the same stream after it, and the drafter (its own
        // stream) reads only this window's final rows and its own K/V. h_commit_ is next written after the next window's
        // results are read, i.e. after this graph has run.  Everything else waits on commit_done_ (wait_commit).
        if (!g_commit_async.load(std::memory_order_acquire) || next_ != nullptr
#if defined(STRATA_MIXED_SPLIT)
            || front_step.active()  // the next front window must not overtake this commit
#endif
        ) {
            const cudaError_t se = cudaStreamSynchronize(cs_);
            if (se != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        } else {
            auto& w5 = verify_wave5_state(this);
            const cudaError_t re = cudaEventRecord(commit_done_, cs_);
            if (re != cudaSuccess) { (void) cudaGetLastError(); (void) cudaStreamSynchronize(cs_); err = std::string("verify: commit event: ") + cudaGetErrorString(re); return false; }
#if defined(_WIN32)
            (void) cudaStreamQuery(cs_);
#endif
            w5.commit_gate.advance();
            commit_pending_ = true;
        }
    }
    if (ple_stage())   // stages that share one session must advance it once
        advance_verify_ple_history(ss_->ple_prev, last_tokens_, n_keep);
    if (next_ == nullptr && strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
        if (auto backing = strata::kernels::KvDiskRegistry::instance().find_session(ss_)) {
            const int64_t committed_blocks = (last_pos0_ + n_keep) / qsa_shapes(*g_).page_size;
            if (!backing->flush_all_layers(committed_blocks, strata::kernels::kKvDiskDecodeFlushBatch, err)) {
                return false;
            }
        }
    }
    ms_commit += ms_since(t0);
#if defined(STRATA_MIXED_SPLIT)
    if (front_step.active()) {
        front_step.finish(MixedVerifyPhase::Idle);
        static std::atomic<bool> reported{false};
        if (!reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata mixed split: committed serial Swift T=1 front + tail\n");
    }
#endif
    return next_ == nullptr || next_->commit(n_keep, err);
}

bool Verifier::commit_deferred() const {
#if defined(STRATA_GPU_METAL)
    return false;   // the Metal window keeps its own bookkeeping: never dropped
#else
#if defined(STRATA_MIXED_SPLIT)
    // The caller must not drop its own half of a two-stage window.
    if (has_front()) return false;
#endif
    if (last_t_ < 1) return false;
    const bool self = replay_heads_.self_committed();   // as commit() above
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
        cudaError_t se = cudaEventQuery(commit_done_);
        if (se == cudaErrorNotReady) se = cudaEventSynchronize(commit_done_);
        if (se != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: commit: ") + cudaGetErrorString(se); return false; }
        commit_pending_ = false;
    }
    return next_ == nullptr || next_->wait_commit(err);
}

