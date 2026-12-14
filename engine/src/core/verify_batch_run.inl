// Split from verify.cpp: batch staging/execution, slot sampling, NaN guard, and logits helpers.
bool Verifier::stage_batch(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                           std::string& err, bool immediate_commit, uint32_t* deferred_ple_rows) {
    using namespace strata::kernels;
    // the row layout: a slot may own a contiguous group of rows (--batch-mtp), also across the stages of a layer split,
    // whose hand-off buffers hold kVerifyNarrowT rows, or set_handoff_rows' (a stage that hands rows on or takes them); a
    // batch window keeps kVerifyMaxT rows (the row tables below) when max_t is longer (--lookup-max-t)
    if (const char* why = batch_rows_error(rows, S, pos, (int) slots_.size(), std::min(max_t_, kVerifyMaxT), hbase,
                                           next_ != nullptr || lb_ > 0, handoff_rows_ > 0 ? handoff_rows_ : kVerifyNarrowT)) {
        err = why;
        return false;
    }
    if (tokens == nullptr || pos == nullptr || g_ == nullptr || ss_ == nullptr) {
        err = "verify: null batch staging input or uninitialized state";
        return false;
    }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    for (int t = 0; t < S; ++t) {
        const SessionState* sp = slots_[(size_t) rows[t]];
        if (sp == nullptr || pos[t] < 0 || pos[t] >= sp->max_cells) {
            err = "verify: slot " + std::to_string(rows[t]) + " runs past its context";
            return false;
        }
    }
    refresh_ar();
    // --batch-mtp only (limit 0 = 0.1.39: no eviction): slot rotation creates new layouts; bound the captured graph
    // pairs, evicting the least recently used layout.  Without a limit the same eviction frees VRAM for a capture.
    const auto key = bkey(rows, S, hbase);
    bool evicted = false;
    if (batch_graph_limit_ > 0 && exec_bm_.find(key) == exec_bm_.end() && exec_bm_.size() >= batch_graph_limit_ &&
        !evict_batch_graph(key, evicted, err))
        return false;
    bm_used_[key] = ++bm_tick_;
    // (a pipelined window that commits after the verdict has its own commit graph: capture_deferred)
    if (!capture_batch(rows, S, hbase, err) || (!staging_deferred_ && !capture_commit_batch(rows, S, hbase, err)))
        return false;
    const Clock::time_point t0 = Clock::now();
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < S; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos[t], s);
        const int32_t pos_t = (int32_t) pos[t];
        std::fill_n(h_pos_ + (size_t) t * (size_t) g.n_head, (size_t) g.n_head, pos_t);
        std::fill_n(pk + (size_t) t * (size_t) g.n_head_kv, (size_t) g.n_head_kv, pos_t);
        std::fill_n(pi + (size_t) t * (size_t) g.idx_q_heads, (size_t) g.idx_q_heads, pos_t);
    }
    if (ss_->ple.ready() && ple_stage()) {
        const bool batch_prefetch = env_on("STRATA_PLE_BATCH_PREFETCH");
        uint32_t local_ple_rows[kVerifyMaxT * PLE_N_HEADS];
        uint32_t* ple_rows = deferred_ple_rows ? deferred_ple_rows : local_ple_rows;
        for (int t = 0; t < S; ++t) {
            const SessionState& sx = *slots_[(size_t) rows[t]];
            int32_t prev[2] = {sx.ple_prev[0], sx.ple_prev[1]};
            if (t > 0 && rows[t] == rows[t - 1]) {
                prev[0] = t > 1 && rows[t - 2] == rows[t] ? tokens[t - 2] : sx.ple_prev[1];
                prev[1] = tokens[t - 1];
            }
            ngram_rows(&tokens[t], prev, 1, ss_->ple.consts, ple_rows + t * PLE_N_HEADS);
            if (!batch_prefetch) ss_->ple.table->prefetch_rows(ple_rows + t * PLE_N_HEADS);
        }
        if (batch_prefetch) ss_->ple.table->prefetch_batch(ple_rows, (size_t) S);
        if (!deferred_ple_rows && !ss_->ple.table->gather_batch(ple_rows, (size_t) S, h_ple_, err)) return false;
    }
    // Only batch_launch queues an immediate commit graph. Deferred windows
    // have separate storage, and run_slot_rows stages the accepted prefix
    // in commit_slot_prefixes after sampling. Self-commit reads no table.
    if (immediate_commit && !batch_self_commits(rows, S)) {
        const int64_t CB = 2 + max_t_;
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            int32_t* c = h_commitb_ + (size_t) rows[first] * CB;
            c[0] = t - first;
            c[1] = t - first - 1;
            for (int64_t j = 0; j < max_t_; ++j)
                c[2 + j] = j < t - first ? (int32_t) pos[first + j] : -1;
        }
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = S;
    for (int t = 0; t < S; ++t) last_rows_[t] = rows[t];
    row_base_ = hbase;   // the graphs' key (and nothing else) reads it until the next stage_batch
    last_batch_ = true;
    for (int t = 0; t < S; ++t) { last_tokens_[t] = tokens[t]; last_pos_b_[t] = pos[t]; }
    ms_host += ms_since(t0);
    return true;
}

bool Verifier::run_slots(int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool, void* user, int32_t* out,
                         std::string& err) {
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = t;
    return run_slot_rows(rows, S, tokens, pos, pool, user, out, err);
}

bool Verifier::run_slot_rows(const int* rows, int S, const int32_t* tokens, const int64_t* pos, PoolMultiFn pool,
                             void* user, int32_t* out, std::string& err, const SlotPenaltyTail* tails) {
    using namespace strata::kernels;
    const OnDevice on_device(device_);
    if (out == nullptr || g_ == nullptr || ss_ == nullptr) { err = "verify batch: null output or uninitialized state"; return false; }
    const ModelGeometry& g = *g_;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    const bool overlap_ple = env_on("STRATA_PLE_BATCH_OVERLAP");
    const bool ready_ple = overlap_ple && ss_->ple.ready() && ple_stage();
    const bool direct_ple = ready_ple && ss_->ple.table->mode() == PleIo::Direct;
    VerifyDeferredPle deferred(overlap_ple, ready_ple, direct_ple,
                               lb_ == 0 && le_ > 1, device_plan_);
    uint32_t deferred_rows[kVerifyMaxT * PLE_N_HEADS];
    if (!stage_batch(rows, S, 0, tokens, pos, err, false,
                     deferred.pending() ? deferred_rows : nullptr)) return false;
    const auto exec_it = exec_bm_.find(bkey(rows, S, 0));
    if (exec_it == exec_bm_.end() || exec_it->second == nullptr) {
        err = "verify batch: missing captured execution graph";
        return false;
    }
    const VerifyRange window_range("strata.batch.window");
    begin_head_replay(exec_it->second);
    const cudaError_t le = cudaGraphLaunch(exec_it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    auto finish_ple = [&] {
        return deferred.complete([&] {
            const auto tp = Clock::now();
            const bool ok = ss_->ple.table->gather_batch(deferred_rows, (size_t) S, h_ple_, err);
            ms_host += ms_since(tp);
            return ok;
        }, [] {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            strata_store_fence();
        }, [&] {
            err += released_note(release_gpu_waits(5000));
        });
    };
    (void) cudaStreamQuery(cs_);
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const int64_t steps = le_ - lb_;
    // #646: a stage whose every expert is resident plans on the device and raises no host doorbells, so the
    // per-layer spin below has nothing to wait for: without the PLE flag the graph finishes with the ring silent
    // ("verify batch: layer K never rang (graph finished)" - K is that stage's first layer), and with it the graph
    // sits on the PLE wait until the 20 s timeout.  As run() does: raise the PLE flag the graph's first wait reads,
    // let the graph run to the end, and skip the host's per-layer service (there is nothing to serve).
    // #646 + #871: the skip is per-window (ar_on), not per-process (all_resident_): a stage that was 100%
    // resident at init takes the doorbell graph while a prompt loan/shrink/swap is in flight (ar_off_), and that
    // graph waits on host doorbells the skipped service never raises (GPU at 100%, host in the sync below).
    if (ar_on()) {
        if (ss_->ple.ready() && ple_stage()) {
            if (deferred.pending()) {
                if (!finish_ple()) return false;
            } else {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
            }
            verify_write_doorbell(flag, 1);
        }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
        if (copy_used_) { cudaStreamSynchronize(copy_); copy_used_ = false; }
        if (prof_on_) collect_profile();
        ++windows;
        if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err, tails);
        if (!sample_rows(S, err, tails)) return false;
        for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
        progress_at("decode");
        progress_beat();
        return true;
    }
    const auto batch_timeout = verify_timeout_s();
    const bool strict_fence = verify_strict_fence();
    refresh_p2p_scatter_env();
    set_plan_slot(0);
    for (int64_t k = 0; k < steps; ++k) {
        const int64_t l = lb_ + k;
        const uint32_t want = (uint32_t) (k + 1);
        const Clock::time_point a = Clock::now();
        auto last_flush = a;
        uint32_t spins = 0;
        progress_at("verify batch: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            strata_cpu_pause();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(2000)) {
                last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    err = "verify batch: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - a > batch_timeout) {
                err = "verify batch: timed out at layer " + std::to_string(l) + released_note(release_gpu_waits(5000));
                return false;
            }
        }
        strata_load_fence();   // as above, for the batch loop's wait
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        progress_at("verify batch: the CPU experts of layer", l);
        // The recorded graph consumes the helper mask and weighted sum just as
        // the solo graph does. Reset both and supply this layer's routing weights.
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, l);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        verify_publish_store_fence(strict_fence);
        if (!sink_.device_hits_only && h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        // Layer 0's GPU experts can now run; layer 1 still waits for
        // the existing flag. Charge the storage wait to host, not pool.
        const bool gather_pending = k == 0 && deferred.pending();
        const double pool_ms = gather_pending ? ms_since(b) : 0.0;
        if (gather_pending && !finish_ple()) return false;
        verify_write_doorbell(flag, want);
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += gather_pending ? pool_ms : ms_since(b);
    }
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(se); return false; }
    if (copy_used_) { cudaStreamSynchronize(copy_); copy_used_ = false; }
    if (prof_on_) collect_profile();
    ++windows;
    if (le_ < g.n_layers) return next_ == nullptr || next_->run_slot_rows(rows, S, tokens, pos, pool, next_user_, out, err, tails);
    if (!sample_rows(S, err, tails)) return false;
    for (int t = 0; t < S; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    note_nonfinite(S, last_pos_b_);
    progress_at("decode");
    progress_beat();
    return true;
}

bool Verifier::commit_slots(std::string& err) {
    thread_local std::vector<int> keep;
    keep.assign(slots_.size(), 0);
    for (int t = 0; t < last_t_; ++t) ++keep[(size_t) last_rows_[t]];
    return commit_slot_prefixes(keep.data(), err);
}

bool Verifier::commit_slot_prefixes(const int* keep, std::string& err) {
    const OnDevice on_device(device_);
    if (!last_batch_ || last_t_ < 1) { err = "verify: commit_slots without a batch window"; return false; }
    if (keep == nullptr) { err = "verify: null keep array in commit_slot_prefixes"; return false; }
    const int S = last_t_;
    const Clock::time_point t0 = Clock::now();
    const int64_t CB = 2 + max_t_;
    const bool self_commit = batch_self_commits(last_rows_, S);
    // One prefix per slot: rejected draft rows must not enter recurrent state.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && last_rows_[t] == last_rows_[first]) ++t;
        if (last_rows_[first] < 0 || (size_t) last_rows_[first] >= slots_.size()) {
            err = "verify: slot index out of range in commit_slot_prefixes";
            return false;
        }
        const int n = keep[last_rows_[first]];
        if (n < 1 || n > t - first) {
            err = "verify: accepted prefix is outside its slot group";
            return false;
        }
        if (self_commit) continue;  // still validate every verdict above
        int32_t* c = h_commitb_ + (size_t) last_rows_[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int j = 0; j < max_t_; ++j)
            c[2 + j] = j < n ? (int32_t) last_pos_b_[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!self_commit) {   // (else the window has kept its rows)
        const auto commit_it = commit_bm_.find(bkey(last_rows_, S, row_base_));
        if (commit_it == commit_bm_.end() || commit_it->second == nullptr) {
            err = "verify: missing batch commit graph";
            return false;
        }
        const cudaError_t le = cudaGraphLaunch(commit_it->second, cs_);
        if (le != cudaSuccess) { err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le); return false; }
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (se != cudaSuccess) { err = std::string("verify: batch commit: ") + cudaGetErrorString(se); return false; }
    }
    if (ple_stage())
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && last_rows_[t] == last_rows_[first]) ++t;
            SessionState& sx = *slots_[(size_t) last_rows_[first]];
            for (int u = first; u < first + keep[last_rows_[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = last_tokens_[u];
            }
        }
    ms_commit += ms_since(t0);
    return next_ == nullptr || next_->commit_slot_prefixes(keep, err);
}

bool Verifier::set_slot_logit_bias(int slot, const std::vector<float>& bias, std::string& err) {
    if (next_ && !next_->set_slot_logit_bias(slot, bias, err)) return false;
    if (le_ >= 0 && le_ < g_->n_layers) return true;
    if (slot < 0 || slot >= (int) slot_bias_dev_.size()) return true;
    const OnDevice on_device(device_);
    if (bias.empty()) {
        if (slot_bias_dev_[(size_t) slot]) cudaFree(slot_bias_dev_[(size_t) slot]);
        slot_bias_dev_[(size_t) slot] = nullptr;
        slot_sp_[(size_t) slot].logit_bias = nullptr;
        return true;
    }
    if (bias.size() != (size_t) n_vocab_) { err = "logit_bias vocabulary size mismatch"; return false; }
    const size_t bytes = bias.size() * sizeof(float);
    if (slot_bias_dev_[(size_t) slot] == nullptr) {
        float* d = nullptr;
        if (cudaMalloc((void**) &d, bytes) != cudaSuccess) { err = "cannot allocate the slot's logit_bias"; return false; }
        slot_bias_dev_[(size_t) slot] = d;
    }
    if (cudaMemcpyAsync(slot_bias_dev_[(size_t) slot], bias.data(), bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
        cudaStreamSynchronize(cs_) != cudaSuccess) { err = "cannot upload the slot's logit_bias"; return false; }
    slot_sp_[(size_t) slot].logit_bias = slot_bias_dev_[(size_t) slot];
    return true;
}

bool Verifier::sample_rows(int S, std::string& err, const SlotPenaltyTail* tails) {
    const VerifyRange sample_range("strata.batch.sample");
    if (S < 0 || S > strata::kernels::kWindowMaxT) {
        err = "verify batch: invalid sample window size";
        return false;
    }
    const bool lora_ready = lm_head_lora_runtime().ready;
    bool lora_applied = false;
    if (lora_ready) {
        ensure_full_logits(S, false);
        if (!lm_head_lora_apply_device(lm_head_lora_runtime(), head_mixed_, head_logits_, S,
                                       g_->n_embd, n_vocab_, cs_, lora_applied, err))
            return false;
    }
    // Stage only the histories actually consumed. A window can mix penalties
    // of different lengths, plain greedy rows and repeated slots (MTP drafts).
    // kWindowMaxT <= 16, hence at most 16 * 4096 entries in either buffer.
    size_t offsets[strata::kernels::kWindowMaxT + 1];
    const int max_hlen = strata::kernels::slot_penalty_offsets(last_rows_, S, slot_sp_.data(), offsets);
    const size_t total = offsets[S];
    if (total != 0) {
        if (slot_hist_h_.size() < total) slot_hist_h_.resize(total);
        for (int t = 0; t < S; ++t) {
            const int hlen = (int) (offsets[t + 1] - offsets[t]);
            if (!hlen) continue;
            const auto& owned = slot_tail_[(size_t) last_rows_[t]];
            const auto tail = tails ? tails[t] : SlotPenaltyTail{owned.data(), (int64_t) owned.size()};
            strata::kernels::slot_penalty_row(last_rows_, last_tokens_, t, tail.data, tail.count,
                                               hlen, slot_hist_h_.data() + offsets[t]);
        }
        const OnDevice on_hist(device_);
        if (slot_hist_cap_ < total || slot_hist_d_ == nullptr) {
            // Keep the former high-water allocation strategy to avoid regrowing
            // device storage as more slots of the same window enable penalties.
            const size_t max_need = (size_t) S * (size_t) max_hlen;
            if (slot_hist_d_ != nullptr) {
                if (cs_ != nullptr) (void) cudaStreamSynchronize(cs_);
                (void) cudaFree(slot_hist_d_);
            }
            slot_hist_d_ = nullptr;
            slot_hist_cap_ = 0;
            if (cudaMalloc((void**) &slot_hist_d_, max_need * sizeof(int32_t)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "verify batch: the penalty-history allocation failed";
                return false;
            }
            slot_hist_cap_ = max_need;
        }
        if (cudaMemcpyAsync(slot_hist_d_, slot_hist_h_.data(), total * sizeof(int32_t),
                            cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "verify batch: the penalty-history copy failed";
            return false;
        }
    }
#if defined(STRATA_USE_HIP)
    static const bool group_requested = [] {
        const char* v = std::getenv("STRATA_SLOT_SAMPLE_RUNS");
        return v && std::strcmp(v, "1") == 0;
    }();
    const bool coalesce = group_requested && !lora_ready;
#else
    constexpr bool coalesce = false;
#endif
    bool materialized = lora_ready;
    const bool any = strata::kernels::dispatch_slot_samples(
        last_rows_, last_pos_b_, offsets, slot_sp_.data(), S, lora_applied, coalesce,
        [&](int t, int count, int hlen, const strata::kernels::SamplerParams& sp) {
            if (!materialized) {
                ensure_full_logits(S, false);
                materialized = true;
            }
            const int32_t* hist = hlen ? slot_hist_d_ + offsets[t] : nullptr;
            const float* logits = head_logits_ + (size_t) t * (size_t) n_vocab_;
#if defined(STRATA_USE_HIP)
            if (count > 1)
                return strata::kernels::try_sample_slot_run(logits, count, (int) n_vocab_, hist, hlen, sp, m_out_ + t, cs_);
#else
            (void) count;
#endif
            strata::kernels::sample_tokens(logits, 1, (int) n_vocab_, hist, hlen, sp, m_out_ + t, cs_);
            return true;
        });
    if (any && cudaStreamSynchronize(cs_) != cudaSuccess) { err = "verify batch: the row sampling failed"; return false; }
    return true;
}

bool Verifier::batch_launch(int base, int S, const int32_t* tokens, const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (b_running_) { err = "verify: batch_launch while this stage is busy"; return false; }
    if (tokens == nullptr || pos == nullptr) { err = "verify: null batch_launch inputs"; return false; }
    int rows[strata::kernels::kVerifyMaxT] = {};
    for (int t = 0; t < S && t < strata::kernels::kVerifyMaxT; ++t) rows[t] = base + t;
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    if (!stage_batch(rows, S, base, tokens, pos, err, true)) return false;
    const auto key = bkey(rows, S, base);
    const auto exec_it = exec_bm_.find(key);
    if (exec_it == exec_bm_.end() || exec_it->second == nullptr) {
        err = "verify: missing batch execution graph";
        return false;
    }
    cudaGraphExec_t commit = nullptr;
    if (!batch_self_commits(rows, S)) {
        const auto commit_it = commit_bm_.find(key);
        if (commit_it == commit_bm_.end() || commit_it->second == nullptr) {
            err = "verify: missing batch commit graph";
            return false;
        }
        commit = commit_it->second;
    }
    begin_head_replay(exec_it->second);
    cudaError_t le = cudaGraphLaunch(exec_it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    if (commit && (le = cudaGraphLaunch(commit, cs_)) != cudaSuccess) {
        err = std::string("verify: batch commit launch: ") + cudaGetErrorString(le) + released_note(release_gpu_waits(5000));
        return false;
    }
    (void) cudaStreamQuery(cs_);
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens)
        for (int t = 0; t < S; ++t) {
            SessionState& sx = *slots_[(size_t) rows[t]];
            sx.ple_prev[0] = sx.ple_prev[1];
            sx.ple_prev[1] = tokens[t];
        }
    refresh_p2p_scatter_env();
    set_plan_slot(0);
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    b_timeout_s_ = verify_timeout_s();
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

int Verifier::batch_serve(PoolMultiFn pool, void* user) {
    if (!b_running_.load(std::memory_order_acquire)) return 1;
    volatile uint32_t* const seq = h_seq_;
    // #646: an all-resident stage's graph raises no host doorbells (see run_slot_rows): nothing to serve per layer,
    // except the PLE flag, which the graph's first wait reads and only the host can raise (the same raise
    // run_slot_rows makes).  Per-window (ar_on): with a loan in flight the doorbell graph needs the per-layer service.
    if (ar_on() && ss_->ple.ready() && ple_stage()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
        verify_write_doorbell((volatile uint32_t*) h_flag_, 1);
    }
    int strict_fence = -1;
    for (;;) {
        // the window's row count is read after the served-layer count: with external serving the window this call
        // began on can have finished and the next one been launched meanwhile, and batch_launch writes its rows
        // (stage_batch) before it resets b_k_, so a count that is the new window's comes with the new rows
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (ar_on() || k >= b_steps_) break;
        const uint32_t want = (uint32_t) (k + 1);
        if (*seq < want) return 0;
        if (strict_fence < 0) strict_fence = verify_strict_fence() ? 1 : 0;
        strata_load_fence();
        const int S = last_t_;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        if (remote_opt_) remote_opt_->begin(h_w_, 0, S);
        if (pool != nullptr) pool(user, h_x_, h_ids_, S, ss_->k, h_ymiss_, lb_ + k);
        if (remote_opt_) remote_opt_->end();
        progress_tick();
        verify_publish_store_fence(strict_fence != 0);
        if (!sink_.device_hits_only && h_flagA_ != nullptr && *(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag_b_ordered(want);   // behind any copy still queued from an earlier layer
        }
        verify_write_doorbell((volatile uint32_t*) h_flag_, want);
        ms_pool += ms_since(b);
        ring_now();
        b_k_.fetch_add(1, std::memory_order_release);
    }
    return 1;
}

int Verifier::batch_poll(PoolMultiFn pool, void* user, std::string& err) {
    if (!b_running_) return 1;
    // set_external_serve: another thread serves the doorbells (batch_serve) and this one only checks for a window that
    // will not finish, as below: its graph ended (or failed) with a layer still to ring, or no layer rang for 20 s.
    // The stream query can wait for the driver's lock while a read's call holds it; the doorbells go on meanwhile.
    // The served count is read before the query and the ring count after it: a layer served in between rang first.
    if (ext_serve_.load(std::memory_order_acquire) && !ar_on()) {
        const int64_t k = b_k_.load(std::memory_order_acquire);
        if (k < b_steps_) {
            const auto now = Clock::now();
            if (now - last_ring() <= std::chrono::milliseconds(2) || now - ext_checked_ < std::chrono::milliseconds(1))
                return 0;
            ext_checked_ = now;   // (at most one query a millisecond: pump calls this in a loop)
            const OnDevice on_device(device_);
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (k + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + k) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > b_timeout_s_) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + k) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
            return 0;
        }
    }
    const OnDevice on_device(device_);
    const int S = last_t_;
    // the layers that have rung so far (batch_serve); with one still to ring: did the graph finish without it, or
    // has it waited too long?
    if (!batch_serve(pool, user)) {
        const auto now = Clock::now();
        if (now - last_ring() > std::chrono::milliseconds(2)) {
            const cudaError_t q = cudaStreamQuery(cs_);
            if (q != cudaErrorNotReady && *(volatile uint32_t*) h_seq_ < (uint32_t) (b_k_ + 1)) {
                err = "verify batch: layer " + std::to_string(lb_ + b_k_) + " never rang (" +
                      (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")";
                b_running_ = false;
                return -1;
            }
            if (now - last_ring() > b_timeout_s_) {
                err = "verify batch: timed out at layer " + std::to_string(lb_ + b_k_) +
                      released_note(release_gpu_waits(5000));
                b_running_ = false;
                return -1;
            }
        }
        return 0;
    }
    const cudaError_t q = cudaStreamQuery(cs_);
    if (q == cudaErrorNotReady) return 0;
    if (q != cudaSuccess) { err = std::string("verify batch: ") + cudaGetErrorString(q); b_running_ = false; return -1; }
    if (copy_used_) {
        const cudaError_t qc = cudaStreamQuery(copy_);   // no host function of this window may raise flag B in the next
        if (qc == cudaErrorNotReady) return 0;
        if (qc != cudaSuccess) { err = std::string("verify batch copy: ") + cudaGetErrorString(qc); b_running_ = false; return -1; }
        copy_used_ = false;
    }
    if (prof_on_) collect_profile();
    if (last_stage()) {
        if (!sample_rows(S, err)) { b_running_ = false; return -1; }
        for (int t = 0; t < S; ++t) b_out_[t] = ((volatile int32_t*) h_out_)[t];
        note_nonfinite(S, last_pos_b_);
    }
    ++windows;
    b_running_ = false;
    progress_beat();
    return 1;
}

// #879: STRATA_NAN_GUARD=0 turns the guard off (no kernel is recorded; the graphs are captured once, so it is read once)
bool Verifier::nan_guard_on() {
    const char* v = std::getenv("STRATA_NAN_GUARD");
    const bool on = (v == nullptr || std::atoi(v) != 0);
    return on;
}

namespace {
// STRATA_NAN_INJECT=<n>[,<n>...] (debug): the windows (counted from 1 over the process) the guard reports as non-finite
const std::vector<long long>& nan_inject_list() {
    static const std::vector<long long> list = [] {
        std::vector<long long> v;
        if (const char* e = std::getenv("STRATA_NAN_INJECT"))
            for (const char* q = e; *q != 0;) {
                char* end = nullptr;
                const long long n = std::strtoll(q, &end, 10);
                if (end == q) break;
                if (n > 0) v.push_back(n);
                q = *end == ',' ? end + 1 : end;
            }
        return v;
    }();
    return list;
}
std::atomic<long long> g_nf_windows{0};
}  // namespace

void Verifier::note_nonfinite(int T, const int64_t* pos_b) {
    nf_row_ = -1;
    nf_pos_ = -1;
    nf_mask_ = 0;
    if (!nan_guard_on() || h_nf_ == nullptr || !last_stage()) return;   // (a stage without the head checks nothing)
    static_assert(strata::kernels::kVerifyLongT <= 32, "nonfinite mask must cover the complete window");
    nf_mask_ = verify_nonfinite_mask(h_nf_, T, strata::kernels::kNonfiniteBlocks);
    const std::vector<long long>& inject = nan_inject_list();
    if (!inject.empty()) {
        const long long k = g_nf_windows.fetch_add(1) + 1;
        if (nf_mask_ == 0 && std::find(inject.begin(), inject.end(), k) != inject.end()) {
            nf_mask_ = 1u;
            std::fprintf(stderr, "strata verify: STRATA_NAN_INJECT: window %lld reported as non-finite\n", k);
        }
    }
    for (int t = 0; t < T && t < 32 && nf_row_ < 0; ++t)
        if ((nf_mask_ >> t) & 1u) nf_row_ = t;
    if (nf_row_ >= 0) nf_pos_ = pos_b != nullptr ? pos_b[nf_row_] : last_pos0_ + nf_row_;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || t >= last_t_ || n_vocab_ <= 0) return false;
    ensure_full_logits(last_t_, false);
    return cudaMemcpyAsync(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                           cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
           cudaStreamSynchronize(cs_) == cudaSuccess;
}


