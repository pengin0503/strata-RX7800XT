// Split from engine/src/kernels/cpu/pool.cpp (Wave 19 modular split, <=55 KB per file).
// Zen 5 progressive PAUSE backoff for short spin-waits (preserves low-latency 1x pause for hot waits,
// lowers L2/CCX coherency traffic on Ryzen 7 9700X during longer waits; portable fallback via strata_cpu_pause()).
// Cache-line-aligned per-worker drain accumulators (eliminates false sharing on worker stack frames).
struct alignas(64) DrainLocalStats {
    uint32_t local_done = 0;
    uint32_t local_sliced = 0;
    int64_t dg_busy_local = 0;
    int64_t dg_tasks_local = 0;
};

static inline void pool_dispatch_spin_pause(uint32_t& spins) noexcept {
    strata_cpu_pause();
    if (spins >= 64u) {
        strata_cpu_pause();
        strata_cpu_pause();
        strata_cpu_pause();
        if (spins >= 256u) {
            for (uint32_t p = 0; p < 12u; ++p) strata_cpu_pause();
            if (spins >= 1024u && (spins & 63u) == 0u && zen5_roofline_opt_on()) {
                pool_thread_yield();
            }
        }
    }
    ++spins;
}

void ExpertPool::native_rows(int e, int r0, int r1) {
    // the native row phases' work for expert `e` of the batch, rows [r0, r1) of its gate/up (mode 5) or down (mode 6)
    const ExpertJobMulti& job = mjobs_[e];
    const int nt = job.nt;
    if (nt <= 0 || r1 <= r0) return;
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const NativeFmt* const nfmt = job.fmt != nullptr ? job.fmt : nfmt_;   // 149-cold: same types and rows
    if (mode_ == 5 && q2_native_kernels(nfmt->gu_type)) {
        // a native Q2_0 pack: gate and up rows on the Q2_0 kernels, then SwiGLU
        alignas(64) thread_local float gbuf[MAXT][FF], ubuf[MAXT][FF];
        alignas(64) float* gp[MAXT];
        alignas(64) float* up[MAXT];
        for (int t = 0; t < nt; ++t) { gp[t] = gbuf[t]; up[t] = ubuf[t]; }
        const int nbk = (int) (nfmt->n_embd / 64);
        q2_rows_any(job.blob, nfmt->gu_row, nbk, job.act, nt, gp, r0, r1);
        q2_rows_any(job.blob + nfmt->up_off, nfmt->gu_row, nbk, job.act, nt, up, r0, r1);
        for (int t = 0; t < nt; ++t)
            for (int r = r0; r < r1; ++r)
                sb.ff[t][r] = (gbuf[t][r] / (1.f + std::exp(-gbuf[t][r]))) * ubuf[t][r];
    } else if (mode_ == 5) {
        alignas(64) float* ff[MAXT];
        for (int t = 0; t < nt; ++t) ff[t] = sb.ff[t];
        if (narithmetic_ == NativeArithmetic::WindowInvariant)
            native_gu_rows_invariant(*nfmt, job.blob, job.nact, nt, ff, r0, r1);
        else
            native_gu_rows(*nfmt, job.blob, job.nact, nt, ff, r0, r1);
    } else if (q2_native_kernels(nfmt->d_type)) {
        // Q2_0 down (most IQ layers): the AVX-512 kernel, ggml-cpu has only a scalar one on x86
        alignas(64) const ActQ* a2[MAXT];
        for (int t = 0; t < nt; ++t) a2[t] = &sb.a2[t];
        q2_rows_any(job.blob + nfmt->down_off, nfmt->d_row, (int) (nfmt->n_ff / 64), a2,
                    nt, job.out, r0, r1);
    } else {
        alignas(64) const void* hq[MAXT];
        for (int t = 0; t < nt; ++t) hq[t] = sb.hq[t];
        if (narithmetic_ == NativeArithmetic::WindowInvariant)
            native_down_rows_invariant(*nfmt, job.blob, hq, nt, job.out, r0, r1);
        else
            native_down_rows(*nfmt, job.blob, hq, nt, job.out, r0, r1);
    }
}

void ExpertPool::drain(int id, ExpertScratch& scratch, uint32_t epoch) {
    if (per_worker_) {   // task j on worker j, once per batch; the host has none (it never calls this for such a batch)
        if (id < 0 || id >= n_) return;
        // Guard against a worker that captured an older epoch before leaving park and woke into a newer per_worker_ batch
        // (or saw per_worker_=true while head_ still holds an already-exhausted normal batch with hi >= hn).
        const uint64_t h = head_.load(std::memory_order_acquire);
        const uint32_t hn = (uint32_t) (h >> 16) & 0xffffu;
        const uint32_t hi = (uint32_t) h & 0xffffu;
        if ((uint32_t) (h >> 32) != epoch || hi >= hn) return;
        wstate_[(size_t) id].state.store(id, std::memory_order_relaxed);
        if (mode_ == 9) prefetch_task(id);
        else {
            const int per = mode_ == 5 ? (int) nfmt_->n_ff : (int) nfmt_->n_embd;
            if (per > 0) {
                const int r0 = (int) ((int64_t) per * id / n_), r1 = (int) ((int64_t) per * (id + 1) / n_);
                const int nb = (int) (mrows_ / per);
                if (r1 > r0)
                    for (int e = 0; e < nb; ++e) native_rows(e, r0, r1);
            }
        }
        done_.fetch_add(1, std::memory_order_release);
        return;
    }
    const int s = numa_n_ == 0 ? 0 : id >= 0 ? wslice_[(size_t) id] : hslice_;
    const bool dg = diag_pool_on();
    DrainLocalStats dstats{};
    for (;;) {
        // STRATA_NUMA_SPLIT: a mode-5/6 batch lives on the slice heads, any other on `head_`; the epoch tag makes the
        // other family's claim fail, so `mode_` is never read before a claim has succeeded (pool.hpp)
        int ci = numa_n_ > 0 ? claim_slice(epoch, s) : -1;
        const bool sliced = ci >= 0;
        if (!sliced) ci = claim(epoch);
        if (ci < 0) break;
        const uint32_t i = (uint32_t) ci;
        const bool dg_task = dg && mode_ >= 5;
        const int64_t dg_t0 = dg_task ? now_ns() : 0;
        if (id >= 0) wstate_[(size_t) id].state.store(ci, std::memory_order_relaxed);
        else { hstate_.store(ci, std::memory_order_relaxed); if (dg) hstate_ms_.store(now_ms(), std::memory_order_relaxed); }
        if (mode_ == 0) {
            const ExpertJob& j = jobs_[i];
            s2_expert_vnni_q(j.blob, *j.act, j.out, scratch);
        } else if (mode_ == 1) {
            const int e = (int) i / parts_a_, part = (int) i % parts_a_;
            const int r0 = (int) ((int64_t) FF * part / parts_a_), r1 = (int) ((int64_t) FF * (part + 1) / parts_a_);
            s2_expert_gu_rows(jobs_[e].blob, *jobs_[e].act, split_[(size_t) e].ff, r0, r1);
        } else if (mode_ == 2) {
            const int e = (int) i / parts_b_, part = (int) i % parts_b_;
            const int r0 = (int) ((int64_t) H * part / parts_b_), r1 = (int) ((int64_t) H * (part + 1) / parts_b_);
            s2_expert_down_rows(jobs_[e].blob, split_[(size_t) e].a2, jobs_[e].out, r0, r1);
        } else if (mode_ == 8) {
            range_fn_(range_ctx_, (int) i);
        } else if (mode_ == 7) {
            dep_task((int) i);   // BW-G: the one-batch layer call (STRATA_POOL_DEP)
        } else if (mode_ >= 5) {
            // plan v0.3 P6: native layers, 5 = gate/up rows, 6 = down rows (the layer's own n_ff / n_embd: Flash-Next's
            // FF / H, or another family's smaller expert)
            // Task j of T over R rows of `h` per expert from matrix row `row0`: the whole phase (R = mrows_, h = per,
            // row0 = 0) or, under the NUMA split, this thread's slice (slice-local row g -> expert g / h, matrix row
            // row0 + g % h)
            const int per = mode_ == 5 ? (int) nfmt_->n_ff : (int) nfmt_->n_embd;
            int64_t R = mrows_, T = mtasks_, j = i;
            int h = per, row0 = 0;
            if (sliced) {
                const NodeSync& ns = nsync_[(size_t) s];
                R = ns.rows; T = ns.tasks; h = ns.h; row0 = ns.row0; j = ci - ns.base;
            }
            if (T > 0 && h > 0) {
                const int64_t g0 = R * j / T, g1 = R * (j + 1) / T;
                for (int64_t g = g0; g < g1;) {
                    const int e = (int) (g / h), l0 = (int) (g % h);
                    const int l1 = (int) std::min<int64_t>(h, l0 + (g1 - g));
                    const int r0 = row0 + l0, r1 = row0 + l1;
                    native_rows(e, r0, r1);
                    g += l1 - l0;
                }
            }
        } else if (mtasks_ > 0) {
            // plan v0.3 P6: an equal range of the phase's rows across ALL its experts (a range may span two)
            const int per = mode_ == 3 ? FF : H;
            const int64_t g0 = mrows_ * (int64_t) i / mtasks_, g1 = mrows_ * (int64_t) (i + 1) / mtasks_;
            for (int64_t r = g0; r < g1;) {
                const int e = (int) (r / per), r0 = (int) (r % per);
                const int r1 = (int) std::min<int64_t>(per, r0 + (g1 - r));
                SplitBufMulti& sb = split_multi_[(size_t) e];
                if (mode_ == 3) {
                    alignas(64) float* ff[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) ff[t] = sb.ff[t];
                    s2_expert_gu_rows_multi(mjobs_[e].blob, mjobs_[e].act, mjobs_[e].nt, ff, r0, r1);
                } else {
                    alignas(64) const ActQ* a2[MAXT];
                    for (int t = 0; t < mjobs_[e].nt; ++t) a2[t] = &sb.a2[t];
                    s2_expert_down_rows_multi(mjobs_[e].blob, a2, mjobs_[e].nt, mjobs_[e].out, r0, r1);
                }
                r += r1 - r0;
            }
        }
        if (dg_task) {
            dstats.dg_busy_local += now_ns() - dg_t0;
            ++dstats.dg_tasks_local;
        }
        if (sliced) ++dstats.local_sliced;
        else ++dstats.local_done;
    }
    if (dstats.dg_tasks_local > 0) {
        DiagW& w = dg_w_[(size_t) (id >= 0 ? id : n_)];
        w.busy.fetch_add(dstats.dg_busy_local, std::memory_order_relaxed);
        w.tasks.fetch_add(dstats.dg_tasks_local, std::memory_order_relaxed);
    }
    if (dstats.local_sliced > 0) {
        NodeSync& ns = nsync_[(size_t) s];
        const uint32_t t = (uint32_t) ns.tasks;
        // the slice's last task stamps its drain time; read by the host once this thread has parked again
        if (ns.done.fetch_add(dstats.local_sliced, std::memory_order_release) + dstats.local_sliced == t)
            ns.drained_ns.store(now_ns(), std::memory_order_relaxed);
    }
    if (dstats.local_done > 0) {
        done_.fetch_add(dstats.local_done, std::memory_order_release);
    }
}

// BW-G: task i of a mode-7 batch (see DepExpert in pool.hpp): i < nb * k_gu = gate/up rows, then down rows.
void ExpertPool::dep_task(int i) {
    const int ngu = dep_nb_ * dep_k_gu_;
    if (i < ngu) {
        const int e = i / dep_k_gu_, p = i % dep_k_gu_;
        const ExpertJobMulti& job = mjobs_[e];
        const int nt = job.nt;
        SplitBufMulti& sb = split_multi_[(size_t) e];
        const NativeFmt* const nfmt = job.fmt != nullptr ? job.fmt : nfmt_;
        const int h = (int) nfmt->n_ff;
        const int r0 = (int) ((int64_t) h * p / dep_k_gu_), r1 = (int) ((int64_t) h * (p + 1) / dep_k_gu_);
        alignas(64) float* ff[MAXT];
        for (int t = 0; t < nt; ++t) ff[t] = sb.ff[t];
        if (narithmetic_ == NativeArithmetic::WindowInvariant)
            native_gu_rows_invariant(*nfmt, job.blob, job.nact, nt, ff, r0, r1);
        else
            native_gu_rows(*nfmt, job.blob, job.nact, nt, ff, r0, r1);
        dep_[(size_t) e].gu_left.fetch_sub(1, std::memory_order_release);   // the rows above are visible to whoever sees the count reach 0
        return;
    }
    const int j = i - ngu;
    const int e = j / dep_k_dn_, p = j % dep_k_dn_;
    const ExpertJobMulti& job = mjobs_[e];
    const int nt = job.nt;
    DepExpert& d = dep_[(size_t) e];
    uint32_t gu_spins = 0;
    while (d.gu_left.load(std::memory_order_acquire) > 0) pool_dispatch_spin_pause(gu_spins);   // this expert's gate/up tasks all claimed earlier: one of them is running
    SplitBufMulti& sb = split_multi_[(size_t) e];
    const NativeFmt* const nfmt = job.fmt != nullptr ? job.fmt : nfmt_;
    // Test-and-test-and-set (TTAS): workers arriving after quant completes avoid exclusive RFO CAS contention.
    int qstate = d.quant.load(std::memory_order_acquire);
    if (qstate != 2) {
        int expect = 0;
        if (qstate == 0 && d.quant.compare_exchange_strong(expect, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            for (int t = 0; t < nt; ++t) native_quant_h(*nfmt, sb.ff[t], sb.hq[t]);
            d.quant.store(2, std::memory_order_release);
        } else {
            uint32_t q_spins = 0;
            while (d.quant.load(std::memory_order_acquire) != 2) pool_dispatch_spin_pause(q_spins);
        }
    }
    const int h = (int) nfmt->n_embd;
    const int r0 = (int) ((int64_t) h * p / dep_k_dn_), r1 = (int) ((int64_t) h * (p + 1) / dep_k_dn_);
    alignas(64) const void* hq[MAXT];
    for (int t = 0; t < nt; ++t) hq[t] = sb.hq[t];
    if (narithmetic_ == NativeArithmetic::WindowInvariant)
        native_down_rows_invariant(*nfmt, job.blob, hq, nt, job.out, r0, r1);
    else
        native_down_rows(*nfmt, job.blob, hq, nt, job.out, r0, r1);
}

void ExpertPool::run_range(int n_tasks, void (*fn)(void*, int), void* ctx) {
    if (n_tasks <= 0 || fn == nullptr) return;
    if (n_ <= 0 || n_tasks == 1) {
        for (int i = 0; i < n_tasks; ++i) fn(ctx, i);
        return;
    }
    range_fn_ = fn;
    range_ctx_ = ctx;
    run_phase(8, n_tasks);
}

void ExpertPool::run_phase(int mode, int n_tasks, bool per_worker) {
    const bool dg_any = diag_pool_on();
    const bool dg = dg_any && (mode == 5 || mode == 6 || mode == 7);
    const int64_t dg_a = dg ? now_ns() : 0;
    wait_parked("before a phase");
    const int64_t dg_b = dg ? now_ns() : 0;
    mode_ = mode;
    njobs_ = n_tasks;
    per_worker_ = per_worker;
    if (dg) dg_pub_ns_.store(now_ns(), std::memory_order_relaxed);   // before the publish: the workers' wake starts here
    const uint32_t e = begin_batch(n_tasks);
    if (host_works_ && !per_worker) drain(-1, host_scratch_, e);
    wait_done(n_tasks);
    const int64_t dg_c = dg ? now_ns() : 0;
    if (numa_phase() || dg) {
        wait_parked("after a phase");
        if (dg) {
            const int64_t dg_d = now_ns();
            dg_wp_before_ns_ += dg_b - dg_a;
            dg_phase_ns_ += dg_c - dg_pub_ns_.load(std::memory_order_relaxed);
            dg_wp_after_ns_ += dg_d - dg_c;
            ++dg_phases_;
        }
    }
    // Each slice's stamp is stored after its last `done` increment, so `wait_done` can return before it lands; the
    // thread that stored it has parked again since (it left the park to claim), and that re-park is what the wait
    // above acquired.  So the stamps are read here, not in `wait_done`.
    if (numa_phase())
        for (int k = 0; k < numa_n_; ++k) {
            const int64_t t = nsync_[(size_t) k].drained_ns.load(std::memory_order_acquire);
            if (t != 0) slice_ms_[k] += (double) (t - pub_ns_) / 1e6;
        }
    hstate_.store(kIdle, std::memory_order_relaxed);
    if (dg_any) hstate_ms_.store(now_ms(), std::memory_order_relaxed);
}

void ExpertPool::run_split(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplit || n_ <= 1 || expert_oracle_q8_0_enabled()) { run(jobs, n); return; }
    const bool dg = diag_pool_on();
    const auto t0 = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    jobs_ = jobs;
    const int threads = n_ + (host_works_ ? 1 : 0);
    // about three tasks per thread in each phase, so the tail is short
    parts_a_ = (std::max)(1, (3 * threads + n - 1) / n);
    parts_b_ = parts_a_;
    run_phase(1, n * parts_a_);
    for (int e = 0; e < n; ++e) act_quant_q8_1(split_[(size_t) e].ff, FF, split_[(size_t) e].a2);
    run_phase(2, n * parts_b_);
    if (dg) ms_drain_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int ExpertPool::phase_tasks(int64_t rows) const {
    const int base = tasks_ == 0 ? 3 * (n_ + (host_works_ ? 1 : 0)) : tasks_;
    if (rows <= 0) return 1;
    return (int) (std::max<int64_t>)(1, (std::min<int64_t>)(rows, (int64_t) base));
}

void ExpertPool::run_split_multi(ExpertJobMulti* jobs, int n) {
    if (n <= 0) return;
    if (n > kMaxSplitMulti || expert_oracle_q8_0_enabled()) {
        // one token at a time through the single-token path (the oracle contract has no multi kernel)
        size_t total_jobs = 0;
        for (int e = 0; e < n; ++e) if (jobs[e].nt > 0) total_jobs += (size_t) jobs[e].nt;
        alignas(64) ExpertJob stack_single[128];
        thread_local std::vector<ExpertJob> heap_single;
        ExpertJob* dst = stack_single;
        if (total_jobs > 128) {
            heap_single.resize(total_jobs);
            dst = heap_single.data();
        }
        size_t idx = 0;
        for (int e = 0; e < n; ++e)
            for (int t = 0; t < jobs[e].nt; ++t) {
                ExpertJob& j = dst[idx++];
                j.blob = jobs[e].blob;
                j.act = jobs[e].act[t];
                j.out = jobs[e].out[t];
            }
        for (size_t i = 0; i < total_jobs; i += kMaxSplit)
            run_split(dst + i, (int) (std::min)((size_t) kMaxSplit, total_jobs - i));
        return;
    }
    const bool dg = diag_pool_on();
    const auto t0 = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    mjobs_ = jobs;
    mrows_ = (int64_t) n * FF;
    mtasks_ = phase_tasks(mrows_);
    run_phase(3, mtasks_);
    const auto t1 = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (int e = 0; e < n; ++e)
        for (int t = 0; t < jobs[e].nt; ++t)
            act_quant_q8_1(split_multi_[(size_t) e].ff[t], FF, split_multi_[(size_t) e].a2[t]);
    const auto t2 = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    mrows_ = (int64_t) n * H;
    mtasks_ = phase_tasks(mrows_);
    run_phase(4, mtasks_);
    if (dg) {
        const auto t3 = std::chrono::steady_clock::now();
        ms_multi_gu += std::chrono::duration<double, std::milli>(t1 - t0).count();
        ms_multi_q += std::chrono::duration<double, std::milli>(t2 - t1).count();
        ms_multi_down += std::chrono::duration<double, std::milli>(t3 - t2).count();
        ms_drain_ += std::chrono::duration<double, std::milli>(t3 - t0).count();
    }
    multi_bytes += (int64_t) n * (int64_t) BLOB;
}

void ExpertPool::run_split_multi_native(const NativeFmt& f, ExpertJobMulti* jobs, int n, NativeArithmetic arithmetic) {
    if (n <= 0) return;
    NativeEnvBatchScope env_batch_scope;
    const bool dg = diag_pool_on();
    const auto t0 = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    // more distinct experts than buffers: run them in batches
    for (int b0 = 0; b0 < n; b0 += kMaxSplitMulti) {
        const int nb = (std::min)(kMaxSplitMulti, n - b0);
        mjobs_ = jobs + b0;
        nfmt_ = &f;
        narithmetic_ = arithmetic;
        if (dep_on_ && !static_slices_ && numa_n_ == 0 && n_ > 1 && !q2_native_kernels(f.gu_type) && !q2_native_kernels(f.d_type)) {
            // BW-G (STRATA_POOL_DEP=1): the whole layer call as one batch, no barrier between the phases (DepExpert, pool.hpp)
            const int per_phase = phase_tasks((int64_t) nb * f.n_ff);
            dep_nb_ = nb;
            dep_k_gu_ = (std::max)(1, (std::min)((int) f.n_ff, (per_phase + nb - 1) / nb));
            dep_k_dn_ = (std::max)(1, (std::min)((int) f.n_embd, (phase_tasks((int64_t) nb * f.n_embd) + nb - 1) / nb));
            for (int e = 0; e < nb; ++e) {
                dep_[(size_t) e].gu_left.store(dep_k_gu_, std::memory_order_relaxed);
                dep_[(size_t) e].quant.store(0, std::memory_order_relaxed);
            }
            const auto a = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            run_phase(7, nb * (dep_k_gu_ + dep_k_dn_));
            if (dg) {
                const auto b = std::chrono::steady_clock::now();
                ms_multi_gu += std::chrono::duration<double, std::milli>(b - a).count();
                ++dg_batches_;
            }
            continue;
        }
        mrows_ = (int64_t) nb * f.n_ff;
        mtasks_ = static_slices_ ? n_ : numa_n_ > 0 ? numa_plan_phase((int) f.n_ff, nb) : phase_tasks(mrows_);
        const auto a = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        run_phase(5, mtasks_, static_slices_);
        const auto b = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int e = 0; e < nb; ++e)
            for (int t = 0; t < mjobs_[e].nt; ++t)
                if (q2_native_kernels(f.d_type)) act_quant_any(split_multi_[(size_t) e].ff[t], (int) f.n_ff, split_multi_[(size_t) e].a2[t]);
                else native_quant_h(f, split_multi_[(size_t) e].ff[t], split_multi_[(size_t) e].hq[t]);
        const auto c = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        mrows_ = (int64_t) nb * f.n_embd;
        mtasks_ = static_slices_ ? n_ : numa_n_ > 0 ? numa_plan_phase((int) f.n_embd, nb) : phase_tasks(mrows_);
        run_phase(6, mtasks_, static_slices_);
        if (dg) {
            const auto d = std::chrono::steady_clock::now();
            ms_multi_gu += std::chrono::duration<double, std::milli>(b - a).count();
            ms_multi_q += std::chrono::duration<double, std::milli>(c - b).count();
            ms_multi_down += std::chrono::duration<double, std::milli>(d - c).count();
            ++dg_batches_;
            dg_quant_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(c - b).count();
        }
    }
    multi_bytes += (int64_t) n * (int64_t) f.bytes;
    mode_ = 0;
    if (dg) {
        const auto t_end = std::chrono::steady_clock::now();
        ms_drain_ += std::chrono::duration<double, std::milli>(t_end - t0).count();
        ++dg_calls_;
        dg_experts_ += n;
        for (int e = 0; e < n; ++e) dg_entries_ += jobs[e].nt;
        dg_run_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(t_end - t0).count();
        if (dg_calls_ % 2000 == 0) diag_pool_print("running");
    }
}

void ExpertPool::prefetch_next(const L3Prefetch& q, const float* x, const int32_t* res_row) {
    if (!static_slices_ || n_ <= 0 || q.router == nullptr || q.nt <= 0 || q.top <= 0 ||
        q.n_expert <= 0 || q.n_embd <= 0 || q.k <= 0 || !q.blob || x == nullptr || res_row == nullptr) return;
    wait_parked("before a prefetch");
    pfq_ = q;
    const size_t nx = (size_t) q.nt * (size_t) q.n_embd;
    pf_x_.resize(nx);
    if (nx > 0) std::memcpy(pf_x_.data(), x, nx * sizeof(float));
    pf_res_.resize((size_t) q.n_expert);
    if (q.n_expert > 0) std::memcpy(pf_res_.data(), res_row, (size_t) q.n_expert * sizeof(int32_t));
    pf_logits_.resize((size_t) q.nt * (size_t) q.n_expert);
    pf_arrive_.store(0, std::memory_order_relaxed);
    mode_ = 9;
    njobs_ = n_;
    per_worker_ = true;
    pf_inflight_ = true;
    (void) begin_batch(n_);   // not waited for: the next batch of any kind stops it (wait_parked)
}

void ExpertPool::prefetch_task(int j) {
    const L3Prefetch& q = pfq_;
    const int W = n_;
    auto stop = [&] { return pf_abort_.load(std::memory_order_acquire); };
    // 1. this worker's experts of the router: logits [t][e] for e in [e0, e1)
    const int e0 = (int) ((int64_t) q.n_expert * j / W);
    const int e1 = (int) ((int64_t) q.n_expert * (j + 1) / W);
    const int ne = e1 - e0;
    if (ne > 0) {
        const size_t tmp_need = (size_t) ne * (size_t) (std::min)(8, q.nt);
        alignas(64) float stack_tmp[1024];
        thread_local std::vector<float> heap_tmp;
        float* tmp_ptr = stack_tmp;
        if (tmp_need > 1024) {
            heap_tmp.resize(tmp_need);
            tmp_ptr = heap_tmp.data();
        }
        for (int t0 = 0; t0 < q.nt; t0 += 8) {
            if (stop()) return;
            const int nt = (std::min)(8, q.nt - t0);
            const uint16_t* rw = q.router + (size_t) e0 * (size_t) q.n_embd;
            const float* rx = pf_x_.data() + (size_t) t0 * (size_t) q.n_embd;
            bool done_simd = false;
#if defined(STRATA_NATIVE_EXPERTS)
            if (cpu_avx2_ok()) {
                bf16_rows_dot_multi(rw, ne, q.n_embd, rx, nt, tmp_ptr);
                done_simd = true;
            }
#endif
            if (!done_simd) {
                for (int t = 0; t < nt; ++t) {
                    const float* xt = rx + (size_t) t * (size_t) q.n_embd;
                    float* ot = tmp_ptr + (size_t) t * (size_t) ne;
                    for (int r = 0; r < ne; ++r) {
                        const uint16_t* wr = rw + (size_t) r * (size_t) q.n_embd;
                        float s = 0.0f;
                        for (int k = 0; k < q.n_embd; ++k) {
                            const uint32_t u = (uint32_t) wr[k] << 16;
                            float wv;
                            std::memcpy(&wv, &u, sizeof(wv));
                            s += wv * xt[k];
                        }
                        ot[r] = s;
                    }
                }
            }
            for (int t = 0; t < nt; ++t)
                std::memcpy(pf_logits_.data() + (size_t) (t0 + t) * (size_t) q.n_expert + (size_t) e0,
                            tmp_ptr + (size_t) t * (size_t) ne, (size_t) ne * sizeof(float));
        }
    }
    // 2. every worker's logits are in
    pf_arrive_.fetch_add(1, std::memory_order_acq_rel);
    uint32_t pf_spins = 0;
    while (pf_arrive_.load(std::memory_order_acquire) < W) {
        if (stop()) return;
        pool_dispatch_spin_pause(pf_spins);
    }
    // 3. the same picks on every worker: votes (k - rank) of the tokens' top k, experts not in VRAM, the best `top`
    alignas(64) int32_t stack_order[512];
    alignas(64) int32_t stack_votes[512];
    thread_local std::vector<int32_t> heap_order;
    thread_local std::vector<int32_t> heap_votes;
    int32_t* order_ptr = stack_order;
    int32_t* votes_ptr = stack_votes;
    if (q.n_expert > 512) {
        heap_order.resize((size_t) q.n_expert);
        heap_votes.resize((size_t) q.n_expert);
        order_ptr = heap_order.data();
        votes_ptr = heap_votes.data();
    }
    std::memset(votes_ptr, 0, (size_t) q.n_expert * sizeof(int32_t));
    const int k = (std::min)(q.k, q.n_expert);
    for (int t = 0; t < q.nt; ++t) {
        const float* lt = pf_logits_.data() + (size_t) t * (size_t) q.n_expert;
        for (int e = 0; e < q.n_expert; ++e) order_ptr[e] = e;
        std::partial_sort(order_ptr, order_ptr + k, order_ptr + q.n_expert, [&](int32_t a, int32_t b) {
            const float la = lt[(size_t) a], lb = lt[(size_t) b];
            const bool a_nan = std::isnan(la), b_nan = std::isnan(lb);
            if (a_nan != b_nan) return !a_nan;
            if (a_nan) return a < b;
            return la > lb || (la == lb && a < b);
        });
        for (int r = 0; r < k; ++r) {
            const int32_t ex = order_ptr[r];
            if (pf_res_[(size_t) ex] < 0) votes_ptr[ex] += k - r;
        }
    }
    alignas(64) int picks[16];
    int np = 0;
    const int top = (std::min)(q.top, 16);
    for (int p = 0; p < top; ++p) {
        int best = -1;
        for (int e = 0; e < q.n_expert; ++e)
            if (votes_ptr[e] > 0 && (best < 0 || votes_ptr[e] > votes_ptr[best])) best = e;
        if (best < 0) break;
        picks[np++] = best;
        votes_ptr[best] = 0;
    }
    // 4. read this worker's slices of the picked blobs: the gate and up rows [ff*j/W, ff*(j+1)/W), the down rows
    // [embd*j/W, embd*(j+1)/W) - exactly the rows the static phases give this worker
    const NativeFmt& f = q.fmt;
    const int64_t g0 = (int64_t) f.n_ff * j / W, g1 = (int64_t) f.n_ff * (j + 1) / W;
    const int64_t d0 = (int64_t) f.n_embd * j / W, d1 = (int64_t) f.n_embd * (j + 1) / W;
    uint64_t acc = 0;
    const bool l2_pf = zen5_l2_tile_blocking_on() || zen5_roofline_opt_on();
    auto touch = [&](const uint8_t* a, size_t n) -> bool {
        for (size_t i = 0; i < n; i += 64) {
            if (l2_pf) {
                if (i + 512 < n) strata::kernels::prefetch_t1(a + i + 512);
                if (i + 1024 < n) strata::kernels::prefetch_t1(a + i + 1024);
            }
            acc += *(const volatile uint8_t*) (a + i);
            if ((i & 4095) == 0 && stop()) return false;
        }
        return true;
    };
    for (int p = 0; p < np; ++p) {
        const uint8_t* b = q.blob(picks[p]);
        if (b == nullptr) continue;
        if (!touch(b + (size_t) g0 * f.gu_row, (size_t) (g1 - g0) * f.gu_row)) break;
        if (!touch(b + f.up_off + (size_t) g0 * f.gu_row, (size_t) (g1 - g0) * f.gu_row)) break;
        if (!touch(b + f.down_off + (size_t) d0 * f.d_row, (size_t) (d1 - d0) * f.d_row)) break;
    }
    pf_sink_.fetch_add(acc & 1, std::memory_order_relaxed);
}

void ExpertPool::run(ExpertJob* jobs, int n) {
    if (n <= 0) return;
    if (n_ <= 1) {   // no workers: run inline, so a single-core machine still produces a token
        ExpertScratch& sc = (n_ == 1 && !scratch_.empty()) ? scratch_[0] : host_scratch_;
        for (int i = 0; i < n; ++i) s2_expert_vnni_q(jobs[i].blob, *jobs[i].act, jobs[i].out, sc);
        return;
    }
    // Wait for every worker to be parked BEFORE touching the batch, so the publish below is the only thing
    // that can move a worker into the drain loop.
    //
    // THE THREE PHASES ARE TIMED SEPARATELY.  They were one number, which cannot distinguish a pool that is
    // slow at the WORK from one that is slow at the SYNCHRONISATION - and those need opposite fixes.
    const bool dg = diag_pool_on();
    const auto t_a = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    wait_parked("before a batch");
    per_worker_ = false;
    const auto t_b = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    jobs_ = jobs;
    njobs_ = n;
    mode_ = 0;
    const uint32_t e = begin_batch(n);   // done, then head (release), then the epoch: the batch is described first

    // ---- **THE HOST DRAINS TOO (R2.2), INSTEAD OF SPINNING ON `done_`.**
    //
    // The loop below used to be `while (done_ != n) strata_cpu_pause();`.  The host is pinned to core 0 - the core
    // `physical_cores(true)` deliberately keeps the five workers off - so for the whole drain that core was
    // idle while five cores did six cores' worth of work.  Measured before the change: 33.7 GB/s against
    // 5/6 x 44.14 = 36.8 for five workers and 44.14 for six.
    //
    // The host claims through the SAME `head_` counter, so this is not a second scheduler and nothing about
    // the ordering changes: `head_` is a single `fetch_add`, every job is the same size, and a thread that
    // arrives late simply claims nothing.  `done_` is still the completion signal and the host still waits for
    // it - what changed is only that the host arrives at that wait having done a share of the work.
    //
    // The host's `done_.fetch_add` is a release for the same reason a worker's is: `j.out` is read by the
    // device after `run()` returns, so the write must be published, not merely performed.
    if (host_works_) {
        uint32_t host_done = 0;
        for (;;) {
            const int ci = claim(e);
            if (ci < 0) break;
            hstate_.store(ci, std::memory_order_relaxed);
            if (dg) hstate_ms_.store(now_ms(), std::memory_order_relaxed);
            const ExpertJob& j = jobs_[ci];
            s2_expert_vnni_q(j.blob, *j.act, j.out, host_scratch_);
            ++host_done;
        }
        if (host_done > 0) done_.fetch_add(host_done, std::memory_order_release);
    }

    wait_done(n);
    // And park again, so the next `run` starts from a known state.  See the header for why `done` alone is
    // not enough.
    const auto t_c = dg ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    wait_parked("after a batch");
    hstate_.store(kIdle, std::memory_order_relaxed);
    if (dg) {
        hstate_ms_.store(now_ms(), std::memory_order_relaxed);
        const auto t_d = std::chrono::steady_clock::now();
        ms_wait_park_ += std::chrono::duration<double, std::milli>(t_b - t_a).count();
        ms_drain_ += std::chrono::duration<double, std::milli>(t_c - t_b).count();
        ms_repark_ += std::chrono::duration<double, std::milli>(t_d - t_c).count();
    }
}
