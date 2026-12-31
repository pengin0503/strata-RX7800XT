// Included by mtp.cpp inside namespace strata::core.

namespace {
bool mtp_hip_graph_disabled() noexcept {
    // MTP's 1-layer graph is safe and fast on ROCm 10.2 / gfx1101 (RX 7800 XT).
    // Evaluated dynamically: only disable via explicit opt-in STRATA_MTP_HIP_GRAPH=0 (do not inherit STRATA_HIP_GRAPH=0).
    return env_flag_exact_0("STRATA_MTP_HIP_GRAPH");
}
thread_local bool g_mtp_eager_run = false;
struct ScopedMtpEager {
    bool prev;
    ScopedMtpEager() : prev(g_mtp_eager_run) { g_mtp_eager_run = true; }
    ~ScopedMtpEager() { g_mtp_eager_run = prev; }
};

bool ensure_pf_dev_buf(int32_t*& pf_dev, int64_t& pf_cap, int64_t rows, int64_t per_row,
                       cudaStream_t cs, std::string& err) {
    if (rows < 0 || per_row <= 0 ||
        (uint64_t) rows > (uint64_t) (std::numeric_limits<size_t>::max() / sizeof(int32_t)) / (uint64_t) per_row ||
        rows > std::numeric_limits<int64_t>::max() / per_row) {
        err = "mtp prefill: input records size overflow";
        return false;
    }
    const int64_t need = rows * per_row;
    if (need == 0 || pf_cap >= need) return true;
    if (pf_dev) {
        if (!mtp_stream_sync(cs)) {
            err = "mtp prefill: stream sync failed before input buffer growth";
            return false;
        }
        (void) cudaFree(pf_dev);
        pf_dev = nullptr;
        pf_cap = 0;
    }
    if (cudaMalloc((void**) &pf_dev, (size_t) need * sizeof(int32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap = need;
    return true;
}

inline void stage_step_pos(int32_t* step, int32_t* pos, int64_t nh, int64_t row, int64_t cell) {
    step[row * 4 + 0] = (int32_t) cell;
    step[row * 4 + 1] = (int32_t) (cell + 1);
    step[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
    step[row * 4 + 3] = (int32_t) (cell + 1);
    for (int64_t h = 0; h < nh; ++h) pos[row * nh + h] = (int32_t) cell;
}

inline void wait_draft_slot(const volatile int32_t* h_out, int j, uint32_t poll_mask, cudaStream_t cs) {
    uint32_t spins = 0;
    while (h_out[j] < 0) {
        strata_cpu_pause();
        if ((++spins & poll_mask) == 0 && cudaStreamQuery(cs) != cudaErrorNotReady) break;
    }
    strata_load_fence();
}
}  // namespace

bool MtpDrafter::finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    cudaGraphExec_t got = nullptr;   // (a failed instantiate leaves nothing in the member)
    cudaError_t ie = ce != cudaSuccess ? ce : cudaGraphInstantiate(&got, graph, 0);
    // #12170: retire only restartable prefill graphs. A prepared draft needs
    // all of its round/step/pair graphs, not just the width being captured.
    // Never evict a handle in flight or retry an invalid capture/launch error.
    if (ce == cudaSuccess && ie == cudaErrorMemoryAllocation && env_flag_exact_1("STRATA_MTP_RECLAIM_PF_GRAPHS")) {
        ie = reclaim_prefill_graphs(ie, cudaSuccess, exec, prefill_exec_, prefill_dev_exec_, [&] {
            (void)cudaGetLastError(); // consume known instantiate OOM; never swallow a later device error
            const auto front = cudaStreamSynchronize(cs);
            return front == cudaSuccess && side_ ? cudaStreamSynchronize(side_) : front;
        }, [](auto old) { return cudaGraphExecDestroy(old); }, [&] { return cudaGraphInstantiate(&got,graph,0); });
    }
    if (ie != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ie);   // the status that failed
        return false;
    }
    if (exec) cudaGraphExecDestroy(exec);
    exec = got;
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp); only a warm-up,
    // so a failure (no VRAM left) is cleared and the first launch uploads it
    if (cudaGraphUpload(exec, cs) != cudaSuccess || !mtp_stream_sync(cs)) (void) cudaGetLastError();
    return true;
}

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (T < 1 || T > max_t_ || T >= 9) { err = "mtp: prefill T out of range"; return false; }
    const bool eager = mtp_hip_graph_disabled();
    if (eager && !g_mtp_eager_run) return true;
    if (!eager && prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (!eager && cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MappedCopy inputs[] = {
        {tok_, m_tok_, T},
        {step_, m_step_, (int64_t) T * 4},
        {pos_, m_pos_, (int64_t) T * g_->n_head},
    };
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (prefill_packet_mode_ == MtpFrontTrial::Candidate)
        mtp_serial_inputs(m_tok_, m_step_, T, max_t_, (int)g_->n_head, tok_, step_, pos_, cs_);
    else
#endif
        copy_from_mapped_multi(inputs, 3, cs_);
    const MtpFrontTrial trial = kv_only_trial();
    const bool ok = record_front(T, 0, Rin_, cs_, err, trial == MtpFrontTrial::Candidate);
    if (!(eager ? ok : finish_capture(cs_, ok, prefill_exec_[T], "prefill", err))) return false;
    prefill_trial_[0][T] = trial;
    return true;
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (T < 1 || T > max_t_ || T >= 9) { err = "mtp: prefill T out of range"; return false; }
    const bool eager = mtp_hip_graph_disabled();
    if (eager && !g_mtp_eager_run) return true;
    if (!eager && prefill_dev_exec_[T]) return true;
    if (!eager && cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MtpFrontTrial trial = kv_only_trial();
    const bool ok = record_front(T, 0, Rin_, cs_, err, trial == MtpFrontTrial::Candidate);
    if (!(eager ? ok : finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err))) return false;
    prefill_trial_[1][T] = trial;
    return true;
}

void MtpDrafter::publish_draft(int j, MtpRowFlow flow) {
    using namespace strata::kernels;
    const float* confidence = draft_ids_only() ? nullptr : probs_;
    if (flow.keep_tail())
        mtp_publish_single(out_ids_, tok_, m_out_, j, cs_, confidence, m_prob_);
    else
        mtp_select(R_, g_->hc * g_->n_embd, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, confidence, m_prob_);
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// Only after the policy and the context independently admit both drafts.
// Keep both front shapes and both attention windows. The second front now
// reads the first tail's R_[0] and tok_[0] without another host launch.
bool MtpDrafter::capture_fixed_pair(int T, std::string& err) {
    if (T < 1 || T > max_t_ || T >= 9 || !direct_rows_ || !window_R_) {
        err = "mtp: invalid fixed pair";
        return false;
    }
    if (pair_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "mtp: fixed pair begin capture";
        return false;
    }
    strata::kernels::mtp_pair_inputs(m_tok_, m_step_, T, (int) g_->n_head, tok_, step_, pos_, cs_);
    MtpFrontTrial trials[2]{};
    const bool ok = MtpRowFlow{true, T}.record_pair([&](MtpRowFlow flow, int start, int tail) {
        // Each leg consumes its own Q before the next front reuses qfull_.
        // A multi-row catch-up still projects only the selected query in record_rest.
        bool query_ready = false;
        return record_front(flow.rows, start, flow.pair_slot == 0 ? window_R_ : R_, cs_, err,
                            false, &trials[flow.pair_slot], &query_ready) &&
               record_rest(tail, flow, cs_, err, query_ready);
    });
    if (!finish_capture(cs_, ok, pair_exec_[T], "fixed pair", err)) return false;
    std::copy_n(trials, 2, pair_qkv_trial_[T]);
    return true;
}
#endif

// The production flag still works outside measurement. Only these
// ordinary serial round/step graphs may contribute to the A/B receipt.
static MtpFrontTrial mtp_live_attention_probe() {
    const MtpFrontTrial cached = []() noexcept {
        return env_flag_1("STRATA_AB_DECODE_PROBE")
            ? mtp_front_trial(std::getenv("STRATA_MTP_ATTN_LIVE_CHUNKS"))
            : MtpFrontTrial::None;
    }();
    return cached;
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    if (T < 1 || T > max_t_ || T >= 9) { err = "mtp: round T out of range"; return false; }
    const bool eager = mtp_hip_graph_disabled();
    if (eager && !g_mtp_eager_run) return true;
    cudaGraphExec_t& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (!eager && exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.init();   // (its allocation before the capture)
    if (!eager && cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    // Catch up all T cells, then run the tail for accepted row a only.
    // Direct and one-row rounds reuse an existing record; dynamic legacy
    // selection needs the selected cell's independent step/position.
    const bool retain = retain_serial_tail_ && !coupled;
    const MtpRowFlow flow{direct_rows_ && !coupled, T, retain ? 0 : -1, retain};
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head;
    // The legacy path additionally needs the dynamic row, residual copy
    // and duplicate step/position record. Each chain step stages its own.
    const MappedCopy in[7] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) T * 4}, {pos_, m_pos_, T * NH},
                              {row_, m_row_, 2}, {Rin_, window_R_, T * HCN}, {step_ + ra * 4, m_step_ + ra * 4, 4},
                              {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
    const float* residual = window_R_;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (flow.direct && serial_meta_mode_ == MtpFrontTrial::Candidate)
        mtp_serial_inputs(m_tok_, m_step_, T, max_t_, (int) NH, tok_, step_, pos_, cs_);
    else
#endif
        residual = flow.stage(in, cs_);
    MtpFrontTrial qkv = MtpFrontTrial::None, shared_q81 = MtpFrontTrial::None;
    const bool observe_shared = !coupled && !force_on_ && shared_q81_requested_ != MtpFrontTrial::None;
    const bool observe_attention = !coupled && !force_on_ && mtp_live_attention_probe() != MtpFrontTrial::None;
    int live_attention = -1;
    bool query_ready = false, published = false;
    ok = record_front(T, 0, residual, cs_, err, false, !coupled && !force_on_ ? &qkv : nullptr, &query_ready);
    if (ok) {
        if (T > 1 && !flow.direct) {
            // K and V already consumed these Q8_1 rows. Q is the next
            // reader and mixed_ is overwritten before its next use.
            copy_mtp_row_to_first(row_, R_, HCN, inj_, g_->hc, xq_, native_q8_1_bytes((int) N), cs_);
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        ok = record_rest(flow.step_row(max_t_), flow, cs_, err, query_ready,
                         observe_shared ? &shared_q81 : nullptr, retain ? &published : nullptr,
                         observe_attention ? &live_attention : nullptr);
        coupled_rec_ = false;
    }
    if (ok && !published) publish_draft(0, flow);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    if (!(eager ? ok : finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err))) return false;
    if (!coupled) {
        qkv_trial_[0][T] = qkv;
        shared_q81_trial_[0][T] = shared_q81;
        live_attention_trial_[0][T] = uint8_t(live_attention + 1);
        fused_serial_tail_[0][T] = published;
    }
    return true;
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (R_[0] or its staged copy, and tok_[0]); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    if (j < 1 || j >= max_t_ - 1 || j >= 9) { err = "mtp: step index out of range"; return false; }
    const bool eager = mtp_hip_graph_disabled();
    if (eager && !g_mtp_eager_run) return true;
    cudaGraphExec_t& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (!eager && exec) return true;
    using namespace strata::kernels;
    const bool retain = retain_serial_tail_ && !coupled;
    const MtpRowFlow flow{direct_rows_ && !coupled, 1, retain ? j : -1, retain};
    const int row = max_t_ + j - 1;
    g_mp.init();
    if (!eager && cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                              {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
    // The direct serial round records these disjoint future slots once.
    // Forced/pipelined and coupled graphs still stage their own records.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (!flow.direct || serial_meta_mode_ != MtpFrontTrial::Candidate)
#endif
        copy_from_mapped_multi(in, 2, cs_);
    coupled_rec_ = coupled;
    coupled_j_ = j;
    g_mp.base = j < kMpGraphs ? j : -1;
    MtpFrontTrial qkv = MtpFrontTrial::None, shared_q81 = MtpFrontTrial::None;
    const bool observe_shared = !coupled && !force_on_ && shared_q81_requested_ != MtpFrontTrial::None;
    const bool observe_attention = !coupled && !force_on_ && mtp_live_attention_probe() != MtpFrontTrial::None;
    int live_attention = -1;
    bool query_ready = false, published = false;
    bool ok = record_front(1, row, flow.next(R_, Rin_), cs_, err, false,
                           !coupled && !force_on_ ? &qkv : nullptr, &query_ready) &&
              record_rest(row, flow, cs_, err, query_ready,
                          observe_shared ? &shared_q81 : nullptr, retain ? &published : nullptr,
                         observe_attention ? &live_attention : nullptr);
    coupled_rec_ = false;
    if (ok && !published) publish_draft(j, flow);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    if (!(eager ? ok : finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err))) return false;
    if (!coupled) {
        qkv_trial_[1][j] = qkv;
        shared_q81_trial_[1][j] = shared_q81;
        live_attention_trial_[1][j] = uint8_t(live_attention + 1);
        fused_serial_tail_[1][j] = published;
    }
    return true;
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (!wait_tail(nullptr)) return;
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    (void) mtp_stream_sync(cs_);
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    if (g_ == nullptr || max_t_ < 1) { err = "mtp prefill: uninitialized drafter"; return false; }
    const OnDevice on_device(device_);
    const bool compact = prefill_packet_mode_ == MtpFrontTrial::Candidate;
    if (!ensure_pf_dev_buf(pf_dev_, pf_cap_, compact ? MtpPrefillPacket{max_t_}.words(max_t_) : max_t_,
                           compact ? 1 : 5 + g_->n_head, cs_, err)) return false;
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (STRATA_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// STRATA_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP default is 1, CUDA default is 0 (E-4).
static bool prefill_per_group_sync() noexcept {
#if defined(STRATA_USE_HIP)
    return env_flag_nonzero("STRATA_MTP_PREFILL_SYNC", true);
#else
    return env_flag_nonzero("STRATA_MTP_PREFILL_SYNC", false);
#endif
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
    if (g_ == nullptr || max_t_ < 1) { err = "mtp prefill: uninitialized drafter"; return false; }
    const OnDevice on_device(device_);
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    if (n <= 0) return true;
    const bool compact = prefill_packet_mode_ == MtpFrontTrial::Candidate;
    const int64_t per_row = compact ? 1 : 5 + g_->n_head;
    if (compact) n = MtpPrefillPacket{max_t_}.words(n);
    if (!ensure_pf_dev_buf(pf_dev_, pf_cap_, n, per_row, cs_, err)) return false;
    const size_t ring_bytes = (size_t) (n * per_row) * sizeof(int32_t);
    if (ring_bytes > 0 && !pf_ring_.reserve(ring_bytes))
        std::fprintf(stderr, "strata mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
    if (n <= 0) return true;
    if (g_ == nullptr || R_rows == nullptr || next_tokens == nullptr || max_t_ < 1 ||
        cell0 < 0 || cell0 > std::numeric_limits<int64_t>::max() - n) {
        err = "mtp prefill: invalid arguments";
        return false;
    }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first = mtp_first_live_chunk(n, cell0, first_needed(), max_t_);
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end.  STRATA_MTP_PREFILL_SYNC=1 keeps the per-group loop,
    // =0 forces E-4 (HIP defaults to 1 to avoid deep un-synced hipGraphLaunch queue stalls under KV streaming).
    const bool per_group_sync = prefill_per_group_sync();
    const bool eager_mode = mtp_hip_graph_disabled();
    const bool compact = prefill_packet_mode_ == MtpFrontTrial::Candidate;
    const size_t hcn_bytes = (size_t) HCN * sizeof(float);
    const MtpPrefillPacket packet{max_t_};
    if (compact && cell0 + n > INT32_MAX) { err = "mtp prefill: compact position out of range"; return false; }
    MtpFrontCoverage injection;
    const auto report_injection = [&] {
        if (prefill_packet_probe_ && first < n) {
            const int64_t words = compact ? packet.words(n-first) : (n-first)*(5+g_->n_head);
            std::fprintf(stderr, "strata mtp: prefill packet mode=%d mapped=%d rows=%lld words=%lld\n",
                         int(compact), int(per_group_sync), (long long)(n-first), (long long)words);
        }
        const auto trial = injection.complete();
        if (trial != MtpFrontTrial::None)
            std::fprintf(stderr, "strata mtp: K/V-only injection mode=%u pos=%lld rows=%lld\n",
                         unsigned(trial) - 1, (long long) (cell0 + first), (long long) injection.total);
    };
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync) {
        const int64_t live = n - first;
        if (live > 0 && !ensure_pf_dev_buf(pf_dev_, pf_cap_, compact ? packet.words(live) : live,
                                          compact ? 1 : per_row, cs_, err)) return false;
        // Reusable thread-local staging vector avoids per-prefill heap allocation.
        thread_local std::vector<int32_t> rec;
        if (live > 0) {
            cudaError_t status;
            if (compact) {
                const size_t words = (size_t)packet.words(live);
                const size_t bytes = words * sizeof(int32_t);
                // Fill the DMA slot itself. Only the pageable fallback
                // needs a scratch vector; direct() fences before reuse.
                auto* pinned = static_cast<int32_t*>(pf_ring_.acquire(bytes));
                if (!pinned) rec.resize(words);
                auto* dst = pinned ? pinned : rec.data();
                packet.encode(dst, next_tokens+first, live, cell0+first);
                status = pinned ? pf_ring_.submit(pf_dev_, dst, bytes, cs_)
                                : PinnedRing::direct(pf_dev_, dst, bytes, cs_);
            } else {
                const size_t words = (size_t) (live * per_row);
                const size_t bytes = words * sizeof(int32_t);
                auto* pinned = static_cast<int32_t*>(pf_ring_.acquire(bytes));
                if (!pinned) rec.resize(words);
                int32_t* tk = pinned ? pinned : rec.data();
                int32_t* stp = tk + live;
                int32_t* ps = stp + 4 * live;
                for (int64_t i = 0; i < live; ++i) {
                    tk[i] = next_tokens[first + i];
                    stage_step_pos(stp, ps, NHp, i, cell0 + first + i);
                }
                status = pinned ? pf_ring_.submit(pf_dev_, tk, bytes, cs_)
                                : PinnedRing::direct(pf_dev_, tk, bytes, cs_);
            }
            if (status != cudaSuccess) {
                err = "mtp prefill: the input records upload failed";
                return false;
            }
        }
        for (int64_t c = first; c < n;) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            const int64_t local = c - first;
            if (!capture_prefill_dev(T, err)) return false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if (compact) {
                // pf_dev_ is stable through this launch, but not across
                // growth: issue outside the reusable prefill_dev graph.
                const int32_t* group = pf_dev_ + packet.offset(local);
                strata::kernels::mtp_serial_inputs(group+2, group, T, max_t_, (int)NHp, tok_, step_, pos_, cs_);
            } else
#endif
            if (cudaMemcpyAsync(tok_, pf_dev_ + local, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, pf_dev_ + live + local * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, pf_dev_ + 5 * live + local * NHp, (size_t) (T * NHp) * 4,
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (hcn_bytes > 0 &&
                cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * hcn_bytes, cudaMemcpyDeviceToDevice,
                                cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (eager_mode) {
                ScopedMtpEager se;
                if (!capture_prefill_dev(T, err)) return false;
            } else if (cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (sync) injection.note(prefill_trial_[1][T], T);
            c += T;
        }
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("mtp prefill: ") + cudaGetErrorString(sync_err);
            return false;
        }
        report_injection();
        ms_prefill += ms_since(t0);
        return true;
    }
    // This mapped path shares its host records with a zero-sync draft.
    // FIFO alone protects device buffers, not these host writes.
    if (first < n && !wait_tail(&err)) return false;
    for (int64_t c = first; c < n;) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (!capture_prefill(T, err)) return false;
        if (compact) {
            MtpPrefillPacket::stage(h_step_, h_tok_, next_tokens+c, T, (int32_t)(cell0+c));
            std::atomic_thread_fence(std::memory_order_seq_cst);
        } else for (int t = 0; t < T; ++t) {
            h_tok_[t] = next_tokens[c + t];
            stage_step_pos(h_step_, h_pos_, NHp, t, cell0 + c + t);
        }
        if (hcn_bytes > 0 &&
            cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * hcn_bytes, cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (eager_mode) {
            ScopedMtpEager se;
            if (!capture_prefill(T, err)) return false;
        } else if (cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("mtp prefill: ") + cudaGetErrorString(sync_err);
            return false;
        }
        injection.note(prefill_trial_[0][T], T);
        c += T;
    }
    report_injection();
    ms_prefill += ms_since(t0);
    return true;
}

// STRATA_DRAFT_TIMING=1: where a draft round's time goes, from hipEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() = default;
    void refresh() noexcept {
        on = env_flag_1("STRATA_DRAFT_TIMING");
    }
    void init() {
        refresh();
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i) {
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) {
                for (int k = 0; k <= i; ++k) {
                    if (eb[k]) { (void) cudaEventDestroy(eb[k]); eb[k] = nullptr; }
                    if (ea[k]) { (void) cudaEventDestroy(ea[k]); ea[k] = nullptr; }
                }
                on = false;
                (void) cudaGetLastError();
                return;
            }
        }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "strata mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "strata mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;
}  // namespace

bool MtpDrafter::enable_fixed_t3(const std::vector<int64_t>& prompt) {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    using namespace strata::spec;
    const auto mode = fixed_t3_mode(std::getenv("STRATA_MTP_ID_ONLY"), std::getenv("STRATA_MTP_TAIL_RELAY"),
                                    std::getenv("STRATA_MTP_ROUND_CHAIN"), !rounds, max_t_, n_dvocab_);
    if (mode == FixedT3::off || !g_ || g_->n_embd != 2048 || !native_experts_ || !owns_draft_head_ ||
        !dhead_ || !dvocab_ || q4_head_ || dhead_q4_packed_ || force_on_ || chain_rule_ || coupled_active_ ||
        mtp_catchup_all() || mtp_adaptive_spec_enabled() || mtp_distill::capture_path() || top2_env() ||
        env_flag_1("STRATA_QWEN4_DRAFT_HEAD2") || max_drafts_ < 2) return false;
    for (auto exec : round_exec_) if (exec) return false;
    for (auto exec : step_exec_) if (exec) return false;
    const OnDevice on_device(device_);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_) != cudaSuccess || prop.warpSize != 32 ||
        !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101") || !strata::kernels::argmax_rows_wanted()) return false;
    if (mode == FixedT3::relay) {
        // No change of vocabulary: even the history-derived tail must be
        // an ID in the loaded subset. Only the host index consumes RAM.
        if (n_vocab_ <= 0 || (int64_t) dvocab_host_.size() != n_dvocab_) return false;
        relay_vocab_.assign((size_t) n_vocab_, false);
        for (int32_t id : dvocab_host_) {
            if (id < 0 || id >= n_vocab_) return false;
            relay_vocab_[(size_t) id] = true;
        }
        tail_relay_.start();
        for (int64_t id : prompt) {
            if (id < 0 || id >= n_vocab_) return false;
            tail_relay_.append((int32_t) id);
        }
    }
    fixed_t3_ = mode;
    return true;
#else
    (void) prompt;
    return false;
#endif
}

int MtpDrafter::stage_unused_probability_mode(int requested) {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    // Optional extension of the existing confidence-safety contract.
    // Keep the packed ordered-softmax route entirely separate.
    const bool packed_ids = dhead_q4_packed_ && n_dvocab_ == 95324 &&
        mtp_front_trial(std::getenv("STRATA_MTP_Q4_PACKED_IDS")) == MtpFrontTrial::Candidate &&
        mtp_q4_fused_argmax_on() &&
        !strata::kernels::mtp_q4_packed::ordered_eligible(std::getenv("STRATA_MTP_Q4_ORDERED"), (int)n_dvocab_, 1);
    if (requested < 0 || requested > 1 || unused_probability_mode_ >= 0 || rounds ||
        fixed_t3_ != strata::spec::FixedT3::off || !g_ || g_->n_embd != 2048 || !native_experts_ ||
        !owns_draft_head_ || !dhead_ || !dvocab_ || n_dvocab_ != 95324 ||
        ((q4_head_ || dhead_q4_packed_) && !packed_ids) || force_on_ || chain_rule_ ||
        coupled_active_ || max_t_ < 2 || max_t_ > 8 ||
        max_drafts_ < 1 || mtp_catchup_all() || mtp_adaptive_spec_enabled() || mtp_distill::capture_path() ||
        top2_env() || env_flag_1("STRATA_QWEN4_DRAFT_HEAD2") || env_flag_1("STRATA_MTP_ROUND_CHAIN") ||
        env_flag_1("STRATA_MTP_PROFILE") || env_flag_1("STRATA_DRAFT_TIMING")) return -1;
    for (auto exec : round_exec_) if (exec) return -1;
    for (auto exec : step_exec_) if (exec) return -1;
    const OnDevice on_device(device_);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_) != cudaSuccess) { (void) cudaGetLastError(); return -1; }
    if (prop.warpSize != 32 || !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101") ||
        !strata::kernels::argmax_rows_wanted()) return -1;
    unused_probability_mode_ = requested;
    return requested;
#else
    (void) requested;
    return -1;
#endif
}

void MtpDrafter::report_unused_probability() const {
    if (unused_probability_mode_ < 0 || unused_probability_steps_ <= 0) return;
    std::fprintf(stderr, "strata mtp: unused probability mode=%d rows=%lld neural=%lld\n",
                 unused_probability_mode_, (long long) n_dvocab_, (long long) unused_probability_steps_);
    if (dhead_q4_packed_)
        std::fprintf(stderr, "strata mtp: packed Wave32 IDs mode=%d rows=%lld completed=%lld\n",
                     unused_probability_mode_, (long long) n_dvocab_, (long long) unused_probability_steps_);
}

void MtpDrafter::report_shared_q81() const {
    if (shared_q81_requested_ == MtpFrontTrial::None) return;
    const unsigned mode = unsigned(shared_q81_requested_);
    std::fprintf(stderr, "strata mtp: shared routed Q8_1 mode=%u rows=1 completed=%llu ineligible=%llu\n",
                 mode - 1, (unsigned long long) shared_q81_completed_[mode],
                 (unsigned long long) (shared_q81_completed_[0] + shared_q81_completed_[3 - mode]));
}

void MtpDrafter::report_live_attention_chunks() const {
    using namespace strata::kernels::mtp_attn_live;
    const auto trial = mtp_live_attention_probe();
    if (trial == MtpFrontTrial::None || g_ == nullptr) return;
    const unsigned mode = unsigned(trial);
    const uint64_t good = live_attention_completed_[mode];
    const uint64_t refused = live_attention_completed_[0] + live_attention_completed_[3 - mode];
    if (!good && !refused) return;
    std::fprintf(stderr, "strata mtp: live attention chunks mode=%u cap=%lld groups=%d heads=%lld completed=%llu ineligible=%llu\n",
                 mode - 1, (long long) cap_, grid_chunks(int(cap_ / kCellsPerChunk), int(g_->n_head_kv)),
                 (long long) g_->n_head_kv, (unsigned long long) good, (unsigned long long) refused);
}

void MtpDrafter::observe_fixed_t3(int accepted) {
    if (!relay_pending_) return;
    tail_relay_.verdict(accepted);
    if (accepted == 2) ++relay_accepted_;
    relay_pending_ = false;
}

void MtpDrafter::report_fixed_t3() const {
    using namespace strata::spec;
    if (fixed_t3_ != FixedT3::off)
        std::fprintf(stderr, "strata mtp fixed T3: %s rows=%lld neural=%lld probes=%lld relays=%lld accepted=%lld\n",
                     fixed_t3_ == FixedT3::ids ? "ids" : "relay", (long long) n_dvocab_,
                     (long long) fixed_steps_, (long long) relay_probes_, (long long) relay_hits_,
                     (long long) relay_accepted_);
}

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (!decode_ready(err)) return false;   // the steps read the 512 experts (record_rest)
    if (g_ == nullptr || tokens == nullptr || drafts == nullptr) { err = "mtp: null draft argument"; return false; }
    const OnDevice on_device(device_);
    if (T < 1 || T > max_t_ || a < 0 || a >= T || p < 0 || p > (std::numeric_limits<int64_t>::max)() - a) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    const bool catchup_all = mtp_catchup_all();
    const bool eager_mode = mtp_hip_graph_disabled();
    if (!catchup_all) T = a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    if (fixed_t3_ != strata::spec::FixedT3::off &&
        (cp || probs || result || n_drafts || min_p != 0 || chain_rule_ || force_on_ || a != T - 1)) {
        err = "mtp: fixed T3 cannot supply a probability, forced or adaptive chain";
        return false;
    }
    const bool distill_cap = mtp_distill::capture_path() != nullptr;
    if (unused_probability_mode_ == 1 && (cp || probs || result || n_drafts || min_p != 0 ||
                                           chain_rule_ || force_on_ || distill_cap)) {
        err = "mtp: an ID-only draft cannot serve a confidence consumer";
        return false;
    }
    if (direct_rows_ && !cp && a != T - 1) {
        err = "mtp: catch-up mode changed after direct row graph selection";
        return false;
    }
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    int max_steps = (int) std::max<int64_t>(0, std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a)));
    const bool adaptive_spec_on = !distill_cap && mtp_adaptive_spec_enabled();
    if (adaptive_spec_on) max_steps = mtp_adaptive_spec_cap_enabled(adaptive_spec_, p, a, max_steps);
    if (max_steps == 0) {
        // The old path prepared a round graph and overwrote its input
        // records, but never replayed it. Nothing consumes those records.
        if (!wait_tail(&err)) return false;
        const auto t0 = Clock::now();
        std::fill_n(drafts, max_t_ - 1, 0);
        if (probs) std::fill_n(probs, max_t_ - 1, 0.f);
        if (n_drafts) *n_drafts = 0;
        if (adaptive_spec_on) adaptive_spec_.record(p, 0);
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
    bool joined_pair = false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const MtpRowFlow route{direct_rows_ && !cp, T};
    const char* const kRoundChainEnv = std::getenv("STRATA_MTP_ROUND_CHAIN");
    static const bool kPairEnvBlocked =
        top2_env() ||
        env_flag_1("STRATA_QWEN4_DRAFT_HEAD2") ||
        env_flag_1("STRATA_MTP_PROFILE") ||
        env_flag_1("STRATA_DRAFT_TIMING") ||
        env_flag_1("STRATA_MTP_ID_ONLY") ||
        env_flag_1("STRATA_MTP_TAIL_RELAY");
    joined_pair = !kPairEnvBlocked &&
                  route.pair_eligible(kRoundChainEnv, max_steps, min_p,
                                      !!chain_rule_, p, st_.max_cells) &&
                  probs && !distill_cap && !force_on_ && !catchup_all && !eager_mode &&
                  dhead_ && dvocab_ && !dhead_q4_packed_ && strata::kernels::multi_block_head_ops();
    if (joined_pair) {
        if (!capture_fixed_pair(T, err)) return false;
    } else
#endif
    {
        if (!capture_round(T, cp, err)) return false;
        for (int j = 1; j < max_steps; ++j)
            if (!capture_step(j, cp, err)) return false;
    }
    if (!wait_tail(&err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    std::copy_n(tokens, T, h_tok_);
    const bool use_serial_metadata = direct_rows_ && !cp && !joined_pair && serial_meta_mode_ == MtpFrontTrial::Candidate;
    if (joined_pair || use_serial_metadata) {
        h_step_[0] = (int32_t) p;
        if (use_serial_metadata) h_step_[1] = max_steps;
    } else {
        for (int t = 0; t < T; ++t) stage_step_pos(h_step_, h_pos_, NH, t, p + t);
        if (MtpRowFlow{direct_rows_ && !cp, T}.needs_tail_record())
            stage_step_pos(h_step_, h_pos_, NH, 2 * max_t_ - 1, coupled_draft_cell(p, a, 0));
        for (int j = 1; j < max_steps; ++j)
            stage_step_pos(h_step_, h_pos_, NH, max_t_ + j - 1, coupled_draft_cell(p, a, j));
    }
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    // Only launched uncoupled steps have a force-token reader.
    if (h_force_ != nullptr && !cp) std::fill_n(h_force_, max_steps, -1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    if (strata::core::sota_mtp_hook_active()) {
        strata::core::SotaMtpDraftStepInput sota_in{};
        sota_in.window_tokens = T; sota_in.accepted_row = a; sota_in.max_draft_steps = max_steps;
        sota_in.root_token_id = (tokens != nullptr && a >= 0 && a < T) ? tokens[a] : -1;
        sota_in.ple_hidden_dim = (do_ple && g_ != nullptr && g_->n_embd > 0) ? static_cast<std::uint64_t>(g_->n_embd) : 0u;
        sota_in.ple_ready = do_ple;
        sota_in.active_tokens = (tokens != nullptr && T > 0) ? tokens : nullptr;
        sota_in.active_token_count = (tokens != nullptr && T > 0) ? static_cast<std::size_t>(T) : 0u;
        const auto sota_plan = strata::core::sota_mtp_plan_draft_step(sota_in);
        strata::core::sota_mtp_emit_telemetry_once(sota_plan, "mtp_draft");
    }
#endif
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    g_dt.refresh();
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    const bool zero_sync = strata::core::zero_sync_decode_enabled();
    const uint32_t poll_mask = zero_sync ? 4095u : 1023u;
    int n = 0;
    MtpFrontTrial qkv_launched[8]{};
    int neural_steps = 0;
    auto launch_round = [&]() -> bool {
        if (eager_mode) {
            ScopedMtpEager se;
            if (!capture_round(T, cp, err)) return false;
        } else {
            cudaGraphExec_t exec = cp ? round_exec_c_[T] : round_exec_[T];
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if (joined_pair) exec = pair_exec_[T];
#endif
            if (cudaGraphLaunch(exec, cs_) != cudaSuccess) {
                err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (joined_pair) std::copy_n(pair_qkv_trial_[T], 2, qkv_launched);
        else if (!cp) qkv_launched[0] = qkv_trial_[0][T];
        return true;
    };
    auto launch_step = [&](int j) -> bool {
        if (joined_pair) return true;  // j == 1 is already enqueued
        if (eager_mode) {
            ScopedMtpEager se;
            if (!capture_step(j, cp, err)) return false;
        } else if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
            err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (!cp) qkv_launched[j] = qkv_trial_[1][j];
        return true;
    };
    if (min_p <= 0.0f && !chain_rule_ && max_steps > 0) {
        if (!launch_round()) return false;
        int neural = max_steps;
        if (fixed_t3_ == strata::spec::FixedT3::relay) {
            // The round's front has already queued real K/V at p..p+a.
            // The previous provisional cell p_old+a_old+1 is overwritten
            // on every round, whether or not its neural step was issued.
            for (int t = 0; t <= a; ++t) tail_relay_.append(tokens[t]);
            const auto offer = tail_relay_.offer();
            if (max_steps == 2 && st_.max_cells - (p + a) >= 4 && offer &&
                (size_t) offer.second < relay_vocab_.size() && relay_vocab_[(size_t) offer.second]) {
                // Only a witnessed candidate incurs a host dependency.
                ++relay_probes_;
                (void) cudaStreamQuery(cs_);
                wait_draft_slot((const volatile int32_t*) h_out_, 0, poll_mask, cs_);
                const int32_t tail = offer.tail_for(((volatile int32_t*) h_out_)[0]);
                if (tail >= 0) {
                    drafts[1] = tail;
                    relay_pending_ = true;
                    neural = 1;
                }
            }
        }
        for (int j = 1; j < neural; ++j) {
            if (!launch_step(j)) {
                relay_pending_ = false;
                (void) mtp_stream_sync(cs_);
                return false;
            }
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        bool all_ready = true;
        for (int j = 0; j < neural; ++j) {
            wait_draft_slot((const volatile int32_t*) h_out_, j, poll_mask, cs_);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (probs) probs[j] = ((volatile float*) h_prob_)[j];
            if (drafts[j] < 0) all_ready = false;
            else prefetch_ple(drafts[j]);
        }
        if (neural < max_steps) prefetch_ple(drafts[1]);
        const bool skip_fast_tail = zero_sync && !force_on_ && !distill_cap && all_ready;
        if (skip_fast_tail) {
            if (!record_tail()) {
                if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
                    relay_pending_ = false;
                    (void) cudaGetLastError();
                    err = std::string("mtp draft: ") + cudaGetErrorString(sync_err);
                    return false;
                }
            }
        } else {
            if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
                relay_pending_ = false;
                (void) cudaGetLastError();
                err = std::string("mtp draft: ") + cudaGetErrorString(sync_err);
                return false;
            }
            strata_load_fence();
            for (int j = 0; j < neural; ++j) {
                drafts[j] = ((volatile int32_t*) h_out_)[j];
                if (probs) probs[j] = ((volatile float*) h_prob_)[j];
            }
        }
        if (fixed_t3_ != strata::spec::FixedT3::off) {
            for (int j = 0; j < neural; ++j) {
                if (drafts[j] < 0 || drafts[j] >= n_vocab_) { relay_pending_ = false; err = "mtp: missing fixed T3 output"; return false; }
            }
            fixed_steps_ += neural;
            relay_hits_ += max_steps - neural;
        }
        neural_steps = neural;
        n = max_steps;
    } else if (max_steps > 0) {
        if (dth) g_dt.init();
        const bool dt = g_dt.on && max_steps <= 16;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        if (!launch_round()) return false;
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        auto wait_step = [&](int j) { wait_draft_slot((const volatile int32_t*) h_out_, j, poll_mask, cs_); };
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        bool all_ready = drafts[0] >= 0;
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        for (int j = 1; j < max_steps && (chain_rule_ ? chain_rule_(j - 1, pj) : pj >= min_p); ++j) {
            if (dt) cudaEventRecord(g_dt.eb[j], cs_);
            tl = Clock::now();
            if (!launch_step(j)) { (void) mtp_stream_sync(cs_); return false; }
            if (dt) g_dt.launch_ms += hms(tl);
            if (dt) cudaEventRecord(g_dt.ea[j], cs_);
            (void) cudaStreamQuery(cs_);
            prefetch_ple(drafts[j - 1]);
            tl = Clock::now();
            wait_step(j);
            if (dt) g_dt.waitj_ms += hms(tl);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (drafts[j] < 0) all_ready = false;
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        if (chain_rule_ && n >= max_steps) (void) chain_rule_(n - 1, pj);   // the last step of a full chain
        prefetch_ple(drafts[n - 1]);
        const Clock::time_point t_pre_sync = Clock::now();
        const bool skip_tail_sync = zero_sync && !dt && !g_mp.on && !force_on_ && !distill_cap && all_ready;
        if (skip_tail_sync) {
            if (!record_tail()) {
                if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = std::string("mtp draft: ") + cudaGetErrorString(sync_err);
                    return false;
                }
            }
        } else if (const cudaError_t sync_err = mtp_stream_sync_status(cs_); sync_err != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("mtp draft: ") + cudaGetErrorString(sync_err);
            return false;
        }
        if (dt) {
            float ms = 0;
            double r = 0, s = 0, gp = 0;
            if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
            for (int j = 1; j < n; ++j) {
                if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
            }
            g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
            g_dt.steps += n - 1; ++g_dt.rounds;
            g_dt.wall_ms += ms_since(t0);
            g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
            if (g_dt.rounds % 300 == 0) g_dt.report();
        }
        neural_steps = n;
        if (g_mp.on) {
            g_mp.collect(n);
            if (g_mp.n[0] % 300 == 0) g_mp.report();
        }
    }
    if (distill_cap && n > 0) {
        // --spec 2 performs exactly one projection. xq_ still holds its Q8_1
        // input, including the independent FP16 sum used by the Q4_0 dot.
        auto& c = mtp_distill::capture();
        if (!c.file || c.pending() || n != 1 || c.xq.size() != size_t(g_->n_embd / 32) * 36) {
            err = "mtp distill: missing or unpaired capture (use serial --spec 2)";
            return false;
        }
        if (!c.xq.empty() &&
            (cudaMemcpyAsync(c.xq.data(), xq_, c.xq.size(), cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
             !mtp_stream_sync(cs_))) {
            (void) cudaGetLastError();
            err = "mtp distill: draft activation copy failed";
            return false;
        }
        c.position = p + a + 1;
        c.anchor = tokens[a];
    }
    if (joined_pair) {
        if (n != 2 || drafts[0] < 0 || drafts[1] < 0 || drafts[0] >= n_vocab_ || drafts[1] >= n_vocab_) {
            err = "mtp: fixed pair failed to publish both IDs";
            return false;
        }
        static const int marker = std::fprintf(stderr, "strata mtp: fixed pair published drafts=2 graphs=1\n");
        (void) marker;
    }
    if (direct_rows_ && !cp && n > 0) {
        static const int marker = std::fprintf(stderr, "strata mtp: direct residual rows\n");
        (void) marker;
    }
    if (serial_meta_probe_ && direct_rows_ && !cp && !joined_pair && neural_steps > 0 && neural_steps < 8 &&
        std::all_of(drafts, drafts + neural_steps, [&](int32_t id) { return id >= 0 && id < n_vocab_; })) {
        const int mode = use_serial_metadata ? 1 : 0;
        static std::atomic<bool> noted[2][8][7]{};
        auto& seen = noted[mode][T - 1][neural_steps - 1];
        if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata mtp: serial metadata mode=%d rows=%d neural=%d copy_nodes=%d\n",
                         mode, T, neural_steps, mode ? 1 : neural_steps);
    }
    if (adaptive_spec_on) adaptive_spec_.record(p, n);
    if (unused_probability_mode_ >= 0) {
        for (int j = 0; j < n; ++j) {
            if (drafts[j] < 0 || drafts[j] >= n_vocab_) { err = "mtp: missing controlled draft output"; return false; }
        }
        unused_probability_steps_ += n;
    }
    // A valid published ID follows every read of xq on its stream, even
    // on the existing zero-sync tail. Merely recording/uploading a graph
    // never increments this counter. Bypassed/relayed drafts aren't neural.
    if (shared_q81_requested_ != MtpFrontTrial::None) {
        for (int j = 0; j < neural_steps; ++j) {
            const auto route = !cp && !joined_pair && drafts[j] >= 0 && drafts[j] < n_vocab_
                ? shared_q81_trial_[j == 0 ? 0 : 1][j == 0 ? T : j] : MtpFrontTrial::None;
            ++shared_q81_completed_[unsigned(route)];
        }
    }
    if (mtp_live_attention_probe() != MtpFrontTrial::None) {
        for (int j = 0; j < neural_steps; ++j) {
            const unsigned route = !cp && !joined_pair && drafts[j] >= 0 && drafts[j] < n_vocab_
                ? live_attention_trial_[j == 0 ? 0 : 1][j == 0 ? T : j] : 0;
            ++live_attention_completed_[route];
        }
    }
    if (retain_serial_tail_ && !cp && !joined_pair && !fused_serial_tail_reported_) {
        for (int j = 0; j < neural_steps; ++j) {
            if (fused_serial_tail_[j == 0 ? 0 : 1][j == 0 ? T : j] && drafts[j] >= 0 && drafts[j] < n_vocab_) {
                std::fprintf(stderr, "strata mtp: retained serial residual with fused publication\n");
                fused_serial_tail_reported_ = true;
                break;
            }
        }
    }
    for (int j = 0; j < n; ++j) {
        const auto trial = qkv_launched[j];
        if (trial == MtpFrontTrial::None || drafts[j] < 0 || drafts[j] >= n_vocab_) continue;
        const unsigned mode = unsigned(trial) - 1;
        if (joined_pair && !pair_reported_[mode]) {
            std::fprintf(stderr, "strata mtp: fixed pair QKV mode=%u leg=%d rows=%d\n", mode, j, T);
            pair_reported_[mode] = true;
        }
        if (!qkv_reported_[mode]) {
            std::fprintf(stderr, "strata mtp: single-row QKV mode=%u K=512 V=512 Q=8192\n", mode);
            qkv_reported_[mode] = true;
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    if (result) *result = {n, max_steps};
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::lookup_context(const float* verified_R, const int32_t* outputs, int n_keep, int64_t pos,
                                const int32_t* lookahead, int n_lookahead, std::string& err) {
    if (!g_ || !verified_R || !outputs || n_keep < 1 || pos < 0 || pos >= st_.max_cells ||
        n_keep > st_.max_cells - pos || n_lookahead < 0 || (n_lookahead && !lookahead) || chain_live_) {
        err = "mtp lookup: invalid committed span";
        return false;
    }
    const OnDevice on_device(device_);
    // A prior draft can return as soon as mapped IDs arrive. The old graph
    // must have finished with h_tok_/h_step_/h_pos_ before prefill uses them.
    if (!wait_tail(&err)) return false;
    // Match draft_long's partition of accepted rows, including the
    // last one-row pass after a wide lookup, to keep projection shapes.
    if (n_keep <= max_t_) {
        if (!prefill(verified_R, outputs, n_keep, pos, err, true)) return false;
    } else {
        const int before_last = n_keep - 1;
        if (!prefill(verified_R, outputs, before_last, pos, err, true) ||
            !prefill(verified_R + (size_t) before_last * g_->hc * g_->n_embd,
                     outputs + before_last, 1, pos + before_last, err, true)) return false;
    }
    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    if (n_lookahead > 0 && pss && pss->ple.ready() && pss->ple.table != nullptr) {
        int32_t prev[2] = {pss->ple_prev[0], pss->ple_prev[1]};
        for (int i = -1; i < n_lookahead; ++i) {
            const int32_t tok = i < 0 ? outputs[n_keep - 1] : lookahead[i];
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, prev, 1, pss->ple.consts, rows16);
            prev[0] = prev[1];
            prev[1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        }
    }
    return true;
}

bool MtpDrafter::draft_long(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                            float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (g_ == nullptr || tokens == nullptr || drafts == nullptr) {
        err = "mtp: null draft argument";
        return false;
    }
    if (T < 1 || T > strata::kernels::kVerifyLongT || a < 0 || a >= T) {
        err = "mtp: draft arguments out of range";
        return false;
    }
    if (a < max_t_) return draft((std::min)(T, max_t_), tokens, p, a, drafts, err, probs, min_p, n_drafts, result);
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    if (!decode_ready(err)) return false;
    // the window's rows: the bound buffer, or the rows draft() would stage from
    const float* rows = (src_R_ != nullptr && src_R_ != window_R_) ? src_R_ : window_R_;
    if (rows == nullptr) { err = "mtp: no window rows bound"; return false; }
    // rows 0..a-1 at cells p..p+a-1 (what the round's catch-up writes), queued on the drafter's stream
    if (!prefill(rows, tokens, a, p, err, false)) return false;
    // row a as a one-row round: stage_source_R copies its residual row into the bound buffer's row 0 (row a >= max_t
    // of the same buffer: the two never overlap), after the catch-up above has read row 0 on the same stream
    const float* saved = src_R_;
    src_R_ = rows + (size_t) a * (size_t) (g_->hc * g_->n_embd);
    const bool ok = draft(1, tokens + a, p + a, 0, drafts, err, probs, min_p, n_drafts, result);
    src_R_ = saved;
    return ok;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (T <= 0 || g_ == nullptr || src_R_ == nullptr || window_R_ == nullptr || src_R_ == window_R_) return true;
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    if (bytes == 0) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaMemcpyAsync((void*) window_R_, src_R_, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    const OnDevice on_device(device_);
    if (!decode_ready(err)) return false;   // the chain's step graphs read the 512 experts
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (g_ == nullptr || tokens == nullptr || (n_force > 0 && force == nullptr)) {
        err = "mtp: null chain argument";
        return false;
    }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_out > 8 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    const bool eager_mode = mtp_hip_graph_disabled();
    if (!eager_mode) {
        if (round_exec_[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
        for (int j = 1; j < n_out; ++j)
            if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    }
    if (!wait_tail(&err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        stage_step_pos(h_step_, h_pos_, NH, t, p + t);
    }
    if (MtpRowFlow{direct_rows_, T}.needs_tail_record())
        stage_step_pos(h_step_, h_pos_, NH, 2 * max_t_ - 1, p + a);
    for (int j = 1; j < max_t_ - 1; ++j) stage_step_pos(h_step_, h_pos_, NH, max_t_ + j - 1, p + a + j);
    // chain_extend can launch any prepared step, but none can read beyond
    // max_t - 2. Leave the padding of the mapped allocation untouched.
    for (int j = 0; j < max_t_ - 1; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;
    const int early = (std::max)(0, (std::min)(n_early, n_out));
    bool ok = false;
    if (eager_mode) {
        ScopedMtpEager se;
        ok = capture_round(T, false, err);
        if (ok && early >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
        for (int j = 1; ok && j < n_out; ++j) {
            ok = capture_step(j, false, err);
            if (ok && j < early) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
        }
    } else {
        ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
        if (ok && early >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
        for (int j = 1; ok && j < n_out; ++j) {
            ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess;
            if (ok && j < early) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
        }
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        const cudaError_t last = cudaGetLastError();
        (void) mtp_stream_sync(cs_);
        if (err.empty()) err = std::string("mtp chain: ") + cudaGetErrorString(last);
        return false;
    }
    chain_early_ = early;
    (void) cudaStreamQuery(cs_);   // submit queue immediately
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::chain_extend(int n_out, std::string& err) {
    const OnDevice on_device(device_);
    if (chain_n_ < 1 || n_out <= chain_n_) return true;
    if (!decode_ready(err)) return false;
    if (n_out > max_t_ - 1 || n_out > 8 || chain_early_ != chain_n_) { err = "mtp: chain arguments out of range"; return false; }
    const bool eager_mode = mtp_hip_graph_disabled();
    if (!eager_mode) {
        for (int j = chain_n_; j < n_out; ++j)
            if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    }
    const Clock::time_point t0 = Clock::now();
    if (!chain_live_) steps_seen_ = chain_n_;   // an ended chain's outputs are all in chain_tok_ (chain_poll)
    bool ok = true;
    if (eager_mode) {
        ScopedMtpEager se;
        for (int j = chain_n_; ok && j < n_out; ++j)
            ok = capture_step(j, false, err) && cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    } else {
        for (int j = chain_n_; ok && j < n_out; ++j)
            ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess && cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        const cudaError_t last = cudaGetLastError();
        (void) mtp_stream_sync(cs_);
        chain_live_ = false;
        if (err.empty()) err = std::string("mtp chain: ") + cudaGetErrorString(last);
        return false;
    }
    (void) cudaStreamQuery(cs_);   // submit queue immediately
    chain_early_ = n_out;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { (void) cudaGetLastError(); err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    if (q != cudaSuccess) { (void) cudaGetLastError(); err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    // Early-event readers have already latched these immutably published
    // outputs. In an extension those slots belong to the preceding chain.
    for (int j = steps_seen_; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts, DraftResult* result) {
    if (result) { *result = {}; if (n_drafts) *n_drafts = 0; }
    if (g_ == nullptr || R_row == nullptr || drafts == nullptr || window_R_ == nullptr || T < 1 || T > max_t_) {
        err = "mtp: draft_first arguments out of range";
        return false;
    }
    if (!decode_ready(err)) return false;   // the first round's steps read the 512 experts
    const OnDevice on_device(device_);
    // row 0 is the real pair; rows 1.. are only read when STRATA_MTP_CATCHUP_ALL=1
    const int64_t HCN = g_->hc * g_->n_embd;
    const size_t hcn_bytes = (size_t) HCN * sizeof(float);
    const int copy_t = mtp_catchup_all() ? T : 1;
    if (hcn_bytes > 0) {
        for (int t = 0; t < copy_t; ++t)
            if (cudaMemcpyAsync((void*) (window_R_ + (size_t) t * HCN), R_row, hcn_bytes,
                                cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                err = "mtp: staging the first residual failed";
                return false;
            }
    }
    int32_t stack_toks[32];
    int32_t* first_tokens = stack_toks;
    thread_local std::vector<int32_t> heap_toks;
    if (T <= 32) {
        std::fill_n(stack_toks, T, token);
    } else {
        heap_toks.assign((size_t) T, token);
        first_tokens = heap_toks.data();
    }
    adaptive_spec_ = {};
    return draft(T, first_tokens, cell, 0, drafts, err, probs, min_p, n_drafts, result);
}
