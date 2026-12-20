// Split from verify.cpp: batch slot capture, deferred commit, graph eviction, and node priorities.
// ================================ BATCH WINDOWS (see init_slots) ================================
namespace {
inline cudaError_t verify_batch_sync_stream(cudaStream_t cs) noexcept {
    const cudaError_t q = cudaStreamQuery(cs);
    return (q == cudaErrorNotReady) ? cudaStreamSynchronize(cs) : q;
}

inline void verify_batch_preupload_graph(cudaGraphExec_t ex, cudaStream_t cs) noexcept {
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || (defined(CUDART_VERSION) && CUDART_VERSION >= 11010)
    if (ex == nullptr) return;
    if (cudaGraphUpload(ex, cs) != cudaSuccess || verify_batch_sync_stream(cs) != cudaSuccess)
        (void) cudaGetLastError();   // only a warm-up: the first launch uploads it (see capture)
#else
    (void) ex; (void) cs;
#endif
}

inline bool verify_batch_ensure_alesha_scratch(const SessionState* ss, int max_t,
                                               float*& a_prelude, float*& s_prev, std::string& err) {
    if (ss == nullptr || ss->alesha_loop == nullptr || !ss->alesha_loop->is_active() ||
        (a_prelude != nullptr && s_prev != nullptr)) {
        return true;
    }
    const size_t buf_bytes = static_cast<size_t>(max_t) *
                             static_cast<size_t>(strata::loop::alesha_v3::kStateDim) * sizeof(float);
    if (buf_bytes == 0) return true;
    if ((a_prelude == nullptr && cudaMalloc(&a_prelude, buf_bytes) != cudaSuccess) ||
        (s_prev == nullptr && cudaMalloc(&s_prev, buf_bytes) != cudaSuccess)) {
        if (a_prelude != nullptr) { cudaFree(a_prelude); a_prelude = nullptr; }
        if (s_prev != nullptr) { cudaFree(s_prev); s_prev = nullptr; }
        (void) cudaGetLastError();
        err = "verify: alesha-v3 scratch cudaMalloc failed";
        return false;
    }
    return true;
}
}  // namespace

bool Verifier::init_slots(const std::vector<SessionState*>& slots, std::string& err) {
    const OnDevice on_device(device_);
    if (g_ == nullptr || ss_ == nullptr) { err = "verify: init_slots before init"; return false; }
    if (slots.empty()) {
        err = "verify: init_slots needs at least one session";
        return false;
    }
    for (SessionState* x : slots) {
        if (x == nullptr || x->layer_lo != ss_->layer_lo || x->layer_hi != ss_->layer_hi ||
            x->max_cells != ss_->max_cells || x->gdn_ord0 != ss_->gdn_ord0 || x->qsa_ord0 != ss_->qsa_ord0) {
            err = "verify: a slot's session is not carved like the stage's own (layer range, context)";
            return false;
        }
    }
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t S = (int64_t) slots.size(), CB = 2 + max_t_;
    const int64_t TS = (s.idx_block - 1) * g_->idx_key_dim, nQ = g_->n_qsa_layers();
    void* d = nullptr;
    if (!mapped((size_t) (S * CB * 4 + 16), (void**) &h_commitb_, (void**) &m_commitb_)) {
        err = "verify: the batch commit staging failed";
        return false;
    }
    const uint64_t a = ((uint64_t) S * CB * 4 + 255) & ~255ull;
    if (cudaMalloc(&d, a + (uint64_t) S * (std::max<int64_t>)(nQ, 1) * TS * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: the batch buffers do not fit";
        return false;
    }
    arena_b_ = d;
    commitb_ = (int32_t*) d;
    tail_snap_b_ = (float*) ((uint8_t*) d + a);
    slots_ = slots;
    slot_sp_.assign(slots.size(), sampling_);   // greedy until set_slot_sampling
    slot_bias_dev_.assign(slots.size(), nullptr);
    slot_tail_.assign(slots.size(), {});
    std::fprintf(stderr, "strata verify: batch windows of up to %lld sequences (layers [%lld, %lld))%s\n", (long long) S,
                 (long long) lb_, (long long) le_, g_batch_self_commit ? ", one-row windows keep their rows" : "");
    const bool attn_rows = g_batch_attn_rows;
    const bool gdn_groups = g_batch_gdn_groups;
    if (attn_rows || gdn_groups) {   // #2234: which are on, and when attention cannot use its own
        bool streamed = false;   // a slot whose KV streams (kv_mode 1) keeps the per-row attention launches
        for (const SessionState* x : slots)
            for (int64_t j = 0; j < x->qsa_alloc && !streamed; ++j)
                streamed = x->qsa_states[x->qsa_ord0 + j].kv_mode == 1;
        std::fprintf(stderr, "strata verify: batch rows in one launch: attention %s (STRATA_BATCH_ATTN_ROWS), "
                     "GDN %s (STRATA_BATCH_GDN_GROUPS)%s\n", attn_rows ? "on" : "off",
                     gdn_groups ? "on" : "off",
                     attn_rows && streamed ? "; the KV streams (--kv-resident), so attention keeps one launch "
                                             "per row" : "");
    }
    return true;
}

bool Verifier::capture_batch(const int* rows, int S, int hbase, std::string& err) {
    const auto key = bkey(rows, S, hbase);
    if (const auto it = exec_bm_.find(key); it != exec_bm_.end() && it->second != nullptr) return true;
    if (!verify_batch_ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)) return false;
    (void) strata::core::take_pending_cuda_error("verify_batch_capture");
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch capture failed";
        return false;
    }
    batch_rec_ = true;
    row_base_ = hbase;
    for (int t = 0; t < S; ++t) brow_[t] = rows[t];
    std::string rerr;
    sel_long_ = 0;   // batch rows: the one-CTA select
    sel_dense_ = false;
    bool bitplane = false;
    const bool ok = record_window(S, cs_, bitplane, rerr);
    batch_rec_ = false;
    row_base_ = 0;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok || ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = !ok ? rerr : std::string("verify: end batch capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphExec_t ex = nullptr;
    const bool made = instantiate_evicting(ex, graph, key, "verify: batch instantiate: ", err);
    cudaGraphDestroy(graph);
    if (!made) return false;
    exec_bm_[key] = ex;
    replay_heads_.remember(ex, bitplane);
    verify_batch_preupload_graph(ex, cs_);
    char list[128] = "";
    size_t pos_l = 0;
    for (int t = 0; t < S && pos_l + 1 < sizeof(list); ++t) {
        const int n = std::snprintf(list + pos_l, sizeof(list) - pos_l, "%s%d", t ? "," : "", rows[t]);
        if (n > 0) pos_l += std::min<size_t>((size_t) n, sizeof(list) - 1 - pos_l);
    }
    std::fprintf(stderr, "strata verify: captured the batch window over slots %s\n", list);
    return true;
}

bool Verifier::capture_commit_batch(const int* rows, int S, int hbase, std::string& err) {
    if (batch_self_commits(rows, S)) return true;   // the window keeps its rows: no commit graph
    const auto key = bkey(rows, S, hbase);
    if (const auto it = commit_bm_.find(key); it != commit_bm_.end() && it->second != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (!verify_batch_ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)) return false;
    (void) strata::core::take_pending_cuda_error("verify_batch_capture");
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin batch commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_commit_ranges(rows, S, CB, commitb_, m_commitb_, cs_,
                           verify_multi_copy("STRATA_BATCH_COMMIT_MULTI"));
        // STRATA_BATCH_GDN_GROUPS=1: one-row groups (no --batch-mtp proposals) commit their recurrence
        // in one launch for all slots; hoisted outside the layer & slot loops (loop-invariant).
        bool one_row = S <= 8;
        for (int t = 1; one_row && t < S; ++t) one_row = rows[t] != rows[t - 1];
        const bool batch_gdn_groups = g_batch_gdn_groups && one_row;
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (!is_qsa_layer(g, l)) {
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                strata::kernels::GdnGroups gg;
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    SessionState& sx = *slots_[(size_t) rows[first]];
                    const int32_t* keep = commitb_ + (size_t) rows[first] * CB;
                    float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    gdn_conv_commit(conv, qkv_L_ + (size_t) gdn_index * MT * C + (size_t) first * C,
                                    (int) C, keep, cs_);
                    if (batch_gdn_groups) {
                        gg.state[gg.n] = state;
                        gg.keep[gg.n] = keep;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = 1;
                        ++gg.n;
                        continue;
                    }
                    gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C + (size_t) first * C, (int) C,
                                        gate_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        beta_L_ + (size_t) gdn_index * MT * HV + (size_t) first * HV,
                                        z_ + (size_t) first * ZV, (const float*) wnm->data, EPS,
                                        y_dummy_ + (size_t) first * ZV, (int) g.ssm_k_heads,
                                        (int) HV, t - first, keep, cs_,
                                        t - first > 1 ? t - first : 0);   // a 1-row group keeps the 0.1.39 kernel
                }
                if (gg.n > 0)
                    gdn_step_norm_groups(gg, h_L_ + (size_t) gdn_index * MT * C, (int) C,
                                         gate_L_ + (size_t) gdn_index * MT * HV, beta_L_ + (size_t) gdn_index * MT * HV,
                                         z_, (const float*) wnm->data, EPS, y_dummy_, (int) g.ssm_k_heads, (int) HV, true,
                                         cs_);
                ++gdn_index;
            } else {
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                    copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS,
                                     TS, cs_);
                    const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                    for (int u = first; u < t; ++u)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + u) * ID,
                                                  commitb_ + (size_t) rows[first] * CB + 2 + (u - first),
                                                  0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss_->ple.ready() && ple_stage())
            for (int t = 0; t < S;) {
                const int first = t;
                while (t < S && rows[t] == rows[first]) ++t;
                copy_indexed(slots_[(size_t) rows[first]]->ple_hist, hist_snap_ + (size_t) first * HS,
                             HS, commitb_ + (size_t) rows[first] * CB + 1, HS, cs_);
            }
    } catch (const std::exception& e) {
        err = std::string("verify batch commit: ") + e.what();
        ok = false;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: batch commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    cudaGraphExec_t cex = nullptr;
    const bool made = instantiate_evicting(cex, graph, key, "verify: batch commit instantiate: ", err);
    cudaGraphDestroy(graph);
    if (made) {
        commit_bm_[key] = cex;
        verify_batch_preupload_graph(cex, cs_);
    }
    return made;
}

// ---- STRATA_PIPED_MTP: commits after the verdict (see the header)

bool Verifier::init_deferred_commit(int rows, std::string& err) {
    const OnDevice on_device(device_);
    if (slots_.empty()) { err = "verify: init_deferred_commit before init_slots"; return false; }
    if (rows < 1) { err = "verify: init_deferred_commit needs at least one row"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t R = (uint64_t) rows, C = (uint64_t) g.ssm_conv_channels, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) std::max<int64_t>(g.n_gdn_layers(), 1), nQ = (uint64_t) std::max<int64_t>(g.n_qsa_layers(), 1);
    const uint64_t HS = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM;
    const uint64_t CB = 2 + (uint64_t) max_t_, nS = (uint64_t) slots_.size();
    const uint64_t floats[6] = {nG * R * C, nG * R * C, nG * R * HV, nG * R * HV, nQ * R * ID, R * HS};
    uint64_t bytes = (nS * CB * 4 + 255) & ~255ull;
    for (uint64_t f : floats) bytes += (f * 4 + 255) & ~255ull;
    if (cudaMalloc(&dc_arena_, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: the saved commit rows (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return false;
    }
    uint8_t* p = (uint8_t*) dc_arena_;
    commitd_ = (int32_t*) p;
    p += (nS * CB * 4 + 255) & ~255ull;
    float** dst[6] = {&dc_qkv_, &dc_h_, &dc_gate_, &dc_beta_, &dc_idx_, &dc_hist_};
    for (int i = 0; i < 6; ++i) {
        *dst[i] = (float*) p;
        p += (floats[i] * 4 + 255) & ~255ull;
    }
    if (!mapped((size_t) (nS * CB * 4 + 16), (void**) &h_commitd_, (void**) &m_commitd_)) {
        err = "verify: the deferred commit staging failed";
        return false;
    }
    dc_rows_ = rows;
    std::fprintf(stderr, "strata verify: pipelined batch windows commit after the verdict (layers [%lld, %lld), %d rows, "
                         "%.1f MiB saved rows)\n", (long long) lb_, (long long) le_, rows, (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_deferred(const int* rows, int S, int hbase, std::string& err) {
    using namespace strata::kernels;
    const auto key = bkey(rows, S, hbase);
    const auto sit = save_bm_.find(key);
    const auto cit = dcommit_bm_.find(key);
    if (sit != save_bm_.end() && sit->second != nullptr && cit != dcommit_bm_.end() && cit->second != nullptr) return true;
    if ((sit != save_bm_.end() && sit->second != nullptr) || (cit != dcommit_bm_.end() && cit->second != nullptr)) {
        (void) verify_batch_sync_stream(cs_);
        if (sit != save_bm_.end()) {
            if (sit->second != nullptr) (void) cudaGraphExecDestroy(sit->second);
            save_bm_.erase(sit);
        }
        if (cit != dcommit_bm_.end()) {
            if (cit->second != nullptr) (void) cudaGraphExecDestroy(cit->second);
            dcommit_bm_.erase(cit);
        }
    }
    cudaGraphExec_t sex = nullptr;
    cudaGraphExec_t cex = nullptr;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ZV = g.ssm_value_dim, ID = g.idx_key_dim, MT = max_t_;
    const int64_t R = dc_rows_, CB = 2 + MT, nQ = g.n_qsa_layers();
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const bool ple = ss_->ple.ready() && ple_stage();
    auto layer_index = [&](int64_t& qsa_index, int64_t& gdn_index) {
        qsa_index = gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
    };
    auto finish = [&](cudaGraphExec_t& ex, bool ok, const char* what) {
        cudaGraph_t graph = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
        if (!ok || ce != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            if (ok) err = std::string(what) + cudaGetErrorString(ce);
            return false;
        }
        const bool made = instantiate_evicting(ex, graph, key, what, err);
        cudaGraphDestroy(graph);
        if (made) verify_batch_preupload_graph(ex, cs_);
        return made;
    };
    if (!verify_batch_ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)) return false;
    // the save: the window's rows [0, S) of the scratch the commit replays -> the group's saved rows [hbase, +S)
    if (sex == nullptr) {
        (void) strata::core::take_pending_cuda_error("verify_batch_capture");
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin save capture failed";
            return false;
        }
        bool ok = true;
        int64_t qsa_index = 0, gdn_index = 0;
        layer_index(qsa_index, gdn_index);
        auto copy = [&](float* dst, const float* src, int64_t n) {
            if (n <= 0) return;
            ok = ok && cudaMemcpyAsync(dst, src, (size_t) n * sizeof(float), cudaMemcpyDeviceToDevice, cs_) == cudaSuccess;
        };
        for (int64_t l = lb_; l < le_; ++l) {
            if (!is_qsa_layer(g, l)) {
                copy(dc_qkv_ + (size_t) (gdn_index * R + hbase) * C, qkv_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_h_ + (size_t) (gdn_index * R + hbase) * C, h_L_ + (size_t) gdn_index * MT * C, S * C);
                copy(dc_gate_ + (size_t) (gdn_index * R + hbase) * HV, gate_L_ + (size_t) gdn_index * MT * HV, S * HV);
                copy(dc_beta_ + (size_t) (gdn_index * R + hbase) * HV, beta_L_ + (size_t) gdn_index * MT * HV, S * HV);
                ++gdn_index;
            } else {
                copy(dc_idx_ + (size_t) (qsa_index * R + hbase) * ID, idx_raw_L_ + (size_t) qsa_index * MT * ID, S * ID);
                ++qsa_index;
            }
        }
        if (ple) copy(dc_hist_ + (size_t) hbase * HS, hist_snap_, S * HS);
        if (!finish(sex, ok, "verify: save capture: ")) {
            if (ok && err.empty()) err = "verify: save capture failed";
            return false;
        }
    }
    // the commit: as capture_commit_batch, replaying the saved rows; the accepted prefixes come from commitd_
    if (cex == nullptr) {
        (void) strata::core::take_pending_cuda_error("verify_batch_capture");
        if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "verify: begin deferred commit capture failed";
            return false;
        }
        bool ok = true;
        try {
            copy_commit_ranges(rows, S, CB, commitd_, m_commitd_, cs_,
                               verify_multi_copy("STRATA_BATCH_COMMIT_MULTI"));
            int64_t qsa_index = 0, gdn_index = 0;
            layer_index(qsa_index, gdn_index);
            for (int64_t l = lb_; l < le_ && ok; ++l) {
                const LayerView v(*wt_, l);
                if (!is_qsa_layer(g, l)) {
                    const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                    if (!wnm) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        SessionState& sx = *slots_[(size_t) rows[first]];
                        const int32_t* keep = commitd_ + (size_t) rows[first] * CB;
                        float* state = sx.gdn_state + (size_t) (gdn_index - sx.gdn_ord0) * gdn_floats;
                        float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                        const int64_t row = gdn_index * R + hbase + first;
                        gdn_conv_commit(conv, dc_qkv_ + (size_t) row * C, (int) C, keep, cs_);
                        // z only feeds the norm's output, which the commit discards (y_dummy_): the window scratch will do
                        gdn_step_norm_multi(state, dc_h_ + (size_t) row * C, (int) C, dc_gate_ + (size_t) row * HV,
                                            dc_beta_ + (size_t) row * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_dummy_ + (size_t) first * ZV,
                                            (int) g.ssm_k_heads, (int) HV, t - first, keep, cs_,
                                            t - first > 1 ? t - first : 0);
                    }
                    ++gdn_index;
                } else {
                    const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                    if (!wikn) { ok = false; break; }
                    for (int t = 0; t < S;) {
                        const int first = t;
                        while (t < S && rows[t] == rows[first]) ++t;
                        const QsaState& st = slots_[(size_t) rows[first]]->qsa_states[qsa_index];
                        copy_from_mapped(st.idx_tail, tail_snap_b_ + ((size_t) rows[first] * nQ + qsa_index) * TS, TS, cs_);
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        for (int u = first; u < t; ++u)
                            native_qsa_indexer_append(dc_idx_ + (size_t) (qsa_index * R + hbase + u) * ID,
                                                      commitd_ + (size_t) rows[first] * CB + 2 + (u - first), 0,
                                                      (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                      rope_scaling(), cs_);
                    }
                    ++qsa_index;
                }
            }
            if (ok && ple)
                for (int t = 0; t < S;) {
                    const int first = t;
                    while (t < S && rows[t] == rows[first]) ++t;
                    copy_indexed(slots_[(size_t) rows[first]]->ple_hist, dc_hist_ + (size_t) (hbase + first) * HS, HS,
                                 commitd_ + (size_t) rows[first] * CB + 1, HS, cs_);
                }
        } catch (const std::exception& e) {
            err = std::string("verify deferred commit: ") + e.what();
            ok = false;
        }
        if (!finish(cex, ok, "verify: deferred commit capture: ")) {
            if (sex != nullptr) { (void) cudaGraphExecDestroy(sex); sex = nullptr; }
            if (ok && err.empty()) err = "verify: deferred commit capture failed";
            return false;
        }
    }
    save_bm_[key] = sex;
    dcommit_bm_[key] = cex;
    return true;
}

bool Verifier::batch_launch_rows(const int* rows, int S, int hbase, const int32_t* tokens, const int64_t* pos,
                                 std::string& err) {
    const OnDevice on_device(device_);
    if (dc_rows_ < 1) { err = "verify: batch_launch_rows without init_deferred_commit"; return false; }
    if (b_running_) { err = "verify: batch_launch_rows while this stage is busy"; return false; }
    if (S < 1 || hbase < 0 || hbase + S > dc_rows_) { err = "verify: a pipelined window outside the saved rows"; return false; }
    if (pre_launch_ && !pre_launch_(cs_, err)) return false;
    staging_deferred_ = true;
    const bool staged = stage_batch(rows, S, hbase, tokens, pos, err);
    staging_deferred_ = false;
    if (!staged || !capture_deferred(rows, S, hbase, err)) return false;
    const auto key = bkey(rows, S, hbase);
    const auto eit = exec_bm_.find(key);
    const auto sit = save_bm_.find(key);
    if (eit == exec_bm_.end() || eit->second == nullptr || sit == save_bm_.end() || sit->second == nullptr) {
        err = "verify: batch launch missing captured graph";
        return false;
    }
    const auto exec = eit->second;
    begin_head_replay(exec);
    cudaError_t le = cudaGraphLaunch(exec, cs_);
    if (le != cudaSuccess) { (void) cudaGetLastError(); err = std::string("verify: batch launch: ") + cudaGetErrorString(le); return false; }
    le = cudaGraphLaunch(sit->second, cs_);   // the rows the commit replays, kept for it
    if (le != cudaSuccess) {
        err = std::string("verify: batch save launch: ") + cudaGetErrorString(le) + released_note(release_gpu_waits(5000));
        return false;
    }
#if !defined(__linux__) || (!defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP))
    (void) cudaStreamQuery(cs_);
#endif
    b_k_ = 0;
    b_steps_ = le_ - lb_;
    ring_now();
    b_running_.store(true, std::memory_order_release);   // last: an external server reads the rest after it
    return true;
}

bool Verifier::batch_commit_rows(const int* rows, int S, int hbase, const int* keep, const int32_t* tokens,
                                 const int64_t* pos, std::string& err) {
    const OnDevice on_device(device_);
    if (rows == nullptr || keep == nullptr || tokens == nullptr || pos == nullptr || h_commitd_ == nullptr || S < 1) {
        err = "verify: invalid deferred commit inputs";
        return false;
    }
    const auto it = dcommit_bm_.find(bkey(rows, S, hbase));
    if (it == dcommit_bm_.end() || it->second == nullptr) { err = "verify: a deferred commit without its window"; return false; }
    const int64_t CB = 2 + max_t_;
    // Each slot's accepted prefix.  The graph reads it from mapped memory when it runs; this slot's entry is written
    // again only at its next verdict, which comes after its next window has passed this stage - behind this commit.
    for (int t = 0; t < S;) {
        const int first = t;
        while (t < S && rows[t] == rows[first]) ++t;
        if (rows[first] < 0 || (size_t) rows[first] >= slots_.size()) {
            err = "verify: deferred commit slot index out of range";
            return false;
        }
        const int n = keep[rows[first]];
        if (n < 1 || n > t - first) { err = "verify: accepted prefix is outside its slot group"; return false; }
        int32_t* c = h_commitd_ + (size_t) rows[first] * CB;
        c[0] = n;
        c[1] = n - 1;
        for (int64_t j = 0; j < max_t_; ++j) c[2 + j] = j < n ? (int32_t) pos[first + j] : -1;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(it->second, cs_);
    if (le != cudaSuccess) { err = std::string("verify: deferred commit launch: ") + cudaGetErrorString(le); return false; }
#if !defined(__linux__) || (!defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP))
    (void) cudaStreamQuery(cs_);
#endif
    if (ple_stage())   // the host's side of the commit (the hash's last two tokens), the accepted rows only
        for (int t = 0; t < S;) {
            const int first = t;
            while (t < S && rows[t] == rows[first]) ++t;
            SessionState& sx = *slots_[(size_t) rows[first]];
            for (int u = first; u < first + keep[rows[first]]; ++u) {
                sx.ple_prev[0] = sx.ple_prev[1];
                sx.ple_prev[1] = tokens[u];
            }
        }
    return true;
}

bool Verifier::evict_batch_graph(const BatchGraphKey& keep, bool& evicted, std::string& err) {
    evicted = false;
    auto old = exec_bm_.end();
    uint64_t oldest = UINT64_MAX;
    for (auto it = exec_bm_.begin(); it != exec_bm_.end(); ++it) {
        if (it->first == keep) continue;
        const auto u = bm_used_.find(it->first);
        const uint64_t t = u == bm_used_.end() ? 0 : u->second;
        if (t < oldest) { oldest = t; old = it; }
    }
    if (old == exec_bm_.end()) return true;
    if (verify_batch_sync_stream(cs_) != cudaSuccess) {
        err = "verify: synchronizing before batch graph eviction failed";
        return false;
    }
    const auto old_key = old->first;
    replay_heads_.forget(old->second);
    if (old->second) cudaGraphExecDestroy(old->second);
    exec_bm_.erase(old);
    bm_used_.erase(old_key);
    auto commit_old = commit_bm_.find(old_key);
    if (commit_old != commit_bm_.end()) {
        if (commit_old->second) cudaGraphExecDestroy(commit_old->second);
        commit_bm_.erase(commit_old);
    }
    // Also reclaim save_bm_ (and dcommit_bm_ when idle) so evicted batch shapes never leak graph-exec VRAM.
    auto save_old = save_bm_.find(old_key);
    if (save_old != save_bm_.end()) {
        if (save_old->second) cudaGraphExecDestroy(save_old->second);
        save_bm_.erase(save_old);
    }
    if (!b_running_.load(std::memory_order_acquire)) {
        auto dcommit_old = dcommit_bm_.find(old_key);
        if (dcommit_old != dcommit_bm_.end()) {
            if (dcommit_old->second) cudaGraphExecDestroy(dcommit_old->second);
            dcommit_bm_.erase(dcommit_old);
        }
    }
    evicted = true;
    return true;
}

bool Verifier::drop_window_graphs(int& dropped, std::string& err) {
    dropped = 0;
    if (prelaunched_ != 0) {
        err = "verify: a prelaunched window is pending; its graph cannot be dropped";
        return false;
    }
    if (verify_batch_sync_stream(cs_) != cudaSuccess) {
        err = "verify: synchronizing before dropping the window graphs failed";
        return false;
    }
    for (int s = 0; s < 3; ++s)
        for (int t = 0; t <= strata::kernels::kVerifyLongT; ++t) {
            for (cudaGraphExec_t* e : {&exec_[s][t], &exec_nr_[s][t]})
                if (*e != nullptr) {
                    replay_heads_.forget(*e);
                    (void) cudaGraphExecDestroy(*e);
                    *e = nullptr;
                    ++dropped;
                }
            launched_[s][t] = launched_nr_[s][t] = false;   // the next graph of that size is a cold first launch again
        }
    return true;
}

bool Verifier::evict_window_graph(int keep_t, bool& evicted, std::string& err) {
    evicted = false;
    if (no_window_eviction_ || keep_t < 1) return true;
    bool have[strata::kernels::kWindowMaxT + 1] = {};
    const int top = std::min<int>(max_t_, strata::kernels::kWindowMaxT);
    for (int t = 1; t <= top; ++t) have[t] = (ar_off_ ? exec_nr_[sel_variant()][t] : exec_[sel_variant()][t]) != nullptr;
    const int victim = strata::core::pick_window_victim(have, top, keep_t, prelaunched_);
    if (victim == 0) return true;
    if (verify_batch_sync_stream(cs_) != cudaSuccess) {
        err = "verify: synchronizing before window graph eviction failed";
        return false;
    }
    cudaGraphExec_t& e = ar_off_ ? exec_nr_[sel_variant()][victim] : exec_[sel_variant()][victim];
    replay_heads_.forget(e);
    cudaGraphExecDestroy(e);
    e = nullptr;
    (ar_off_ ? launched_nr_ : launched_)[sel_variant()][victim] = false;   // the next graph of that size is a cold first launch again
    evicted = true;
    return true;
}

// STRATA_GRAPH_PRIO: the capture-time notes.  A fork note keeps cs's current tail (the node the branch's first kernel
// will depend on); a tail note keeps a priority stream's current tail and the priority its nodes should run at
// (1 = the device's highest, -1 = its lowest).  No-ops with the switch off, outside a capture, and on HIP / Metal.
void Verifier::note_prio_fork(cudaStream_t from) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(from, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_forks_.push_back(deps[i]);
#else
    (void) from;
#endif
}

void Verifier::note_prio_tail(cudaStream_t on, int prio) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (!graph_prio_on()) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaGraphNode_t* deps = nullptr;
    size_t nd = 0;
    if (prio_capture_deps(on, &st, &deps, &nd) != cudaSuccess || st != cudaStreamCaptureStatusActive) {
        (void) cudaGetLastError();
        return;
    }
    for (size_t i = 0; i < nd; ++i) prio_tails_.push_back({deps[i], prio});
#else
    (void) on; (void) prio;
#endif
}

// STRATA_GRAPH_PRIO: what priorities the captured kernel nodes carry (a histogram, logged once per window graph).
void Verifier::apply_node_priorities(cudaGraph_t graph, int T) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int lo = 0, hi = 0;
    if (cudaDeviceGetStreamPriorityRange(&lo, &hi) != cudaSuccess) { (void) cudaGetLastError(); return; }
    auto histogram = [&](std::map<int, int>& h) {
        size_t nn = 0;
        if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess) { (void) cudaGetLastError(); h.clear(); return; }
        std::vector<cudaGraphNode_t> nodes(nn);
        if (nn > 0 && cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) { (void) cudaGetLastError(); h.clear(); return; }
        nodes.resize(nn);
        h.clear();
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty;
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeAttrValue v{};
            if (cudaGraphKernelNodeGetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++h[v.priority];
            else { (void) cudaGetLastError(); ++h[999]; }
        }
    };
    std::map<int, int> h;
    histogram(h);
    bool captured = false;
    for (auto& [p, c] : h) captured = captured || (p != 0 && p != 999 && c > 0);
    int repaired = 0, walked_forks = (int) prio_forks_.size(), walked_tails = (int) prio_tails_.size();
    if (!captured && !prio_tails_.empty()) {
        std::set<cudaGraphNode_t> stop(prio_forks_.begin(), prio_forks_.end()), seen;
        std::vector<cudaGraphNode_t> stack;
        std::vector<cudaGraphNode_t> deps;
        for (auto& [tail, pr] : prio_tails_) {
            stack.clear();
            stack.push_back(tail);
            while (!stack.empty()) {
                cudaGraphNode_t nd = stack.back();
                stack.pop_back();
                if (stop.count(nd) || !seen.insert(nd).second) continue;
                cudaGraphNodeType ty;
                if (cudaGraphNodeGetType(nd, &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
                    cudaKernelNodeAttrValue v{};
                    v.priority = pr > 0 ? hi : lo;
                    if (cudaGraphKernelNodeSetAttribute(nd, cudaKernelNodeAttributePriority, &v) == cudaSuccess) ++repaired;
                    else (void) cudaGetLastError();
                }
                size_t nd_n = 0;
                if (prio_node_deps(nd, nullptr, &nd_n) != cudaSuccess) { (void) cudaGetLastError(); nd_n = 0; }
                if (nd_n > 0) {
                    if (deps.size() < nd_n) deps.resize(nd_n);
                    if (prio_node_deps(nd, deps.data(), &nd_n) == cudaSuccess)
                        for (size_t i = 0; i < nd_n; ++i) stack.push_back(deps[i]);
                    else (void) cudaGetLastError();
                }
            }
        }
        histogram(h);
    }
    std::string s;
    for (auto& [p, c] : h) s += " " + std::to_string(c) + " x prio " + (p == 999 ? std::string("?") : std::to_string(p)) + ";";
    std::fprintf(stderr, "strata verify: the %d-token window's kernel node priorities (range %d..%d):%s %s (%d forks, %d tails noted%s)\n",
                 T, lo, hi, s.c_str(), captured ? "captured from the streams" : "NOT captured from the streams",
                 walked_forks, walked_tails, repaired > 0 ? (", " + std::to_string(repaired) + " nodes set from the notes").c_str() : "");
#else
    (void) graph; (void) T;
#endif
}

bool Verifier::instantiate_evicting(cudaGraphExec_t& ex, cudaGraph_t graph, const BatchGraphKey& key,
                                   const char* what, std::string& err, int keep_t, unsigned long long flags) {
    // #997: every layout of active slots keeps its own graph pair (20-30 MiB each on an L40S), and with an expert cache
    // sized to the reserve the next window graph - a batch layout or a one-request window captured on first use - can
    // find no VRAM left: free the least recently used layouts until it fits (they are captured again when needed)
    // (into a local: what a failed instantiate leaves in the output is not specified, and `ex` is a member that
    // capture() reads as "captured" when it is not null)
    capture_oom_ = false;
    graphs_made_counter().fetch_add(1, std::memory_order_relaxed);
    cudaGraphExec_t got = nullptr;
    cudaError_t ie = cudaGraphInstantiate(&got, graph, flags);
    int freed = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted;) {
        (void) cudaGetLastError();
        if (!evict_batch_graph(key, evicted, err)) return false;
        if (evicted) {
            ++freed;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed > 0)
        std::fprintf(stderr, "strata verify: no VRAM for a new window graph: freed the graphs of %d older batch slot "
                             "layouts, %zu kept (a larger --vram-reserve-mib keeps more)\n", freed, exec_bm_.size());
    // #3702: a single-request window with nothing of a batch left to free: free the graphs of other window sizes
    int freed_sizes = 0;
    for (bool evicted = true; ie == cudaErrorMemoryAllocation && evicted && keep_t > 0;) {
        (void) cudaGetLastError();
        if (!evict_window_graph(keep_t, evicted, err)) return false;
        if (evicted) {
            ++freed_sizes;
            ie = cudaGraphInstantiate(&got, graph, flags);
        }
    }
    if (freed_sizes > 0)
        std::fprintf(stderr, "strata verify: no VRAM for the %d-token window graph: freed the graphs of %d other window "
                             "sizes (they are captured again when used; a larger --vram-reserve-mib or "
                             "--vram-reserve-later-mib keeps them)\n", keep_t, freed_sizes);
    if (ie != cudaSuccess) {
        capture_oom_ = ie == cudaErrorMemoryAllocation;
        if (capture_oom_) (void) cudaGetLastError();
        got = nullptr;
        err = std::string(what) + cudaGetErrorString(ie);
        return false;
    }
    ex = got;
    return true;
}

bool Verifier::prepare(int T, bool& no_vram, std::string& err) {
    no_vram = false;
    if (T < 1 || T > max_t_) { err = "verify: window size out of range"; return false; }
    if (next_ != nullptr || lb_ > 0) return true;
    const OnDevice on_device(device_);
    refresh_ar();
    if ((ar_off_ ? exec_nr_[sel_variant()][T] : exec_[sel_variant()][T]) != nullptr) return true;
    capture_oom_ = false;
    if (capture(T, err)) return true;
    no_vram = capture_oom_;
    return false;
}
