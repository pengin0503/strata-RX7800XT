// Split from verify.cpp: graph capture, commit capture, staging, profiling, and prelaunch.
namespace {
bool ensure_alesha_scratch(const SessionState* ss, int max_t, float*& prelude, float*& s_prev, std::string& err) {
    if (ss == nullptr || ss->alesha_loop == nullptr || !ss->alesha_loop->is_active() ||
        (prelude != nullptr && s_prev != nullptr))
        return true;
    const size_t buf_bytes = static_cast<size_t>(max_t) *
                             static_cast<size_t>(strata::loop::alesha_v3::kStateDim) * sizeof(float);
    if (buf_bytes == 0) return true;
    if ((prelude == nullptr && cudaMalloc(&prelude, buf_bytes) != cudaSuccess) ||
        (s_prev == nullptr && cudaMalloc(&s_prev, buf_bytes) != cudaSuccess)) {
        if (prelude != nullptr) { cudaFree(prelude); prelude = nullptr; }
        if (s_prev != nullptr) { cudaFree(s_prev); s_prev = nullptr; }
        (void) cudaGetLastError();
        err = "verify: alesha-v3 scratch cudaMalloc failed";
        return false;
    }
    return true;
}
}  // namespace

void Verifier::refresh_ar() {
    if (!all_resident_ || h_res_ == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = h_res_ + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    const bool off = n > 0 && verify_any_nonresident(r, (size_t) n);
    if (off != ar_off_) {
        ar_off_ = off;
        std::fprintf(stderr, "strata verify: layers [%lld, %lld) %s\n", (long long) lb_, (long long) (le_ < 0 ? g_->n_layers : le_),
                     off ? "have experts out of VRAM (a prompt loan, a shrink or a swap): the doorbell graph runs the windows"
                         : "are 100% VRAM resident again: the zero-doorbell graph");
    }
}

bool Verifier::capture(int T, std::string& err) {
    const auto cap_t0 = std::chrono::steady_clock::now();
    cudaGraphExec_t& exec_t = ar_off_ ? exec_nr_[sel_variant()][T] : exec_[sel_variant()][T];
    if (exec_t != nullptr) return true;
    {   // said before the capture: a process that exits inside it (#1275: Windows, 313 MiB free) leaves this line as the trace
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
            std::fprintf(stderr, "strata verify: capturing the %d-token window (%zu MiB of VRAM free)\n", T, free_b >> 20);
        else
            (void) cudaGetLastError();
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    // #5636: an error an earlier unchecked call left in the thread's slot is said and cleared here; otherwise the first launch check of the capture
    // (copy_i32_from_mapped: "invalid argument" on sm_70 / sm_75) reads it and ends the engine as if that launch had failed
    (void) strata::core::take_pending_cuda_error("the verify window's capture");
#endif
    if (!ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)) return false;
    (void) strata::core::take_pending_cuda_error("verify_capture");
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    prio_forks_.clear();
    prio_tails_.clear();
#endif
    std::string rerr;
    bool bitplane = false, hc_folded = false;
    uint8_t hc_input = 0;
    auto wide = strata::kernels::q6_head_reduce::WideRoute::other;
    const bool ab_decode_probe = env_opt_bool("STRATA_AB_DECODE_PROBE") == 1;
    const char* wide_flag = ab_decode_probe ? std::getenv("STRATA_RDNA3_Q6K_HEAD_WIDE") : nullptr;
    const bool observe_wide = wide_flag && wide_flag[0] >= '0' && wide_flag[0] <= '2' && !wide_flag[1];
    uint8_t page_wave = 0;
    const char* page_flag = ab_decode_probe ? std::getenv("STRATA_VERIFY_QSA_PAGE_WAVE") : nullptr;
    const bool observe_page = page_flag && (page_flag[0] == '0' || page_flag[0] == '1') && !page_flag[1];
    uint8_t wide_masks = 0;
    const bool observe_masks = ab_decode_probe &&
                               strata::kernels::qsa_verify_masks_mode(std::getenv("STRATA_VERIFY_QSA_WIDE_MASKS")) >= 0;
    uint8_t screen = 0;
    VerifySelfCommitCapture commit_mode;
    const bool observe_screen = ab_decode_probe && strata::kernels::head_screen_2bit_enabled();
    const bool ok = record_window(T, cs_, bitplane, rerr, &hc_folded, &hc_input,
                                  observe_wide ? &wide : nullptr, observe_page ? &page_wave : nullptr,
                                  observe_masks ? &wide_masks : nullptr, observe_screen ? &screen : nullptr, &commit_mode);
    if (observe_screen && !screen) screen = kHeadScreenProbeFallback;
    if (observe_masks && !wide_masks) wide_masks = kQsaWideMasksProbeFallback;
    if (observe_wide && wide == strata::kernels::q6_head_reduce::WideRoute::other)
        wide = strata::kernels::q6_head_reduce::WideRoute::probe_fallback;
    if (observe_page && !page_wave)
        page_wave = kQsaPageWaveProbeFallback;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        err = rerr;
        return false;
    }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("verify: end capture: ") + cudaGetErrorString(ce);
        return false;
    }
#if defined(STRATA_USE_HIP)
    if (const char* vn = std::getenv("STRATA_VERIFY_NODES"); vn != nullptr) {
        const int verify_nodes_mode = verify_helper_parse_int(vn, 0) >= 2 ? 2 : 1;
        size_t nn = 0;
        if (hipGraphGetNodes(graph, nullptr, &nn) != hipSuccess) { (void) hipGetLastError(); nn = 0; }
        std::vector<hipGraphNode_t> nodes(nn);
        if (nn > 0 && hipGraphGetNodes(graph, nodes.data(), &nn) != hipSuccess) { (void) hipGetLastError(); nodes.clear(); nn = 0; }
        nodes.resize(nn);
        std::map<std::string, int> kinds;
        std::string seq;
        size_t shown = 0;
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty{};
            if (hipGraphNodeGetType(nd, &ty) != hipSuccess) { (void) hipGetLastError(); continue; }
            std::string name;
            if (ty == hipGraphNodeTypeKernel) {
                hipKernelNodeParams kp{};
                if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
#if defined(_WIN32)
                    using Fn_hipKernelNameRefByPtr = const char* (*)(const void*, hipStream_t);
                    static auto p_hipKernelNameRefByPtr = reinterpret_cast<Fn_hipKernelNameRefByPtr>(
                        GetProcAddress(GetModuleHandleA("amdhip64_7.dll"), "hipKernelNameRefByPtr"));
                    const char* fn = p_hipKernelNameRefByPtr ? p_hipKernelNameRefByPtr(kp.func, nullptr) : nullptr;
#else
                    const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
#endif
                    if (fn != nullptr) name = fn;
                }
                if (name.empty()) name = "type" + std::to_string((int) ty);
            } else if (ty == hipGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == hipGraphNodeTypeMemset) name = "memset";
            else name = "type" + std::to_string((int) ty);
            ++kinds[name];
            if (verify_nodes_mode >= 2 && shown++ < 400) seq += "\n  " + name.substr(0, 110);
        }
        std::vector<std::pair<int, std::string>> v;
        v.reserve(kinds.size());
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 80; ++i) std::fprintf(stderr, "\n %4d x %.110s", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n%s\n", seq.c_str());
    }
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)   // a CUDA debug listing (node types, kernel names)
    if (std::getenv("STRATA_VERIFY_NODES") != nullptr) {   // what the window graph holds
        size_t nn = 0;
        if (cudaGraphGetNodes(graph, nullptr, &nn) != cudaSuccess) { (void) cudaGetLastError(); nn = 0; }
        std::vector<cudaGraphNode_t> nodes(nn);
        if (nn > 0 && cudaGraphGetNodes(graph, nodes.data(), &nn) != cudaSuccess) { (void) cudaGetLastError(); nodes.clear(); nn = 0; }
        nodes.resize(nn);
        std::map<std::string, int> kinds;
        for (cudaGraphNode_t nd : nodes) {
            cudaGraphNodeType ty{};
            if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            std::string name = "type" + std::to_string((int) ty);
            if (ty == cudaGraphNodeTypeKernel) {
                cudaKernelNodeParams kp{};
                if (cudaGraphKernelNodeGetParams(nd, &kp) == cudaSuccess) {
#if CUDART_VERSION >= 12030   // cudaFuncGetName arrived in CUDA 12.3
                    const char* fn = nullptr;
                    if (cudaFuncGetName(&fn, kp.func) == cudaSuccess && fn) name = fn;
#endif
                }
            } else if (ty == cudaGraphNodeTypeMemcpy) name = "memcpy";
            else if (ty == cudaGraphNodeTypeMemset) name = "memset";
            ++kinds[name];
        }
        std::vector<std::pair<int, std::string>> v;
        v.reserve(kinds.size());
        for (auto& [k2, c] : kinds) v.push_back({c, k2});
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "strata verify: the %d-token window graph has %zu nodes:", T, nn);
        for (size_t i = 0; i < v.size() && i < 40; ++i) std::fprintf(stderr, " %d x %.60s;", v[i].first, v[i].second.c_str());
        std::fprintf(stderr, "\n");
#if CUDART_VERSION >= 12030   // the programmatic (PDL) edges: CUDA allows them only from a kernel node to a kernel node
        size_t ne = 0;
#if CUDART_VERSION >= 13000
        if (cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &ne) != cudaSuccess) { (void) cudaGetLastError(); ne = 0; }
#else
        if (cudaGraphGetEdges_v2(graph, nullptr, nullptr, nullptr, &ne) != cudaSuccess) { (void) cudaGetLastError(); ne = 0; }
#endif
        std::vector<cudaGraphNode_t> from(ne), to(ne);
        std::vector<cudaGraphEdgeData> ed(ne);
#if CUDART_VERSION >= 13000
        const cudaError_t ge = cudaGraphGetEdges(graph, from.data(), to.data(), ed.data(), &ne);
#else
        const cudaError_t ge = cudaGraphGetEdges_v2(graph, from.data(), to.data(), ed.data(), &ne);
#endif
        size_t prog = 0, bad = 0;
        for (size_t i = 0; ge == cudaSuccess && i < ne; ++i) {
            if (ed[i].type != cudaGraphDependencyTypeProgrammatic) continue;
            ++prog;
            cudaGraphNodeType ta, tb2;
            if (cudaGraphNodeGetType(from[i], &ta) != cudaSuccess || cudaGraphNodeGetType(to[i], &tb2) != cudaSuccess ||
                ta != cudaGraphNodeTypeKernel || tb2 != cudaGraphNodeTypeKernel)
                ++bad;
        }
        if (ge != cudaSuccess) cudaGetLastError();
        std::fprintf(stderr, "strata verify: %zu edges, %zu programmatic (PDL), %zu of them not kernel to kernel%s\n", ne,
                     prog, bad, ge != cudaSuccess ? " (the edge query failed)" : "");
#endif
    }
#endif
    unsigned long long iflags = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (graph_prio_on()) {   // STRATA_GRAPH_PRIO: the nodes run at their own (captured or repaired) priorities
        apply_node_priorities(graph, T);
        iflags = cudaGraphInstantiateFlagUseNodePriority;
    }
#endif
#if defined(STRATA_USE_HIP)
    if (env_on("STRATA_LAUNCH_PROBE")) {   // how many nodes (about one AQL packet each) the window graph holds
        size_t nn = 0, nk = 0;
        if (hipGraphGetNodes(graph, nullptr, &nn) != hipSuccess) { (void) hipGetLastError(); nn = 0; }
        std::vector<hipGraphNode_t> nodes(nn);
        if (nn > 0 && hipGraphGetNodes(graph, nodes.data(), &nn) != hipSuccess) { (void) hipGetLastError(); nodes.clear(); nn = 0; }
        nodes.resize(nn);
        for (hipGraphNode_t nd : nodes) {
            hipGraphNodeType ty{};
            if (hipGraphNodeGetType(nd, &ty) == hipSuccess && ty == hipGraphNodeTypeKernel) ++nk;
        }
        std::fprintf(stderr, "strata tdr-probe: the %d-token window graph has %zu nodes, %zu of them kernels\n", T, nn, nk);
    }
#endif
    const bool made = instantiate_evicting(exec_t, graph, {}, "verify: instantiate: ", err, T, iflags);
    cudaGraphDestroy(graph);
    if (!made) return false;
    replay_heads_.remember(exec_t, bitplane, hc_folded, hc_input, wide, page_wave, wide_masks, screen, commit_mode);
    const cudaError_t ue = cudaGraphUpload(exec_t, cs_);
    const cudaError_t us = (ue == cudaSuccess) ? verify_helper_sync_stream(cs_) : ue;
    std::fprintf(stderr, "strata verify: captured the %d-token window (upload %s, sync %s) in %.1f ms\n", T,
                 cudaGetErrorString(ue), cudaGetErrorString(us),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cap_t0).count());
    // The upload only warms the graph; the first launch does it otherwise. A failed one (out of memory on a full card)
    // must not stay pending: the next kernel wrapper's cudaGetLastError would read it and end the engine (#3702).
    if (ue != cudaSuccess || us != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr, "strata verify: the %d-token window's upload was skipped (the first launch does it)\n", T);
    }
    return true;
}

bool Verifier::capture_commit(std::string& err) {
    if (commit_exec_ != nullptr) return true;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const QsaShapes s = shapes_of(g);
    const int64_t C = g.ssm_conv_channels, HV = g.ssm_v_heads, ID = g.idx_key_dim, MT = max_t_;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t TS = (s.idx_block - 1) * ID;
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    if (!ensure_alesha_scratch(ss_, max_t_, alesha_a_prelude_, alesha_s_prev_, err)) return false;
    (void) strata::core::take_pending_cuda_error("verify_capture");
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err = "verify: begin commit capture failed";
        return false;
    }
    bool ok = true;
    try {
        copy_i32_from_mapped(commit_, m_commit_, verify_commit_word_count(MT, ple_history_log_), cs_);
        int64_t qsa_index = 0, gdn_index = 0;
        for (int64_t l = 0; l < lb_; ++l) (is_qsa_layer(g, l) ? qsa_index : gdn_index) += 1;
        // engine-latency (STRATA_COMMIT_BATCH, default on; =0 keeps the per-layer loop): every GDN layer's conv history and
        // state in two launches instead of two per layer (~70 graph nodes fewer; the same arithmetic per layer, bitwise).
        // The commit runs between a window and the draft round, which on HIP waits for it.
        const bool commit_batch = env_default_on("STRATA_COMMIT_BATCH");
        bool gdn_batched = false;
        if (commit_batch) {
            int64_t n_gdn = 0;
            bool norms_ok = true;   // the per-layer loop checks each layer's ssm_norm.weight: keep that check
            for (int64_t l = lb_; l < le_ && norms_ok; ++l)
                if (!is_qsa_layer(g, l)) {
                    ++n_gdn;
                    norms_ok = need(LayerView(*wt_, l), "ssm_norm.weight", err) != nullptr;
                }
            if (!norms_ok) ok = false;
            else if (n_gdn > 0)
                gdn_batched = gdn_commit_layers(
                    ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats, (int64_t) gdn_floats,
                    (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size, qkv_L_ + (size_t) gdn_index * MT * C,
                    MT * C, h_L_ + (size_t) gdn_index * MT * C, MT * C, gate_L_ + (size_t) gdn_index * MT * HV,
                    beta_L_ + (size_t) gdn_index * MT * HV, MT * HV, (int) C, (int) g.ssm_k_heads, (int) HV, (int) MT,
                    (int) n_gdn, commit_, cs_,
                    gdn_commit_log_ ? gdn_commit_log_ + (size_t) gdn_index * MT * gdn_commit_log::stride((int) HV) : nullptr,
                    &gdn_commit_log_used_);
        }
        // the QSA layers' tail restore + indexer append, one launch for all of them (one block per layer)
        bool qsa_batched = false;
        if (commit_batch && ok && !g_no_batch_kv) {
            QsaIndexerLayers il;
            int nq = 0;
            int64_t mc = -1;
            bool fits = true;
            for (int64_t l = lb_, qi = qsa_index; l < le_ && fits; ++l) {
                if (!is_qsa_layer(g, l)) continue;
                const WeightRef* wikn = need(LayerView(*wt_, l), "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; fits = false; break; }
                const QsaState& st = ss.qsa_states[qi];
                if (nq >= QsaIndexerLayers::kMax || (mc >= 0 && st.max_cells != mc)) { fits = false; break; }
                mc = st.max_cells;
                il.gamma[nq] = (const float*) wikn->data;
                il.tail_src[nq] = tail_snap_ + (size_t) qi * TS;
                il.tail[nq] = st.idx_tail; il.dead[nq] = st.idx_dead; il.pooled[nq] = st.idx_pooled;
                il.block_pos[nq] = st.idx_block_pos;
                ++nq;
                ++qi;
            }
            if (ok && fits && nq > 0) {
                native_qsa_indexer_append_steps_layers(idx_raw_L_ + (size_t) qsa_index * MT * ID, MT * ID, commit_ + 2, 1,
                                                       (int) MT, 0, EPS, il, nq, s, mc, rope_scaling(), cs_);
                qsa_batched = true;
            }
        }
        for (int64_t l = lb_; l < le_ && ok; ++l) {
            const LayerView v(*wt_, l);
            if (is_qsa_layer(g, l) && qsa_batched) {
                ++qsa_index;
            } else if (!is_qsa_layer(g, l) && gdn_batched) {
                ++gdn_index;
            } else if (!is_qsa_layer(g, l)) {
                if (MT > kVerifyMaxT) {   // gdn_step_norm_multi takes kVerifyMaxT tokens; gdn_commit_layers takes more
                    err = "verify commit: windows past " + std::to_string(kVerifyMaxT) + " tokens (--lookup-max-t) need "
                          "the batched GDN commit (unset STRATA_COMMIT_BATCH=0, STRATA_GDN_SPLIT, STRATA_GDN_COMMIT_SPLIT=0)";
                    ok = false;
                    break;
                }
                const WeightRef* wnm = need(v, "ssm_norm.weight", err);
                if (!wnm) { ok = false; break; }
                float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
                float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                const float* qkv = qkv_L_ + (size_t) gdn_index * MT * C;
                gdn_conv_commit(conv, qkv, (int) C, commit_, cs_);
                gdn_step_norm_multi(state, h_L_ + (size_t) gdn_index * MT * C, (int) C, gate_L_ + (size_t) gdn_index * MT * HV,
                                    beta_L_ + (size_t) gdn_index * MT * HV, z_, (const float*) wnm->data, EPS, y_dummy_,
                                    (int) g.ssm_k_heads, (int) HV, (int) MT, commit_, cs_,
                                    (int) MT);   // S26: t_out_begin = MT - the replay's outputs (y_dummy_) are never read
                ++gdn_index;
            } else {
                const QsaState& st = ss.qsa_states[qsa_index];
                const WeightRef* wikn = need(v, "indexer.k_norm.weight", err);
                if (!wikn) { ok = false; break; }
                copy_from_mapped(st.idx_tail, tail_snap_ + (size_t) qsa_index * TS, TS, cs_);
                const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                if (!g_no_batch_kv) {
                    native_qsa_indexer_append_steps(idx_raw_L_ + (size_t) qsa_index * MT * ID, commit_ + 2, 1, (int) MT, 0,
                                                    (const float*) wikn->data, EPS, ib, s, st.max_cells, rope_scaling(), cs_);
                } else {
                    for (int64_t t = 0; t < MT; ++t)
                        native_qsa_indexer_append(idx_raw_L_ + (size_t) (qsa_index * MT + t) * ID, commit_ + 2 + t, 0,
                                                  (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                  rope_scaling(), cs_);
                }
                ++qsa_index;
            }
        }
        if (ok && ss.ple.ready() && ple_stage()) {
            if (ple_history_log_)
                ple_history_restore(ss.ple.hist, hist_snap_, commit_, commit_ + verify_commit_window_index(MT), cs_);
            else
                copy_indexed(ss.ple.hist, hist_snap_, HS, commit_ + 1, HS, cs_);
        }
    } catch (const std::exception& e) {
        err = std::string("verify commit: ") + e.what();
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
        err = std::string("verify: commit capture: ") + cudaGetErrorString(ce);
        return false;
    }
    // (through the same path as the window graphs: on a full card it frees older batch layouts and retries, and the error
    // it reports is the instantiate's own)
    const bool made = instantiate_evicting(commit_exec_, graph, {}, "verify: commit instantiate: ", err, 0);
    cudaGraphDestroy(graph);
    return made;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        stage_verify_rope_positions(h_pos_, max_t_, t, g.n_head, g.n_head_kv, g.idx_q_heads, (int32_t) (pos0 + t));
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    // the overlapped split: the next stage's graph is launched after this, and must see THIS window's raise
    if (hflag_out_h_ != nullptr) *(volatile uint32_t*) hflag_out_h_ = 0;
    if (herr_h_ != nullptr) *(volatile uint32_t*) herr_h_ = 0;
    if (hdrop_h_ != nullptr) *(volatile uint32_t*) hdrop_h_ = (g_test_drop > 0 && windows + 1 == g_test_drop) ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
    last_t_ = T;
    if (rs_on_ && T >= 1 && T <= strata::kernels::kVerifyLongT) ++rs_win_[T];
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

void Verifier::collect_profile() {
    if (prof_ == nullptr || prof_h_.empty()) return;
    if (cudaMemcpyAsync(prof_h_.data(), prof_, prof_h_.size() * sizeof(unsigned long long),
                        cudaMemcpyDeviceToHost, cs_) == cudaSuccess &&
        verify_helper_sync_stream(cs_) == cudaSuccess) {
        accumulate_profile(prof_h_.data());
    }
}

void Verifier::accumulate_profile(const unsigned long long* stamps) {
    double before[2][kProfPer];
    std::memcpy(before, prof_sum_, sizeof before);
    accumulate_profile_inner(stamps);
    if (last_t_ >= 1 && last_t_ <= strata::kernels::kVerifyLongT) {
        for (int k = 0; k < 2; ++k)
            for (int i = 0; i < kProfPer; ++i) prof_t_sum_[last_t_][k][i] += prof_sum_[k][i] - before[k][i];
        ++prof_t_win_[last_t_];
    }
}

void Verifier::accumulate_profile_inner(const unsigned long long* stamps) {
    const ModelGeometry& g = *g_;
    const int64_t L = g.n_layers;
    auto at = [&](int64_t l, int i) { return stamps[(size_t) (l * kProfPer + i)]; };
    // D8: the derived columns below read stamps the hc-read kernels write themselves or the next
    // layer's first.  A slot no kernel stamped is 0 and its unsigned difference wrapped to ~1e19 ns -
    // which is why (gap)/head/hc0 printed ~1e14 ms per window.  A missing or out-of-order stamp now
    // contributes nothing.
    const auto gap = [](unsigned long long to, unsigned long long from) {
        return (from != 0 && to != 0 && to >= from) ? (double) (to - from) : 0.0;
    };
    // only this stage's layers [lb_, le_) are ever stamped (a layer split); the head only on the last stage
    for (int64_t l = lb_; l < le_; ++l) {
        const int kind = is_qsa_layer(g, l) ? 1 : 0;
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            prof_sum_[kind][i] += (double) (x - prev);
            prev = x;
        }
        {   // the FFN-side read split like hc-read0: norm 30, down 31, up 32; what is left of 17 is the router, plan, doorbell
            const double n1 = gap(at(l, 30), at(l, 16)), d1 = gap(at(l, 31), at(l, 30)), u1 = gap(at(l, 32), at(l, 31));
            if (n1 > 0 && d1 > 0 && u1 > 0) {
                prof_sum_[kind][30] += n1;
                prof_sum_[kind][31] += d1;
                prof_sum_[kind][32] += u1;
                prof_sum_[kind][17] -= gap(at(l, 32), at(l, 16));
            }
            const double rt = gap(at(l, 33), at(l, 32));   // of what is left of 17: the projection + top-k
            if (u1 > 0 && rt > 0) { prof_sum_[kind][33] += rt; prof_sum_[kind][17] -= rt; }
        }
        if (l + 1 < le_) prof_sum_[kind][25] += gap(at(l + 1, 0), at(l, 24));
        const double dn = gap(at(l, 27), at(l, 0)), dd = gap(at(l, 28), at(l, 27)), du = gap(at(l, 1), at(l, 28));
        if (dn > 0 && dd > 0 && du > 0) {   // the split exists: show it split, not twice
            prof_sum_[kind][27] += dn;      // hc-read0: norm
            prof_sum_[kind][28] += dd;      //           down
            prof_sum_[kind][29] += du;      //           up (through both halves, as before)
            prof_sum_[kind][1] -= gap(at(l, 1), at(l, 0));   // (hc-read0 shown split)
        }
    }
    if (le_ == L) prof_sum_[0][26] += gap(at(L, 1), at(L, 0));
    ++prof_windows_;
}

// 0.1.43 (STRATA_ADAPT_OVERLAP): hold the host until the adaptive tier's copies up to `layer` have landed.  The wait
// is a spin on an atomic the copy stream's host functions raise (no driver call here); 20 s is the window's own limit.
bool Verifier::adapt_gate_wait(int32_t layer, std::string& err) {
    const Clock::time_point t0 = Clock::now();
    uint32_t spins = 0;
    // each tier's counter climbs to the last layer it swaps this round, so an all-layers wait asks for that layer
    const AdaptGate& ag = *adapt_gate_;
    const int32_t want = (std::min)(layer, ag.last), want_peer = (std::min)(layer, ag.peer_last);
    const bool wait_main = ag.last >= 0 && ((size_t) layer >= ag.has.size() || ag.has[(size_t) layer] != 0);
    const bool wait_peer = ag.peer_last >= 0 && ((size_t) layer >= ag.peer_has.size() || ag.peer_has[(size_t) layer] != 0);
    bool announced = false;   // the watchdog's label is set only once the wait really starts: no cost when the copies landed
    while ((wait_main && ag.reached() < want) || (wait_peer && ag.peer_reached() < want_peer)) {
        if (!announced) {
            progress_at("verify window: waiting for the adaptive tier's copies of layer", layer);
            announced = true;
        }
        strata_cpu_pause();
        if ((++spins & 1023u) != 0) continue;
        if (Clock::now() - t0 > std::chrono::seconds(20)) {
            // the release drains the window's own streams, never the tier's copy stream: say so, and hand out the
            // gate's words and this window's GPU breadcrumbs (STRATA_VERIFY_TRACE) - the last landed layer is the
            // exact place the stream stopped, which the released window's error line alone never told (#2188's class)
            const int32_t reach = adapt_gate_->reached(), land = adapt_gate_->landed.load();
            const int32_t hl = adapt_gate_->hland != nullptr ? *adapt_gate_->hland : -2;
            if (g_trace) trace_ev("GATE-TIMEOUT", -1, layer, reach);
            std::fprintf(stderr, "strata verify: the adaptive gate waited %lld ms for layer %d: reached %d "
                                 "(atomic %d, copy signal %d) - the tier's copy stream was not drained by the release\n",
                         (long long) ms_since(t0), (int) layer, (int) reach, (int) land, (int) hl);
            if (g_trace) trace_dump(stderr);
            err = "verify: the adaptive tier's copies for layer " + std::to_string(layer) + " never landed" +
                  released_note(release_gpu_waits(5000)) +
                  " (the copy stream itself is not drained: reached " + std::to_string(reach) + " of " +
                  std::to_string(layer) + ", STRATA_VERIFY_TRACE=1 prints where the stream stopped)";
            std::fflush(stderr);
            return false;
        }
    }
    ms_gate += ms_since(t0);
    return true;
}

bool Verifier::handoff_failed(std::string& err) const {
    if (herr_h_ == nullptr || *(const volatile uint32_t*) herr_h_ == 0) return false;
    err = "verify: layer split: the hand-off into layer " + std::to_string(lb_) + " did not arrive within " +
          std::to_string(g_split_wait_ns / 1000000ull) + " ms (STRATA_SPLIT_WAIT_MS); the window was not used. "
          "STRATA_SPLIT_OVERLAP=0 runs the serial order";
    trace_ev("HANDOFF-TIMEOUT", -1, lb_, (int64_t) (g_split_wait_ns / 1000000ull));
    return true;
}

bool Verifier::chain_overlap() const {
    return next_ != nullptr && hflag_out_h_ != nullptr && hflag_out_d_ != nullptr && hcount_d_ != nullptr &&
           next_->hflag_in_h_ == hflag_out_h_ && next_->device_ != device_ && !next_->ple_stage();
}

bool Verifier::prelaunch(int T, const int32_t* tokens, int64_t pos0, VerifyPrelaunchGate& gate, std::string& err) {
    const OnDevice on_device(device_);
    prelaunched_ = 0;
    if (T < 1 || T > max_t_) { err = "verify: prelaunch window size out of range"; return false; }
    const int variant = verify_select_variant(pos0, T, cap_, false);  // split prelaunch never uses the dense variant
    cudaGraphExec_t exec_t = ar_off_ ? exec_nr_[variant][T] : exec_[variant][T];   // #871: the variant the previous stage refreshed
    if (exec_t == nullptr) { err = "verify: prelaunch before the window was captured"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU (#267); restart the engine"; return false; }
    if (pos0 + T > ss_->qsa_states[ss_->qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    sel_dense_ = variant == 2;
    sel_long_ = variant == 1;
    const Clock::time_point t0 = Clock::now();
    const bool rs_counted = rs_on_ && T >= 1 && T <= strata::kernels::kVerifyLongT;
    stage_inputs(T, tokens, pos0);
    auto rollback_stage = [&] {
        staged_ = false;
        if (rs_counted && rs_win_[T] > 0) --rs_win_[T];
    };
    if (trace_h_ != nullptr && trace_n_ > 0) std::memset(trace_h_, 0, (size_t) trace_n_ * 8);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    trace_ev("WINDOW-PRE", -1, -1, pos0 * 16 + T);
    ms_host += ms_since(t0);
    if (h_bal_ != nullptr && !bal_p_.empty()) std::memset(h_bal_, 0, bal_p_.size() * 4 * 8);   // this window's stamps only
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // 0.1.43: the same gate run() applies before it launches (the adaptive tier's copies land first)
    if (adapt_gate_ != nullptr && adapt_gate_->active.load(std::memory_order_acquire) && ar_on() &&
        !adapt_gate_wait((int32_t) g_->n_layers, err)) { rollback_stage(); return false; }
    if (!gate.arm()) { rollback_stage(); err = "verify: parent cancelled split prelaunch"; return false; }
    strata::dispatch::Stats::get().graph_launch(T, ar_on() ? 0 : 1);
    const cudaError_t le = cudaGraphLaunch(exec_t, cs_);
    trace_ev("LAUNCHED", -1, -1, (int64_t) le);
    if (le != cudaSuccess) {
        (void) cudaGetLastError();
        rollback_stage();
        (void) gate.cancel();   // submission was rejected, no wait to drain
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
#if defined(_WIN32)
    (void) cudaStreamQuery(cs_);
#endif
    prelaunched_ = T;
    return true;
}

