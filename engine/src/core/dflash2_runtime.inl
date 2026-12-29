// src/core/dflash2_runtime.inl - included inside namespace strata::core by dflash2.cpp.

// The part of a context update after the activations are quantized: per layer the keys and values (projection, k-norm, rope, ring write).  Also what a ring
// rebuild runs over logged rows: `xq` / `xd` are then the log's codes and scales, `pos` the rows' positions (device), rt_ctx_ their rope table.
bool Dflash2Drafter::record_kv(int n, cudaStream_t cs, const uint8_t* xq, const float* xd, const int32_t* pos, std::string& err) {
    using namespace kernels;
    const auto* cb = CtxBatch::ensure_ptrs(ctx_batch_, *this, err);
    if (!cb) return false;
    const bool publish_once = N_ == 2048 && (fork_ || swift_context_grid_enabled());
    for (int l = 0; l < L_; ++l) {
        const auto& lp = cb->layers[l];
        CtxBatch::gemm2(lp.k_proj, lp.v_proj, kc_, vc_, n, cs, xq, xd);
        stamp("gemm:kp");
        // A forked attention may already be reading tag_ after layer 0's
        // event. Later context layers publish K/V only, never rewrite the
        // same position tag concurrently with an earlier attention reader.
        const bool first_tag = l == 0 || !publish_once;
        df2_kv_ring(kc_, vc_, lp.k_norm, pos, rt_ctx_, kring_[l], vring_[l], kRing, n, NKV_, eps_, cs, first_tag ? tag_ : nullptr, d_meta_ + 18);
        stamp("df2_kv_ring");
        if (fork_) {
            const cudaError_t ev_err = cudaEventRecord(ev_ctx_[l], cs);
            if (ev_err != cudaSuccess) {
                err = std::string("dflash2: ctx event record: ") + cudaGetErrorString(ev_err);
                return false;
            }
        }
    }
    return true;
}

bool Dflash2Drafter::record_context(const float* taps, int n, cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    if (skip_part("ctx")) return true;
    const auto* cb = CtxBatch::ensure_ptrs(ctx_batch_, *this, err);
    if (!cb) return false;
    const int tap_n = (int) taps_.size() * N_;
    if (rope) df2_rope_table_inv(d_meta_ + 0, n, rope_inv_, rt_ctx_, cs);
    stamp("df2_rope_table");
    df2_quant_rows(taps, tap_n, n, xqc_, xdc_, cs);
    stamp("df2_quant_rows");
    CtxBatch::gemm1(cb->fc, fcy_, n, cs, xqc_, xdc_);
    stamp("gemm:fc");
    df2_rms_quant(fcy_, cb->hidden_norm, nullptr, n, N_, eps_, xqc_, xdc_, cs);
    stamp("df2_rms_quant");
    if (log_on_ && n > 0) {   // the ring log: these codes and scales are all the K/V of the five layers are made from (see begin_request)
        const cudaError_t e1 = df2_memcpy_async_nz(h_logq_, xqc_, (size_t) n * N_, cudaMemcpyDeviceToHost, cs);
        const cudaError_t e2 = (e1 == cudaSuccess)
            ? df2_memcpy_async_nz(h_logd_, xdc_, (size_t) n * (N_ / 32) * 4, cudaMemcpyDeviceToHost, cs)
            : e1;
        if (e2 != cudaSuccess) {
            err = std::string("dflash2: context log transfer: ") + cudaGetErrorString(e2);
            return false;
        }
    }
    return record_kv(n, cs, xqc_, xdc_, d_meta_ + 0, err);
}

bool Dflash2Drafter::record_block(cudaStream_t cs, std::string& err, bool rope) {
    using namespace kernels;
    const auto* cb = CtxBatch::ensure_ptrs(ctx_batch_, *this, err);
    if (!cb) return false;
    // One lookup per block, not one per operator per layer.
    const char* const omitted = std::getenv("STRATA_DF2_SKIP");
    static const bool skip_tiny = omitted && *omitted && std::strstr(omitted, "tiny");
    static const bool skip_small = omitted && *omitted && std::strstr(omitted, "small");
    static const bool skip_qkvo = omitted && *omitted && std::strstr(omitted, "qkvo");
    static const bool skip_attn = omitted && *omitted && std::strstr(omitted, "attn");
    static const bool skip_mlp = omitted && *omitted && std::strstr(omitted, "mlp");
    const bool tiny = !skip_tiny, small = !skip_small, qkvo = !skip_qkvo;
    const bool attention = !skip_attn, mlp = !skip_mlp;
    const bool causal = [] {
        const char* mode_env = std::getenv("STRATA_DF2_ATTN_MODE");
        return dflash2_causal_attention(mode_env ? mode_env : "", kGeometryName);
    }();
    const bool complete = L_ > 0 && !(omitted && *omitted);
    const bool dump_on = std::getenv("STRATA_DF2_DUMP") != nullptr;
    const bool prefix_ok = prefix_mode_ >= 0 && complete && !prof_ && !df2_hip_graph_disabled() && !dump_on;
    const auto admitted = df2_causal_prefix(prefix_mode_ >= 0, causal, prefix_ok, N_, ndraft_);
    const Df2CausalPrefix prefix = prefix_mode_ == 1 ? admitted : Df2CausalPrefix{};
    prefix_queued_ = admitted.final_begin ? (uint8_t) (prefix_mode_ + 1) : 0;
    const int B = kRows;
    const int offset = df2_selector_offset(reuse_selector_, complete, N_, cb->sel_hidden_proj.cols, ndraft_);
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
    const bool final_eligible = final_writes_mode_ >= 0 && complete && !prof_ && standard_embed_ && native_embed() &&
        !dump_on && kernels::cpu::is_swift_iq3_xxs(kernels::cpu::expert_layout(), kCompiledGeometry);
    const bool final_writes = final_eligible && final_writes_mode_ == 1;
    final_writes_queued_ = final_writes_probe_ && final_eligible ? (!final_writes ? 1 : offset ? 3 : 2) : 0;
#endif
    if (rope) df2_rope_table_inv(d_meta_ + 8, B, rope_inv_, rt_blk_, cs);
    stamp("df2_rope_table");
    // Plasm's cached mask embedding, scoped to this round: gather the
    // anchor + ONE model-supplied mask. Restore every raw residual, RMS
    // and quantized row before the first position-dependent operation.
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
    const bool mask_eligible = mask_mode_ >= 0 && standard_embed_ && complete && !prof_ &&
                               N_ == 2048 && B == 8 && native_embed() && !dump_on;
    const bool mask = mask_eligible && mask_mode_ == 1;
    mask_queued_ = mask_probe_ ? (!mask_eligible ? 3 : mask ? 2 : 1) : 0;
    if (mask) {
        embed_(d_meta_ + 24, 2, h_, cs);
        df2_mask_rms_quant(h_, cb->layers[0].input_layernorm, xn_, eps_, xqp_, xdp_, cs);
    } else
#endif
    {
        embed_(d_meta_ + 24, B, h_, cs);
        stamp("embed_");
        df2_rms_quant(h_, cb->layers[0].input_layernorm, xn_, B, N_, eps_, xqp_, xdp_, cs);
    }
    stamp("df2_rms_quant");
    const int dyn_cols = 4 * (N_ / group_);   // Flash-Next: 640, Qwen4: 512
    const int dyn_half = dyn_cols / 2;        // Flash-Next: 320, Qwen4: 256
    for (int l = 0; l < L_; ++l) {
        const auto& lp = cb->layers[l];
        if (tiny) CtxBatch::gemm1(lp.akp, dyn_, B, cs, xqp_, xdp_);
        stamp("gemm:akp");
        if (small) df2_conv_quant(xn_, dyn_, dyn_cols, lp.base_a, B, N_, group_, xqp_, xdp_, cs);
        stamp("df2_conv_quant");
        if (qkvo) CtxBatch::gemm3(lp.q_proj, lp.k_proj, lp.v_proj, q_, k_, v_, B, cs, xqp_, xdp_);
        stamp("gemm:qp");
        if (small) df2_norm_rope_qk(q_, k_, lp.q_norm, lp.k_norm, rt_blk_, qn_, kblk_, B, NH_, NKV_, eps_, cs);
        stamp("df2_norm_rope_qk");
        if (fork_) cudaStreamWaitEvent(cs, ev_ctx_[l], 0);   // the context update has written this layer's ring
        // The earlier layers need their full outputs: even a masked
        // future V can affect the last layer's 0*Inf/NaN PV behavior.
        // Only the *last* layer can leave dead outputs unwritten. Its Q/K/V
        // producers and all GEMM calls keep the original physical width.
        const bool last = l + 1 == L_;
        const int live = last ? prefix.active_rows : B;
        if (attention) df2_attention(qn_, kring_[l], vring_[l], kblk_, v_, d_meta_ + 17, kRing, window_, part_, xqp_, xdp_, cs, tag_, d_meta_ + 18, NH_, NKV_, causal, live);
        stamp("df2_attention");
        if (qkvo) CtxBatch::gemm1(lp.o_proj, o_, B, cs, xqp_, xdp_);
        stamp("gemm:o_proj");
        if (small) df2_conv_rms_quant(o_, dyn_ + dyn_half, dyn_cols, lp.base_a + 2 * N_, h_, lp.post_attention_layernorm, xn_, live, N_, group_, eps_, xqp_, xdp_, cs);
        stamp("df2_conv_rms_quant");
        if (tiny) CtxBatch::gemm1(lp.mkp, dyn_, B, cs, xqp_, xdp_);
        stamp("gemm:mkp");
        if (small) df2_conv_quant(xn_, dyn_, dyn_cols, lp.base_m, live, N_, group_, xqp_, xdp_, cs);
        stamp("df2_conv_quant");
        if (mlp) CtxBatch::gemm2(lp.gate_proj, lp.up_proj, gate_, up_, B, cs, xqp_, xdp_);
        stamp("gemm:gp");
        if (small) df2_swiglu_quant(gate_, up_, live, I_, xqp_, xdp_, cs);
        stamp("df2_swiglu_quant");
        if (mlp) CtxBatch::gemm1(lp.down_proj, mlp_, B, cs, xqp_, xdp_);
        stamp("gemm:mlp.down_proj");
        // the next layer's input norm, or after the last layer the final norm (-> fn_, the rows the head and the selector read)
        const float* next_gamma = last ? cb->final_norm : cb->layers[l + 1].input_layernorm;
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
        if (last && final_writes) {
            df2_swift_final_rms(mlp_, dyn_ + dyn_half, dyn_cols, lp.base_m + 2 * N_, h_, next_gamma, fn_,
                                prefix.final_rows(), prefix.final_begin, eps_, offset ? xqp_ : nullptr,
                                offset ? xdp_ : nullptr, cs);
        } else
#endif
        if (small) df2_conv_rms_quant(mlp_, dyn_ + dyn_half, dyn_cols, lp.base_m + 2 * N_, h_, next_gamma,
                                      last ? fn_ : xn_, last ? prefix.final_rows() : B, N_, group_, eps_, xqp_, xdp_, cs,
                                      last ? prefix.final_begin : 0);
        stamp("df2_conv_rms_quant");
    }
    native_quantize_q8_1(fn_ + N_, xq_, N_, ndraft_, cs);   // rows 1..7, the head's format
    // The last conv_rms_quant already produced both planar quant_block
    // outputs while writing fn_. Drop the anchor row for the selector.
    // df2_gemm may read eight columns; the allocated 5*N_*8 planes
    // cover the discarded ninth row too. The native head uses separate
    // xq_/xil_ bytes. The fork event still dominates both selector inputs.
    if (!offset) df2_quant_rows(fn_ + N_, N_, ndraft_, xqp_, xdp_, cs);
    const auto* sel_q = xqp_ + offset;
    const auto* sel_d = xdp_ + offset / 32;
    selector_queued_ = probe_selector_ ? (!complete ? 3 : offset ? 2 : 1) : 0;
    const bool hs_fork = fork_ && cs2_ != nullptr && ev_hs_[0] != nullptr && ev_hs_[1] != nullptr;   // the selector's projection beside the head, the top-k and their launches
    if (hs_fork) {
        cudaEventRecord(ev_hs_[0], cs);
        cudaStreamWaitEvent(cs2_, ev_hs_[0], 0);
        CtxBatch::gemm1(cb->sel_hidden_proj, hsel_, ndraft_, cs2_, sel_q, sel_d);
        cudaEventRecord(ev_hs_[1], cs2_);
    }
    if (!skip_part("head")) {
        if (head_screen_ != nullptr) {
            if (!kernels::head_screen_2bit_topk16(head_screen_, xq_, ndraft_, topval_, toptok_, cs)) {
                if (hs_fork) (void) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
                err = "dflash2: head_screen_2bit_topk16 failed";
                return false;
            }
            stamp("df2_head_screen_2bit");
            topk_queued_ = 0;
        } else {
            // the verify window's head kernel (interleaved activations, rows a warp by the card's table): bitwise native_mmvq's output, so the drafts are the same
            if (df2_env_flag("STRATA_DF2_HEAD_IL", true) && native_mmvq_il_supported(head_type_, ndraft_, (int) n_dvocab_)) {
                native_q8_1_interleave(xq_, xil_, N_, ndraft_, cs);
                native_mmvq_il(head_type_, head_w_, xq_, xil_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
            } else
                native_mmvq(head_type_, head_w_, xq_, logits_, N_, (int) n_dvocab_, ndraft_, cs);
            stamp("native_mmvq");
            const bool lane_winners = topk_lane_winners_ && complete;
            df2_topk(logits_, (int) n_dvocab_, dvocab_, ndraft_, topscratch_, topval_, toptok_, cs, lane_winners);
            topk_queued_ = topk_probe_ ? (!complete ? 3 : lane_winners ? 2 : 1) : 0;
            stamp("df2_topk");
        }
    }
    if (hs_fork) cudaStreamWaitEvent(cs, ev_hs_[1], 0);
    else CtxBatch::gemm1(cb->sel_hidden_proj, hsel_, ndraft_, cs, sel_q, sel_d);
    stamp("gemm:candidate_selector.hidden_projection");
    df2_select(hsel_, topval_, toptok_, cb->sel_pred_cb, cb->sel_succ_cb, rank_, ndraft_, d_meta_ + 16, out_tok_,
               out_prob_, cs, cb->sel_pred_q4);
    stamp("df2_select");
    return true;
}

bool Dflash2Drafter::capture(int n, const float* taps, std::string& err) {
    if (exec_[n] || df2_hip_graph_disabled()) return true;
    const bool fork_on = !prof_ && df2_env_flag("STRATA_DF2_FORK", false);
    if (fork_on && !ensure_fork_stream(err)) return false;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "dflash2: begin capture"; return false; }
    kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
    kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);   // the context rows' and the block rows' tables in one launch, before the branches split
    // the context update (fc, the keys and values) and the block's front run side by side: they meet before each layer's attention
    // measured: -0.3 ms a round on an RTX 3060, +0.0..0.7 on a Strix Halo (gfx1151), so the HIP builds keep one stream (STRATA_DF2_FORK=1 / 0 overrides)
    fork_ = fork_on;
    bool ok = true;
    if (fork_) {
        if (cudaEventRecord(ev_fork_, cs_) != cudaSuccess || cudaStreamWaitEvent(cs2_, ev_fork_, 0) != cudaSuccess) {
            err = "dflash2: capture fork event failed";
            ok = false;
        }
    }
    if (ok) ok = record_context(taps, n, fork_ ? cs2_ : cs_, err, false);
    if (fork_ && cudaEventRecord(ev_join_, cs2_) != cudaSuccess) {
        if (ok) err = "dflash2: capture join record failed";
        ok = false;
    }
    if (ok) ok = record_block(cs_, err, false);
    if (fork_ && cudaStreamWaitEvent(cs_, ev_join_, 0) != cudaSuccess) {
        if (ok) err = "dflash2: capture join wait failed";
        ok = false;
    }
    fork_ = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs_, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    const cudaError_t ie = ce == cudaSuccess ? cudaGraphInstantiate(&exec_[n], graph, 0) : ce;
    if (ie != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("dflash2: capture: ") + cudaGetErrorString(ie);
        return false;
    }
    cudaGraphDestroy(graph);
    const cudaError_t ue = cudaGraphUpload(exec_[n], cs_);
    const cudaError_t se = (ue == cudaSuccess) ? df2_stream_sync(cs_) : ue;
    if (se != cudaSuccess) {
        (void) cudaGraphExecDestroy(exec_[n]);
        exec_[n] = nullptr;
        err = std::string("dflash2: capture upload/sync: ") + cudaGetErrorString(se);
        return false;
    }
    mask_graph_[n] = mask_queued_;
    selector_graph_[n] = selector_queued_;
    topk_graph_[n] = topk_queued_;
    prefix_graph_[n] = prefix_queued_;
    final_writes_graph_[n] = final_writes_queued_;
    return true;
}

bool Dflash2Drafter::clone_alloc(const Dflash2Drafter& parent, std::string& err) {
    if (parent.blob_ == nullptr) { err = "dflash2: the parent drafter has no pack loaded"; return false; }
    device_ = parent.device_;
    const OnDevice on_device(device_);
    N_ = parent.N_; L_ = parent.L_; NH_ = parent.NH_; NKV_ = parent.NKV_; HD_ = parent.HD_; I_ = parent.I_; window_ = parent.window_;
    group_ = parent.group_; rank_ = parent.rank_; mask_token_ = parent.mask_token_; theta_ = parent.theta_; eps_ = parent.eps_;
    taps_ = parent.taps_; vocab_ = parent.vocab_; q4_ = parent.q4_; tensors_ = parent.tensors_;
    blob_ = parent.blob_; blob_shared_ = true;
    return make_streams(err) && alloc(err);
}

bool Dflash2Drafter::clone_bind(const Dflash2Drafter& parent, std::string& err) {
    if (!parent.bound_ || !blob_shared_) { err = "dflash2: the parent drafter is not bound"; return false; }
    const OnDevice on_device(device_);
    standard_embed_ = parent.standard_embed_;
    embed_ = parent.embed_; head_w_ = parent.head_w_; head_type_ = parent.head_type_; n_dvocab_ = parent.n_dvocab_;
    dvocab_ = parent.dvocab_; dhead_ = parent.dhead_; dhead_shared_ = true;
    ndraft_ = parent.ndraft_;
    head_screen_k_ = parent.head_screen_k_;
    if (parent.head_screen_ != nullptr) {
        if (head_screen_ == nullptr) {
            head_screen_ = kernels::head_screen_2bit_create_view(parent.head_screen_, nullptr, 0, head_screen_k_, cs_);
            if (head_screen_ == nullptr) { err = "dflash2: slot drafter's 2-bit screen view failed"; return false; }
            vram_ += kernels::head_screen_2bit_bytes(head_screen_);
        }
    } else {
        if (n_dvocab_ <= 0 || (uint64_t) n_dvocab_ > (std::numeric_limits<size_t>::max)() / ((uint64_t) kDrafts * 4ULL)) {
            err = "dflash2: invalid draft vocabulary size";
            return false;
        }
        if (!logits_) {
            if (cudaMalloc((void**) &logits_, (size_t) kDrafts * (size_t) n_dvocab_ * 4) != cudaSuccess) { err = "dflash2: the slot drafter's draft logits do not fit"; return false; }
            vram_ += (uint64_t) kDrafts * (uint64_t) n_dvocab_ * 4;
        }
    }
    bound_ = true;
    return true;
}

bool Dflash2Drafter::copy_state_from(Dflash2Drafter& src, std::string& err, bool preserve_source_deferred) {
    if (src.device_ != device_ || src.L_ != L_ || src.NKV_ != NKV_ || src.N_ != N_ || src.HD_ != HD_) { err = "dflash2: the two drafters are not alike"; return false; }
    if (!src.context_wait(err) || !context_wait(err)) return false;
    bool swift = false;
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
    swift = CtxBatch::is_swift_q4_lite(*this) &&
        (!bound_ || (standard_embed_ && native_embed() &&
                     kernels::cpu::is_swift_iq3_xxs(kernels::cpu::expert_layout(), kCompiledGeometry)));
#endif
    if (swift && src.has_deferred()) {
        // A parked slot may have stopped while still waiting for draft
        // rows. Its pinned taps aren't in its ring or its rewind log yet.
        // Materialize all resident rows before handing it back to solo
        // decode. Unlike a draft, a handoff must preserve the oldest row
        // of a full deferred ring for subsequent checkpoint rewinds.
        struct DeferredRestore {
            int64_t& lo;
            int64_t& hi;
            int64_t begin, end;
            bool restore = true;
            ~DeferredRestore() { if (restore) { lo = begin; hi = end; } }
        } saved{src.dpend_lo_, src.dpend_hi_, src.dpend_lo_, src.dpend_hi_};
        if (saved.end - saved.begin == kRing2048 && !src.catch_up(saved.end - 1, err)) return false;
        if (!src.catch_up(saved.end, err)) return false;
        // An active checkpoint donor has to keep its final staged tap
        // even after materializing the ring for the recipient.
        saved.restore = preserve_source_deferred;
    }
    const OnDevice on_device(device_);
    if (df2_stream_sync(src.cs_) != cudaSuccess || df2_stream_sync(cs_) != cudaSuccess) { err = "dflash2: sync before a state copy"; return false; }
    const auto copy_failed = [&](const char* why) {
        err = why;
        (void) df2_stream_sync(cs_);
        epoch_ = (std::max)(epoch_, src.epoch_);
        invalidate_ring();
        return false;
    };
    const size_t ring_bytes = (size_t) kRing * NKV_ * HD_ * 4;
    for (int l = 0; l < L_; ++l)
        if (df2_memcpy_async_nz(kring_[l], src.kring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            df2_memcpy_async_nz(vring_[l], src.vring_[l], ring_bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) return copy_failed("dflash2: ring copy");
    if (df2_memcpy_async_nz(tag_, src.tag_, (size_t) kRing * 8, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) return copy_failed("dflash2: tag copy");
    if (df2_stream_sync(cs_) != cudaSuccess) return copy_failed("dflash2: state copy sync");
    // These destination taps describe its previous conversation. Keeping
    // them after the epoch/lineage copy could replay them into the new one.
    clear_deferred();
    copy_log_state_from(src);   // history, the log (shared copy-on-write), the tag shadow, the epoch, ring_hi_ and have_ctx_
    return true;
}

float* Dflash2Drafter::defer_rows(int64_t pos0, int n, std::string& err) {
    if (pos0 < 0 || n <= 0 || taps_.empty() || N_ <= 0 ||
        pos0 > (std::numeric_limits<int64_t>::max)() - n ||
        n > kRing2048 - pos0 % kRing2048) {
        err = "dflash2: invalid defer_rows arguments";
        return nullptr;
    }
    if (dpend_ == nullptr) {
        if (taps_.size() > (std::numeric_limits<size_t>::max)() / ((size_t) kRing2048 * (size_t) N_ * 4)) {
            err = "dflash2: deferred-rows buffer size overflow";
            return nullptr;
        }
        const OnDevice on_device(device_);
        if (cudaHostAlloc((void**) &dpend_, (size_t) kRing2048 * taps_.size() * (size_t) N_ * 4, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            dpend_ = nullptr;
            err = "dflash2: the deferred-rows buffer does not fit in pinned memory";
            return nullptr;
        }
    }
    if (!has_deferred() || pos0 != dpend_hi_) { dpend_lo_ = pos0; dpend_hi_ = pos0; }
    dpend_hi_ = pos0 + n;
    if (dpend_hi_ - dpend_lo_ > kRing2048) dpend_lo_ = dpend_hi_ - kRing2048;
    n_deferred_rows += n;
    return dpend_ + (size_t) (pos0 % kRing2048) * (size_t) (taps_.size() * (size_t) N_);
}

bool Dflash2Drafter::stage_deferred(float* taps, int64_t pos0, int rows, std::string& err) {
    const size_t row = taps_.size() * (size_t) N_;
    if (rows <= 0 || row == 0) return true;
    const auto s = df2_deferred_replay_span(pos0, rows, kRing2048);
    if ((s.first > 0 && df2_memcpy_async_nz(taps, dpend_ + (size_t) s.slot * row, (size_t) s.first * row * sizeof(float),
                                            cudaMemcpyHostToDevice, cs_) != cudaSuccess) ||
        (s.second > 0 && df2_memcpy_async_nz(taps + (size_t) s.first * row, dpend_, (size_t) s.second * row * sizeof(float),
                                             cudaMemcpyHostToDevice, cs_) != cudaSuccess)) {
        // A wrap can fail after its first DMA was already accepted.
        // The caller must be able to reuse the pinned ring on return.
        (void) df2_stream_sync(cs_);
        err = "dflash2: the deferred rows' upload";
        return false;
    }
    return true;
}

bool Dflash2Drafter::catch_up(int64_t upto, std::string& err) {
    last_catchup_tile_ = 0;
    if (!has_deferred()) return true;
    const Clock::time_point t0 = Clock::now();
    const OnDevice on_device(device_);
    int64_t from = std::max<int64_t>(0, std::max<int64_t>(dpend_lo_, upto - 2047));
    upto = std::min<int64_t>(upto, dpend_hi_);
    int64_t replayed = 0;
    bool batch = false;
    bool probe_replay = false;
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_DF2_NO_BIND)
    // The unbound case is the GPU ring test; actual serving must use a
    // native embedding, not a bind_raw callback.
    const bool eligible = deferred_batch_mode_ >= 0 &&
        (!bound_ || (standard_embed_ && native_embed() &&
                     kernels::cpu::is_swift_iq3_xxs(kernels::cpu::expert_layout(), kCompiledGeometry))) &&
        !prof_ && df2_env_flag("STRATA_DF2_CTX_BATCH", true) && upto - from > kRows;
    if (eligible && deferred_batch_mode_ == 1) {
        if (!context_wait(err)) return false;
        // A preflight refusal is a normal fallback, not a caller error.
        std::string prep_err;
        if (ensure_ctx_batch(prep_err)) {
            const size_t bytes = (size_t)CtxBatch::kB * taps_.size() * (size_t)N_ * sizeof(float);
            if (!ctx_batch_->deferred_landing) {
                if (cudaMalloc((void**)&ctx_batch_->deferred_landing, bytes) == cudaSuccess)
                    vram_ += bytes;
                else {
                    ctx_batch_->deferred_landing = nullptr;
                    (void)cudaGetLastError();
                }
            }
            batch = ctx_batch_->deferred_landing != nullptr;
        }
    }
    probe_replay = eligible && deferred_batch_probe_;
#endif
    if (batch) {
        bool ok = false;
        try { ok = context_impl(ctx_batch_->deferred_landing, upto - from, from, err, true); }
        catch (const std::exception& e) { err = e.what(); }
        if (!ok) {
            // Failure can leave writes and DMA in flight. Don't hand a
            // partially rebuilt ring back to the next draft.
            (void) df2_stream_sync(cs_);
            invalidate_ring();
            return false;
        }
        replayed = upto - from;
        from = upto;
    }
    while (from < upto) {
        const int m = (int)std::min<int64_t>(kRows, upto - from);
        if (!context_wait(err) || !stage_deferred(landing_, from, m, err) ||
            !context(landing_, m, from, err)) return false;
        from += m;
        replayed += m;
    }
    dpend_lo_ = std::max<int64_t>(upto, dpend_lo_);
    if (dpend_lo_ >= dpend_hi_) dpend_lo_ = dpend_hi_ = 0;
    ++n_catchups;
    n_catchup_rows += replayed;
    ms_catchup += ms_since(t0);
    if (replayed > 0) last_catchup_tile_ = batch ? CtxBatch::kB : kRows;
    if (probe_replay)
        std::fprintf(stderr, "strata dflash2: deferred replay mode=%d rows=%lld tile=%d\n",
                     deferred_batch_mode_, (long long)replayed, last_catchup_tile_);
    return true;
}

void Dflash2Drafter::set_max_drafts(int n) {
    n = (std::max)(1, (std::min)(n, (int) kDrafts));
    if (n == ndraft_) return;
#if defined(__linux__)
    if (cuda_handle_ != nullptr && cuda_set_max_drafts_ != nullptr) {
        char cerr[256] = {};
        (void) cuda_set_max_drafts_(cuda_handle_, n, cerr, sizeof(cerr));
        ndraft_ = n;
        return;
    }
#endif
    const OnDevice on_device(device_);
    if (cs_) (void) df2_stream_sync(cs_);
    if (cs2_) (void) df2_stream_sync(cs2_);
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    graph_taps_ = nullptr;
    ndraft_ = n;
}

bool Dflash2Drafter::prepare(const float* taps, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
#if defined(__linux__)
    if (cuda_handle_ != nullptr) {
        graph_taps_ = taps;
        return true;
    }
#endif
    if (taps == nullptr) { err = "dflash2: null taps pointer"; return false; }
    if (graph_taps_ && graph_taps_ != taps) {
        for (const auto& e : exec_) if (e) { err = "dflash2: taps moved after capture"; return false; }
    }
    if (prof_ != nullptr || df2_hip_graph_disabled()) { graph_taps_ = taps; return true; }   // no graphs on STRATA_HIP_GRAPH=0
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (int i = 0; i < 8; ++i) h_meta_[i] = i;
    const int warm = df2_warm_graphs(warm_mode_ == 1, ndraft_);
    for (int n = 1; n <= warm; ++n) {
        if (exec_[n]) continue;
        if (!capture(n, taps, err)) return false;
        graph_taps_ = taps;   // pin even a partially completed prepare
    }
    if (warm_mode_ >= 0 && df2_env_flag("STRATA_AB_DECODE_PROBE", false))
        std::fprintf(stderr, "strata dflash2: warm cap=%d prepared=%d drafts=%d\n", warm_mode_, warm, ndraft_);
    ms_capture = ms_since(t0);
    return true;
}

// The ordinary 64-row context scratch is stream-local. A rewind can
// reuse it after a completed context update, without allocating a second
// ring or any wider per-thread accumulation. Explicit positions may be
// sparse: never infer the next one from the preceding row during replay.
int Dflash2Drafter::batch_context_kv(const int32_t* pos, int rows, const uint8_t* q, const float* scales, bool grid) {
    auto* cb = ctx_batch_;
    int sent = 0;
    for (int l = 0; l < L_; ++l) {
        const auto& lp = cb->layers[l];
        sent += CtxBatch::gemm2(lp.k_proj, lp.v_proj, cb->kc, cb->vc, rows, cs_, q, scales, grid);
        kernels::df2_kv_ring(cb->kc, cb->vc, lp.k_norm, pos, cb->rt, kring_[l], vring_[l],
                             kRing, rows, NKV_, eps_, cs_, grid && l ? nullptr : tag_, d_meta_ + 18);
    }
    return sent;
}

bool Dflash2Drafter::context(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    return context_impl(taps, n, pos0, err, false);
}

bool Dflash2Drafter::context_impl(const float* taps, int64_t n, int64_t pos0, std::string& err, bool from_deferred) {
    if (n <= 0) return true;
    if (taps == nullptr || pos0 < 0 || n > (int64_t) (std::numeric_limits<int32_t>::max)() - pos0) { err = "dflash2: invalid context arguments"; return false; }
#if defined(__linux__)
    if (cuda_handle_ != nullptr) {
        const Clock::time_point tc0 = Clock::now();
        int64_t skip = 0;
        int64_t use_n = n;
        int64_t use_pos0 = pos0;
        if (use_n > kRing) {
            skip = use_n - kRing;
            use_pos0 += skip;
            use_n = kRing;
        }
        const size_t tap_n = taps_.size() * (size_t) N_;
        const size_t bytes = (size_t) use_n * tap_n * sizeof(float);
        std::vector<float> host_taps((size_t) use_n * tap_n);
        if (from_deferred) {
            for (int64_t i = 0; i < use_n; ++i) {
                const size_t slot = (size_t) ((use_pos0 + i) % kRing2048);
                std::memcpy(host_taps.data() + (size_t) i * tap_n, dpend_ + slot * tap_n, tap_n * sizeof(float));
            }
        } else {
            const OnDevice on_d(device_);
            if (cudaMemcpyAsync(host_taps.data(), taps + (size_t) skip * tap_n, bytes, cudaMemcpyDeviceToHost, cuda_copy_cs_) != cudaSuccess ||
                df2_stream_sync(cuda_copy_cs_) != cudaSuccess) {
                err = "dflash2: CUDA offload context D2H failed";
                return false;
            }
        }
        char cerr[512] = {};
        if (!cuda_context_(cuda_handle_, host_taps.data(), use_n, use_pos0, cerr, sizeof(cerr))) {
            err = cerr[0] ? std::string(cerr) : "dflash2: strata_df2_cuda_context failed";
            return false;
        }
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        ms_ctx += ms_since(tc0);
        return true;
    }
#endif
    if (!context_wait(err)) return false;
    const OnDevice on_device(device_);
    const int tap_n = (int) taps_.size() * N_;
    if (df2_env_flag("STRATA_DF2_CTX_BATCH", true) && n > kRows && prof_ == nullptr && ensure_ctx_batch(err)) {
        auto* cb = CtxBatch::ensure_ptrs(ctx_batch_, *this, err);
        if (!cb) return false;
        constexpr int B = CtxBatch::kB;
        df2_publish_meta(h_meta_, d_meta_, m_meta_, epoch_, cs_);

        bool slot_pend[2] = {false, false};
        int64_t slot_p0[2] = {-1, -1};
        int slot_cnt[2] = {0, 0};
        auto flush_slot = [&](int s, bool fenced) -> bool {
            if (!slot_pend[s]) return true;
            slot_pend[s] = false;
            if (!fenced) {
                const cudaError_t es = df2_event_sync(cb->ev[s]);
                if (es != cudaSuccess) {
                    err = std::string("dflash2: ") + cudaGetErrorString(es);
                    return false;
                }
            }
            if (log_on_ && !cur_.store(slot_p0[s], slot_cnt[s], N_, cb->h_logq[s], cb->h_logd[s])) {
                err = "dflash2: inconsistent staged log layout";
                return false;
            }
            return true;
        };

        const bool grid = swift_context_grid_enabled();
        int64_t fc_grids = 0, kv_grids = 0, fused_positions = 0;
        int64_t dropped_fc = 0, dropped_kv = 0, omitted_iota = 0;
        const bool df2_env_clean =
            !std::getenv("STRATA_DF2_DUMP") && !std::getenv("STRATA_DF2_SKIP");
        const bool tail_eligible = context_tail_mode_ >= 0 && df2_env_clean;
        const bool tail = tail_eligible && context_tail_mode_ == 1;
        const int64_t first = df2_first_context_batch(log_on_, n, kRing, B);
        for (int64_t r0 = first; r0 < n; r0 += B) {
            const int m = (int) std::min<int64_t>(B, n - r0);
            const bool need_kv = (r0 + m) > (n - kRing);
            const int s = (int)((r0/B) & 1);
            if (log_on_ && !flush_slot(s, false)) {
                (void) df2_stream_sync(cs_);
                invalidate_ring();
                return false;
            }

            const auto plan = df2_context_tail(tail, log_on_, n - r0, m, kRing);
            const int fc_rows = m - plan.drop_fc;
            const int kv_rows = need_kv ? m - plan.drop_kv : 0;
            if (grid) {
                if (!need_kv) ++omitted_iota;
            } else if (!tail || need_kv)
                kernels::df2_iota_pos(cb->pos, (int32_t) (pos0 + r0 + plan.drop_kv), tail ? kv_rows : m, cs_);
            else ++omitted_iota; // a log-only tile never consumes positions
            dropped_fc += plan.drop_fc;
            if (need_kv) dropped_kv += plan.drop_kv;
            const float* tile = nullptr;
            if (from_deferred) {
                // The previous tile's quant reads precede this upload in
                // cs_. A pinned-ring wrap needs two ordered segments.
                if (!stage_deferred(cb->deferred_landing, pos0 + r0 + plan.drop_fc, fc_rows, err)) return false;
                tile = cb->deferred_landing;
            } else {
                tile = taps + (size_t)(r0 + plan.drop_fc) * (size_t)tap_n;
            }
            kernels::df2_quant_rows(tile, tap_n, fc_rows, cb->xqc, cb->xdc, cs_);
            fc_grids += CtxBatch::gemm1(cb->fc, cb->fcy, fc_rows, cs_, cb->xqc, cb->xdc, grid);
            kernels::df2_rms_quant(cb->fcy, cb->hidden_norm, nullptr, fc_rows, N_, eps_, cb->xqc, cb->xdc, cs_);
            if (log_on_) {
                if (df2_memcpy_async_nz(cb->h_logq[s], cb->xqc, (size_t) m * N_, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
                    df2_memcpy_async_nz(cb->h_logd[s], cb->xdc, (size_t) m * (N_ / 32) * sizeof(float), cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
                    (df2_log_needs_fence(n-r0, B) && cudaEventRecord(cb->ev[s], cs_) != cudaSuccess)) {
                    (void) df2_stream_sync(cs_);
                    invalidate_ring();
                    err = "dflash2: context log transfer or fence failed";
                    return false;
                }
                slot_pend[s] = true;
                slot_p0[s] = pos0 + r0;
                slot_cnt[s] = m;
            }
            if (need_kv) {
                const size_t start = (size_t) (plan.drop_kv - plan.drop_fc);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                if (grid) {
                    kernels::df2_swift_iota_rope(cb->pos, (int32_t)(pos0 + r0 + plan.drop_kv), kv_rows, rope_inv_, cb->rt, cs_);
                    ++fused_positions;
                } else
#endif
                    kernels::df2_rope_table_inv(cb->pos, kv_rows, rope_inv_, cb->rt, cs_);
                kv_grids += batch_context_kv(cb->pos, kv_rows, cb->xqc + start * N_,
                                             cb->xdc + start * (N_ / 32), grid);
                const uint64_t ep_tag = static_cast<uint64_t>(static_cast<uint32_t>(epoch_)) << 32;
                for (int i = plan.drop_kv; i < m; ++i)
                    slot_pos_[(size_t) ((pos0 + r0 + i) % kRing)] = static_cast<int64_t>(ep_tag | static_cast<uint32_t>(pos0 + r0 + i));
            }
        }
        if (const cudaError_t ss = df2_stream_sync(cs_); ss != cudaSuccess) {
            invalidate_ring();
            err = std::string("dflash2: ") + cudaGetErrorString(ss);
            return false;
        }
        if (log_on_ && (!flush_slot(0, true) || !flush_slot(1, true))) {
            invalidate_ring();
            return false;
        }
        if (context_grid_probe_)
            std::fprintf(stderr, "strata dflash2: context grid mode=%d rows=%lld fc=%lld kv=%lld fused_pos=%lld omitted_iota=%lld\n",
                         context_grid_mode_, (long long)n, (long long)fc_grids, (long long)kv_grids,
                         (long long)fused_positions, (long long)omitted_iota);
        if (tail_eligible && context_tail_probe_)
            std::fprintf(stderr, "strata dflash2: context tail mode=%d log=%d rows=%lld omitted_iota=%lld dropped_fc=%lld dropped_kv=%lld\n",
                         context_tail_mode_, (int)log_on_, (long long)n, (long long)omitted_iota,
                         (long long)dropped_fc, (long long)dropped_kv);
        have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
        ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
        return true;
    }
    if (from_deferred) {
        err = "dflash2: batched deferred context unavailable";
        return false;
    }
    for (int64_t r0 = 0; r0 < n; r0 += kRows) {
        const int m = (int) std::min<int64_t>(kRows, n - r0);
        for (int i = 0; i < m; ++i) h_meta_[i] = (int32_t) (pos0 + r0 + i);
        df2_publish_meta(h_meta_, d_meta_, m_meta_, epoch_, cs_);
        log_stage(pos0 + r0, m);
        if (!record_context(taps + (size_t) r0 * (size_t) tap_n, m, cs_, err)) { (void) df2_stream_sync(cs_); pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); return false; }
        if (const cudaError_t ss = df2_stream_sync(cs_); ss != cudaSuccess) { pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); err = std::string("dflash2: ") + cudaGetErrorString(ss); return false; }
        log_flush();
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_async(const float* taps, int64_t n, int64_t pos0, std::string& err) {
    if (n < 1 || n > kRows) { err = "dflash2: context_async rows out of range"; return false; }
    if (taps == nullptr || pos0 < 0 || n > (int64_t) (std::numeric_limits<int32_t>::max)() - pos0) { err = "dflash2: invalid context_async arguments"; return false; }
    if (!context_wait(err)) return false;   // h_meta_ is read by the queued copy: the previous call must be done
    const OnDevice on_device(device_);
    for (int i = 0; i < (int) n; ++i) h_meta_[i] = (int32_t) (pos0 + i);
    df2_publish_meta(h_meta_, d_meta_, m_meta_, epoch_, cs_);
    log_stage(pos0, (int) n);
    if (!record_context(taps, (int) n, cs_, err)) { (void) df2_stream_sync(cs_); pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); return false; }
    ctx_pending_ = true;
    have_ctx_ = std::max<int64_t>(have_ctx_, pos0 + n);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n);
    return true;
}

bool Dflash2Drafter::context_wait(std::string& err) {
    if (!ctx_wait_error_.empty()) { err = ctx_wait_error_; return false; }
    if (!ctx_pending_) return true;
    const OnDevice on_device(device_);
    const auto status = df2_stream_sync(cs_);
    if (status != cudaSuccess) {
        // The uploads may be partial. A later successful query does not
        // validate them, and their pending log must never be published.
        ctx_wait_error_ = std::string("dflash2: context wait: ") + cudaGetErrorString(status);
        err = ctx_wait_error_;
        return false;
    }
    ctx_pending_ = false;
    log_flush();
    return true;
}

bool Dflash2Drafter::draft(const float* taps, int n_new, int64_t pos0, int32_t anchor, int32_t* drafts, float* probs, std::string& err) {
    return draft_launch(taps, n_new, pos0, anchor, err) && draft_finish(drafts, probs, err);
}

bool Dflash2Drafter::draft_launch(const float* taps, int n_new, int64_t pos0, int32_t anchor, std::string& err) {
    if (!bound_) { err = "dflash2: not bound"; return false; }
    if (launched_) { err = "dflash2: draft_launch while prior launch pending"; return false; }
    if (taps == nullptr || pos0 < 0) { err = "dflash2: invalid draft_launch arguments"; return false; }
#if defined(__linux__)
    if (cuda_handle_ != nullptr) {
        if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
        const Clock::time_point t0 = Clock::now();
        const size_t tap_n = taps_.size() * (size_t) N_;
        const size_t bytes = (size_t) n_new * tap_n * sizeof(float);
        {
            const OnDevice on_d(device_);
            if (cudaMemcpyAsync(cuda_hip_taps_pin_, taps, bytes, cudaMemcpyDeviceToHost, cuda_copy_cs_) != cudaSuccess ||
                df2_stream_sync(cuda_copy_cs_) != cudaSuccess) {
                err = "dflash2: CUDA offload tap D2H failed";
                return false;
            }
        }
        const NativeEmbed* ne = native_embed();
        if (ne == nullptr || !ne->copy_row_f32(anchor, cuda_emb_tmp_.data())) {
            err = "dflash2: CUDA offload anchor embedding lookup failed";
            return false;
        }
        char cerr[512] = {};
        if (!cuda_draft_launch_(cuda_handle_, cuda_hip_taps_pin_, n_new, pos0, anchor, cuda_emb_tmp_.data(), cerr, sizeof(cerr))) {
            err = cerr[0] ? std::string(cerr) : "dflash2: strata_df2_cuda_draft_launch failed";
            return false;
        }
        launch_t0_ = t0;
        launch_n_ = n_new;
        launch_pos0_ = pos0;
        launched_ = true;
        return true;
    }
#endif
    if (!context_wait(err)) return false;
    if (n_new < 1 || n_new > kRows) { err = "dflash2: draft rows out of range"; return false; }
    if (pos0 > (int64_t) (std::numeric_limits<int32_t>::max)() - (int64_t) n_new - 8) { err = "dflash2: draft position exceeds int32 range"; return false; }
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    const bool direct = df2_hip_graph_disabled();
    if (!direct && graph_taps_ != nullptr && graph_taps_ != taps) { err = "dflash2: the taps buffer moved after capture"; return false; }
    if (!prof_ && !direct && !exec_[n_new]) {
        // the staging must hold valid positions while the capture runs the (empty) kernels' parameter checks
        for (int i = 0; i < 8; ++i) h_meta_[i] = (int32_t) (pos0 + i);
        if (!capture(n_new, taps, err)) return false;
        graph_taps_ = taps;
    }
    const int64_t s = pos0 + n_new;
    for (int i = 0; i < 8; ++i) { h_meta_[i] = (int32_t) (pos0 + (std::min)(i, n_new - 1)); h_meta_[8 + i] = (int32_t) (s + i); }
    h_meta_[16] = anchor;
    h_meta_[18] = epoch_;
    h_meta_[17] = (int32_t) s;
    h_meta_[24] = anchor;
    for (int i = 1; i < 8; ++i) h_meta_[24 + i] = mask_token_;
    for (int i = 0; i < kDrafts; ++i) { ((volatile int32_t*) h_out_)[i] = -1; }
#if defined(__linux__) && defined(STRATA_USE_HIP)
    std::atomic_thread_fence(std::memory_order_release);
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
    log_stage(pos0, n_new);
    if (timing_) cudaEventRecord(ev_a_, cs_);
    if (prof_) {   // the same round without its graph, an event after every stage
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        prof_->start();
        stamp("start");
        const bool recorded = record_context(taps, n_new, cs_, err) && record_block(cs_, err);
        prof_->seal();
        if (!recorded) { (void) df2_stream_sync(cs_); pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); return false; }
    } else if (direct) {
        kernels::copy_i32_from_mapped(d_meta_, m_meta_, 32, cs_);
        kernels::df2_rope_table_inv(d_meta_, 16, rope_inv_, rt_ctx_, cs_);
        if (!record_context(taps, n_new, cs_, err, false) || !record_block(cs_, err, false)) { (void) df2_stream_sync(cs_); pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); return false; }
    } else {
        if (const cudaError_t ge = cudaGraphLaunch(exec_[n_new], cs_); ge != cudaSuccess) { pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); err = std::string("dflash2 draft: ") + cudaGetErrorString(ge); return false; }
        mask_queued_ = mask_graph_[n_new];
        selector_queued_ = selector_graph_[n_new];
        topk_queued_ = topk_graph_[n_new];
        prefix_queued_ = prefix_graph_[n_new];
        final_writes_queued_ = final_writes_graph_[n_new];
    }
    if (timing_) cudaEventRecord(ev_b_, cs_);
    launch_t0_ = t0;
    launch_n_ = n_new;
    launch_pos0_ = pos0;
    launched_ = true;
    return true;
}

bool Dflash2Drafter::draft_finish(int32_t* drafts, float* probs, std::string& err) {
    if (!launched_) { err = "dflash2: draft_finish without draft_launch"; return false; }
    if (drafts == nullptr) { err = "dflash2: null drafts output buffer"; return false; }
    launched_ = false;
#if defined(__linux__)
    if (cuda_handle_ != nullptr) {
        char cerr[512] = {};
        if (!cuda_draft_finish_(cuda_handle_, drafts, probs, cerr, sizeof(cerr))) {
            err = cerr[0] ? std::string(cerr) : "dflash2: strata_df2_cuda_draft_finish failed";
            return false;
        }
        const int64_t s = launch_pos0_ + launch_n_;
        have_ctx_ = std::max<int64_t>(have_ctx_, s);
        ring_hi_ = std::max<int64_t>(ring_hi_, s);
        ms_draft += ms_since(launch_t0_);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    const int n_new = launch_n_;
    const int64_t pos0 = launch_pos0_, s = pos0 + n_new;
    const Clock::time_point t0 = launch_t0_;
    if (const cudaError_t ss = df2_stream_sync(cs_); ss != cudaSuccess) { pend_pos0_ = -1; pend_n_ = 0; invalidate_ring(); err = std::string("dflash2 draft: ") + cudaGetErrorString(ss); return false; }
    if (prof_) prof_collect();  // harvest only after the normal completion fence
    log_flush();
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = i < ndraft_;
        drafts[i] = made ? ((volatile int32_t*) h_out_)[i] : 0;
        if (probs) probs[i] = made ? ((volatile float*) h_out_)[16 + i] : 0.0f;
    }
    prefix_last_replay_ = prefix_queued_ == 2;
    if (prefix_probe_) {
        bool ok = prefix_queued_ != 0 && (!prefix_drafts_ || ndraft_ == prefix_drafts_);
        for (int i = 0; ok && i < ndraft_; ++i) {
            const float prob = ((volatile float*) h_out_)[16 + i];
            ok = drafts[i] >= 0 && prob > 0.0f && prob <= 1.0f;
        }
        if (!ok) ++prefix_ineligible_;
        else {
            prefix_drafts_ = ndraft_;
            ++prefix_completed_;
            auto word = [&](uint32_t u) {
                for (int b = 0; b < 32; b += 8) {
                    prefix_digest_ ^= (u >> b) & 255u;
                    prefix_digest_ *= 1099511628211ull;
                }
            };
            for (int i = 0; i < ndraft_; ++i) {
                const float prob = ((volatile float*) h_out_)[16 + i];
                uint32_t bits;
                std::memcpy(&bits, &prob, sizeof(bits));
                word((uint32_t) drafts[i]);
                word(bits);
            }
        }
    }
    auto once = [](std::atomic<bool>& seen) {
        return !seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed);
    };
    if (final_writes_queued_) {
        static std::atomic<bool> noted[3]{};
        if (once(noted[final_writes_queued_ - 1]))
            std::fprintf(stderr, "strata dflash2: final writes mode=%d residual=%d planar=%d\n",
                         final_writes_queued_ != 1, final_writes_queued_ == 1, final_writes_queued_ != 2);
    }
    if (mask_queued_) {
        static std::atomic<bool> noted[3]{};
        if (once(noted[mask_queued_ - 1]))
            std::fprintf(stderr, "strata dflash2: mask reuse=%s width=%d rows=%d\n",
                         mask_queued_ == 3 ? "ineligible" : mask_queued_ == 2 ? "1" : "0", N_, mask_queued_ == 2 ? 2 : 8);
    }
    if (selector_queued_ && ndraft_ >= 1 && ndraft_ <= kDrafts) {
        static std::atomic<bool> noted[3][kDrafts]{};
        if (once(noted[selector_queued_ - 1][ndraft_ - 1]))
            std::fprintf(stderr, "strata dflash2: selector reuse=%s width=%d drafts=%d\n",
                         selector_queued_ == 3 ? "unobserved" : selector_queued_ == 2 ? "1" : "0", N_, ndraft_);
    }
    if (topk_queued_ && ndraft_ >= 1 && ndraft_ <= kDrafts) {
        static std::atomic<bool> noted[3][kDrafts]{};
        if (once(noted[topk_queued_ - 1][ndraft_ - 1]))
            std::fprintf(stderr, "strata dflash2: topk lane winners=%s drafts=%d vocab=%lld\n",
                         topk_queued_ == 3 ? "unobserved" : topk_queued_ == 2 ? "1" : "0", ndraft_, (long long) n_dvocab_);
    }
    if (timing_) {
        float ms = 0;
        if (cudaEventElapsedTime(&ms, ev_a_, ev_b_) == cudaSuccess) ms_gpu += ms;
    }
    have_ctx_ = std::max<int64_t>(have_ctx_, s);
    ring_hi_ = std::max<int64_t>(ring_hi_, pos0 + n_new);
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool Dflash2Drafter::debug_ring(std::vector<float>& kv, std::vector<int64_t>& tags, std::string& err) {
    const OnDevice on_device(device_);
    if (!context_wait(err)) return false;
    const size_t per = (size_t) kRing * NKV_ * HD_;
    kv.resize((size_t) L_ * 2 * per);
    tags.resize((size_t) kRing);
    if (cs2_ && df2_stream_sync(cs2_) != cudaSuccess) { err = "dflash2: debug ring sync"; return false; }
    for (int l = 0; l < L_; ++l) {
        if (df2_memcpy_async_nz(kv.data() + ((size_t) l * 2) * per, kring_[l], per * 4, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
            df2_memcpy_async_nz(kv.data() + ((size_t) l * 2 + 1) * per, vring_[l], per * 4, cudaMemcpyDeviceToHost, cs_) != cudaSuccess) {
            (void) df2_stream_sync(cs_);
            err = "dflash2: debug ring copy";
            return false;
        }
    }
    if (df2_memcpy_async_nz(tags.data(), tag_, (size_t) kRing * 8, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
        df2_stream_sync(cs_) != cudaSuccess) {
        (void) df2_stream_sync(cs_);
        err = "dflash2: debug tag copy";
        return false;
    }
    return true;
}

bool Dflash2Drafter::debug_rows(std::vector<float>& rows, std::string& err) {
    if (prefix_last_replay_ || (launched_ && prefix_queued_ == 2)) {
        err = "dflash2: full debug rows require STRATA_DF2_CAUSAL_PREFIX=0";
        return false;
    }
    const OnDevice on_device(device_);
    rows.resize((size_t) kRows * (size_t) N_);
    if (df2_memcpy_async_nz(rows.data(), fn_, rows.size() * 4, cudaMemcpyDeviceToHost, cs_) != cudaSuccess ||
        df2_stream_sync(cs_) != cudaSuccess) { err = "dflash2: debug copy"; return false; }
    return true;
}
