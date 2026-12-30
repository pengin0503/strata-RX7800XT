// Included by mtp.cpp inside namespace strata::core.

// ---- STRATA_BATCH_MTP_FUSED=1: multi-slot batched MTP drafting (opt-in, default off)

bool MtpDrafter::can_draft_slots(const BatchSlotDraft* items, int n_items) const {
    if (items == nullptr || n_items < 2 || g_ == nullptr || ss_ == nullptr || head_ == nullptr || wt_ == nullptr) return false;
    if (experts_lent_ || chain_live_ || max_t_ < 2 || cell_floor_enabled() || mtp_catchup_all() || top2_env()) return false;
    if (rr_res_ != nullptr) return false;
    for (int i = 0; i < n_items; ++i) {
        const BatchSlotDraft& it = items[i];
        const MtpDrafter* sl = it.slot;
        if (sl == nullptr || it.R_rows == nullptr || it.tokens == nullptr || it.out_drafts == nullptr) return false;
        if (it.keep < 1 || it.keep > 2 || it.pos0 < 0) return false;
        for (int j = 0; j < i; ++j)
            if (items[j].slot == sl) return false;
        if (sl->device_ != device_ || sl->window_ != window_ || sl->cap_ != cap_ || sl->g_ != g_) return false;
        if (sl->max_t_ < 2 || (std::min)(sl->max_t_ - 1, sl->max_drafts_) != 1) return false;
        if (sl->coupled_active_ || sl->cell_floor_enabled() || sl->chain_live_ || sl->experts_lent_) return false;
        if (sl->rr_res_ != nullptr) return false;
        if (sl->hnorm_stream_ != hnorm_stream_ || sl->q4_ != q4_ || sl->q4_head_ != q4_head_ ||
            sl->native_experts_ != native_experts_) return false;
        if (sl->head_ != head_ || sl->dhead_ != dhead_ || sl->dhead_type_ != dhead_type_ ||
            sl->dvocab_ != dvocab_ || sl->n_dvocab_ != n_dvocab_) return false;
        if (sl->st_.kv_hybrid || st_.kv_hybrid) return false;
        if (sl->st_.kv_rot != st_.kv_rot || sl->st_.kv_q4 != st_.kv_q4 || sl->st_.kv_int8 != st_.kv_int8) return false;
        const int a = it.keep - 1;
        if (it.pos0 >= sl->st_.max_cells - a) return false;
    }
    return true;
}

bool MtpDrafter::ensure_batch_mtp_buffers(std::string& err) {
    if (bm_ready_) return true;
    const int cap_m = (std::min)(std::min(max_t_, strata::kernels::kFusedGrMaxT),
                               (std::min)(strata::kernels::kQsaAttnMaxSlots, 8));
    if (cap_m < 2 || g_ == nullptr) { err = "mtp batch: max_t < 2"; return false; }
    const ModelGeometry& g = *g_;
    const uint64_t M = (uint64_t) cap_m, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc;
    const uint64_t NH = (uint64_t) g.n_head, FF = (uint64_t) g.n_ff;
    const uint64_t attn_floats = attn_scratch_floats_ > 0 ? (uint64_t) attn_scratch_floats_ : 0;
    const uint64_t attn_bytes = M * attn_floats * sizeof(float);
    const int attn_slots_env = env_tristate_int("STRATA_BATCH_MTP_ATTN_SLOTS");
    const bool want_attn_slots = attn_floats > 0 &&
                                 (attn_slots_env > 0 || (attn_slots_env < 0 && attn_bytes <= 32ull * 1024ull * 1024ull));

    auto cleanup = [&]() {
        if (bm_arena_) { cudaFree(bm_arena_); bm_arena_ = nullptr; }
        void* hs[] = {h_bm_tok_, h_bm_step_, h_bm_pos_, h_bm_out_, h_bm_prob_};
        for (void* h : hs) if (h) strata::core::host_free_guarded(h);
        h_bm_tok_ = m_bm_tok_ = nullptr;
        h_bm_step_ = m_bm_step_ = nullptr;
        h_bm_pos_ = m_bm_pos_ = nullptr;
        h_bm_out_ = m_bm_out_ = nullptr;
        h_bm_prob_ = m_bm_prob_ = nullptr;
        bm_Rin_cu_ = bm_Rin_acc_ = nullptr;
        bm_tok_ = bm_step_ = bm_pos_ = nullptr;
        bm_sh_gate_ = bm_sh_up_ = bm_sh_g_ = nullptr;
        bm_x_bf16_ = nullptr;
        bm_dummy_inj_ = nullptr;
        bm_attn_scratch_ = nullptr;
    };

    const bool ok_map = mapped((size_t) (2 * M * 4 + 64), (void**) &h_bm_tok_, (void**) &m_bm_tok_) &&
                        mapped((size_t) (2 * M * 4 * 4 + 64), (void**) &h_bm_step_, (void**) &m_bm_step_) &&
                        mapped((size_t) (2 * M * NH * 4 + 64), (void**) &h_bm_pos_, (void**) &m_bm_pos_) &&
                        mapped((size_t) (M * 4 + 64), (void**) &h_bm_out_, (void**) &m_bm_out_) &&
                        mapped((size_t) (M * 4 + 64), (void**) &h_bm_prob_, (void**) &m_bm_prob_);
    if (!ok_map) {
        cleanup();
        err = "mtp batch: mapped staging failed";
        return false;
    }

    auto carve = [&](Bump& b) {
        bm_tok_ = b.take<int32_t>(2 * M);
        bm_step_ = b.take<int32_t>(2 * M * 4);
        bm_pos_ = b.take<int32_t>(2 * M * NH);
        bm_Rin_cu_ = b.take<float>(M * HC * N);
        bm_Rin_acc_ = b.take<float>(M * HC * N);
        bm_sh_gate_ = b.take<float>(M * FF);
        bm_sh_up_ = b.take<float>(M * FF);
        bm_sh_g_ = b.take<float>(M);
        bm_x_bf16_ = b.take<uint16_t>(M * N);
        bm_dummy_inj_ = b.take<float>(M * HC);
        bm_attn_scratch_ = want_attn_slots ? b.take<float>(M * (uint64_t) attn_scratch_floats_) : nullptr;
    };
    Bump count;
    carve(count);
    if (count.overflow || count.used == 0 || count.used > SIZE_MAX) {
        cleanup();
        err = "mtp batch: staging buffer size overflow";
        return false;
    }
    if (cudaMalloc(&bm_arena_, count.used) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        err = "mtp batch: staging buffers do not fit";
        return false;
    }
    if (count.used > 0 && cudaMemsetAsync(bm_arena_, 0, count.used, cs_) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        err = "mtp batch: staging buffer clear failed";
        return false;
    }
    Bump real;
    real.base = (uint8_t*) bm_arena_;
    carve(real);
    if (real.overflow) {
        (void) mtp_stream_sync(cs_);
        cleanup();
        err = "mtp batch: staging buffer layout overflow";
        return false;
    }
    vram_ += count.used;
    bm_max_t_ = cap_m;
    bm_ready_ = true;
    std::fprintf(stderr, "strata mtp: STRATA_BATCH_MTP_FUSED=1 active (chunk_cap=%d, staging %.2f MiB, attn_slots=%s)\n",
                 bm_max_t_, (double) count.used / 1048576.0, bm_attn_scratch_ != nullptr ? "on" : "per-row");
    return true;
}

bool MtpDrafter::record_front_slots(int T, const int32_t* tok_d, const int32_t* step_d, const int32_t* pos_d,
                                    const float* Rin_d, QsaState* const* states, cudaStream_t cs, std::string& err,
                                    bool omit_injection) {
    using namespace strata::kernels;
    if (T < 1 || T > kFusedGrMaxT || g_ == nullptr || wt_ == nullptr || states == nullptr) {
        err = "mtp batch front: invalid arguments";
        return false;
    }
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    int wt_fc_embedding, wt_fc_hidden;
    const void* wp_fc_embedding = wq(MtpDenseId::FcEmbedding, wt_fc_embedding);
    const void* wp_fc_hidden = wq(MtpDenseId::FcHidden, wt_fc_hidden);
    try {
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp batch: token_embd.weight is missing"; return false; }
        if (const NativeEmbed* ne = native_embed()) {
            ne->gather_dev(tok_d, T, emb_, cs);
        } else {
            if (we->data == nullptr || we->ne0 <= 0 || we->code_bits <= 0 || we->code_bits > 8 || (8 / we->code_bits) == 0 || we->group_elems <= 0) {
                err = "mtp batch: invalid token_embd quantization parameters";
                return false;
            }
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_d, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32(MtpDenseId::EmbedNorm), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        if (hnorm_stream_)
            native_qsa_rms_norm_grouped(Rin_d, f32(MtpDenseId::HiddenNorm), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_d, f32(MtpDenseId::HiddenNorm), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_attn = false;
        {
            const float* w_attn_norm = f32(MtpDenseId::AttnNorm);
            const uint16_t* w_attn_down = bf16(MtpDenseId::AttnDown);
            const uint16_t* w_attn_up = bf16(MtpDenseId::AttnUp);
            const uint16_t* w_attn_inj = bf16(MtpDenseId::AttnInject);
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = w_attn_norm;
                fa[t].w_down = w_attn_down;
                fa[t].w_up = w_attn_up;
                fa[t].w_inject = omit_injection ? nullptr : w_attn_inj;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = omit_injection ? nullptr : inj_ + t * HC;
                fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_attn = fused_gr_read_multi(fa, T, xn_, cs);
        }
        if (!q8_attn) native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        project_kv(T, cs);
        prepare_heads(HeadKind::Key, T, pos_d, states, cs);
        // Each row appends into its own slot's QsaState
        for (int t = 0; t < T; ++t) {
            QsaState& st = *states[t];
            if (st.kv_q4)
                kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                                  vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
            else if (st.kv_int8)
                kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_d + t * 4,
                                  kcur_ + (size_t) t * NKV * HD, vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
            else
                kv_append_step(st.k_pool, st.v_pool, st.page_table, step_d + t * 4, kcur_ + (size_t) t * NKV * HD,
                               vcur_ + (size_t) t * NKV * HD, s, cs, &st.host);
        }
    } catch (const std::exception& e) {
        err = std::string("mtp batch front: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::record_rest_slots(int T, int32_t* step_d, const int32_t* pos_d, QsaState* const* states,
                                   cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    if (T < 1 || T > kFusedGrMaxT || T > kQsaAttnMaxSlots || g_ == nullptr || ss_ == nullptr || states == nullptr) {
        err = "mtp batch rest: invalid arguments";
        return false;
    }
    if (!decode_ready(err)) return false;
    const ModelGeometry& g = *g_;
    const SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    int wt_q_proj;
    const void* wp_q_proj = wq(MtpDenseId::Query, wt_q_proj);
    try {
        // ---- batched Q projection + Q norm + RoPE (xq_ already holds mixed_[0..T-1] from Pass 2 record_front_slots)
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        prepare_heads(HeadKind::Query, T, pos_d, states, cs);

        // ---- per-slot dense attention (dual-track: fused qsa_decode_attn_slots when available, else sequential per-row on attn_scratch_)
        if (window_ > 0) window_ids(step_d, T, (int) window_, ident_, cap_, cs);
        QsaAttnSlotPools sp{};
        for (int t = 0; t < T; ++t) sp.p[t] = qsa_attn_pools(*states[t]);
        const bool split_attn = env_flag_nonzero("STRATA_QSA_SPLIT_ATTN", false);
        const bool fused_attn = !split_attn && bm_attn_scratch_ != nullptr &&
                                qsa_decode_attn_slots(qcur_, sp, ident_, step_d, cap_, s, bm_attn_scratch_, attn_, T, cs);
        if (!fused_attn) {
            for (int t = 0; t < T; ++t) {
                if (!(split_attn && qsa_decode_attn_split(qcur_ + (size_t) t * NH * HD, sp.p[t],
                                                          ident_ + (size_t) t * (size_t) cap_, step_d + t * 4, cap_, s,
                                                          attn_scratch_, (uint64_t) attn_scratch_floats_,
                                                          attn_ + (size_t) t * NH * HD, 1, cs)))
                    qsa_decode_attn_batch(qcur_ + (size_t) t * NH * HD, sp.p[t], ident_ + (size_t) t * (size_t) cap_,
                                          step_d + t * 4, cap_, s, attn_scratch_, attn_ + (size_t) t * NH * HD, 1, cs);
            }
        }
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        project_attention_output(T, cs);

        // ---- MLP hyper-connection (attention residual write folded in)
        const bool qfuse_hc = mtp_qfuse_hc_on();
        bool q8_mlp = false;
        {
            const float* w_mlp_norm = f32(MtpDenseId::MlpNorm);
            const uint16_t* w_mlp_down = bf16(MtpDenseId::MlpDown);
            const uint16_t* w_mlp_up = bf16(MtpDenseId::MlpUp);
            const uint16_t* w_mlp_inj = bf16(MtpDenseId::MlpInject);
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = w_mlp_norm;
                fa[t].w_down = w_mlp_down;
                fa[t].w_up = w_mlp_up;
                fa[t].w_inject = w_mlp_inj;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = (native_experts_ ? hit_xq_ : xq_) + (size_t) t * (N / 32) * 36;
            }
            q8_mlp = fused_gr_read_multi(fa, T, xn_, cs);
        }

        // ---- MoE: batched router + grouped 512 resident experts + shared expert on cs (HIP single-stream)
        NativeSharedWeights nsw;
        nsw.gate_data = wq(MtpDenseId::SharedGate, nsw.gate_type);
        nsw.up_data = wq(MtpDenseId::SharedUp, nsw.up_type);
        nsw.down_data = wq(MtpDenseId::SharedDown, nsw.down_type);
        nsw.q8_1 = xq_;
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        const bool fuse_head_gr = env_flag_nonzero("STRATA_FUSE_HEAD_GR", false);
        const bool head_mix_multi_on = mtp_head_mix_multi_on();
        const bool native_router = native_router_enabled() && g.n_expert == 512 && K == 10;
        const uint16_t* w_gate = bf16(MtpDenseId::Router);
        if (T > 1 && native_router) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, w_gate, logits_, g.n_expert, (int) N, (int) g.n_expert, T, cs);
            native_router_top10_multi(logits_, ids_, w_, T, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                bf16_gemv_fp32_mmvf(mixed_ + t * N, w_gate, logits_ + t * g.n_expert, (int) N, (int) g.n_expert, cs);
                if (native_router)
                    native_router_top10(logits_ + t * g.n_expert, ids_ + t * K, w_ + t * K, cs);
                else
                    router_top10(logits_ + t * g.n_expert, 1, (int) g.n_expert, (int) K, ids_ + t * K, w_ + t * K, cs);
            }
        }
        if (native_experts_) {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) expert_layout_.bytes, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            if (!q8_mlp) native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(expert_layout_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_,
                                  (int64_t) T * K, (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) strata::kernels::cpu::BLOB, grp_ptr_,
                               grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        if (need_bf16_x) f32_to_bf16_bulk(mixed_, bm_x_bf16_, (int64_t) T * N, cs);
        const char* const share_q81_env = std::getenv("STRATA_MTP_SHARE_Q81");
        if (mtp_reuse_routed_q81(share_q81_env, native_experts_, q8_mlp, false)) {
            nsw.x_q8_1 = hit_xq_;
            strata::dispatch::note("mtp: shared routed Q8_1 batch");
        }
        shared_expert_multi(T, mixed_, bm_x_bf16_, nsw, bf16(MtpDenseId::SharedScalar),
                            bm_sh_gate_, bm_sh_up_, bm_sh_g_, shared_, N, g.n_ff, cs,
                            q8_mlp ? (const void*) (native_experts_ ? hit_xq_ : xq_) : nullptr, 0);
        const bool no_multi_gr = env_flag_nonempty_nonzero("STRATA_NO_MULTI_GR");
        const bool native_combine = native_moe_combine_enabled();
        if (T > 1 && native_combine) {
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        } else {
            for (int t = 0; t < T; ++t) {
                if (native_combine)
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
        }
        if (!fuse_head_gr) {
            if (no_multi_gr) {
                for (int t = 0; t < T; ++t)
                    gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
            } else {
                gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
            }
        }

        // ---- final mixer + batched draft head (1x lm_head weight read for all T slots)
        const float* w_mix_norm = f32(MtpDenseId::FinalNorm);
        const uint16_t* w_mix_down = bf16(MtpDenseId::FinalDown);
        const uint16_t* w_mix_up = bf16(MtpDenseId::FinalUp);
        bool q8_head = false;
        if (fuse_head_gr || head_mix_multi_on) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = fuse_head_gr;
                if (fuse_head_gr) {
                    fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                    fa[t].inject_out = bm_dummy_inj_ + t * HC;
                }
                fa[t].w_norm = w_mix_norm;
                fa[t].w_down = w_mix_down;
                fa[t].w_up = w_mix_up;
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].mixed = sample_ + t * N;
                if (qfuse_hc) fa[t].q8_mixed = xq_ + (size_t) t * (N / 32) * 36;
            }
            q8_head = fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, w_mix_norm, w_mix_down, w_mix_up, nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, bm_dummy_inj_ + t * HC, cs);
        }
        if (!q8_head) native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        bool fused_done = false;
#if defined(STRATA_USE_HIP)
        if (dhead_q4_packed_ && !top2_env() && mtp_q4_fused_argmax_on()) {
            strata::kernels::mtp_q4_packed::project_argmax_prob(
                dhead_, xq_, (int) nv, T, sub ? dvocab_ : nullptr, arg_scratch_, out_ids_, probs_, cs);
            fused_done = true;
        }
#endif
        if (!fused_done) {
        project_draft_head((int) N, (int) nv, T, cs);
        const bool qwen4_draft_head2_bm = env_flag_exact_1("STRATA_QWEN4_DRAFT_HEAD2");
        if (qwen4_draft_head2_bm) {
            draft_head2_argmax_prob(head_logits_, T, (int) nv, sub ? dvocab_ : nullptr, arg_scratch_, out_ids_, probs_, cs);
        } else {
            if (argmax_rows_wanted()) {
                argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
            } else {
                SamplerParams sp_g;
                sp_g.greedy = true;
                sp_g.temperature = 0.0f;
                sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp_g, out_ids_, cs);
            }
            draft_top_prob(head_logits_, T, (int) nv, out_ids_, sub ? dvocab_ : nullptr, probs_, top_scratch_, cs);
        }
        }
        const MappedCopy out_c[2] = {{m_bm_out_, out_ids_, T}, {m_bm_prob_, probs_, T}};
        copy_from_mapped_multi(out_c, 2, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp batch rest: ") + e.what();
        return false;
    }
    return true;
}

bool MtpDrafter::capture_batch_slots(const MtpSlotFronts& plan, unsigned mask, bool eager, QsaState* const* states_cu,
                                     QsaState* const* states_acc, cudaGraphExec_t& out_exec, std::string& err) {
    const int n_cu = plan.catchup, n_acc = plan.accepted;
    MtpSlotGraphs<cudaGraphExec_t>::Key key;
    if (!eager) {
        key = bm_graphs_.key(states_acc, n_acc, mask, plan.omit());
        out_exec = bm_graphs_.find_or_evict(key, [&](cudaGraphExec_t exec) {
            if (cs_) (void) cudaStreamSynchronize(cs_);
            if (exec) cudaGraphExecDestroy(exec);
        });
        if (out_exec) return true;
    }
    using namespace strata::kernels;
    const int64_t NH = g_->n_head;
    const int M = bm_max_t_;
    if (!eager) {
        const cudaError_t cap_e = cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal);
        if (cap_e != cudaSuccess) {
            (void) cudaGetLastError();
            err = std::string("mtp batch: begin capture: ") + cudaGetErrorString(cap_e);
            return false;
        }
    }
    bool ok = false;
    try {
        if (n_cu > 0) {
            const MappedCopy in[6] = {
                {bm_tok_, m_bm_tok_, n_cu},
                {bm_step_, m_bm_step_, (int64_t) n_cu * 4},
                {bm_pos_, m_bm_pos_, (int64_t) n_cu * NH},
                {bm_tok_ + M, m_bm_tok_ + M, n_acc},
                {bm_step_ + M * 4, m_bm_step_ + M * 4, (int64_t) n_acc * 4},
                {bm_pos_ + M * NH, m_bm_pos_ + M * NH, (int64_t) n_acc * NH},
            };
            copy_from_mapped_multi(in, 6, cs_);
        } else {
            const MappedCopy in[3] = {
                {bm_tok_ + M, m_bm_tok_ + M, n_acc},
                {bm_step_ + M * 4, m_bm_step_ + M * 4, (int64_t) n_acc * 4},
                {bm_pos_ + M * NH, m_bm_pos_ + M * NH, (int64_t) n_acc * NH},
            };
            copy_from_mapped_multi(in, 3, cs_);
        }
        ok = plan.record([&](bool catchup, int rows, bool omit) {
            const int off = catchup ? 0 : M;
            return record_front_slots(rows, bm_tok_ + off, bm_step_ + off * 4, bm_pos_ + off * NH,
                                      catchup ? bm_Rin_cu_ : bm_Rin_acc_, catchup ? states_cu : states_acc, cs_, err, omit);
        });
        if (ok)
            ok = record_rest_slots(n_acc, bm_step_ + M * 4, bm_pos_ + M * NH, states_acc, cs_, err);
    } catch (const std::exception& e) {
        err = std::string("mtp batch: ") + e.what();
        ok = false;
    } catch (...) {
        err = "mtp batch: unknown exception during capture";
        ok = false;
    }
    if (eager) { out_exec = nullptr; return ok; }
    cudaGraphExec_t exec = nullptr;
    if (!finish_capture(cs_, ok, exec, "batch slots", err)) return false;
    bm_graphs_.insert(key, exec, [](cudaGraphExec_t e) { if (e) cudaGraphExecDestroy(e); });
    out_exec = exec;
    return true;
}

bool MtpDrafter::draft_slots(const BatchSlotDraft* items, int n_items, std::string& err) {
    if (!decode_ready(err)) return false;
    if (!can_draft_slots(items, n_items)) {
        err = "mtp batch: preconditions not met";
        return false;
    }
    const OnDevice on_device(device_);
    if (!wait_tail(&err)) return false;
    for (int i = 0; i < n_items; ++i)
        if (items[i].slot != this && !items[i].slot->wait_tail(&err)) return false;
    if (!ensure_batch_mtp_buffers(err)) return false;

    // Canonicalize order by slot pointer so round-robin slot rotation reuses the exact same captured graphs (<= 16 for 4 slots).
    int stack_order[32];
    thread_local std::vector<int> heap_order;
    int* order = stack_order;
    if (n_items > 32) {
        heap_order.resize((size_t) n_items);
        order = heap_order.data();
    }
    for (int i = 0; i < n_items; ++i) order[i] = i;
    std::sort(order, order + n_items, [&](int a, int b) { return items[a].slot < items[b].slot; });

    const int64_t NH = g_->n_head;
    const int64_t HCN = g_->hc * g_->n_embd;
    const size_t hcn_bytes = (size_t) HCN * sizeof(float);
    const int M = bm_max_t_;
    const bool eager = mtp_hip_graph_disabled();
    const auto batch_catchup_trial = kv_only_trial("STRATA_MTP_BATCH_CATCHUP_NO_INJECT");
    const bool profile_or_timing = env_flag_1("STRATA_MTP_PROFILE") || env_flag_1("STRATA_DRAFT_TIMING");
    const bool ab_probe = env_flag_1("STRATA_AB_DECODE_PROBE");
    for (int base = 0; base < n_items; base += M) {
        const int chunk = (std::min)(M, n_items - base);
        QsaState* states_cu[8] = {};
        QsaState* states_acc[8] = {};
        int cu_items[8] = {};
        int n_cu = 0;
        unsigned mask = 0;
        for (int i = 0; i < chunk; ++i) {
            const int idx = order[base + i];
            const BatchSlotDraft& it = items[idx];
            states_acc[i] = &it.slot->kv_state_rw();
            if (it.keep == 2) {
                mask |= 1u << i;
                cu_items[n_cu] = idx;
                states_cu[n_cu] = states_acc[i];
                ++n_cu;
            }
        }
        const auto trial = n_cu ? batch_catchup_trial : MtpFrontTrial::None;
        const MtpSlotFronts plan(n_cu, chunk, trial, trial != MtpFrontTrial::None && profile_or_timing);
        cudaGraphExec_t exec = nullptr;
        auto capture = [&]() { return capture_batch_slots(plan, mask, eager, states_cu, states_acc, exec, err); };
        if (!eager && !capture()) return false;

        const Clock::time_point t0 = Clock::now();
        for (int c = 0; c < n_cu; ++c) {
            const BatchSlotDraft& it = items[cu_items[c]];
            h_bm_tok_[c] = it.tokens[0];
            stage_step_pos(h_bm_step_, h_bm_pos_, NH, c, it.pos0);
        }
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[base + i]];
            const int a = it.keep - 1;
            h_bm_tok_[M + i] = it.tokens[a];
            stage_step_pos(h_bm_step_, h_bm_pos_, NH, M + i, it.pos0 + a);
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        if (hcn_bytes > 0) {
            for (int c = 0; c < n_cu; ++c) {
                const BatchSlotDraft& it = items[cu_items[c]];
                if (cudaMemcpyAsync(bm_Rin_cu_ + (size_t) c * HCN, it.R_rows, hcn_bytes,
                                    cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                    err = std::string("mtp batch: staging catch-up R failed: ") + cudaGetErrorString(cudaGetLastError());
                    (void) mtp_stream_sync(cs_);
                    return false;
                }
            }
            for (int i = 0; i < chunk; ++i) {
                const BatchSlotDraft& it = items[order[base + i]];
                const int a = it.keep - 1;
                if (cudaMemcpyAsync(bm_Rin_acc_ + (size_t) i * HCN, it.R_rows + (size_t) a * HCN, hcn_bytes,
                                    cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
                    err = std::string("mtp batch: staging accepted R failed: ") + cudaGetErrorString(cudaGetLastError());
                    (void) mtp_stream_sync(cs_);
                    return false;
                }
            }
        }
        if (eager) {
            ScopedMtpEager se;
            if (!capture()) return false;
        } else if (cudaGraphLaunch(exec, cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            (void) mtp_stream_sync(cs_);
            return false;
        }
        (void) cudaStreamQuery(cs_);

        // Overlap per-slot NVMe PLE prefetch with the batched MTP graph on the GPU
        int32_t ple_prev[8][2] = {};
        SessionState* ple_ss_arr[8] = {};
        auto prefetch_slot_ple = [&](int i, int32_t tok) {
            SessionState* pss = ple_ss_arr[i];
            if (pss == nullptr || tok < 0) return;
            uint32_t rows16[strata::kernels::PLE_N_HEADS];
            strata::kernels::ngram_rows(&tok, ple_prev[i], 1, pss->ple.consts, rows16);
            ple_prev[i][0] = ple_prev[i][1];
            ple_prev[i][1] = tok;
            pss->ple.table->prefetch_rows(rows16);
        };
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[base + i]];
            SessionState* pss = it.slot->ple_session();
            if (pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr) {
                ple_ss_arr[i] = pss;
                ple_prev[i][0] = pss->ple_prev[0];
                ple_prev[i][1] = pss->ple_prev[1];
                prefetch_slot_ple(i, it.tokens[it.keep - 1]);
            }
        }

        progress_at("mtp batch draft: waiting for the GPU");
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp batch: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        strata_load_fence();
        const double chunk_ms = ms_since(t0);
        if (plan.mode != MtpFrontTrial::None && ab_probe)
            std::fprintf(stderr, "strata mtp: batch catchup no-inject mode=%d catchup=%d accepted=%d eager=%d\n",
                         int(plan.omit()), n_cu, chunk, int(eager));
        for (int i = 0; i < chunk; ++i) {
            const BatchSlotDraft& it = items[order[base + i]];
            const int32_t d0 = ((volatile int32_t*) h_bm_out_)[i];
            const float p0 = ((volatile float*) h_bm_prob_)[i];
            it.out_drafts[0] = d0;
            for (int j = 1; j < it.slot->max_t_ - 1; ++j) it.out_drafts[j] = 0;
            if (it.out_prob != nullptr) *it.out_prob = p0;
            prefetch_slot_ple(i, d0);
            it.slot->ms_draft += chunk_ms / (double) chunk;
            ++it.slot->rounds;
        }
    }
    return true;
}
