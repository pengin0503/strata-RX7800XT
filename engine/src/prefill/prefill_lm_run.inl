// engine/src/prefill/prefill_lm_run.inl - Prefill::lm_run, drain_pipeline, reserve_uploads, and Prefill::run.
// Preserves HIP (RX 7800 XT gfx1101 / ROCm 10.2) + CUDA (sm_86+) compatibility, zero per-half string allocations, pre-reserved scratch.
bool Prefill::lm_run(const std::vector<Seg>& segs, int depth, const std::vector<LmSub>* given_super, std::string& err) {
    err.clear();
    if (segs.empty()) return true;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    PrefillCopyGuard copy_guard{m.cs, m.copy};
    const core::ModelGeometry& g = *m.g;
    auto ss_of = [&](size_t i) -> core::SessionState* {
        const Seg& sg = segs[i];
        return (size_t) depth < sg.stage_ss.size() && sg.stage_ss[(size_t) depth] != nullptr ? sg.stage_ss[(size_t) depth] : m.ss;
    };
    core::SessionState* ssp = ss_of(0);
    const bool multi = segs.size() > 1;
    int64_t qsa_score_tiles = 0, qsa_score_peak_pitch = 0;
    int64_t n = 0;
    for (const Seg& sg : segs) n += sg.n;
    const int64_t pos0 = segs[0].pos0;
    const auto t_start = Clock::now();
    const cudaStream_t cs = (cudaStream_t) m.cs;
    Impl::LmBufs& lb = m.lm;
    if (!lb.mixed && tap_block_input_ && !tap_layers_.empty()) {
        err = "prefill (layer-major): Swift compact mixed images do not contain a block-input tap";
        return false;
    }
    uint64_t hc_up_restored = 0, hc_up_reused = 0;
    const int64_t L = g.n_layers;
    const int64_t LB = stage_lb_, LE = stage_le_;
    const int swift_embed = swift_embedding_run_mode(g,
        !multi && !given_super && !remote_prefill() && !next_ && !hand_in_ && !m.pp && LB == 0 && LE == L);
    if (hand_in_ == nullptr) stopped_at_ = -1;
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    std::vector<std::array<int32_t, 2>> prevs(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) prevs[i] = {ss_of(i)->ple_prev[0], ss_of(i)->ple_prev[1]};
    PfTimer pt;
    const int mmq_identity_mode = swift_mmq_identity_mode(g,
        !multi && !given_super && !remote_prefill() && !next_ && !hand_in_ && !m.pp && !helper_ && LB == 0 && LE == L);
    mmq::IdentityDemand mmq_identity;
    auto use_mmq_identity = [&] {
        mmq_identity.need(m.ids_identity != nullptr, [&] {
            const size_t n_rows = mmq_ids_rows((size_t) m.T);
            if (n_rows > 0) mmq::iota(m.ids_identity, (int64_t) n_rows, m.cs);
        });
    };
    if (mmq_identity_mode != 1) use_mmq_identity();
    const bool ple_on = m.ss->ple.ready();
    const bool ple_batch_env = ple_batch_enabled();
    const bool ple_recompute = ple_on && ple_batch_env && ple_prefill_recompute_enabled(m.device);
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (m.ss->ple.w.key_bf16 != nullptr || m.ss->ple.w.key_native_data != nullptr) &&
                           ple_batch_budget_ok(m.region_bytes, ple_recompute && bf16x2(m.f16_io), ple_recompute);
    int ple_q8_mode = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* const ple_q8_setting = std::getenv("STRATA_PF_SWIFT_LM_PLE_Q8");
    if (ple_q8_setting && ple_q8_setting[0] >= '0' && ple_q8_setting[0] <= '2' && !ple_q8_setting[1] &&
        ple_batch && !multi && !m.pp && LB == 0 && LE == L && hand_in_ == nullptr && next_ == nullptr &&
        m.ss->ple.table->mode() == strata::kernels::PleIo::Direct &&
        std::strcmp(m.ss->ple.table->format(), "Q8_0") == 0 &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g) &&
        moe_metadata_gfx1101()) ple_q8_mode = ple_q8_setting[0] - '0';
#endif
    const bool ple_transfer_probe_env = env_cfg::is_true_token(std::getenv("STRATA_PLE_TRANSFER_PROBE"));
    const bool ple_q8_probe = ple_q8_mode >= 0 && ple_transfer_probe_env;
    const int64_t S = m.lm.S;
    int64_t tsub = m.T;
    if (lm_force_)
        for (const Prefill* q = this; q != nullptr; q = q->next_) tsub = std::min(tsub, q->impl_->T);
    std::vector<std::vector<LmSub>> supers_own;
    const std::vector<std::vector<LmSub>>* supers_p = &supers_own;
    std::vector<std::vector<LmSub>> one_given;
    if (given_super != nullptr) {
        one_given.push_back(*given_super);
        supers_p = &one_given;
    } else {
        std::vector<LmSub> cur;
        int64_t cur_rows = 0;
        for (size_t si = 0; si < segs.size(); ++si)
            for (int64_t p0s = 0; p0s < segs[si].n; p0s += S) {
                const int64_t piece = std::min(S, segs[si].n - p0s);
                if (!cur.empty() && cur_rows + piece > S) {
                    supers_own.push_back(std::move(cur));
                    cur.clear();
                    cur_rows = 0;
                }
                for (int64_t c0s = 0; c0s < piece; c0s += tsub) {
                    LmSub sb;
                    sb.seg = (int) si;
                    sb.c0 = p0s + c0s;
                    sb.T = std::min(tsub, piece - c0s);
                    sb.t0 = cur_rows + c0s;
                    cur.push_back(sb);
                }
                cur_rows += piece;
            }
        if (!cur.empty()) supers_own.push_back(std::move(cur));
    }
    const std::vector<std::vector<LmSub>>& supers = *supers_p;
    size_t flat_total = 0;
    for (const auto& sp : supers) flat_total += sp.size();
    std::vector<std::pair<int, int>> flat;
    flat.reserve(flat_total);
    for (size_t si = 0; si < supers.size(); ++si)
        for (size_t c = 0; c < supers[si].size(); ++c) flat.push_back({(int) si, (int) c});
    std::vector<int64_t> flat_base(supers.size(), 0);
    for (size_t si = 1; si < supers.size(); ++si) flat_base[si] = flat_base[si - 1] + (int64_t) supers[si - 1].size();
    auto sub_at = [&](int64_t gi) -> const LmSub& { return supers[(size_t) flat[(size_t) gi].first][(size_t) flat[(size_t) gi].second]; };
    std::vector<std::array<int32_t, 2>> prev0s = prevs;
    PleLmTransfer ple_slot[2], ple_image;
    uint64_t ple_chunks = 0, ple_rows = 0, ple_packed_rows = 0, ple_indexed_rows = 0, ple_upload_bytes = 0;
    auto ple_gather = [&m, &segs, &prev0s, &sub_at, &ple_slot, ple_q8_mode](int64_t gi, int buf, std::string& e) -> bool {
        const LmSub& sb = sub_at(gi);
        const int64_t* tokens = segs[(size_t) sb.seg].tokens;
        const int64_t c0 = sb.c0, T = sb.T;
        const std::array<int32_t, 2>& prev0 = prev0s[(size_t) sb.seg];
        auto at = [&](int64_t i) { return i < 2 ? prev0[(size_t) i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        strata::kernels::ngram_contiguous_rows(tokens + c0, (size_t) T, pv, m.ss->ple.consts,
                                              m.ple_rows[buf].data());
        auto& slot = ple_slot[buf];
        slot = {};
        const bool pinned = m.ple_pageable[buf].empty();
        if (!PleLmTransfer::request(ple_q8_mode, pinned, T))
            return m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), size_t(T), m.ple_emb_host[buf], e);
        return m.ss->ple.table->gather_batch(m.ple_rows[buf].data(), size_t(T), m.ple_emb_host[buf], e,
                                            &slot.packed, nullptr, 0, false,
                                            PleLmTransfer::request_groups(ple_q8_mode, pinned, T) ? &slot.groups : nullptr);
    };
    std::string& ple_next_err = m.run_scratch.ple_next_err;
    ple_next_err.clear();
    std::future<bool> ple_next;
    int ple_buf = 0;
    auto ple_land = [&](int64_t gi, int64_t T) -> bool {
        const auto tp = Clock::now();
        if (!ple_next.get()) { err = ple_next_err; return false; }
        ple_image = ple_slot[ple_buf]; // Snapshot before starting the next worker.
        size_t bytes;
        if (!ple_image.bytes(T, bytes)) {
            err = "prefill: invalid layer-major PLE transfer layout";
            return false;
        }
        if ((bytes > 0 &&
             (m.ple_pageable[ple_buf].empty()
                  ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], bytes, cudaMemcpyHostToDevice, cs)
                  : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], bytes, cs)) != cudaSuccess) ||
            cudaEventRecord(m.ple_copied[ple_buf], cs) != cudaSuccess) {
            err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (gi + 1 < (int64_t) flat.size()) {
            if (const cudaError_t st = pf_sync_event_fast(m.ple_copied[ple_buf ^ 1]); st != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(st);
                return false;
            }
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1 = gi + 1, b = ple_buf ^ 1] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c1, b, ple_next_err);
            });
        }
        if (ple_q8_probe) {
            ++ple_chunks;
            ple_rows += T;
            if (ple_image.packed) ple_packed_rows += T;
            if (ple_image.groups) ple_indexed_rows += T;
            ple_upload_bytes += bytes;
        }
        ple_buf ^= 1;
        stats_.ms_ple += ms_since(tp);
        return true;
    };
    struct Restore {
        Impl& m;
        float *R, *mixed, *inj;
        uint16_t* mixed_h;
        ~Restore() { m.R = R; m.mixed = mixed; m.inj = inj; m.mixed_h = mixed_h; }
    } restore{m, m.R, m.mixed, m.inj, m.mixed_h};
    float* const R_chunk = m.R;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    double ms_attn = 0, ms_experts = 0, ms_host_tables = 0, ms_wait_a = 0;
    const int32_t NEr = strata::prefill::lm_expert_count(g.n_expert, NE);
    const env_cfg::ScopedRunEnv run_env_scope;
    std::vector<int> pf_job((size_t) NEr, -1);
    const bool pf_on = [] { const char* e = std::getenv("STRATA_LM_PREFETCH"); return e == nullptr || e[0] != '0'; }();
    const bool lm_gr_unfused = gr_unfused();
    const bool lm_qsa_fuse_nr = qsa_fuse_nr();
    const bool lm_qsa_fuse_gate = qsa_fuse_gate();
    int kv_reuse = -1;
    uint64_t copied_pages = 0, reused_pages = 0;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (const int v = pf_parse_flag01(std::getenv("STRATA_PF_LM_KV_REUSE")); v >= 0 &&
        !m.pp && LB == 0 && LE == L && !m.kv_paged && m.stage.present()) {
        cudaDeviceProp prop{};
        if (cached_device_properties(m.device, prop) && prop.warpSize == 32 &&
            strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) kv_reuse = v;
    }
#endif
    const bool lm_select_old = env_cfg::select_old();
    const bool lm_dense = DenseQsa::enabled(m.device, !m.pp && LB == 0 && LE == L, lm_select_old);
    DenseQsa dense_qsa;
    const bool lm_prompt_attn_old = env_cfg::prompt_attn_old();
    int lm_page_wave = -1, lm_query_suffix = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int lm_page_asked = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_QSA_PAGE_WAVE"));
    const int lm_suffix_asked = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_QSA_QUERY_SUFFIX"));
    if ((lm_page_asked >= 0 || lm_suffix_asked >= 0) && lm_dense && !lm_prompt_attn_old && !m.kv_paged &&
        !multi && !given_super && !next_ && !hand_in_ && !remote_prefill() && !std::getenv("STRATA_QSA_STAT") &&
        strata::kernels::cpu::is_swift_iq3_xxs(lay, g) && moe_metadata_gfx1101()) {
        lm_page_wave = lm_page_asked;
#if defined(STRATA_WMMA_GFX11)
        if (!m.f16_io && !m.mixed_bf_lo && !std::getenv("STRATA_COLD_TRACE"))
            lm_query_suffix = lm_suffix_asked;
#endif
    }
#endif
    const bool kv_ab_probe = moe_metadata_mode(std::getenv("STRATA_PF_KV_AB_PROBE")) == 1;
    const GdnRunEnv lm_gdn_env = GdnRunEnv::load();
    const auto& lm_mmq_plan = mmq_plan();
    const auto& lm_rope_sc = strata::kernels::rope_scaling();
    const bool lm_qsa_probe = (lm_page_wave >= 0 || lm_query_suffix >= 0 || lb.qsa_rope_mode >= 0) && kv_ab_probe;
    uint64_t lm_rope_chunks = 0, lm_rope_rows = 0;
    QsaRopeUse lm_rope_use;
    const bool lm_group_gather = env_cfg::prefill_group_gather();
    const bool lm_stream_ahead = stream_ahead_enabled();
    int lm_csr_mode = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (const int mode = moe_metadata_mode(std::getenv("STRATA_PF_LM_CSR_COMPACT"));
        mode >= 0 && !m.pp && LB == 0 && LE == L && moe_metadata_gfx1101()) lm_csr_mode = mode;
#endif
    int lm_byte_mode = -1, lm_gate_mode = -1, lm_h11p_mode = -1, lm_mix_store_mode = -1;
    bool lm_swift_probe = false;
    int lm_router_map_mode = -1;
    int32_t* lm_router_map_dev = nullptr;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int map_request = swift_lm_router_mode(std::getenv("STRATA_PF_SWIFT_LM_ROUTER_MAP"));
    const int byte_request = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_ID8"));
    const int gate_request = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_GATE"));
    const int h11p_request = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_H11P"));
    const int lm_mix_store_request = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_MIXED_IMAGES"));
    if ((byte_request >= 0 || gate_request >= 0 || h11p_request >= 0 || lm_mix_store_request >= 0 ||
         map_request >= 0) &&
        !m.pp && LB == 0 && LE == L && N == 2048 && K == 8 && NEr == 256 &&
        strata::kernels::cpu::is_swift_iq3_xxs(lay, g) && moe_metadata_gfx1101()) {
        lm_byte_mode = byte_request;
        lm_gate_mode = gate_request;
        if (!multi && !given_super && !next_ && !hand_in_ && !remote_prefill() &&
            !env_cfg::dbg_feat_path() && !env_cfg::dbg_route_override_path()) {
            lm_router_map_mode = map_request;
            if (map_request > 0 && lb.idsw_host) {
                void* alias = nullptr;
                if (cudaHostGetDevicePointer(&alias, lb.idsw_host, 0) == cudaSuccess)
                    lm_router_map_dev = static_cast<int32_t*>(alias);
                else
                    (void) cudaGetLastError();
            }
        }
        if (!tap_block_input_ || tap_layers_.empty()) lm_mix_store_mode = lm_mix_store_request;
        if (kFF == 512 && !m.fused_bufs && !m.group_cap && lb.xa == nullptr &&
            m.Hh && m.GU && m.Dm && lb.mixed_h && fused::h11p_wanted())
            lm_h11p_mode = h11p_request;
        lm_swift_probe = kv_ab_probe;
    }
    const bool lm_wave8 = lm_byte_mode == 1 && moe_metadata_mode(std::getenv("STRATA_PF_MOE_ROUTE_WAVE8")) == 1;
#endif
    // The compact admission above also checks device and pipeline topology.
    const int lm_weight_mode = lm_csr_mode == 1
        ? moe_metadata_mode(std::getenv("STRATA_PF_LM_DEVICE_WEIGHTS")) : -1;
    const bool lm_csr_probe = lm_csr_mode >= 0 && kv_ab_probe;
    const bool lm_mmq_tier_sort = detail::mmq_tier_sort_requested();
    struct LmStagerDrain {
        Stager* st = nullptr;
        void finish() {
            if (Stager* live = std::exchange(st, nullptr)) live->finish();
        }
        ~LmStagerDrain() { finish(); }
    } lm_stager;
    auto lm_prefetch = [&](int64_t l) -> bool {
        std::fill(pf_job.begin(), pf_job.end(), -1);
        if (m.src == nullptr || !pf_on) return true;
        // Discover and build in one pass reusing persistent scratch (Stager::start swaps buffers to retain capacity).
        auto& js = m.run_scratch.stager_jobs;
        js.clear();
        const size_t blob_bytes = lay.blob_bytes(l);
        strata::prefill::visit_lm_streamed_experts(l, NEr, m.cache ? m.host_res : nullptr,
            [&](int64_t ll, int32_t e) { return m.src->pinned(ll, e); },
            [&](int32_t e) {
                if (js.capacity() < size_t(NEr)) js.reserve(size_t(NEr));
                pf_job[size_t(e)] = int(js.size());
                const uint8_t* b = m.src->transient(l, e) ? nullptr : m.src->blob_stable(l, e);
                if (b) js.push_back({b, blob_bytes});
                else js.push_back({nullptr, blob_bytes, m.src, int32_t(l), e});
            });
        if (!js.empty()) {
            m.stager->start(std::move(js));
            lm_stager.st = m.stager.get();
        }
        return true;
    };
    int64_t lm_streamed = 0, lm_resident = 0, lm_groups = 0, lm_supers = 0, lm_groups_f16 = 0, lm_groups_fz = 0;
    uint64_t lm_bytes = 0;
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;

    // Hoisted per-layer scratch vectors for lm_experts (pre-reserved; zero per-layer/per-super-chunk reallocations).
    struct LmEntry { int32_t e, r0, nr; };
    struct LmGrp { size_t j0, j1; int32_t r0, nr, maxr; int64_t b_at, u_at, uo_at, nu; };
    const size_t ner_cap = (size_t) std::max<int32_t>(NEr, 1) + 1;
    std::vector<int32_t> lm_cnt, lm_off, lm_uniq, lm_slot, lm_fillp, lm_route_words;
    lm_cnt.reserve(ner_cap); lm_off.reserve(ner_cap); lm_uniq.reserve(ner_cap); lm_fillp.reserve(ner_cap);
    auto& lm_fill = m.run_scratch.fill; lm_fill.clear(); if (lm_fill.capacity() < ner_cap) lm_fill.reserve(ner_cap);
    auto& lm_layer_pin = m.run_scratch.layer_pin; lm_layer_pin.clear(); if (lm_layer_pin.capacity() < ner_cap) lm_layer_pin.reserve(ner_cap);
    auto& lm_job_of = m.run_scratch.job_of; lm_job_of.clear(); if (lm_job_of.capacity() < ner_cap) lm_job_of.reserve(ner_cap);
    auto& lm_stage_of = m.run_scratch.stage_of; lm_stage_of.clear(); if (lm_stage_of.capacity() < ner_cap) lm_stage_of.reserve(ner_cap);
    std::vector<float> lm_row_w;
    std::vector<LmEntry> lm_ents; lm_ents.reserve(ner_cap);
    std::vector<LmGrp> lm_grps; lm_grps.reserve(ner_cap);
    std::vector<size_t> lm_last_ent, lm_ent_u; lm_last_ent.reserve(ner_cap); lm_ent_u.reserve(ner_cap);
    #include "prefill_lm_experts.inl"
#if defined(STRATA_HAVE_DFLASH2)
    auto& tap_slot = m.run_scratch.tap_slot;
    tap_slot.clear();
    const bool tap_on = !tap_layers_.empty() && on_taps && segs.size() == 1 && LB == 0 && LE == L && tap_cap_ > 0;
    if (tap_on) {
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_layers_.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        const auto lm_taps = core::tap_plan::stage_layers(
            tap_layers_, tap_block_input_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output,
            stage_lb_, stage_le_, g.n_layers);
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < lm_taps.size(); ++i) tap_slot[(size_t) lm_taps[i]] = (int) i;
    } else if (!tap_layers_.empty()) {
        err = "prefill (layer-major): the DFlash2 taps are not supported for this read";
        return false;
    }
#endif
    // Uses shared kPfHcNames from prefill_helpers.inl (zero per-half/per-layer/per-chunk std::string heap allocations).
    constexpr int step_words = strata::kernels::kStepCount;
    const bool residual_slots_probe = lb.residual_slots_mode >= 0 && kv_ab_probe;
    std::vector<strata::prefill::LmQsaStepSpan> step_spans;
    std::vector<int32_t> step_image;
    uint64_t step_writes = 0, step_upload_bytes = 0, step_chunks = 0;
    uint64_t lm_mix_candidates = 0, retained_slot_supers = 0;
    for (size_t sci = 0; sci < supers.size(); ++sci) {
        const std::vector<LmSub>& subs = supers[sci];
        if (subs.empty()) continue;
        int64_t Sn = 0;
        for (const LmSub& sb : subs) Sn = std::max(Sn, sb.t0 + sb.T);
        QsaRopeChunk lm_angles;
        bool try_lm_angles = lb.qsa_rope_angles && !multi && !given_super &&
            swift_lm_rope_covers(subs, segs[0].pos0, segs[0].n, Sn);
#if defined(STRATA_HAVE_DFLASH2)
        const int64_t super_pos = segs[0].pos0 + subs[0].c0;
        const int64_t tap_s0 = tap_on ? std::min<int64_t>(Sn, std::max<int64_t>(0, tap_first_ - super_pos)) : Sn;
        const int64_t tap_super_rows = Sn - tap_s0;
        if (tap_on && tap_super_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the super-chunk's tapped rows"; return false; }
#endif
        // Every sub-chunk and the host reader must agree on one byte stride.
        const bool lm_byte_ids = lm_byte_mode == 1 && Sn > 0 && Sn <= INT32_MAX / 8 && Sn <= lb.S;
        const auto lm_router_handoff = swift_lm_router_handoff(lm_router_map_mode, Sn, lb.S, lb.idsw_host_n,
                                                              lm_router_map_dev != nullptr, lm_weight_mode == 1);
        auto* const router_ids = lm_router_handoff.mapped_ids ? lm_router_map_dev : lb.ids;
        auto* const router_weights = lm_router_handoff.mapped_weights
            ? reinterpret_cast<float*>(lm_router_map_dev + lm_router_handoff.weights_word_offset()) : lb.w;
        const int64_t nc = (int64_t) subs.size();
        const bool residual_slots_eligible = lb.residual_slots_mode >= 0 && R_chunk && lb.R2 &&
            strata::prefill::swift_lm_keep_residual_slots(nc, lb.r_dev, LB != 0 || LE != L || next_, !multi && !given_super);
        const bool resident_slots = residual_slots_eligible && lb.residual_slots_mode == 1;
        const bool move_residual = !lb.r_dev && !resident_slots;
        retained_slot_supers += resident_slots;
        if (move_residual && (lb.no_residual_host || !lb.R_host)) {
            err = "prefill (layer-major): persistent residual slots no longer cover the super-chunk";
            return false;
        }
        if (residual_slots_probe && residual_slots_eligible)
            std::fprintf(stderr, "strata prefill: Swift LM residual slots mode=%d super=%zu rows=%lld chunks=%lld d2h=%llu h2d=%llu\n",
                         lb.residual_slots_mode, sci, (long long) Sn, (long long) nc,
                         (unsigned long long) (resident_slots ? 0 : uint64_t(Sn) * D * sizeof(float) * (LE-LB)),
                         (unsigned long long) (resident_slots ? 0 : uint64_t(Sn) * D * sizeof(float) * (LE-LB)));
        const bool keep_hc_up_views = lb.hc_ffn_up && nc > 1;
        if (lb.qsa_steps_probe) step_chunks += uint64_t(nc);
        if (lb.qsa_steps) {
            if (Sn <= 0 || Sn > lb.S) { err = "prefill: shared QSA steps do not fit the super-chunk"; return false; }
            step_spans.clear();
            step_spans.reserve(subs.size());
            for (const auto& sb : subs) {
                if (sb.seg < 0 || size_t(sb.seg) >= segs.size() || sb.c0 < 0 ||
                    segs[size_t(sb.seg)].pos0 < 0 || sb.c0 > INT32_MAX - segs[size_t(sb.seg)].pos0) {
                    err = "prefill: invalid segment for shared QSA steps";
                    return false;
                }
                step_spans.push_back({sb.t0, segs[size_t(sb.seg)].pos0 + sb.c0, sb.T});
            }
            step_image.resize(size_t(Sn) * step_words);
            if (!strata::prefill::write_lm_qsa_steps(step_image.data(), lb.S, step_spans, Sn,
                    [&](int32_t* dst, int64_t pos, int64_t count) {
                        fill_prefill_qsa_steps(dst, pos, count, s, strata::kernels::qsa_step_fill);
                    })) {
                err = "prefill: incomplete shared QSA step image";
                return false;
            }
            const size_t bytes = step_image.size() * sizeof(int32_t);
            if (bytes > 0 && m.up_ring.h2d(lb.qsa_steps, step_image.data(), bytes, cs) != cudaSuccess) {
                err = "prefill: shared layer-major QSA steps could not be uploaded";
                return false;
            }
            ++step_writes;
            step_upload_bytes += bytes;
        }
        int64_t last_seg0 = -1;
        for (int64_t c = 0; c < nc; ++c) if (subs[(size_t) c].seg == 0) last_seg0 = c;
        ++lm_supers;
        lm_mid_ = true;
        for (int64_t l = LB; l <= LE; ++l) {
            const auto ta = Clock::now();
            if (l < LE && !lm_prefetch(l)) return false;
            auto r_buf = [&](int64_t c) { return (c & 1) ? lb.R2 : R_chunk; };
            auto issue_up = [&](int64_t c) {
                const int64_t TT = subs[(size_t) c].T;
                if (TT > 0 && !pf_copy_ok(cudaMemcpyAsync(r_buf(c), lb.R_host + (size_t) subs[(size_t) c].t0 * D,
                                                          (size_t) TT * D * 4, cudaMemcpyHostToDevice, m.copy),
                                          err, "layer-major residual upload"))
                    return false;
                return pf_copy_ok(cudaEventRecord(lb.ev_in[c & 1], m.copy), err, "layer-major upload fence");
            };
            auto release_residual = [&](int64_t c) {
                return pf_copy_ok(cudaEventRecord(lb.ev_done[c & 1], cs), err, "layer-major residual fence") &&
                       pf_copy_ok(cudaStreamWaitEvent(m.copy, lb.ev_done[c & 1], 0), err, "layer-major residual wait");
            };
            if (move_residual && l > 0 && !issue_up(0)) return false;
            const auto ordinal = lm_mixer_ordinals(g, l);
            const bool is_qsa = l < LE && core::is_qsa_layer(g, l);
            const bool ffn_fp32 = l < LE && (lm_mmq_plan.layer[(size_t) l] ||
                                      (lb.xa && lm_fused_layer(l, m.group_cap > 0)));
            if (l < LE && lm_mix_store_mode >= 0 && lm_swift_probe)
                lm_mix_candidates += uint64_t(Sn) * (ffn_fp32 ? 1 : 2);
            LmKvPrefix prefix;
            strata::prefill::LmHcUpViews<core::WeightRef> hc_up_views;
            for (int64_t c = 0; c < nc; ++c) {
                if (should_stop && should_stop()) { err = "cancelled"; return false; }
                core::progress_beat();
                const LmSub& sub = subs[(size_t) c];
                const Seg& sgm = segs[(size_t) sub.seg];
                const int64_t* const tokens = sgm.tokens;
                ssp = ss_of((size_t) sub.seg);
                core::progress_at("reading the prompt (layer-major): layer", l, sgm.pos0 + sub.c0);
                const int64_t c0 = sub.c0;
                const int64_t T = sub.T, p0 = sgm.pos0 + c0;
                const int64_t t0 = sub.t0;
                const int64_t gi = flat_base[sci] + c;
                // c is 0 or 1 on the retained route. No later chunk
                // aliases its buffer while this super-chunk is live.
                m.R = lb.r_dev ? lb.R + t0 * D : r_buf(c);
                if (move_residual) {
                    if (l > 0) {
                        if (c + 1 < nc && !issue_up(c + 1)) return false;
                        if (!pf_copy_ok(cudaStreamWaitEvent(cs, lb.ev_in[c & 1], 0), err, "layer-major in wait")) return false;
                    } else {
                        if (!pf_copy_ok(cudaStreamWaitEvent(cs, lb.ev_out[c & 1], 0), err, "layer-major out wait")) return false;
                    }
                }
                m.mixed = lb.mixed ? lb.mixed + t0 * N : nullptr;
                m.mixed_h = lb.mixed_h + t0 * N;
                m.inj = lb.inj + t0 * HC;
                float* const acc = lb.acc + t0 * N;
                if (l == 0) {
                    pt.mark(kPfStart, cs);
                    bool batched = false, embed_residual = false;
                    if (!try_batched_embed_gather(m, g, tokens, c0, T, p0, nullptr, true, cs, batched,
                                                   embed_residual, swift_embed, err))
                        return false;
                    for (int64_t t = 0; !batched && t < T; ++t)
                        if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, cs, err)) return false;
                    if (!embed_residual) gr_broadcast(m.emb, m.R, T, cs);
                    if (ple_on && !ple_next.valid())
                        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, gi, b = ple_buf] {
                            strata::aux_cpus::pin_current_thread();
                            return ple_gather(gi, b, ple_next_err);
                        });
                    {
                        std::array<int32_t, 2>& pvv = prevs[(size_t) sub.seg];
                        if (T > 0) {
                            pvv[0] = T == 1 ? pvv[1] : (int32_t) tokens[c0 + T - 2];
                            pvv[1] = (int32_t) tokens[c0 + T - 1];
                        }
                    }
                } else if (l > LB) {
                    gr_write(m.R, acc, m.inj, HC, T, cs);
                    if (strata::kernels::cvec().covers(l - 1))
                        strata::kernels::cvec_apply(m.R, l - 1, T, D, nullptr, 0, nullptr, 0, false, cs);
#if defined(STRATA_HAVE_DFLASH2)
                    if (tap_on && !tap_block_input_ && tap_slot[(size_t) (l - 1)] >= 0) {
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.R + lo * D,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_layers_.size() * (size_t) N + (size_t) tap_slot[(size_t) (l - 1)] * (size_t) N,
                                                          (int64_t) tap_layers_.size() * N, N, (int) HC, (int) (T - lo), cs);
                    }
#endif
                }
                if (l == LE && next_ != nullptr) {
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (c == 0 && next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
                    if (!release_residual(c)) return false;
                    if (T > 0 && cudaMemcpyAsync(next_->impl_->lm.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4,
                                                 cudaMemcpyDeviceToHost, m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the layer split's hand-off failed";
                        return false;
                    }
                    if (!pf_copy_ok(cudaEventRecord(lb.ev_out[c & 1], m.copy), err, "layer-major download fence")) return false;
                    continue;
                }
                if (l == LE) {
                    stats_.tokens += T;
                    ++stats_.chunks;
                    if (!dump_final_residuals_64(m.R, T, p0, c0, cs, err)) return false;
                    if (on_chunk || on_stage_chunk) {
                        if (const cudaError_t st = pf_sync_stream_fast((hipStream_t) cs); st != cudaSuccess) {
                            err = std::string("prefill: ") + cudaGetErrorString(st);
                            return false;
                        }
                        lm_mid_ = c != last_seg0 && last_seg0 >= 0;
                        if (sub.seg == 0) {
                            if (on_stage_chunk && !lm_mid_ && !on_stage_chunk(p0 + T, err)) return false;
                            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
                        }
                    }
                    // Unlike a normal layer the last stage has no download to
                    // fence the slot. The lookahead at c+1 uploads c+2 into
                    // this same buffer while gr_write/taps may still read it.
                    if (move_residual && c + 2 < nc && !release_residual(c)) return false;
                    continue;
                }
                const core::LayerView v(*m.wt, l);
                if (l == 1 && ple_on && !ple_land(gi, T)) return false;
                if (l == 1 && ple_on) {
                    if (!run_ple_block(m, ssp->ple_hist, m.ss->ple.w, m.ss->ple.scratch, T, ple_batch, ple_recompute, cs,
                                       pt, stats_.ms_ple, err, ple_image.packed, ple_image.packed, nullptr, ple_image.groups))
                        return false;
                }
                const int32_t* step_host = lb.qsa_steps ? step_image.data() + size_t(t0) * step_words : m.steps_host.data();
                const int32_t* step_dev = lb.qsa_steps ? lb.qsa_steps + size_t(t0) * step_words : m.steps_dev;
                if (!lb.qsa_steps && is_qsa && T > 0) {
                    fill_prefill_qsa_steps(m.steps_host.data(), p0, T, s, strata::kernels::qsa_step_fill);
                    const size_t bytes = size_t(T) * step_words * sizeof(int32_t);
                    if (bytes > 0 && m.up_ring.h2d(m.steps_dev, m.steps_host.data(), bytes, cs) != cudaSuccess) {
                        err = "prefill: the QSA step records' upload failed";
                        return false;
                    }
                    if (lb.qsa_steps_probe) { ++step_writes; step_upload_bytes += bytes; }
                }
                bool normed = false;
                for (int half = 0; half < 2; ++half) {
                    const std::string& sn = kPfHcNames[half][0];
                    const std::string& sd = kPfHcNames[half][1];
                    const std::string& su = kPfHcNames[half][2];
                    const std::string& si = kPfHcNames[half][3];
                    const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                          *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                    if (!wn || !wd || !wu || !wi) return false;
                    core::WeightRef wd_q8, wu_q8;
                    pt.mark(kPfHc, cs);
                    const bool compact_up = lb.hc_up_views_mode >= 0 && !wu->data && wu->hc_up_exact_q8;
                    uint16_t* const up_scratch = keep_hc_up_views && half ? lb.hc_ffn_up : m.hc_fp16_up;
                    if (compact_up && keep_hc_up_views && wd->data && !wd->hc_q8 && !wd->q8_scale) {
                        const auto use = hc_up_views.use(unsigned(half), wu, [&](const core::WeightRef& src, core::WeightRef& view) {
                            const core::WeightRef* stored = &src;
                            if (!hc_acquire_views(wd, stored, wd_q8, view, up_scratch,
                                                  m.ss->hc_fp16_view_elements, cs, err)) return false;
                            if (stored == &view) return true;
                            err = "prefill: did not materialize the compact layer-major HC Up view";
                            return false;
                        });
                        if (use == strata::prefill::LmHcUpView::Failed) return false;
                        hc_up_restored += use == strata::prefill::LmHcUpView::Restored;
                        hc_up_reused += use == strata::prefill::LmHcUpView::Reused;
                    } else {
                        if (keep_hc_up_views) hc_up_views.invalidate(unsigned(half));
                        if (!hc_acquire_views(wd, wu, wd_q8, wu_q8,
                                              up_scratch, m.ss->hc_fp16_view_elements, cs, err)) return false;
                        hc_up_restored += compact_up;
                    }
                    if (lm_gr_unfused) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, cs, m.xn16_lo);
                    else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, cs, m.xn16_lo);
                    normed = false;
                    if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, 0, cs)) return false;
                    gr_silu(m.lo, m.lo16, T, cs, m.lo16_lo);
                    if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, cs)) return false;
                    if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo, 0, cs)) return false;
                    // Even when MMQ needs the FP32 slab for some expert
                    // halves, GDN and QSA have only narrow-image consumers.
                    float* mix_out = lm_mix_store_mode == 1 && (half == 0 || !ffn_fp32) ? nullptr : m.mixed;
                    if (lm_gr_unfused) gr_mix(m.xn, m.gated, mix_out, m.mixed_bf, T, cs, m.mixed_h, m.mixed_bf_lo);
                    else gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, mix_out, m.mixed_bf, T, cs, m.mixed_h,
                                  m.mixed_bf_lo);
                    if (wd_q8.data && wd_q8.hc_q8) {
                        core::NativeDense::hc_bf16_release(cs, 0, 0);
                        core::NativeDense::hc_bf16_release(cs, 1, 0);
                    }
#if defined(STRATA_HAVE_DFLASH2)
                    if (half == 0 && tap_on && tap_block_input_ && tap_slot[(size_t) l] >= 0) {
                        const int64_t lo = std::min<int64_t>(T, std::max<int64_t>(0, tap_s0 - t0));
                        if (lo < T)
                            strata::kernels::df2_tap_rows(m.mixed + lo * N,
                                                          tap_dev_ + (size_t) (t0 + lo - tap_s0) * tap_layers_.size() * (size_t) N + (size_t) tap_slot[(size_t) l] * (size_t) N,
                                                          (int64_t) tap_layers_.size() * N, N, 1, (int) (T - lo), cs);
                    }
#endif
                    if (half == 0 && !is_qsa) {
                        if (!run_gdn_mixer(m, g, v, ssp->gdn_state, ssp->gdn_ord0, ordinal.gdn, gdn_floats, T, 0,
                                           false, false, cs, pt, err, l, p0, &lm_gdn_env)) return false;
                    } else if (half == 0) {
                        const core::QsaState& st = ssp->qsa_states[ordinal.qsa];
                        const core::WeightRef *wq = need(v, "attn_q.weight", err), *wk = need(v, "attn_k.weight", err),
                                              *wv = need(v, "attn_v.weight", err), *wo = need(v, "attn_output.weight", err),
                                              *wik = need(v, "indexer.k_proj.weight", err),
                                              *wiq = need(v, "indexer.q_proj.weight", err),
                                              *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                              *wiqn = need(v, "indexer.q_norm.weight", err),
                                              *wikn = need(v, "indexer.k_norm.weight", err);
                        if (!wq || !wk || !wv || !wo || !wik || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                        pt.mark(kPfQsa, cs);
                        if (!native_proj(m.gemm, wk, m.mixed_h, m.Kc, T, ProjectionName(v, "attn_k.weight"), err)) return false;
                        if (!native_proj(m.gemm, wv, m.mixed_h, m.Vc, T, ProjectionName(v, "attn_v.weight"), err)) return false;
                        if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, ProjectionName(v, "attn_q.weight"), err)) return false;
                        if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, ProjectionName(v, "indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        const int64_t identity_rows = lm_dense ? qsa_dense_batches(m.score_slab, step_host, T, m.cap) : 0;
                        const bool all_dense = identity_rows == T;
                        auto query = qsa_query_span(p0, T, all_dense ? T : 0, N, kIdxQW);
                        if (!all_dense) {
                            bool query_projected = false;
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11) && defined(__linux__)
                            const int64_t dead = swift_lm_query_skip(1, T, identity_rows, lm_query_suffix >= 0);
                            if (dead && m.mixed_bf && m.q_idx && wiq->resident && wiq->data &&
                                wiq->kind == core::WeightKind::Bf16InF32 && !wiq->hc_fp16 && !wiq->q8_scale &&
                                wiq->ne0 == N && wiq->ne1 == kIdxQW && wiq->elements == N * kIdxQW &&
                                wiq->bytes == N * kIdxQW * sizeof(uint16_t)) {
                                const auto requested = qsa_query_span(p0, T, lm_query_suffix == 1 ? dead : 0, N, kIdxQW);
                                query_projected = strata_wmma_qsa_query_bf16(m.mixed_bf + requested.x0,
                                    (const uint16_t*) wiq->data, m.q_idx + requested.q0, requested.rows, cs);
                                if (query_projected) query = requested;
                                if (lm_qsa_probe)
                                    std::fprintf(stderr, "strata prefill: Swift LM QSA suffix mode=%d layer=%lld pos=%lld rows=%lld ran=%d projected=%lld\n",
                                        lm_query_suffix, (long long) l, (long long) p0, (long long) T,
                                        int(query_projected), (long long) query.rows);
                            }
#endif
                            if (!query_projected && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T,
                                    ProjectionName(v, "indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                        }
#if defined(STRATA_USE_HIP) && defined(__linux__)
                        if (try_lm_angles && lm_qsa_fuse_nr) {
                            try_lm_angles = false;
                            const int64_t origin = segs[0].pos0 + subs[0].c0;
                            if (enqueue_qsa_rope_chunk(lb.qsa_rope_angles, origin, Sn, lm_rope_sc, cs)) {
                                lm_angles = {lb.qsa_rope_angles, origin, Sn};
                                ++lm_rope_chunks;
                                lm_rope_rows += uint64_t(Sn);
                            }
                        }
#else
                        (void) try_lm_angles;
#endif
                        if (lm_qsa_fuse_nr) {
                            const auto path = rms_rope_rows(m.Kc, 512, 256, m.Kc, 512, (const float*) wkn->data,
                                T, 2, 256, EPS, p0, lm_rope_sc, cs, lm_angles);
                            if (lm_qsa_probe && lb.qsa_rope_mode >= 0) lm_rope_use.note(path, T * 2);
                        } else {
                            rms_rows(m.Kc, (const float*) wkn->data, T * 2, 256, 256, EPS, cs);
                            rope(m.Kc, T, 2, 256, 512, p0, lm_rope_sc, cs);
                        }
                        const bool staged = !m.kv_paged && st.kv_mode == 1;
                        if (m.kv_paged && !paged_kv_state(st, s)) {
                            err = "prefill (layer-major): a segment did not provide the planned paged KV layout";
                            return false;
                        }
                        // Append mirrors the exact same values into this identity
                        // stage and the host copy. Attention only reads it. In
                        // particular a partial last page is live up to p0 only.
                        const bool reuse = kv_reuse == 1 && prefix.advance(sub.seg, p0, T,
                            staged && st.host.present() && !st.host.cold.active());
                        if (staged && kv_reuse >= 0)
                            (reuse ? reused_pages : copied_pages) += (p0 + s.page_size - 1) / s.page_size;
                        if (staged && !reuse) {
                            pt.mark(kPfKvStage, cs);
                            strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                                core::qsa_kv_format(st),
                                                                (p0 + s.page_size - 1) / s.page_size, s, cs);
                            pt.mark(kPfQsa, cs);
                        }
                        run_qsa_kv_append(m, st, s, T, p0, staged, cs);
                        run_qsa_query_prep(m, st, wqn, wiqn, T, p0, cs, query, lm_angles,
                                           lm_qsa_probe && lb.qsa_rope_mode >= 0 ? &lm_rope_use : nullptr);
                        if (!run_qsa_indexer_append(m, st, s, wikn, T, p0, cs, pt, err, {step_host, step_dev})) return false;
                        pt.mark(kPfQsaSel, cs);
                        const bool wave_eligible = qsa_prefill_wave_requested(lm_page_wave, T, lm_prompt_attn_old) &&
                            !m.kv_paged && st.kv_int8 && !st.kv_rot && !st.kv_hybrid && !st.kv_q4 &&
                            !st.host.cold.active() && s.page_size == 4 && s.idx_block == 4 && s.idx_top_k == 2048 &&
                            m.cap == 2051;
                        const auto dense_plan = swift_lm_dense_plan(lm_page_wave, T, identity_rows, wave_eligible);
                        dense_qsa.emit(m, s, step_dev, dense_plan.before());
                        for (int64_t next = identity_rows; next < T;) {
                            const int64_t q0 = next;
                            const auto tile = qsa_score_batch(m.score_slab, step_host, T, q0);
                            if (tile.rows < 1) { err = "prefill (layer-major): invalid QSA score slab"; return false; }
                            const int64_t nb = tile.rows;
                            const int64_t pitch = tile.pitch;
                            if (m.score_slab.compact) {
                                ++qsa_score_tiles;
                                qsa_score_peak_pitch = std::max(qsa_score_peak_pitch, pitch);
                            }
                            next += nb;
                            const int32_t* steps0 = step_dev + q0 * strata::kernels::kStepCount;
                            const int64_t active = (int64_t) step_host[(size_t) ((q0 + nb - 1) * strata::kernels::kStepCount +
                                                                                    strata::kernels::kStepNBid)] + 1;
                            qsa_select_tile(m, st, s, steps0, q0, nb, pitch, active, lm_select_old);
                        }
                        const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                           : core::qsa_attn_pools(st);
                        pt.mark(kPfQsaAttn, cs);
                        const bool old_attn = lm_prompt_attn_old;
                        if (m.kv_paged) {
                            if (!run_qsa_paged_attn(m, st, s, T, p0, 0, old_attn, lm_qsa_fuse_gate, false, cs, err, {step_host, step_dev})) return false;
                            pt.mark(kPfQsa, cs);
                        } else {
                            const bool gate_asked = !old_attn && (!st.kv_rot || st.kv_q4 || st.kv_hybrid) && lm_qsa_fuse_gate;
                            const bool wave_ran = wave_eligible && strata::kernels::qsa_prompt_attn_page_wave(
                                m.q, pools, m.sel_ids, step_dev, m.cap, s, gate_asked ? nullptr : m.attn, T, cs,
                                lm_page_wave, gate_asked ? m.Qf : nullptr, gate_asked ? m.attn_h : nullptr, gate_asked ? ZV : 0);
                            // The selector slab aliases other temporaries.
                            // Never send a deferred prefix to stock attention.
                            dense_qsa.emit(m, s, step_dev, dense_plan.rebuild(wave_ran));
                            if (wave_eligible && lm_qsa_probe) {
                                const int64_t omitted = dense_plan.omitted(wave_ran);
                                uint64_t words = 0;
                                for (int64_t r = 0; r < omitted; ++r)
                                    words += uint64_t(step_host[size_t(r) * step_words + strata::kernels::kStepNKv]);
                                std::fprintf(stderr, "strata prefill: Swift LM QSA page wave mode=%d layer=%lld pos=%lld rows=%lld ran=%d omitted=%lld id_words=%llu\n",
                                    lm_page_wave, (long long) l, (long long) p0, (long long) T, int(wave_ran),
                                    (long long) omitted, (unsigned long long) words);
                            }
                            const bool gated = gate_asked && (wave_ran ||
                                strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, step_dev, m.cap, s,
                                                                           m.Qf, m.attn_h, ZV, T, cs));
                            if (!wave_ran && !gated && (old_attn ||
                                !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, step_dev, m.cap, s, m.attn, T, cs)))
                                for (int64_t q0 = 0; q0 < T; q0 += m.attn_batch) {
                                    const int64_t nb = std::min(m.attn_batch, T - q0);
                                    strata::kernels::qsa_decode_attn_batch(m.q + q0 * kQW, pools, m.sel_ids + q0 * m.cap,
                                                                           step_dev + q0 * strata::kernels::kStepCount, m.cap,
                                                                           s, m.attn_scratch, m.attn + q0 * kQW, nb, cs);
                                }
                            if (!gated && (st.kv_rot || st.kv_hybrid)) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, cs);
                            pt.mark(kPfQsa, cs);
                            if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, cs);
                        }
                        if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, ProjectionName(v, "attn_output.weight"), err)) return false;
                    } else {
                        const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                                              *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                                              *wsg = need(v, "ffn_gate_shexp.weight", err),
                                              *wsu = need(v, "ffn_up_shexp.weight", err),
                                              *wsd = need(v, "ffn_down_shexp.weight", err);
                        if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
                        pt.mark(kPfRouter, cs);
                        if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, ProjectionName(v, "ffn_gate_inp.weight"), err, 0, m.mixed_bf_lo)) return false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                        if (lm_byte_ids)
                            moe_route_swift_bytes(m.logits, reinterpret_cast<uint8_t*>(router_ids) + t0 * K,
                                                  router_weights + t0 * K, T, lm_wave8, cs);
                        else
#endif
                            route(m.logits, router_ids + t0 * K, router_weights + t0 * K, T, m.g->n_expert, cs);
                        if (!native_shared_gate_up(m.gemm, wsg, wsu, m.mixed_h, m.sgate, m.sup, m.sh_h,
                                                   T, v, cs, err, l, p0, int(kv_ab_probe))) return false;
                        if (!native_proj(m.gemm, wsd, m.sh_h, m.shared, T, ProjectionName(v, "ffn_down_shexp.weight"), err)) return false;
                        if (wgi->kind != core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
                        m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
                        if (m.mixed_bf_lo) m.gemm.bf16(m.mixed_bf_lo, (const uint16_t*) wgi->data, m.sg, T, 1, N, 0, 1.0f);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                        const bool gate_ok = lm_gate_mode >= 0 && T > 0 && T <= INT32_MAX / 8 &&
                            !((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(acc)) & 15);
                        if (gate_ok && lm_gate_mode == 1)
                            moe_swift_shared_init(m.shared, m.sg, acc, T, cs);
                        else
#endif
                            moe_shared_init(m.shared, m.sg, acc, T, cs);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                        if (lm_swift_probe && gate_ok)
                            std::fprintf(stderr, "strata prefill: Swift LM gate mode=%d layer=%lld pos=%lld rows=%lld\n",
                                         lm_gate_mode, (long long) l, (long long) p0, (long long) T);
#endif
                        break;
                    }
                    const core::WeightRef* wnn = nullptr;
                    if (!lm_gr_unfused) {
                        wnn = need(v, "hc_ffn_norm.weight", err);
                        if (!wnn) return false;
                    }
                    if (wnn) {
                        gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, cs,
                                         m.xn16_lo);
                        normed = true;
                    } else {
                        gr_write(m.R, m.bo, m.inj, HC, T, cs);
                    }
                }
                if (move_residual) {
                    if (!release_residual(c)) return false;
                    if (T > 0 && cudaMemcpyAsync(lb.R_host + (size_t) t0 * D, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost,
                                                 m.copy) != cudaSuccess) {
                        err = "prefill (layer-major): the residual rows' download failed";
                        return false;
                    }
                    if (!pf_copy_ok(cudaEventRecord(lb.ev_out[c & 1], m.copy), err, "layer-major download fence")) return false;
                }
            }
            ms_attn += ms_since(ta);
            if (l == LE) break;
            if (!lm_experts(l, Sn, lm_byte_ids, lm_router_handoff, subs)) return false;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_on && tap_super_rows > 0) {
            if (const cudaError_t st = pf_sync_stream_fast((hipStream_t) cs); st != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(st); return false; }
            if (!on_taps(tap_dev_, tap_super_rows, super_pos + tap_s0, err)) return false;
        }
#endif
        if (next_ != nullptr) {
            if (!pf_copy_ok(pf_sync_stream_fast((hipStream_t) cs), err, "layer-major split compute") ||
                !pf_copy_ok(pf_sync_stream_fast(m.copy), err, "layer-major split hand-off")) return false;
            if (on_stage_chunk && last_seg0 >= 0 &&
                !on_stage_chunk(segs[0].pos0 + subs[(size_t) last_seg0].c0 + subs[(size_t) last_seg0].T, err))
                return false;
            next_err_.clear();
            next_run_ = std::async(std::launch::async, [this, segs_c = std::make_shared<std::vector<Seg>>(segs), depth,
                                                        sp_super = std::make_shared<std::vector<LmSub>>(supers[sci])] {
                strata::aux_cpus::pin_current_thread();
                return next_->lm_run(*segs_c, depth + 1, sp_super.get(), next_err_);
            });
        }
    }
    lm_mid_ = false;
    if (ple_next.valid()) ple_next.wait();
    if (const cudaError_t st = pf_sync_stream_fast((hipStream_t) cs); st != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(st);
        return false;
    }
    if (const cudaError_t cst = pf_sync_stream_fast(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_reuse >= 0)
        std::fprintf(stderr, "strata prefill: layer-major KV reuse=%d copied_pages=%llu reused_pages=%llu page_size=%lld\n",
                     kv_reuse, (unsigned long long) copied_pages, (unsigned long long) reused_pages, (long long) s.page_size);
    if (ple_q8_probe)
        std::fprintf(stderr, "strata prefill: Swift LM PLE Q8 mode=%d chunks=%llu rows=%llu packed=%llu indexed=%llu bytes=%llu\n",
                     ple_q8_mode, static_cast<unsigned long long>(ple_chunks), static_cast<unsigned long long>(ple_rows),
                     static_cast<unsigned long long>(ple_packed_rows), static_cast<unsigned long long>(ple_indexed_rows),
                     static_cast<unsigned long long>(ple_upload_bytes));
    if (mmq_identity_mode >= 0 && m.ids_identity && kv_ab_probe)
        std::fprintf(stderr, "strata prefill: Swift MMQ identity mode=%d path=lm launches=%d entries=%zu\n",
                     mmq_identity_mode, int(mmq_identity.written),
                     mmq_identity.written ? mmq_ids_rows(size_t(m.T)) : size_t(0));
    if (lm_qsa_probe && lb.qsa_rope_mode >= 0)
        std::fprintf(stderr, "strata prefill: Swift LM QSA RoPE mode=%d scratch=%d supers=%llu produced=%llu heads=%lld reused=%lld\n",
                     lb.qsa_rope_mode, int(lb.qsa_rope_angles != nullptr),
                     (unsigned long long) lm_rope_chunks, (unsigned long long) lm_rope_rows,
                     (long long) lm_rope_use.heads, (long long) lm_rope_use.reused);
    dense_qsa.report();
    report_qsa_score_slab(m.score_slab, qsa_score_tiles, qsa_score_peak_pitch);
    if (m.kv_paged) {
        for (size_t i = 0; i < segs.size(); ++i)
            if (!check_paged_kv(*ss_of(i), err)) return false;
    }
    stats_.ms_total += ms_since(t_start);
    if (lb.hc_up_views_mode >= 0 && hc_up_restored)
        std::fprintf(stderr, "strata prefill: layer-major compact HC Up request=%d scratch=%llu restores=%llu reuses=%llu bf16_write_bytes=%llu\n",
                     lb.hc_up_views_mode,
                     static_cast<unsigned long long>(lb.hc_ffn_up ? m.ss->hc_fp16_view_elements * sizeof(uint16_t) : 0),
                     static_cast<unsigned long long>(hc_up_restored), static_cast<unsigned long long>(hc_up_reused),
                     static_cast<unsigned long long>(hc_up_restored * m.ss->hc_fp16_view_elements * sizeof(uint16_t)));
    if (lb.qsa_steps_probe)
        std::fprintf(stderr, "strata prefill: layer-major QSA steps reuse=%d layers=%lld supers=%lld chunks=%llu rows=%lld writes=%llu bytes=%llu cap=%lld vram=%d\n",
                     int(lb.qsa_steps != nullptr), (long long) g.n_qsa_layers(), (long long) lm_supers,
                     (unsigned long long) step_chunks, (long long) n, (unsigned long long) step_writes,
                     (unsigned long long) step_upload_bytes, (long long) S, int(lb.r_dev));
    if (lm_mix_candidates)
        std::fprintf(stderr, "strata prefill: Swift mixed images mode=%d path=lm-store rows=%llu bytes=%llu\n",
                     lm_mix_store_mode, (unsigned long long) lm_mix_candidates,
                     (unsigned long long) lm_mix_candidates * N * sizeof(float));
    const char* residual_location = lb.r_dev ? "VRAM" : retained_slot_supers == uint64_t(lm_supers) ? "VRAM slots" :
        retained_slot_supers ? "VRAM slots and pinned RAM" : "pinned RAM";
    std::fprintf(stderr, "strata prefill: layer-major (layers %lld..%lld): %lld tokens in %lld super-chunk(s) of up to %lld (R in %s, %lld MiB VRAM free before), "
                         "%lld expert blobs streamed (%.1f MB), %lld resident, %lld expert groups (%lld on the FP16 path, %lld fused); %.0f ms (host: "
                         "enqueueing the attention halves %.0f, the experts %.0f: waiting for the attention halves "
                         "%.0f, the routing tables %.0f)\n",
                 (long long) LB, (long long) LE, (long long) n, (long long) lm_supers, (long long) S,
                 residual_location, (long long) lb.free_mib,
                 (long long) lm_streamed, (double) lm_bytes / 1e6, (long long) lm_resident, (long long) lm_groups,
                 (long long) lm_groups_f16, (long long) lm_groups_fz, ms_since(t_start), ms_attn, ms_experts, ms_wait_a, ms_host_tables);
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        const std::string line = pt.format_phases(kPfNames, total);
        std::fprintf(stderr, "strata prefill timing (layer-major): %lld tokens, GPU timeline %.0f ms:%s\n",
                     (long long) n, total, line.c_str());
    }
    for (size_t i = 0; i < segs.size(); ++i) {
        ss_of(i)->ple_prev[0] = prevs[i][0];
        ss_of(i)->ple_prev[1] = prevs[i][1];
    }
    copy_guard.complete = true;
    return true;
}

bool Prefill::drain_pipeline(std::string& err) {
    bool ok = true;

    if (next_run_.valid()) {
        if (!next_run_.get()) {
            err = next_err_;
            ok = false;
        }
    }

    if (next_ != nullptr) {
        std::string tail_err;
        if (!next_->drain_pipeline(tail_err)) {
            if (ok) err = tail_err;
            ok = false;
        }
    }

    return ok;
}

bool Prefill::reserve_uploads(int64_t T) {
    bool ok = true;
    if (impl_ != nullptr && T > 0) {
        Impl& m = *impl_;
        const core::OnDevice on_device(m.device);
        size_t bytes = (size_t) (T * K) * sizeof(int32_t);
        if (!m.ple_pageable[0].empty() || !m.ple_pageable[1].empty())
            bytes = std::max(bytes, (size_t) (T * N) * sizeof(float));
        ok = m.up_ring.reserve(bytes);
    }
    if (next_ != nullptr) ok = next_->reserve_uploads(T) && ok;
    return ok;
}

bool Prefill::run(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, Output output) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) strata::kernels::qsa_two_pass_on();   // HIP: a set STRATA_SELECT_TWO_PASS says once it is not used
#endif
#if defined(STRATA_GPU_METAL)
    static strata::kernels::two_pass::RequestStatus tp_status(env_cfg::select_two_pass_raw());
    (void) tp_status.on("Metal");
    {
        const auto t0 = std::chrono::steady_clock::now();
        const bool taps = !tap_layers_.empty() && on_taps;
        if (taps && !strata::metal_engine::prompt_taps(tap_layers_, tap_first_, on_taps, err)) return false;
        const bool ok = strata::metal_engine::prompt_run(tokens, n, pos0, embd_rows, on_chunk, err);
        if (taps) {
            std::string off_err;
            strata::metal_engine::prompt_taps(tap_layers_, 0, {}, off_err);
        }
        stats_.tokens += n;
        stats_.chunks += 1;
        stats_.ms_total += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }
#endif
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    constexpr bool lm_hip = true;
#else
    constexpr bool lm_hip = false;
#endif
    if (!remote_prefill() && hand_in_ == nullptr && impl_ &&
        strata::prefill_layer_major_resolve(lm_env_text(), lm_hip, stage_count(), strata::qwen_defaults_026())) {
        const bool by_default = !lm_env_explicit();
        for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_by_default_ = by_default;
        std::string why;
        if (by_default) {
            static bool noted = false;
            if (!noted) {
                noted = true;
                std::fprintf(stderr, "strata prefill: layer-major prefill is on for this layer split (each layer's experts are read once per "
                                     "super-chunk of up to %lld tokens, not once per chunk; STRATA_PREFILL_LAYER_MAJOR=0 or STRATA_DEFAULTS=026 "
                                     "turns it off)\n", (long long) kLmDefaultOnTokens);
            }
        }
        static int64_t off_in_row = 0;
        if (lm_prepare_chain(n, why) > 0) {
            off_in_row = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            // STRATA_SELECT_TWO_PASS is in run_impl's selection only, not in this walk: say so once
            static strata::kernels::two_pass::RequestStatus tp_status(env_cfg::select_two_pass_raw());
            (void) tp_status.on("the layer-major prompt path");
#endif
            bool ok = run_layer_major(tokens, n, pos0, err);
            std::string drain_err;
            if (!drain_pipeline(drain_err) && ok) {
                ok = false;
                err = drain_err;
            }
            for (Prefill* p = this; p != nullptr; p = p->next_) p->lm_mid_ = false;
            lm_release_chain();
            return ok;
        }
        static std::string said;
        const bool is_short = why == "a short prompt";
        if (why != said && !(by_default && is_short)) {
            said = why;
            std::fprintf(stderr, "strata prefill: layer-major off for this prompt: %s\n", why.c_str());
        }
        if (!is_short && ++off_in_row % 16 == 0) {
            std::fprintf(stderr, "strata prefill: layer-major still off, %lld long prompts in a row (now: %s)\n",
                         (long long) off_in_row, why.c_str());
        }
    }
    const bool body_ok = run_impl(tokens, n, pos0, err, output);

    std::string drain_err;
    const bool drain_ok = drain_pipeline(drain_err);

    if (!body_ok) return false;
    if (!drain_ok) {
        err = drain_err;
        return false;
    }
    if (mmq::direct_mode() == 1) {
        const bool log = env_cfg::flag_default_off("STRATA_MMQ_DIRECT_LOG");
        for (const Prefill* p = this; log && p != nullptr; p = p->next_)
            std::fprintf(stderr, "strata prefill: layers %lld..%lld: %lld of %lld resident experts read in place, %lld "
                                 "streamed (STRATA_MMQ_DIRECT, totals)\n", (long long) p->stage_lb_,
                         (long long) p->stage_le_, (long long) p->stats_.experts_direct,
                         (long long) p->stats_.experts_resident, (long long) p->stats_.experts_streamed);
    }
    return true;
}
