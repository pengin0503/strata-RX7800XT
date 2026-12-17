// engine/src/prefill/prefill_lm_experts.inl - Layer-major MoE expert grouping, staging, and execution lambda for Prefill::lm_run.
    auto lm_experts = [&](int64_t l, int64_t Sn, bool byte_ids, const SwiftLmRouterHandoff& handoff,
                          const std::vector<LmSub>& subs) -> bool {
        const auto th0 = Clock::now();
        struct StagerDone {
            LmStagerDrain& jobs;
            ~StagerDone() { jobs.finish(); }
        } stager_done{lm_stager};
        if (G <= 0) { err = "prefill (layer-major): invalid group row cap"; return false; }
        const int64_t rows = Sn * K;
        // Router and every gather use cs. lb.w is a dedicated super-chunk
        // slab, not expert scratch; its next producer follows the final gather.
        const bool weight_eligible = lm_weight_mode >= 0 && m.Dm && lb.acc && lb.w &&
            moe_lm_weight_eligible(Sn, G, N, K, NEr, lm_csr_mode,
                ((reinterpret_cast<uintptr_t>(m.Dm) | reinterpret_cast<uintptr_t>(lb.acc)) & 15) == 0);
        const bool device_weights = weight_eligible && lm_weight_mode == 1;
        int32_t* idsw = lb.idsw_host;
        const size_t id_bytes = (size_t) rows * (byte_ids ? 1 : sizeof(int32_t));
        if (!handoff.mapped_ids && !pf_copy_ok(cudaMemcpyAsync(idsw, lb.ids, id_bytes, cudaMemcpyDeviceToHost, cs),
                        err, "layer-major router IDs download")) return false;
        if (!device_weights && !handoff.mapped_weights && !pf_copy_ok(cudaMemcpyAsync(idsw + rows, lb.w, (size_t) rows * 4,
                                                          cudaMemcpyDeviceToHost, cs),
                                          err, "layer-major router weights download")) return false;
        core::progress_at("reading the prompt (layer-major): waiting for the GPU (attention, router) at layer", l, pos0);
        if (!pf_copy_ok(cudaStreamSynchronize(cs), err, "layer-major router readback fence")) return false;
        core::progress_at("reading the prompt (layer-major): the experts of layer", l, pos0);
        pt.fold();
        ms_wait_a += ms_since(th0);
        const auto th1 = Clock::now();
        if (lm_swift_probe && lm_router_map_mode >= 0)
            std::fprintf(stderr, "strata prefill: Swift LM router map requested=%d actual=%d layer=%lld rows=%lld id_bytes=%zu weight_bytes=%zu\n",
                         lm_router_map_mode, handoff.mapped_weights ? 2 : handoff.mapped_ids ? 1 : 0,
                         (long long) l, (long long) Sn, handoff.mapped_ids ? size_t(0) : id_bytes,
                         (device_weights || handoff.mapped_weights) ? size_t(0) : size_t(rows) * sizeof(float));
        if (lm_swift_probe && lm_byte_mode >= 0 && byte_ids == (lm_byte_mode == 1))
            std::fprintf(stderr, "strata prefill: Swift ID8 mode=%d path=lm layer=%lld rows=%lld bytes=%zu\n",
                         lm_byte_mode, (long long) l, (long long) Sn, id_bytes);
        const auto* ids8 = reinterpret_cast<const uint8_t*>(idsw);
        const float* w_h = (const float*) (idsw + rows);
        auto& cnt = lm_cnt; cnt.assign((size_t) NEr, 0);
        auto& off = lm_off; off.resize((size_t) NEr + 1); off[0] = 0;
        if (byte_ids) {
            if (NEr >= 256) {
                for (int64_t i = 0; i < rows; ++i) ++cnt[ids8[(size_t) i]];
            } else {
                for (int64_t i = 0; i < rows; ++i) {
                    const int32_t e = ids8[(size_t) i];
                    if (e >= NEr) { err = "prefill (layer-major): routed id out of range"; return false; }
                    ++cnt[(size_t) e];
                }
            }
        } else {
            for (int64_t i = 0; i < rows; ++i) {
                const int32_t e = idsw[(size_t) i];
                if (e < 0 || e >= NEr) { err = "prefill (layer-major): routed id out of range"; return false; }
                ++cnt[(size_t) e];
            }
        }
        if (on_routes && !strata::prefill::observe_lm_routes(idsw, Sn, K, byte_ids, subs, lm_route_words,
                [&](const int32_t* ids, int64_t words) { on_routes(l, ids, words); })) {
            err = "prefill (layer-major): invalid router observer sub-chunks";
            return false;
        }
        const int mmq_gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42;
        const int mmq_dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
        // HIP's ordinary lm_fused_layer is deliberately disabled. This opt-in
        // replaces only the FP16 expert walk. H11P may round differently:
        // keep the old groups, route weights, row order and FP32 scatter.
        const bool mmq_layer = mmq_plan().layer[(size_t) l] != 0;
        const bool h11p_ok = lm_h11p_mode >= 0 &&
            swift_lm_h11p_eligible(G, fused::h11p_takes_pair(mmq_gt, mmq_dt) && fused::native_supported(mmq_gt, mmq_dt),
                m.Hh && lb.mixed_h, mmq_layer, m.fused_bufs || m.group_cap > 0,
                !((reinterpret_cast<uintptr_t>(m.Hh) | reinterpret_cast<uintptr_t>(lb.mixed_h) |
                   reinterpret_cast<uintptr_t>(m.GU) | reinterpret_cast<uintptr_t>(m.Dm)) & 15),
                (size_t) m.T * K * kFF * sizeof(uint16_t), fused::group_bytes(G, MMQ_GROUP),
                (size_t) m.T * K * kFF2 * sizeof(float));
        const bool swift_h11p = h11p_ok && lm_h11p_mode == 1;
        const bool fz_l = swift_h11p || (lb.xa != nullptr && lm_fused_layer(l, m.group_cap > 0));
        if (!lb.mixed && (mmq_layer || (fz_l && !swift_h11p))) {
            err = "prefill (layer-major): Swift compact mixed images do not contain FP32 expert input";
            return false;
        }
        // a layer MMQ does not take runs run_impl's FP16 path (port, 2026-10-24): each expert dequantized to FP16 once
        // per super-chunk, then per entry its rows' FP16 inputs (lb.mixed_h, the bits run_impl's gather reads) through
        // two FP16 GEMMs into the group's Dm rows; the group's rows are added per token as on the MMQ path
        const bool fp16_l = !mmq_layer && !fz_l;   // (fz_l without an MMQ layer: a build without MMQ, a layer of the plan's `fo` set)
        // ---- the routed experts in id order (or GPUOS readiness-tier + row-count order when STRATA_MMQ_TIER_SORT=1 /
        // STRATA_MMQ_RESIDENT_SORT_NE=1): resident ones from the cache, the others staged once (run_impl's walk)
        // (started before the tables are built: the stager's threads read while the host builds them)
        auto& uniq = lm_uniq; uniq.clear();
        for (int32_t e = 0; e < NEr; ++e) {
            off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
            if (cnt[(size_t) e] > 0) uniq.push_back(e);
        }
        auto resident = [&](int32_t e) { return m.host_res && m.cache && m.host_res[(size_t) l * NEr + e] >= 0; };
        if (!fp16_l && !fz_l && lm_mmq_tier_sort) {
            const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * NEr : nullptr;
            auto& layer_pin = lm_layer_pin; layer_pin.clear();
            if (m.src != nullptr) {
                layer_pin.assign((size_t) NEr, 0);
                for (int32_t e : uniq)
                    if (!layer_res || layer_res[(size_t) e] < 0)
                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
            }
            detail::mmq_lm_sort_uniq(cnt, off, uniq, layer_res, layer_pin.empty() ? nullptr : layer_pin.data(), pf_on);
        }
        // the stager was started with every streamed expert of the layer when its attention halves began (the
        // prefetch); an expert the routing skipped is never waited for (a later job's issue covers its buffer)
        auto& job_of = lm_job_of; job_of.resize(uniq.size());
        auto& stage_of = lm_stage_of; stage_of.assign(uniq.size(), -1);
        for (size_t u = 0; u < uniq.size(); ++u) job_of[u] = pf_job[(size_t) uniq[u]];
        for (int32_t e = 0; e < NEr; ++e)   // prefetched but not routed: not read, if not started yet
            if (cnt[(size_t) e] == 0 && pf_job[(size_t) e] >= 0) m.stager->skip(pf_job[(size_t) e]);
        if (!pf_on && m.src != nullptr) {   // STRATA_LM_PREFETCH=0: the routed experts only, started now
            std::vector<Stager::Job> js;
            for (size_t u = 0; u < uniq.size(); ++u) {
                const int32_t e = uniq[u];
                if (resident(e) || m.src->pinned(l, e)) continue;
                if (js.empty()) js.reserve(uniq.size());
                job_of[u] = (int) js.size();
                if (m.src->transient(l, e)) {
                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                    continue;
                }
                const uint8_t* b = m.src->blob_stable(l, e);
                if (!b) {   // #4695: as in lm_prefetch
                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                    continue;
                }
                js.push_back({b, (size_t) lay.blob_bytes(l)});
            }
            if (!js.empty()) {
                m.stager->start(std::move(js));
                lm_stager.st = m.stager.get();
            }
        }
        // the tables: rows sorted by expert (token order within one), then per group its bounds and per-token CSR
        int32_t* th = lb.tab_host;
        int32_t* row_tok = th;
        auto& row_w = lm_row_w;
        if (!device_weights) row_w.resize((size_t) rows);
        {
            auto& fill = lm_fill;
            if (device_weights) {
                // Keep the original rank until CSR placement, no extra staging slab.
                if (byte_ids) detail::mmq_lm_scatter_route_idx(ids8, (int32_t) rows, off, fill, row_tok);
                else detail::mmq_lm_scatter_route_idx(idsw, (int32_t) rows, off, fill, row_tok);
            } else {
                if (byte_ids) detail::mmq_lm_scatter_rows(ids8, w_h, Sn, (int32_t) K, off, fill, row_tok, row_w.data());
                else detail::mmq_lm_scatter_rows(idsw, w_h, Sn, (int32_t) K, off, fill, row_tok, row_w.data());
            }
        }
        auto& ents = lm_ents; ents.clear();
        // Build the release index in the same traversal as the row entries.
        // uniq has only positive counts; every expert contributes >=1 entry.
        auto& last_ent = lm_last_ent; last_ent.clear();
        auto& ent_u = lm_ent_u; ent_u.clear();
        for (int32_t e : uniq) {
            for (int64_t r = off[(size_t) e], end = r + cnt[(size_t) e]; r < end; r += G) {
                ents.push_back({e, (int32_t) r, (int32_t) std::min<int64_t>(G, end - r)});
                ent_u.push_back(last_ent.size());
            }
            last_ent.push_back(ents.size() - 1);
        }
        auto& grps = lm_grps; grps.clear();
        for (size_t j = 0; j < ents.size();) {
            LmGrp gp{};
            gp.j0 = j;
            gp.r0 = ents[j].r0;
            int32_t nr = 0, maxr = 0;
            while (j < ents.size() && j - gp.j0 < (size_t) MMQ_GROUP && nr + ents[j].nr <= G) {
                nr += ents[j].nr;
                maxr = std::max(maxr, ents[j].nr);
                ++j;
            }
            gp.j1 = j;
            gp.nr = nr;
            gp.maxr = maxr;
            grps.push_back(gp);
        }
        const int64_t E = (int64_t) ents.size();
        if (E > lm_entries_max(rows, G)) { err = "prefill (layer-major): more expert entries than the tables hold"; return false; }
        const bool compact = lm_csr_mode == 1;
        const int64_t max_entries = lm_entries_max(rows, G);
        const int64_t full = lm_table_ints(rows, G);
        if (full > (int64_t) lb.tab_n || full > (int64_t) lb.tab_host_n || grps.size() > ents.size()) {
            err = "prefill (layer-major): the tables overflow"; return false;
        }
        // Compact form: [row_tok][exact bounds][ordered rows][optional ordered weights]
        // [group 0 tokens + offsets][group 1 tokens + offsets]... .
        // Sum(nu) <= rows and groups <= E, so the original arena suffices.
        const int64_t groups = (int64_t) grps.size();
        const int64_t b_end = rows + (compact ? E + groups : 2 * max_entries);
        const int64_t ur_at = compact ? b_end : b_end + 2 * rows + max_entries;
        const int64_t ut_at = compact ? ur_at + (device_weights ? rows : 2 * rows) : b_end;
        const int64_t uo_base = compact ? ut_at : ut_at + rows;
        int32_t* bounds = th + rows;
        int32_t* u_rows = th + ur_at;
        float* u_w = (float*) (u_rows + rows);
        int32_t* u_tok = th + ut_at;
        int32_t* u_off = th + uo_base;
        int64_t b_used = 0, u_used = 0, uo_used = 0;
        // per group, the tokens in order of first appearance and each token's rows in row order (counting, O(rows));
        // `slot` maps a token to its place in the group (-1: not in it), reset through the group's own token list
        auto& slot = lm_slot; slot.assign((size_t) Sn, -1);
        auto& fillp = lm_fillp;
        if (!compact) fillp.clear();
        for (LmGrp& gp : grps) {
            gp.b_at = b_used;
            for (size_t j = gp.j0; j < gp.j1; ++j) bounds[b_used++] = ents[j].r0 - gp.r0;
            bounds[b_used++] = gp.nr;
            gp.u_at = u_used;
            if (compact) {
                gp.nu = device_weights
                    ? detail::mmq_device_weight_csr(row_tok + gp.r0, gp.nr, slot, fillp,
                                                   u_tok + u_used, u_rows + gp.r0)
                    : detail::mmq_compact_csr(row_tok + gp.r0, row_w.data() + gp.r0, gp.nr, slot, fillp,
                                             u_tok + u_used, u_rows + gp.r0, u_w + gp.r0);
                gp.uo_at = u_used + gp.nu;
                u_used += 2 * gp.nu + 1;
                continue;
            }
            gp.uo_at = uo_used;
            int32_t* ut = u_tok + u_used;
            int32_t* uo = u_off + uo_used;
            int64_t nu = 0;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t t = row_tok[gp.r0 + r];
                if (slot[(size_t) t] < 0) { slot[(size_t) t] = (int32_t) nu; ut[nu] = t; uo[nu] = 0; ++nu; }
                ++uo[slot[(size_t) t]];
            }
            if (fillp.size() < (size_t) nu) fillp.resize((size_t) nu);
            for (int64_t i = 0, acc_n = 0; i < nu; ++i) { const int32_t c = uo[i]; uo[i] = (int32_t) acc_n; fillp[(size_t) i] = (int32_t) acc_n; acc_n += c; }
            uo[nu] = gp.nr;
            for (int32_t r = 0; r < gp.nr; ++r) {
                const int32_t p = fillp[(size_t) slot[(size_t) row_tok[gp.r0 + r]]]++;
                u_rows[gp.r0 + p] = r;
                u_w[gp.r0 + p] = row_w[(size_t) (gp.r0 + r)];
            }
            for (int64_t i = 0; i < nu; ++i) slot[(size_t) ut[i]] = -1;
            gp.nu = nu;
            u_used += nu;
            uo_used += nu + 1;
        }
        const int64_t at = compact ? ut_at + u_used : full;
        if (at > full || b_used != E + groups) { err = "prefill (layer-major): table layout mismatch"; return false; }
        if (lm_csr_probe)
            std::fprintf(stderr, "strata prefill: LM CSR compact mode=%d layer=%lld rows=%lld words=%lld full=%lld\n",
                         lm_csr_mode, (long long) l, (long long) rows, (long long) at, (long long) full);
        // (u_rows / u_w are indexed by the group's own row range [r0, r0 + nr) of the layer)
        if (!pf_copy_ok(cudaMemcpyAsync(lb.tab, th, (size_t) at * 4, cudaMemcpyHostToDevice, cs),
                        err, "layer-major expert table upload")) return false;
        const int32_t* d_row_tok = lb.tab;
        const int32_t* d_bounds = lb.tab + rows;
        const int32_t* d_u_tok = lb.tab + ut_at;
        const int32_t* d_u_off = lb.tab + uo_base;
        const int32_t* d_u_rows = lb.tab + ur_at;
        const float* d_u_w = (const float*) (d_u_rows + rows);
        auto scatter_group = [&](const LmGrp& gp) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
            if (device_weights) {
                moe_scatter_device_weights(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                                           lb.w, gp.nu, lb.acc, cs);
                return;
            }
#endif
            moe_scatter_add(m.Dm, d_u_tok + gp.u_at, d_u_off + gp.uo_at, d_u_rows + gp.r0,
                            d_u_w + gp.r0, gp.nu, lb.acc, cs);
        };
        ms_host_tables += ms_since(th1);
        // P4-SMALL / MMQ group gather: a fused layer or grouped-MMQ layer holds its open group's staged slots until
        // the group's launch (`STAGE_GRP` slots).
        const bool lm_group_env = lm_group_gather;
        const bool group_lm = lm_group_env && !fz_l && !fp16_l && lay.native && MMQ_GROUP <= mmq::kGatherGroupMax;
        const bool need_grp = fz_l || group_lm;
        const int stage_n = need_grp ? STAGE_GRP : STAGE;
        const size_t ahead = fz_l ? (size_t) std::max(0, STAGE_GRP - MMQ_GROUP - 1) : (size_t) std::max(0, STAGE - 1);
        int stage_next = 0;
        auto stage_one = [&](size_t u) -> bool {
            const int32_t e = uniq[u];
            if (resident(e)) return true;
            if (m.src == nullptr) { err = "prefill (layer-major): an expert is neither resident nor in a source"; return false; }
            const int sl = stage_next;
            stage_next = (stage_next + 1) % stage_n;
            const auto tq = Clock::now();
            const bool pinned = m.src->pinned(l, e);
            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
            if (pinned && !b) { err = "prefill (layer-major): expert source has no blob"; return false; }
            if (m.stage_live[sl] && !pf_copy_ok(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0),
                                                err, "layer-major staging slot wait")) return false;
            if (!pinned) {
                if (job_of[u] < 0) { err = "prefill (layer-major): missing stager job for unpinned expert"; return false; }
                m.stager->pass(job_of[u]);   // the prefetched jobs below it the routing skipped get no DMA
            }
            if (!pf_submit_blob(m, sl, b, pinned ? -1 : job_of[u], (size_t) lay.blob_bytes(l), true, err)) return false;
            if (pinned) ++stats_.experts_dma;
            m.stage_live[sl] = true;
            stage_of[u] = sl;
            stats_.ms_experts_host += ms_since(tq);
            ++stats_.experts_streamed;
            ++lm_streamed;
            lm_bytes += (uint64_t) lay.blob_bytes(l);
            return true;
        };
        const size_t mmq_gub = fp16_l || swift_h11p ? 0 : mmq::matrix_bytes(mmq_gt, kFF2, N);
        const size_t mmq_db = fp16_l || swift_h11p ? 0 : mmq::matrix_bytes(mmq_dt, N, kFF);
        const bool stream_ahead = lm_stream_ahead;
        const size_t lookahead = group_lm ? (size_t) std::max(0, STAGE_GRP - MMQ_GROUP - 1) : (fz_l ? ahead : (size_t) std::max(0, STAGE - 1));
        const size_t max_pending = group_lm ? (size_t) std::max(1, STAGE_GRP - 4) : (size_t) std::max(1, STAGE);
        size_t staged = 0, pending = 0, u = 0;
        const uint8_t* blob_dev = nullptr;
        size_t gi = 0;
        int dq = -1;   // FP16 path: the dequant slot of the current expert
        // fused: the open group's expert pointers and the staged slots its launch gives back; the super-chunk's rows to int8 once per layer
        const uint8_t* fz_blob[MMQ_GROUP] = {};
        int fz_rel[MMQ_GROUP] = {};
        int fz_nrel = 0, swift_wait = -1;
        fused::NativeGeom fz_geom{};
        bool lm_fp4 = false;
        if (fz_l) {
            const auto& f = lay.fmt[(size_t) l];
            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
            constexpr int kTypeNvfp4Lm = (int) strata::quant::Type::NVFP4;
            lm_fp4 = !f.had_gu && !f.had_d && f.gu_type == kTypeNvfp4Lm && f.d_type == kTypeNvfp4Lm && fp4_tc::wanted();
            if (swift_h11p) {
                // No int8 XA (and no rotation) on this route. All groups
                // will install the FP16 view before their native products.
                fused::set_down_rotation(false, nullptr);
            } else if (lm_fp4) fp4_tc::quantize_act(lb.mixed, Sn, N, lb.xa, cs);
            else fused::quantize_act_native(lb.mixed, Sn, N, lb.xa, cs);
        }
        mmq::GatherGroup gg;
        int gg_slots[MMQ_GROUP];
        int gg_nslots = 0, gg_wait = -1;
        for (size_t j = 0; j < ents.size(); ++j) {
            const int32_t e = ents[j].e;
            const LmGrp& gp = grps[gi];
            if (j == 0 || ents[j - 1].e != e) {   // the next expert: staged ahead, waited for, its blob located
                if (j > 0) ++u;
                const size_t u1 = group_lm ? ent_u[gp.j1 - 1] + 1 : uniq.size();
                while (staged < uniq.size() &&
                       (fz_l ? (staged <= u + ahead)
                             : ((stream_ahead ? pending < max_pending : staged <= u + lookahead) &&
                                (staged < u1 || job_of[staged] < 0)))) {
                    if (!stage_one(staged)) return false;
                    if (stage_of[staged] >= 0) ++pending;
                    ++staged;
                }
                if (stage_of[u] < 0) {
                    blob_dev = m.cache->device_slot(m.host_res[(size_t) l * NEr + e]);
                    ++stats_.experts_resident;
                    ++lm_resident;
                } else {
                    if (swift_h11p) {
                        // All staged experts are issued on m.copy in uniq order.
                        // Only the last DMA in the open group needs a wait.
                        // An expert split across groups was already fenced.
                        swift_wait = stage_of[u];
                    } else if (!group_lm) {
                        pt.mark(kPfWaitCopy, cs);
                        if (!pf_copy_ok(cudaStreamWaitEvent(cs, m.copied[stage_of[u]], 0), err, "expert copy wait")) return false;
                    }
                    blob_dev = m.stage_dev[stage_of[u]];
                }
            }
            const size_t q = j - gp.j0;
            if (fp16_l) {
                pt.mark(kPfDequant, cs);
                if (j == 0 || ents[j - 1].e != e) {   // the expert's FP16 matrices, once (run_impl's dequant)
                    dq = (dq + 1) % DQ;
                    if (lay.native) {
                        const auto& f = lay.fmt[(size_t) l];
                        constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                        strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                           m.dq_gu[dq], cs,
                                                           (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                        strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[dq], cs,
                                                        (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                    } else {
                        blob_dequant_f16(blob_dev, m.dq_gu[dq], m.dq_d[dq], cs);
                    }
                    if (stage_of[u] >= 0) {   // the blob is read by the dequant: its ring slot is free
                        if (!pf_copy_ok(cudaEventRecord(m.used[stage_of[u]], cs), err, "expert slot release")) return false;
                        m.used_of[stage_of[u]] = stage_of[u];
                        if (pending > 0) --pending;
                    }
                }
                // this entry's rows (group-relative offset o): FP16 inputs, gate/up, SwiGLU, down
                const int64_t o = ents[j].r0 - gp.r0, nr = ents[j].nr;
                gather_rows16(lb.mixed_h, d_row_tok + ents[j].r0, m.Xs + o * N, nr, N, cs);
                pt.mark(kPfGemmGU, cs);
                m.gemm.f16(m.Xs + o * N, m.dq_gu[dq], m.GU + o * kFF2, nr, kFF2, N);
                swiglu_interleaved(m.GU + o * kFF2, m.Hh + o * kFF, nr, cs);
                pt.mark(kPfGemmD, cs);
                m.gemm.f16(m.Hh + o * kFF, m.dq_d[dq], m.Dm + o * N, nr, N, kFF);
                if (j + 1 < gp.j1) continue;
                pt.mark(kPfCombine, cs);
                scatter_group(gp);
                ++lm_groups;
                ++lm_groups_f16;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (fz_l) {   // P4-SMALL: the group's experts where they are; its two products and SwiGLU in one launch pair at its last entry
                fz_blob[q] = blob_dev;
                if (j == last_ent[u] && stage_of[u] >= 0) fz_rel[fz_nrel++] = stage_of[u];
                if (j + 1 < gp.j1) continue;
                const int ngx = (int) (gp.j1 - gp.j0);
                pt.mark(kPfGemmGU, cs);
                fused::group_bounds(d_bounds + gp.b_at, ngx, m.GU, cs);
                if (swift_wait >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    if (!pf_copy_ok(cudaStreamWaitEvent(cs, m.copied[swift_wait], 0),
                                    err, "Swift LM expert group wait")) return false;
                    swift_wait = -1;
                    pt.mark(kPfGemmGU, cs);
                }
                fused::Batch fb;
                fb.e0 = 0;
                fb.e1 = ngx;
                for (int i = 0; i < ngx; ++i) fb.blob[i] = fz_blob[i];
                fused::want_dm_f16(false);
                const size_t h_bytes = swift_h11p ? (size_t) G * kFF * sizeof(uint16_t) : m.H_bytes;
                void* const h = swift_h11p ? static_cast<void*>(m.Hh) : static_cast<void*>(m.H);
                fused::p1a_input(lb.mixed_h, h_bytes);
                if (lm_fp4) fp4_tc::experts(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, m.H, m.Dm, cs);
                else fused::experts_native(fb, fz_geom, ngx, gp.nr, m.GU, lb.xa, d_row_tok + gp.r0, h, m.Dm, cs);
                fused::p1a_input(nullptr, 0);
                if (fz_nrel > 0) {   // the group's staged blobs are read: one shared event frees all of their slots
                    const int rel = fz_rel[fz_nrel - 1];
                    if (!pf_copy_ok(cudaEventRecord(m.used[rel], cs), err, "expert slot release")) return false;
                    for (int i = 0; i < fz_nrel; ++i) m.used_of[fz_rel[i]] = rel;
                    pending = pending >= (size_t) fz_nrel ? pending - (size_t) fz_nrel : 0;
                    fz_nrel = 0;
                }
                pt.mark(kPfCombine, cs);
                scatter_group(gp);
                ++lm_groups;
                ++lm_groups_fz;
                ++gi;
                core::progress_beat();
                continue;
            }
            if (group_lm) {
                gg.blob[q] = blob_dev;
                gg.n = (int) q + 1;
                if (stage_of[u] >= 0) {
                    gg_wait = stage_of[u];
                    if (j == last_ent[u]) {
                        gg_slots[gg_nslots++] = stage_of[u];
                    }
                }
                if (j + 1 < gp.j1) continue;
                const auto& f = lay.fmt[(size_t) l];
                if (gg_wait >= 0) {
                    pt.mark(kPfWaitCopy, cs);
                    if (!pf_copy_ok(cudaStreamWaitEvent(cs, m.copied[gg_wait], 0), err, "expert copy wait")) return false;
                }
                pt.mark(kPfDequant, cs);
                if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                              m.grp_d, mmq_db, cs, 0, nullptr, MMQ_TAIL)) {
                    for (int i = gg.first; i < gg.n; ++i) {
                        const uint8_t* b = gg.blob[i];
                        mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                           m.grp_gu + (size_t) i * mmq_gub, m.grp_d + (size_t) i * mmq_db, cs,
                                           nullptr, nullptr, i + 1 == gg.n ? MMQ_TAIL : 0);
                    }
                }
                if (gg_nslots > 0) {
                    const int rel = gg_slots[gg_nslots - 1];
                    if (!pf_copy_ok(cudaEventRecord(m.used[rel], cs), err, "expert slot release")) return false;
                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                    pending = pending >= (size_t) gg_nslots ? pending - (size_t) gg_nslots : 0;
                }
                gg = mmq::GatherGroup{};
                gg_nslots = 0;
                gg_wait = -1;
            } else {
                pt.mark(kPfDequant, cs);
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off, mmq_db,
                                       m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                } else {
                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, cs);
                }
                if (j == last_ent[u] && stage_of[u] >= 0) {   // the blob is read: its ring slot is free
                    if (!pf_copy_ok(cudaEventRecord(m.used[stage_of[u]], cs), err, "expert slot release")) return false;
                    m.used_of[stage_of[u]] = stage_of[u];
                    if (pending > 0) --pending;
                }
                if (j + 1 < gp.j1) continue;
                if (!pf_copy_ok(cudaMemsetAsync(m.grp_gu + (size_t) (gp.j1 - gp.j0) * mmq_gub, 0, MMQ_TAIL, cs), err, "expert MMQ tail")) return false;
                if (!pf_copy_ok(cudaMemsetAsync(m.grp_d + (size_t) (gp.j1 - gp.j0) * mmq_db, 0, MMQ_TAIL, cs), err, "expert MMQ tail")) return false;
            }
            // ---- the group's products over all of its rows of the super-chunk, then the rows added per token
            const int ngx = (int) (gp.j1 - gp.j0);
            pt.mark(kPfGemmGU, cs);
            mmq::quantize(lb.mixed, d_row_tok + gp.r0, m.Xq, mmq_gt, N, N, gp.nr, cs);
            use_mmq_identity();
            mmq::Product gu;
            gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
            gu.n = ngx; gu.xq = m.Xq; gu.bounds = d_bounds + gp.b_at; gu.ids = m.ids_identity;
            gu.total_rows = gp.nr; gu.max_rows = gp.maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
            m.mmq_ctx->run(gu, cs);
            mmq::swiglu(m.GU, m.H, gp.nr, kFF, !lay.native, cs);
            pt.mark(kPfGemmD, cs);
            mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, gp.nr, cs);
            mmq::Product dn;
            dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
            dn.n = ngx; dn.xq = m.Hq; dn.bounds = d_bounds + gp.b_at; dn.ids = m.ids_identity;
            dn.total_rows = gp.nr; dn.max_rows = gp.maxr; dn.dst = m.Dm; dn.ld_dst = N;
            m.mmq_ctx->run(dn, cs);
            pt.mark(kPfCombine, cs);
            scatter_group(gp);
            ++lm_groups;
            ++gi;
            core::progress_beat();
        }
        if (lm_swift_probe && h11p_ok && !grps.empty())
            std::fprintf(stderr, "strata prefill: Swift LM H11P mode=%d layer=%lld rows=%lld entries=%zu experts=%zu groups=%zu\n",
                         lm_h11p_mode, (long long) l, (long long) Sn, ents.size(), uniq.size(), grps.size());
        if (lm_csr_probe && weight_eligible && !grps.empty())
            std::fprintf(stderr, "strata prefill: LM device weights mode=%d layer=%lld routes=%lld groups=%zu words=%lld\n",
                         lm_weight_mode, (long long) l, (long long) rows, grps.size(), (long long) at);
        ms_experts += ms_since(th0);
        return true;
    };

