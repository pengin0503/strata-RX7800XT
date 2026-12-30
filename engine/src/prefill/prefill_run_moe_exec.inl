// engine/src/prefill/prefill_run_moe_exec.inl - MoE expert compute lambda and weight-stationary/staged/streamed execution loops.
                        // one expert's products from its blob on the device; `slot` (a ring slot, or -1 for a resident
                        // expert) is released once the blob is read; `cslot`: the expert-cache slot the blob is in (-1:
                        // a ring slot or the peer's), which STRATA_MMQ_DIRECT reads in place
                        // Few-row experts (fewrows.hpp): research switch STRATA_PF_FEWROWS, off unless set
                        const bool fr_env = run_fr_env;
                        // Hoist per-layer env checks for staged fused native batches (zero static const).
                        const bool fz_need_fp16_in = fz_staged && !fz_fp4 && (fused::h11p_wanted() || fused::p1a_wanted());
                        bool fr_q_done = false;   // the layer's rows quantized to q8_1 (once per layer)
                        struct DqGrpItem { int64_t o0; int64_t ne; int q; };
                        DqGrpItem dq_grp[DQ];
                        int dq_grp_n = 0;
                        const bool dq_grp_on = [&]() -> bool {
#if defined(STRATA_USE_HIP)
                            const char* e = std::getenv("STRATA_PF_DQ_GROUP");
                            if (e && e[0] == '0') return false;
                            return T >= 128 && m.dq_gu[0] != nullptr && m.dq_d[0] != nullptr &&
                                   (N % 64 == 0) && (kFF % 64 == 0) && kFF2 >= 256 && N >= 256;
#else
                            return false;
#endif
                        }();
                        auto flush_dq_grp = [&]() {
                            if (dq_grp_n <= 0) return;
                            StrataPfGemmGroupedDesc gu_d{}, dn_d{};
                            gu_d.N = (int) kFF2; gu_d.K = (int) N;
                            dn_d.N = (int) N;    dn_d.K = (int) kFF;
                            for (int gi = 0; gi < dq_grp_n; ++gi) {
                                const auto& it = dq_grp[gi];
                                if (it.ne <= 0) continue;
                                gu_d.t[gu_d.n_tasks++] = {m.Xs + it.o0 * N, m.dq_gu[it.q], m.GU + it.o0 * kFF2, (int) it.ne, 0, 0};
                                dn_d.t[dn_d.n_tasks++] = {m.Hh + it.o0 * kFF, m.dq_d[it.q], m.Dm + it.o0 * N, (int) it.ne, 0, 0};
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (gu_d.n_tasks < 2 || !strata_pf_gemm_f16_grouped(gu_d, m.cs)) {
                                for (int gi = 0; gi < dq_grp_n; ++gi) {
                                    const auto& it = dq_grp[gi];
                                    if (it.ne > 0) m.gemm.f16(m.Xs + it.o0 * N, m.dq_gu[it.q], m.GU + it.o0 * kFF2, it.ne, kFF2, N);
                                }
                            }
                            for (int gi = 0; gi < dq_grp_n; ) {
                                int64_t r0 = dq_grp[gi].o0, rn = dq_grp[gi].ne;
                                ++gi;
                                while (gi < dq_grp_n && dq_grp[gi].o0 == r0 + rn) { rn += dq_grp[gi].ne; ++gi; }
                                if (rn > 0) {
                                    swiglu_interleaved(m.GU + r0 * kFF2, m.Hh + r0 * kFF, rn, m.cs);
                                    if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, rn, kFF, had_block, had_sh, m.cs);
                                }
                            }
                            pt.mark(kPfGemmD, cs);
                            if (dn_d.n_tasks < 2 || !strata_pf_gemm_f16_grouped(dn_d, m.cs)) {
                                for (int gi = 0; gi < dq_grp_n; ++gi) {
                                    const auto& it = dq_grp[gi];
                                    if (it.ne > 0) m.gemm.f16(m.Hh + it.o0 * kFF, m.dq_d[it.q], m.Dm + it.o0 * N, it.ne, N, kFF);
                                }
                            }
                            dq_grp_n = 0;
                        };
                        auto compute = [&](size_t j, const uint8_t* blob_dev, int slot, int32_t cslot) -> bool {
                            const int32_t e = order[j];
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on && (!use_mmq || direct || wmma_l || cslot < 0 || !lay.native ||
                                             mmq_gub != (size_t) core::nibble::kRows * nib_l.raw_gu_row ||
                                             mmq_db != nib_l.down_bytes))
                                core::nibble::fatal(l, "the prompt path",
                                                    !use_mmq ? "no MMQ for the layer (the FP16 path dequantizes GGUF blocks)"
                                                    : direct ? "STRATA_MMQ_DIRECT reads the slots in place"
                                                    : wmma_l ? "the WMMA tiles read GGUF blocks"
                                                    : cslot < 0 ? "an expert not in this GPU's slots (streamed or the peer's)"
                                                                : "the MMQ group buffers are not the blob's [gate | up] and down");
#endif
                            pt.mark(kPfDequant, cs);
                            if (fz_staged) {   // P4-SMALL: the batch's experts where they are; its two products and SwiGLU at its last expert
                                fz_b.blob[j - fz_j0] = blob_dev;
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (j + 1 - fz_j0 < (size_t) fused::kMaxBatch && gg_nslots < MMQ_GROUP && j + 1 < order.size()) return true;
                                if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                    pt.mark(kPfWaitCopy, cs);
                                    if (!wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1])) return false;
                                }
                                fz_b.e0 = (int) fz_j0;
                                fz_b.e1 = (int) (j + 1);
                                pt.mark(kPfGemmGU, cs);
                                if (!fz_fp4) fused::want_dm_f16(false);
                                // Expose FP16 layer inputs (m.mixed_h) to native_h11p_kernel (STRATA_PF_F16=2) on staged partial-cache discrete gfx11
                                if (fz_need_fp16_in) fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                                // the layer's tables (group_bounds, before the walk) and rows: the batch's experts are local indices of them
                                if (fz_fp4) fp4_tc::experts(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                else fused::experts_native(fz_b, fz_geom, (int) order.size(), T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                                if (fz_need_fp16_in) fused::p1a_input(nullptr, 0);
                                if (gg_nslots > 0) {   // the batch's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    if (!pf_copy_ok(cudaEventRecord(m.used[rel], m.cs), err, "expert slot release")) return false;
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                fz_j0 = j + 1;
                                return true;
                            }
                            if (i8_l) {   // OWN-I8: the expert joins the int8 kernels' open group; the group's products run in the flush
                                g8.add(j, blob_dev);
                                if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                if (!strata::prefill::i8grp::Group::last(j, order.size())) return true;
                                if (!flush(0)) return false;
                                g8.reset();
                                return true;
                            }
                            if (use_mmq) {
                                // gather the expert into its group slot (GGUF blocks, unchanged or converted)
                                const size_t q = j % MMQ_GROUP;
                                // the group's last expert also zeroes the MMQ tail after its slot (see MMQ_TAIL)
                                const bool last_of_group = q + 1 == MMQ_GROUP || j + 1 == order.size();
                                if (direct) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    uint8_t* gp = cslot >= 0 && ((uintptr_t) blob_dev | (uintptr_t) f.down_off) % 16 == 0
                                                      ? m.cache->slot_tail(cslot, f.bytes, mmq_plan().d_over[(size_t) l])
                                                      : nullptr;
                                    if (gp) {   // read in its slot: the guard after the blob is zeroed at the group end
                                        tgu.p[q] = blob_dev;
                                        td.p[q] = blob_dev + f.down_off;
                                        gd.p[gd.n++] = gp;
                                        ++stats_.experts_direct;
                                    } else {
                                        const int c = ns++;
                                        tgu.p[q] = m.grp_gu + (size_t) c * mmq_gub;
                                        td.p[q] = m.grp_d + (size_t) c * mmq_db;
                                        if (gg_now) {
                                            gg.blob[c] = blob_dev;
                                            gg.n = c + 1;
                                            if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                        } else {
                                            mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                               mmq_db, m.grp_gu + (size_t) c * mmq_gub,
                                                               m.grp_d + (size_t) c * mmq_db, m.cs);
                                        }
                                    }
                                    if (slot >= 0 && !gg_now) { if (!pf_copy_ok(cudaEventRecord(m.used[slot], m.cs), err, "expert slot release")) return false; m.used_of[slot] = slot; }
                                    if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                    if (gg_now) {   // also when the last entry was direct (a no-op without gathers)
                                        if (!flush(0)) return false;
                                        gg = mmq::GatherGroup{};
                                    }
                                } else {
                                if (gg_now) {
                                    gg.blob[q] = blob_dev;
                                    gg.n = (int) q + 1;
                                    if (slot >= 0) { gg_ents[gg_nslots] = cur_entry; gg_slots[gg_nslots++] = slot; }
                                    if (!last_of_group) return true;
                                    if (!flush(MMQ_TAIL)) return false;
                                    gg = mmq::GatherGroup{};
                                } else if (lay.native) {
                                    const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                                    if (nib_l.on) {   // as the group gather (flush), one expert at its group position q
                                        const uint8_t* one[mmq::kGatherGroupMax] = {};
                                        one[q] = blob_dev;
                                        if (const int rc = core::nibble::gather_gguf(nib_l, one, (int) q, (int) q + 1, m.grp_gu,
                                                                                     mmq_gub, m.grp_d, mmq_db,
                                                                                     last_of_group ? MMQ_TAIL : 0, m.cs); rc != 0)
                                            core::nibble::fatal(l, "the prompt path's gather", cudaGetErrorString((cudaError_t) rc));
                                    } else
#endif
                                    // NVFP4: this expert's scales go next to its group slot in the same launch
                                    mmq::gather_native(blob_dev, blob_dev + f.up_off, mmq_gub / 2, blob_dev + f.down_off,
                                                       mmq_db, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs,
                                                       f.tail_off ? blob_dev + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + q * 4 : nullptr, last_of_group ? MMQ_TAIL : 0);
                                } else {
                                    mmq::gather_strata_q2(blob_dev, m.grp_gu + q * mmq_gub, m.grp_d + q * mmq_db, m.cs);
                                    if (last_of_group) {
                                        if (!pf_copy_ok(cudaMemsetAsync(m.grp_gu + (size_t) (q + 1) * mmq_gub, 0, MMQ_TAIL, m.cs), err, "expert MMQ tail")) return false;
                                        if (!pf_copy_ok(cudaMemsetAsync(m.grp_d + (size_t) (q + 1) * mmq_db, 0, MMQ_TAIL, m.cs), err, "expert MMQ tail")) return false;
                                    }
                                }
                                if (slot >= 0 && !gg_now) { if (!pf_copy_ok(cudaEventRecord(m.used[slot], m.cs), err, "expert slot release")) return false; m.used_of[slot] = slot; }
                                if (q + 1 < MMQ_GROUP && j + 1 < order.size()) return true;
                                }
                                // the group's products: gate/up, swiglu, the group's H to q8_1, down
                                const size_t j0 = j - q, g = j0 / MMQ_GROUP, n = order.size();
                                const int ngx = (int) (q + 1);
                                if (m.group_cap > 0) {
                                    // STRATA_PF_GROUP_SCRATCH: GU / H / Hq hold this range's rows only (the same
                                    // products: gate/up writes its absolute rows at GU - ra; SwiGLU, the q8_1 copy and
                                    // down read them from 0)
                                    const MoeRange whole{(int32_t) j0, (int32_t) (j + 1), (int32_t) (n + 1 + g * (MMQ_GROUP + 1))};
                                    const int32_t s0 = m.sub_first[g];
                                    const size_t ns = s0 < 0 ? 1 : (size_t) [&] { size_t c = 0; while (s0 + c < m.sub.size() && (size_t) m.sub[s0 + c].a < j + 1) ++c; return c; }();
                                    for (size_t si = 0; si < ns; ++si) {
                                        const MoeRange rg = s0 < 0 ? whole : MoeRange{m.sub[s0 + si].a, m.sub[s0 + si].b, m.sub[s0 + si].rel};
                                        const int64_t ra = m.bounds_host[rg.a], nra = m.bounds_host[rg.b] - ra;
                                        if (nra <= 0) continue;
                                        if (nra > m.group_cap) {
                                            err = "prefill: STRATA_PF_GROUP_SCRATCH: a range of " + std::to_string(nra) +
                                                  " rows passes the scratch's " + std::to_string(m.group_cap);
                                            return false;
                                        }
                                        const int nx = rg.b - rg.a;
                                        const size_t eo = (size_t) (rg.a - (int32_t) j0);   // the range's first slot in the group
                                        int64_t maxr = 0;
                                        for (int32_t i = rg.a; i < rg.b; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[(size_t) i]]);
                                        pt.mark(kPfGemmGU, cs);
                                        use_mmq_identity();
                                        mmq::Product gu;
                                        gu.w = m.grp_gu + eo * mmq_gub; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = nx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + rg.a; gu.ids = m.ids_identity;
                                        gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU - ra * kFF2; gu.ld_dst = kFF2;
                                        gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                        m.mmq_ctx->run(gu, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::swiglu_scaled(m.GU, m.H, nra, kFF, m.bounds_dev + rg.a, nx, m.grp_tail + eo * 4, ra, m.cs);
                                        else
                                            mmq::swiglu(m.GU, m.H, nra, kFF, !lay.native, m.cs);
                                        if (had_d)   // per row, as the whole group's path
                                            strata::kernels::hadamard_rows(m.H, m.H, nra, kFF, had_block, had_sh, m.cs);
                                        pt.mark(kPfGemmD, cs);
                                        mmq::quantize(m.H, nullptr, m.Hq, mmq_dt, kFF, kFF, nra, m.cs, m.Hscale);
                                        mmq::Product dn;
                                        dn.w = m.grp_d + eo * mmq_db; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = nx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + rg.rel;
                                        dn.ids = m.ids_identity; dn.total_rows = nra; dn.max_rows = maxr; dn.dst = m.Dm + ra * N;
                                        dn.ld_dst = N;
                                        dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                        m.mmq_ctx->run(dn, m.cs);
                                        if (lay.native && lay.fmt[(size_t) l].tail_off)
                                            mmq::down_row_scales(m.row_sd + ra, dn.bounds, nx, m.grp_tail + eo * 4, nra, m.cs);
                                    }
                                    return true;
                                }
                                const int64_t r0 = m.bounds_host[j0], nr = m.bounds_host[j + 1] - r0;
                                int64_t maxr = 0;
                                for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order[i]]);
                                pt.mark(kPfGemmGU, cs);
                                if (wmma_l) {   // pf_wmma: gate/up, SwiGLU to FP16, down - the group in 2 tile launches
                                    const int32_t* dnb = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                    const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_gt, m.grp_gu, mmq_gub, kFF2, (int) N, m.Xs, (int) N, m.bounds_dev + j0, ngx,
                                        (int) maxr, m.GU, kFF2, m.cs);
                                    swiglu_split_f16(m.GU + r0 * kFF2, m.Hh + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                    if (had_d)   // APR: folded down weights take H (s * h), rotated in fp16 storage as the FP16 path does
                                        strata::kernels::hadamard_rows_f16(m.Hh + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                    pt.mark(kPfGemmD, cs);
                                    const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                        mmq_dt, m.grp_d, mmq_db, (int) N, kFF, m.Hh + r0 * kFF, kFF, dnb, ngx, (int) maxr,
                                        m.Dm + r0 * N, (int) N, m.cs);
                                    if (!ok1 || !ok2) { err = "prefill: the WMMA expert tiles could not launch"; return false; }
                                    return true;
                                }
                                if (direct) {
                                    // one launch: the direct experts' guards (their down over-read) and the zeroed tail
                                    // after the last gathered expert (see MMQ_TAIL)
                                    mmq::prep_group(gd, mmq_plan().d_over[(size_t) l],
                                                    ns ? m.grp_gu + (size_t) ns * mmq_gub : nullptr,
                                                    ns ? m.grp_d + (size_t) ns * mmq_db : nullptr, MMQ_TAIL, m.cs);
                                }
                                use_mmq_identity();
                                mmq::Product gu;
                                gu.w = m.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                gu.n = ngx; gu.xq = m.Xq; gu.bounds = m.bounds_dev + j0; gu.ids = m.ids_identity;
                                gu.total_rows = T * K; gu.max_rows = maxr; gu.dst = m.GU; gu.ld_dst = kFF2;
                                gu.y_scale = mmq::fp4_activations(mmq_gt) ? m.Xscale : nullptr;
                                if (direct) gu.tab = &tgu;
                                m.mmq_ctx->run(gu, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // gate/up scales applied as read
                                    mmq::swiglu_scaled(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, m.bounds_dev + j0, ngx,
                                                       m.grp_tail, r0, m.cs);
                                else
                                    mmq::swiglu(m.GU + r0 * kFF2, m.H + r0 * kFF, nr, kFF, !lay.native, m.cs);
                                if (had_d)
                                    strata::kernels::hadamard_rows(m.H + r0 * kFF, m.H + r0 * kFF, nr, kFF, had_block, had_sh, m.cs);
                                pt.mark(kPfGemmD, cs);
                                mmq::quantize(m.H + r0 * kFF, nullptr, m.Hq, mmq_dt, kFF, kFF, nr, m.cs, m.Hscale);
                                mmq::Product dn;
                                dn.w = m.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                dn.n = ngx; dn.xq = m.Hq; dn.bounds = m.bounds_dev + n + 1 + g * (MMQ_GROUP + 1);
                                dn.ids = m.ids_identity; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = m.Dm + r0 * N;
                                dn.ld_dst = N;
                                dn.y_scale = mmq::fp4_activations(mmq_dt) ? m.Hscale : nullptr;
                                if (direct) dn.tab = &td;
                                m.mmq_ctx->run(dn, m.cs);
                                if (lay.native && lay.fmt[(size_t) l].tail_off)   // s_down: applied by the combine
                                    mmq::down_row_scales(m.row_sd + r0, dn.bounds, ngx, m.grp_tail, nr, m.cs);
                                if (direct) {
                                    tgu = mmq::WeightTab{};
                                    td = mmq::WeightTab{};
                                    gd = mmq::GuardTab{};
                                    ns = 0;
                                }
                                return true;
                            }
                            // few rows: the quantized grouped kernels on the GGUF blob, no dequantize (fewrows.hpp)
                            if (fr_env) {
                                const int64_t fo0 = m.off[(size_t) e], fne = m.cnt[(size_t) e];
                                if (fewrows_takes(fr_env, !use_mmq, lay.native, had_gu || had_d, fne)) {
                                    const auto& f = lay.fmt[(size_t) l];
                                    const bool need_xq = (m.fr_xq == nullptr || m.fr_xq_rows < T);
                                    const bool need_rec = (m.fr_rec == nullptr);
                                    const bool need_scr = (m.fr_scr == nullptr);
                                    if (need_xq || need_rec || need_scr) {
                                        bool alloc_xq = false, alloc_rec = false, alloc_scr = false;
                                        void* new_xq = m.fr_xq;
                                        uint8_t* new_rec = m.fr_rec;
                                        void* new_scr = m.fr_scr;
                                        const size_t xb = (size_t) T * (((size_t) N + 31u) / 32u) * 36u;
                                        bool ok = true;
                                        if (need_xq) {
                                            new_xq = nullptr;
                                            ok = (cudaMalloc(&new_xq, xb) == cudaSuccess);
                                            alloc_xq = ok;
                                        }
                                        if (ok && need_rec) {
                                            new_rec = nullptr;
                                            ok = (cudaMalloc((void**) &new_rec, (size_t) m.g->n_expert * kFewRowsRecBytes) == cudaSuccess);
                                            alloc_rec = ok;
                                        }
                                        if (ok && need_scr) {
                                            new_scr = nullptr;
                                            ok = (cudaMalloc(&new_scr, strata::kernels::native_expert_scratch_bytes(kFewRows, f.n_ff)) == cudaSuccess);
                                            alloc_scr = ok;
                                        }
                                        if (!ok) {
                                            (void) cudaGetLastError();
                                            if (alloc_xq) (void) cudaFree(new_xq);
                                            if (alloc_rec) (void) cudaFree(new_rec);
                                            if (alloc_scr) (void) cudaFree(new_scr);
                                            err = "prefill: few-row experts: no memory";
                                            return false;
                                        }
                                        if (need_xq) {
                                            if (m.fr_xq != nullptr) {
                                                (void) cudaStreamSynchronize(m.cs);
                                                (void) cudaFree(m.fr_xq);
                                            }
                                            m.fr_xq = new_xq;
                                            m.fr_xq_rows = T;
                                            fr_q_done = false;
                                        }
                                        if (need_rec) m.fr_rec = new_rec;
                                        if (need_scr) m.fr_scr = new_scr;
                                    }
                                    if (!fr_q_done) {   // the layer's T rows as q8_1, once
                                        strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                                        fr_q_done = true;
                                    }
                                    uint8_t* rec = m.fr_rec + j * kFewRowsRecBytes;
                                    fewrows_record(rec, blob_dev, (int) fne, (int) fo0, m.cs);
                                    const strata::kernels::NativeExpertLayout FL =
                                        strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                                    pt.mark(kPfGemmGU, cs);
                                    strata::kernels::native_expert_grouped(FL, (const unsigned long long*) rec, (const int32_t*) (rec + 8),
                                                                           (const int32_t*) (rec + 16), (const int32_t*) (rec + 24),
                                                                           m.src_dev + fo0, 1, fne, m.fr_xq, m.fr_scr, m.Dm, m.cs, 1);
                                    if (slot >= 0) { if (!pf_copy_ok(cudaEventRecord(m.used[slot], m.cs), err, "expert slot release")) return false; m.used_of[slot] = slot; }
                                    return true;
                                }
                            }
                            const int q = dq_grp_on ? dq_grp_n : (int) (j % DQ);
                            if (lay.native) {
                                // plan v0.3 P6: a native pack's layer, dequantized by llama.cpp's own formulas
                                const auto& f = lay.fmt[(size_t) l];
                                constexpr int kNvfp4 = (int) strata::quant::Type::NVFP4;
                                strata::kernels::iq_dequant_gu_f16(f.gu_type, blob_dev, blob_dev + f.up_off, f.n_ff, f.n_embd,
                                                                   m.dq_gu[q], m.cs,
                                                                   (f.gu_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) : nullptr);
                                strata::kernels::iq_dequant_f16(f.d_type, blob_dev + f.down_off, f.n_embd * f.n_ff, m.dq_d[q], m.cs,
                                                                (f.d_type == kNvfp4 && f.tail_off) ? (const float*) (blob_dev + f.tail_off) + 2 : nullptr);
                            } else {
                                blob_dequant_f16(blob_dev, m.dq_gu[q], m.dq_d[q], m.cs);
                            }
                            if (slot >= 0) { if (!pf_copy_ok(cudaEventRecord(m.used[slot], m.cs), err, "expert slot release")) return false; m.used_of[slot] = slot; }
                            const int64_t o0 = m.off[(size_t) e], ne = m.cnt[(size_t) e];
                            if (dq_grp_on) {
                                dq_grp[dq_grp_n++] = {o0, ne, q};
                                if (dq_grp_n == DQ || j + 1 == order.size()) flush_dq_grp();
                                return true;
                            }
                            pt.mark(kPfGemmGU, cs);
                            m.gemm.f16(m.Xs + o0 * N, m.dq_gu[q], m.GU + o0 * kFF2, ne, kFF2, N);
                            swiglu_interleaved(m.GU + o0 * kFF2, m.Hh + o0 * kFF, ne, m.cs);
                            // APR, deliberately in place on the fp16 H: hadamard_rows_f16 reads fp16, runs the
                            // butterflies in fp32 and rounds once on the store, so against an fp32 rotation the only
                            // extra error is the one fp16 rounding of the SwiGLU output before it (~2^-11 relative per
                            // value; the GEMM reads fp16 either way).  An fp32 rotation would need a T*K*640 float
                            // buffer (~200 MiB at an 8k chunk) or a fused SwiGLU + rotation kernel, for the fallback
                            // of types and builds without MMQ (the MMQ path rotates fp32 H).  native_expert_parity
                            // bounds the fp16 rotation against the float one at relative L1 error < 2e-3.  The
                            // gate/up input (Xs above) is handled the same way.
                            if (had_d) strata::kernels::hadamard_rows_f16(m.Hh + o0 * kFF, ne, kFF, had_block, had_sh, m.cs);
                            pt.mark(kPfGemmD, cs);
                            m.gemm.f16(m.Hh + o0 * kFF, m.dq_d[q], m.Dm + o0 * N, ne, N, kFF);
                            return true;
                        };
                        if (ws_layer) {
                            // STRATA_MMQ_WS: the layer's gate/up in one launch, H of all its rows in one pass, its down
                            // in one launch (no expert of the layer is staged or streamed: nothing to wait for or give
                            // back beyond what the walk would)
                            stats_.experts_resident += (int64_t) order.size();
                            pt.mark(kPfGemmGU, cs);
                            if (!ws::gate_up(wl, m.cs)) {   // the layer was taken because ws::faster said so
                                err = "prefill: the weight-stationary gate/up declined a layer it was picked for";
                                return false;
                            }
                            mmq::swiglu_quant(m.GU, m.Hq, T * K, !lay.native, m.cs);
                            pt.mark(kPfGemmD, cs);
                            ws::down(wl, m.cs);
                            if (stream_all && group_gather) give_back(consumed);
                        } else if (!stream_all) {
                            size_t staged = 0;
                            size_t pending = 0;
                            // P4-SMALL: the layer's tables from the routed experts' row bounds (absolute, uploaded above), once; every
                            // batch of experts below reads its own experts' tiles out of them (the streamed path's fused::group, from bounds)
                            if (fz_staged && !order.empty()) fused::group_bounds(m.bounds_dev, (int) order.size(), m.GU, m.cs);
                            const bool stream_ahead = run_stream_ahead;
                            const size_t lookahead = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP - 1) : STAGE - 1;
                            const size_t max_pending = group_resident ? (size_t) (STAGE_GRP - MMQ_GROUP) : (size_t) STAGE;
                            for (size_t j = 0; j < order.size(); ++j) {
                                // Resident experts occupy no staging slot. Keep max_pending actual transfers ahead,
                                // rather than positions in the mixed resident/streamed order; when grouped, do not
                                // block on a next-group Stager job (`staged >= j1 && job_of[staged] >= 0`) before the
                                // open group `[j0, j1)` is flushed and launched on `m.cs`.
                                const size_t j1 = group_resident
                                                      ? std::min(order.size(), (j / MMQ_GROUP + 1) * (size_t) MMQ_GROUP)
                                                      : order.size();
                                while (staged < order.size() &&
                                       (stream_ahead ? pending < max_pending : staged <= j + lookahead) &&
                                       (staged < j1 || job_of[staged] < 0)) {
                                    if (!stage_one(staged)) return false;
                                    if (stage_of[staged] >= 0) ++pending;
                                    ++staged;
                                }
                                const int32_t e = order[j];
                                if (stage_of[j] < 0) {
                                    ++stats_.experts_resident;
                                    if (!compute(j, m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]), -1,
                                                 m.host_res[(size_t) l * m.g->n_expert + e])) return false;
                                } else {
                                    if (!group_resident) {   // grouped: the flush waits once, on the group's last copy
                                        pt.mark(kPfWaitCopy, cs);
                                        if (!pf_copy_ok(cudaStreamWaitEvent(m.cs, m.copied[stage_of[j]], 0), err, "expert copy wait")) return false;
                                    }
                                    if (!compute(j, m.stage_dev[stage_of[j]], stage_of[j], -1)) return false;
                                    --pending;   // compute recorded the slot's release event before any reuse
                                }
                            }
                        } else {
                            // the streamed walk: this layer's entries [k, kend) in id order; an entry the routing did not
                            // pick only gives its slot back
                            size_t k = seq_start[(size_t) l];
                            const size_t kend = seq_start[(size_t) l + 1];
                            // STRATA_I8_DEFER=1 (opt-in, the int8 expert groups only): a streamed entry the routing did not pick no longer
                            // launches the open int8 group early.  Without it, every such entry while an int8 group holds ring slots runs the
                            // experts gathered so far as a launch of their own (MMQ's flush only gathers, its GEMM still waits for the full
                            // group; the int8 flush IS the launch), so a group of 16 experts is cut into fragments of one or a few experts and
                            // tens of rows - the int8 kernels' least efficient shape.  With it, the entry's own slot gets its event at once and
                            // the hand-back to the stager waits until the group has launched (the flush records the group's slot events; the
                            // walk's `gg_nslots == 0 -> give_back(consumed)` then hands back everything up to here), so no slot of the open group
                            // can be refilled before it is read.  The stager is held back by those entries meanwhile: when the entries not yet
                            // handed back plus a full group would come near the ring, the early launch is kept.
                            const bool i8_defer = run_i8_defer;
                            auto release_to = [&](int32_t e_stop) -> bool {
                                while (k < kend && seq[k].e < e_stop) {
                                    const bool defer = i8_defer && i8_l && gg_nslots > 0 &&
                                                       (k + 1 - given_upto) + (size_t) strata::prefill::i8grp::kGroupMax + 2 < (size_t) m.ring;
                                    if (gg_nslots > 0 && !defer && !flush(0)) return false;   // the open group's slots get their event first
                                    // An unrouted entry needs no GPU wait. The issuer must still
                                    // have read used_of[sl] before we replace its old generation.
                                    if (!wait_issued(k)) return false;
                                    const int sl = (int) (k % (size_t) m.ring);
                                    if (!pf_copy_ok(cudaEventRecord(m.used[sl], m.cs), err, "expert slot release")) return false;
                                    m.used_of[sl] = sl;
                                    consumed = ++k;
                                    if (!defer) give_back(consumed);
                                }
                                return true;
                            };
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (!release_to(e)) return false;
                                if (k < kend && seq[k].e == e) {
                                    const int sl = (int) (k % (size_t) m.ring);
                                    if (!wait_issued(k)) return false;
                                    if (!group_gather) {
                                        pt.mark(kPfWaitCopy, cs);
                                        if (!wait_copied(k, (size_t) sl)) return false;
                                    }
                                    cur_entry = k;
                                    if (!compute(j, m.stage_dev[sl], sl, -1)) return false;
                                    consumed = ++k;
                                    if (!group_gather || gg_nslots == 0) give_back(consumed);   // its group was gathered
                                } else {
                                    const bool r0 = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                                    const uint8_t* bp = r0 ? m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e])
                                                           : (m.pp && m.pp->peer ? m.pp->peer->slot_ptr(l, e) : nullptr);   // over the cap: P2P
                                    if (bp == nullptr) { err = "prefill: an expert is neither resident, streamed nor on the peer"; return false; }
                                    ++stats_.experts_resident;
                                    if (!compute(j, bp, -1, r0 ? m.host_res[(size_t) l * m.g->n_expert + e] : -1)) return false;
                                    if (group_gather && gg_nslots == 0) give_back(consumed);
                                }
                            }
                            if (!release_to(m.g->n_expert)) return false;
                        }
                        if (dq_grp_n > 0) flush_dq_grp();
