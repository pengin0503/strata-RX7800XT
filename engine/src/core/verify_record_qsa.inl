// Split from verify.cpp: QSA attention/indexer branch inside Verifier::record_window::pre.
                // ======================= QSA =======================
                const int64_t qi = qsa_idx[(size_t) l];
                if (!owns_qsa(ss, qi, nQall)) {
                    err = "verify: invalid QSA layer index";
                    return false;
                }
                // Check every slot before the first per-row read (also the ungrouped fallback).
                const QsaState& st = ss.qsa_states[qi];
                if (batch_rec_) {
                    for (int t = tb; t < te; ++t) {
                        if (t + 1 < te) vr_prefetch_r(slots_[(size_t) brow_[t + 1]]);
                        if (!owns_qsa(slot_ss(t), qi, nQall)) {
                            err = "verify: invalid slot QSA layer index";
                            return false;
                        }
                        const QsaState& slot_st = slot_ss(t).qsa_states[qi];
                        if (slot_st.kv_rot != st.kv_rot || slot_st.kv_hybrid != st.kv_hybrid) {
                            err = "verify: slot QSA KV rotation/hybrid mode mismatches stage session";
                            return false;
                        }
                    }
                }
                if (!nat_rope && (!st.cos_tab || !st.sin_tab)) {
                    err = "verify: legacy RoPE needs a session angle table";
                    return false;
                }
                const WeightRef *wik = need(v, "indexer.k_proj.weight", err), *wq = need(v, "attn_q.weight", err),
                                *wk = need(v, "attn_k.weight", err), *wv = need(v, "attn_v.weight", err),
                                *wo = need(v, "attn_output.weight", err), *wiq = need(v, "indexer.q_proj.weight", err),
                                *wqn = need(v, "attn_q_norm.weight", err), *wkn = need(v, "attn_k_norm.weight", err),
                                *wiqn = need(v, "indexer.q_norm.weight", err), *wikn = need(v, "indexer.k_norm.weight", err);
                if (!wik || !wq || !wk || !wv || !wo || !wiq || !wqn || !wkn || !wiqn || !wikn) return false;
                if (!wik->data || !wiq->data || !wqn->data || !wkn->data || !wiqn->data || !wikn->data) {
                    err = v.name("qsa") + ": null weight data pointer";
                    return false;
                }
                if (!native_of(wq, v.name("attn_q.weight"), err) || !native_of(wk, v.name("attn_k.weight"), err) ||
                    !native_of(wv, v.name("attn_v.weight"), err) || !native_of(wo, v.name("attn_output.weight"), err))
                    return false;
                // nat_qsa, nat_rope, rscale, fuse_nr_hd, and fuse_nr_id are hoisted to record_window scope.
                auto norm_rope_on = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos,
                                        cudaStream_t sx) {
                    if (nat_qsa) native_qsa_rms_norm_weighted(data, (const float*) norm->data, data, cols, rows, EPS, sx);
                    else rms_norm_weighted(data, (const float*) norm->data, rows, cols, EPS, sx);
                    if (nat_rope) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rscale, pos, sx);
                    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st.cos_tab, st.sin_tab, pos, sx);
                };
                // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope in one launch, bit-identical to the pair
                // (rope_parity check 6); STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes
                auto norm_rope_s = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos, cudaStream_t ns) {
                    const bool can_fuse = (cols == (int) HD) ? fuse_nr_hd
                                        : (cols == (int) ID) ? fuse_nr_id
                                        : (fuse_nr_hd && native_norm_rope_usable(cols, (int) s.n_rot));
                    if (can_fuse) {
                        native_qsa_rms_norm_rope(data, cols, (const float*) norm->data, data, rows, cols, (int) s.n_rot, EPS,
                                                 rscale, pos, ns);
                        return;
                    }
                    norm_rope_on(data, norm, rows, cols, pos, ns);
                };
                auto norm_rope = [&](float* data, const WeightRef* norm, int rows, int cols, const int32_t* pos) {
                    norm_rope_s(data, norm, rows, cols, pos, cs);
                };
                float* idx_raw = idx_raw_L_ + (size_t) qi * MT * ID;
                // the per-token GEMVs / norms / RoPEs / copies of this layer as one launch over the
                // window's rows each - row-wise identical arithmetic (STRATA_DEC_BATCH=0: token by token)
                // STRATA_DF_QB_Q4 (default on since 0.1.45; STRATA_DF_QB_Q4=0 gives the old token-by-token path): a Q4_0 KV cache
                // takes the batched window too - its one per-token extra, the query's rotation, is row-wise and the batched
                // path rotates (270650e).  The generated ids are identical (p620 gfx1201, A4000 sm_86, P100 sm_60, short and
                // long prompts), and the 6-token verify graph is 1950 nodes instead of 2610 (#2403: an RX 6900 XT faulted in
                // the first verify graph launch with --kv q4_0 + KV streaming + MTP; whether the graph size is the cause is
                // not confirmed)
                const bool qb = dec_batch && n > 1 && nat_qsa && nat_rope && (!st.kv_q4 || qb_q4);
                // The main, side-projection and parallel query streams must use
                // the same Q|gate layout and norm/RoPE dispatch. Only the caller
                // owns projection scheduling and stream joins.
                auto prepare_queries = [&](cudaStream_t ns) -> bool {
                    const int group = qb ? n : 1;
                    for (int t = tb; t < te; t += group) {
                        float* qc = qcur_ + t * NH * HD;
                        const float* qg = qfull_ + t * NH * 2 * HD;
                        const int rows = (int) (group * NH);
                        if (fuse_nr_hd) {
                            native_qsa_rms_norm_rope(qg, (int) (2 * HD), (const float*) wqn->data, qc,
                                                     rows, (int) HD, (int) s.n_rot, EPS, rscale, pos_ + t * NH, ns);
                        } else {
                            if (qb) {
                                copy_rows_strided(qc, qg, rows, HD, 2 * HD, ns);
                            } else if (rows > 0 && HD > 0 &&
                                       cudaMemcpy2DAsync(qc, HD * sizeof(float), qg, 2 * HD * sizeof(float),
                                                         HD * sizeof(float), rows, cudaMemcpyDeviceToDevice, ns) != cudaSuccess) {
                                (void) cudaGetLastError();
                                err = "verify: the q/gate split failed";
                                return false;
                            }
                            norm_rope_on(qc, wqn, rows, (int) HD, pos_ + t * NH, ns);
                        }
                        if (st.kv_rot) fwht256_inplace_cuda(qc, rows, ns);
                    }
                    return true;
                };
                if (!q8_attn) quant_in(xm, (int) N);
                // STRATA_DF_BRANCH: the query side (q and its norm/RoPE/rotation on side 0, the indexer query on side 1)
                // beside the K/V side; the indexer query joins before the block scores, the query before attention
                const bool qbr = br && qb && !sel_dense_;
                if (qbr) {
                    if (!fork(0)) return false;
                    native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                (int) (NH * 2 * HD), n, df_side_[0]);
                    if (!prepare_queries(df_side_[0])) return false;
                    if (!fork(1)) return false;
                    bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                              IQ * ID, N, IQ * ID, n, df_side_[1]);
                    norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, df_side_[1]);
                }
                // STRATA_SIDE_MIXER=1 / =2 (fork Eddoursul 34a35db + b063c13): the indexer's key projection,
                // the tail's snapshot, its keys appended, its query projection, norm and RoPE, the block scores and the
                // top-k read only the mixer's input and the indexer's own state - =1 runs them on a branch beside the
                // attention's projections; =2 also the queries' chain on a second branch.  Each step below is
                // the in-line code with its stream as a parameter; with the switch off they run on cs in the same order
                // as before (STRATA_DF_BRANCH, the same idea for fewer of these steps, is off whenever this is on).
                // norm_rope_s is defined above using window-hoisted fuse_nr_hd / fuse_nr_id.
                bool idx_kq_ready = false;
                auto idx_key = [&](cudaStream_t ns) {
#if defined(__linux__) && defined(STRATA_USE_HIP)
                    // idx_raw_L_ and qidx_ are distinct arena slices. Only move
                    // the projection: normalize/rotate at the original query site.
                    // Both indexer launches run on ns (cs, or the same side fork).
                    if (mmvf_tile2::index_allowed(n, qb, sel_dense_, qbr, batch_rec_)) {
                        idx_kq_ready = bf16_gemv_fp32_mmvf_tile2(
                            mixed_ + tb * N, (const uint16_t*) wik->data, idx_raw + tb * ID,
                            (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID, N, ID, IQ * ID, n, ns);
                        if (idx_kq_ready) return;
                    }
#endif
                    if (qb) bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wik->data, idx_raw + tb * ID, ID, N, ID, n, ns);
                    else for (int t = tb; t < te; ++t)
                        bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wik->data, idx_raw + t * ID, (int) N, (int) ID, ns);
                };
                auto idx_snap = [&](cudaStream_t ns) {
                    if (TS <= 0) return;
                    if (batch_rec_) {
                        if (!keep_rows)
                            copy_tail_snapshots(brow_, tb, te, nQall, qi, TS, tail_snap_b_,
                                                [&](int t) { return slot_ss(t).qsa_states[qi].idx_tail; }, ns);
                    } else if (grp == 0 && !commit_mode.omit_qsa_tail) {
                        // A solo self-commit appends the only accepted token
                        // in-place. Only a replaying commit needs the backup.
                        copy_from_mapped(tail_snap_ + (size_t) qi * TS, st.idx_tail, TS, ns);
                    }
                };
                auto idx_append = [&](cudaStream_t ns) {
                    if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                        const QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
                        native_qsa_indexer_append_steps(idx_raw + tb * ID, step_ + tb * kStepCount + kStepPos, kStepCount,
                                                        n, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                        rscale, ns);
                    } else {
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs && !g_no_batch_kv);
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            const QsaIndexerBuffers ib{sx.idx_tail, sx.idx_dead, sx.idx_pooled, sx.idx_block_pos};
                            if (t - first > 1)   // a slot's rows: one launch (slot_runs)
                                native_qsa_indexer_append_steps(idx_raw + first * ID, step_ + first * kStepCount + kStepPos,
                                                                kStepCount, t - first, 0, (const float*) wikn->data, EPS,
                                                                ib, s, sx.max_cells, rscale, ns);
                            else
                                native_qsa_indexer_append(idx_raw + first * ID, step_ + first * kStepCount + kStepPos, 0,
                                                          (const float*) wikn->data, EPS, ib, s, sx.max_cells,
                                                          rscale, ns);
                        }
                    }
                };
                auto idx_query = [&](cudaStream_t ns) {
                    if (sel_dense_) return;   // the identity selector never reads the indexer query
                    if (qb) {
                        if (!idx_kq_ready)
                            bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) wiq->data, qidx_ + tb * IQ * ID,
                                                      IQ * ID, N, IQ * ID, n, ns);
                        norm_rope_s(qidx_ + tb * IQ * ID, wiqn, (int) (n * IQ), (int) ID, pos_i + tb * IQ, ns);
                    } else
                        for (int t = tb; t < te; ++t) {
                            float* qx = qidx_ + t * IQ * ID;
                            if (!idx_kq_ready)
                                bf16_gemv_fp32_mmvf(mixed_ + t * N, (const uint16_t*) wiq->data, qx, (int) N, (int) (IQ * ID), ns);
                            norm_rope_s(qx, wiqn, (int) IQ, (int) ID, pos_ + t * NH, ns);
                        }
                };
                // Precompute batch QSA slot groups & mode flags so selection, resolve, and attention can be batched
                // across distinct slots (even with kv_mode==1 streamed KV).
                bool stream_opt_ok = batch_qsa_stream_opt && te > tb &&
                                     (strata::kernels::KvDiskRegistry::instance().active_count() == 0);
                strata::kernels::QsaScoreGroups sg;
                strata::kernels::KvResolveGroups rg;
                sg.ng = 0;
                rg.ng = 0;
                if (stream_opt_ok) {
                    for (int t = tb; t < te && stream_opt_ok;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        if (t < te) vr_prefetch_r(slots_[(size_t) brow_[t]]);
                        const int ntok = t - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        if (sg.ng >= strata::kernels::kScoreMaxGroups || ntok > 8 || !sx.idx_pooled || !sx.idx_dead) {
                            stream_opt_ok = false;
                            break;
                        }
                        for (int prev = 0; prev < sg.ng; ++prev) {
                            if (sg.pooled[prev] == sx.idx_pooled) { stream_opt_ok = false; break; }
                        }
                        if (!stream_opt_ok) break;
                        sg.pooled[sg.ng] = sx.idx_pooled;
                        sg.dead[sg.ng] = sx.idx_dead;
                        sg.first[sg.ng] = first - tb;
                        sg.ntok[sg.ng] = ntok;
                        ++sg.ng;
                        if (sx.kv_mode == 1) {
                            // Never split one slot across two concurrent resolve groups; if ntok*max_pages_per_q
                            // exceeds this slot's resident capacity (or n_slots < 1024), fall back to the default loop.
                            if (rg.ng >= strata::kernels::kKvResolveMaxGroups ||
                                verify_kv_rows(ntok, sx.kv_mode, sx.n_slots, cap_, s.page_size, s.idx_block) < ntok ||
                                !sx.map.page_table || !sx.map.ctl) {
                                stream_opt_ok = false;
                                break;
                            }
                            for (int prev = 0; prev < rg.ng; ++prev) {
                                if (rg.map[prev].page_table == sx.map.page_table || rg.map[prev].ctl == sx.map.ctl) {
                                    stream_opt_ok = false;
                                    break;
                                }
                            }
                            if (!stream_opt_ok) break;
                            rg.map[rg.ng] = sx.map;
                            rg.slots[rg.ng] = qsa_attn_pools(sx);
                            rg.host[rg.ng] = sx.host;
                            rg.fmt[rg.ng] = qsa_kv_format(sx);
                            rg.first[rg.ng] = first - tb;
                            rg.ntok[rg.ng] = ntok;
                            ++rg.ng;
                        }
                    }
                }
                bool streamed = false;   // a streamed KV cache keeps the per-row resolve-then-attend order
                // STRATA_BATCH_ATTN_ROWS=1: the window's rows in ONE launch per step - scores with each row's
                // own indexer keys, the top-k over all rows (row-independent), attention with each row's own pools -
                // instead of 3-4 one-row launches per row; the same per-row arithmetic.  Not with KV streaming
                // (qsa_kv_resolve has work per slot then).
                bool rows_ok = batch_rec_ && !stream_opt_ok && g_batch_attn_rows && te > tb && te - tb <= strata::kernels::kAttnRowsMax;
                if (batch_rec_ && !stream_opt_ok && (g_qsa_slots || rows_ok)) {
                    bool any_streamed = false;
                    for (int t = tb; t < te; ++t) {
                        if (t + 1 < te) vr_prefetch_r(slots_[(size_t) brow_[t + 1]]);
                        if (slot_ss(t).qsa_states[qi].kv_mode == 1) {
                            any_streamed = true;
                            break;
                        }
                    }
                    streamed = g_qsa_slots && any_streamed;
                    if (any_streamed) rows_ok = false;
                }
                auto idx_select = [&](cudaStream_t ns) {
                    if (sel_dense_) return;  // input stream already emitted this group's rows
                    if (batch_rec_) {
                        const int n_rows = te - tb;
                        if (stream_opt_ok) {
                            if (!strata::kernels::qsa_block_scores_slot_groups(
                                    sg, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, max_blocks_, s,
                                    scores_ + (size_t) tb * max_blocks_, ns)) {
                                for (int g0 = 0; g0 < sg.ng; ++g0) {
                                    const int r0 = tb + sg.first[g0];
                                    qsa_block_scores(sg.pooled[g0], sg.dead[g0], qidx_ + r0 * IQ * ID,
                                                     step_ + r0 * kStepCount, sg.ntok[g0], max_blocks_, s,
                                                     scores_ + (size_t) r0 * max_blocks_, ns);
                                }
                            }
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (rows_ok) {
                            strata::kernels::QsaScoreRows sr;
                            sr.n = n_rows;
                            for (int t = tb; t < te; ++t) {
                                if (t + 1 < te) vr_prefetch_r(slots_[(size_t) brow_[t + 1]]);
                                const QsaState& sx = slot_ss(t).qsa_states[qi];
                                sr.pooled[t - tb] = sx.idx_pooled;
                                sr.dead[t - tb] = sx.idx_dead;
                            }
                            qsa_block_scores_rows(sr, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n_rows,
                                                  max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns);
                            qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n_rows,
                                           max_blocks_, cap_, s, sel_ + (size_t) tb * cap_, ns);
                            return;
                        }
                        if (g_qsa_slots && !streamed) {
                            for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                                const int m = (std::min)(te - t0, kQsaAttnMaxSlots);
                                const float* pooled[kQsaAttnMaxSlots];
                                const float* dead[kQsaAttnMaxSlots];
                                for (int i = 0; i < m; ++i) {
                                    const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                    pooled[i] = sx.idx_pooled;
                                    dead[i] = sx.idx_dead;
                                }
                                if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount,
                                                            m, max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, ns))
                                    for (int t = t0; t < t0 + m; ++t)
                                        qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID,
                                                         step_ + t * kStepCount, 1, max_blocks_, s,
                                                         scores_ + (size_t) t * max_blocks_, ns);
                                qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m,
                                               max_blocks_, cap_, s, sel_ + (size_t) t0 * cap_, ns);
                            }
                            return;
                        }
                        for (int t = tb; t < te;) {
                            const int first = t;
                            t = run_end(first, te, slot_runs);
                            const int m = t - first;
                            const QsaState& sx = slot_ss(first).qsa_states[qi];
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID,
                                             step_ + first * kStepCount, m, max_blocks_, s,
                                             scores_ + (size_t) first * max_blocks_, ns);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m,
                                           max_blocks_, cap_, s, sel_ + (size_t) first * cap_, ns);
                        }
                        return;
                    }
                    if (sel_long_ && !select_long_explicit_wide_masks()) {   // STRATA_SELECT_LONG: long-context window graphs (bit-exact ids)
                        qsa_block_scores_long(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n,
                                              max_blocks_, s, scores_ + (size_t) tb * max_blocks_, ns, -1);
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, topk_scratch_);
                        return;
                    }
                    qsa_block_scores(st.idx_pooled, st.idx_dead, qidx_ + tb * IQ * ID, step_ + tb * kStepCount, n, max_blocks_,
                                     s, scores_ + (size_t) tb * max_blocks_, ns);
#if defined(STRATA_USE_HIP)
                    if (sel_long_ && lb_ == 0 && le_ == g.n_layers && next_ == nullptr) {
                        // Explicit wide-masks probe: same score producer, only the wide top-k tail changes on gfx1101.
                        int actual = -1;
                        qsa_block_topk_long(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_,
                                            cap_, s, sel_ + (size_t) tb * cap_, ns, -1, nullptr, wide_masks ? &actual : nullptr);
                        if (wide_masks) masks_coverage.note(actual, n);
                        return;
                    }
#endif
                    qsa_block_topk(scores_ + (size_t) tb * max_blocks_, step_ + tb * kStepCount, n, max_blocks_, cap_, s,
                                   sel_ + (size_t) tb * cap_, ns);
                };
                // the attention's queries: the projection (mm on cs, which may read F4's interleaved copy; on a branch
                // F4's kernel too, its copy written on cs before the fork - bitwise the same), the q/gate
                // split with norm and RoPE, the rotation
                const bool q_il = side_proj && mmvq_il &&
                                  strata::kernels::native_mmvq_il_supported(wq->native_type, n, (int) (NH * 2 * HD));
                unsigned fused_kvq = 0;
                auto q_chain = [&](cudaStream_t ns) -> bool {
                    if (ns == cs) {
                        if (!(fused_kvq & 4)) mm(wq, qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD));
                    }
                    else if (q_il) strata::kernels::native_mmvq_il(wq->native_type, wq->native_data, xq_, xil_,
                                                                   qfull_ + tb * NH * 2 * HD, (int) N, (int) (NH * 2 * HD), n, ns);
                    else native_mmvq(wq->native_type, wq->native_data, xq_, qfull_ + tb * NH * 2 * HD, (int) N,
                                     (int) (NH * 2 * HD), n, ns);
                    return prepare_queries(ns);
                };
                if (sidem) {
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    idx_key(side_);
                    idx_snap(side_);
                    idx_append(side_);
                    idx_query(side_);
                    idx_select(side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { (void) cudaGetLastError(); err = "verify: the indexer's branch could not join"; return false; }
                }
                if (side_proj) {   // the queries beside the keys and values (fork b063c13)
                    if (q_il && !il_ready && n >= 2 && xq_ != nullptr && xil_ != nullptr) {   // the copy before the fork (mm(wk) / mm(wv) on cs reuse it)
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork") || !q_chain(side2_)) return false;
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { (void) cudaGetLastError(); err = "verify: the queries' branch could not join"; return false; }
                }
                if (!sidem) idx_key(cs);
                stamp(l, 7, grp);
                // Only K and V are candidates when a branch already owns Q. Move
                // the projection only: the original Q chain still does norm, RoPE and FWHT.
                const strata::kernels::NativeMmvqProjection kvq[] = {
                    {wk->native_type, (int) (NKV * HD), wk->native_data, kcur_ + tb * NKV * HD},
                    {wv->native_type, (int) (NKV * HD), wv->native_data, vcur_ + tb * NKV * HD},
                    {wq->native_type, (int) (NH * 2 * HD), wq->native_data, qfull_ + tb * NH * 2 * HD}};
                fused_kvq = strata::kernels::native_mmvq_fused(kvq, (qbr || side_proj) ? 2 : 3, xq_, (int) N, n, cs);
                if (!(fused_kvq & 1)) mm(wk, kvq[0].y, (int) N, kvq[0].rows);
                if (!(fused_kvq & 2)) mm(wv, kvq[1].y, (int) N, kvq[1].rows);
                if (qb) norm_rope(kcur_ + tb * NKV * HD, wkn, (int) (n * NKV), (int) HD, pos_k + tb * NKV);
                else for (int t = tb; t < te; ++t) norm_rope(kcur_ + t * NKV * HD, wkn, (int) NKV, (int) HD, pos_ + t * NH);
                if (st.kv_rot) {   // K and V rotated before they are stored (kv_q4.hpp)
                    fwht256_inplace_cuda(kcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                } else if (st.kv_hybrid) {   // K8V4: only V is rotated
                    fwht256_inplace_cuda(vcur_ + tb * NKV * HD, (int64_t) n * NKV, cs);
                }
                stamp(l, 8, grp);
                if (!sidem) idx_snap(cs);
                // #783 PR-d (stuchapin909): the window's K/V cells in one launch per pool instead of one per token (a
                // batch's rows each have their own K/V, so that case keeps the loop)
                if (dec_batch && !g_no_batch_kv && !batch_rec_) {
                    const int32_t* step_b = step_ + tb * kStepCount;
                    const float* kc_b = kcur_ + tb * NKV * HD;
                    const float* vc_b = vcur_ + tb * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        // #1188: a streamed state's host copy gets the window's cells too, as the per-token path below
                        // writes them - without it a block that was not resident when its cells were appended came
                        // back from the host copy without them, and free generation degenerated into repetition
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();
                        kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_b, kStepCount,
                                           kc_b, kc_b, (int) (NKV * HD), n, s, cs, mirror ? &hk : nullptr);
                        kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_b, kStepCount, n, vc_b, vc_b, s, cs,
                                           mirror ? &hv : nullptr);
                    } else if (st.kv_q4)
                        kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_b, kStepCount, n, kc_b, vc_b, s, cs,
                                           &st.host);
                    else if (st.kv_int8)
                        kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_b, kStepCount,
                                           kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else if (n > 1)
                        kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_b, kStepCount,
                                        kc_b, vc_b, (int) (NKV * HD), n, s, cs, &st.host);
                    else
                        kv_append_step(st.k_pool, st.v_pool, st.page_table, step_b, kc_b, vc_b, s, cs, &st.host);
                } else
                for (int t = tb; t < te;) {
                    const int first = t;
                    const QsaState& st = slot_ss(first).qsa_states[qi];   // the row's own K/V (ss's outside a batch)
                    // a slot's rows in one launch per pool (slot_runs)
                    t = run_end(first, te, slot_runs && !g_no_batch_kv);
                    const int m = t - first;
                    const int32_t* step_t = step_ + first * kStepCount;
                    const float* kc = kcur_ + first * NKV * HD;
                    const float* vc = vcur_ + first * NKV * HD;
                    if (st.kv_hybrid) {   // K8V4: the unused half's lanes folded onto the used pool (layer.cpp)
                        const KvHostPools hk = kv_hybrid_k_half(st.host), hv = kv_hybrid_v_half(st.host);
                        const bool mirror = st.host.present();   // streamed: the host copy too
                        if (m > 1) {
                            kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kStepCount,
                                               kc, kc, (int) (NKV * HD), m, s, cs, mirror ? &hk : nullptr);
                            kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, step_t, kStepCount, m, vc, vc, s, cs,
                                               mirror ? &hv : nullptr);
                        } else {
                            kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, step_t, kc, kc, s, cs,
                                              mirror ? &hk : nullptr);
                            kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, step_t, vc, vc, s, cs,
                                              mirror ? &hv : nullptr);
                        }
                    } else if (st.kv_q4) {
                        if (m > 1) kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, step_t, kStepCount, m, kc, vc, s, cs, &st.host);
                        else kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else if (st.kv_int8) {
                        if (m > 1)
                            kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kStepCount, kc,
                                               vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    } else {
                        if (m > 1)
                            kv_append_steps(st.k_pool, st.v_pool, st.page_table, step_t, kStepCount,
                                            kc, vc, (int) (NKV * HD), m, s, cs, &st.host);
                        else
                            kv_append_step(st.k_pool, st.v_pool, st.page_table, step_t, kc, vc, s, cs, &st.host);
                    }
                }
                if (!sidem) idx_append(cs);
                stamp(l, 9, grp);
                if (qbr) {
                    if (!join(1)) return false;   // the indexer query, for the block scores
                } else {
                    if (!side_proj && !q_chain(cs)) return false;
                    if (!sidem) idx_query(cs);
                }
                stamp(l, 10, grp);
                if (stream_opt_ok) {
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    if (rg.ng > 0)
                        strata::kernels::kv_stream_resolve_groups(rg, sel_ + (size_t) tb * cap_,
                                                                  step_ + tb * kStepCount, cap_, s, cs);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                        const int m = (std::min)(te - t0, kQsaAttnMaxSlots);
                        QsaAttnSlotPools px;
                        for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                        if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                   step_ + t0 * kStepCount, cap_, s,
                                                   attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                   attn_ + t0 * NH * HD, m, cs))
                            for (int t = t0; t < t0 + m; ++t)
                                qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                      step_ + t * kStepCount, cap_, s,
                                                      attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                      attn_ + t * NH * HD, 1, cs);
                    }
                } else
                if (rows_ok) {
                    const int n_rows = te - tb;
                    strata::kernels::QsaAttnPoolsRows pr;
                    pr.n = n_rows;
                    for (int t = tb; t < te; ++t) {
                        if (t + 1 < te) vr_prefetch_r(slots_[(size_t) brow_[t + 1]]);
                        pr.p[t - tb] = qsa_attn_pools(slot_ss(t).qsa_states[qi]);
                    }
                    if (!sidem) idx_select(cs);
                    else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "verify: the indexer's branch could not join";
                        return false;
                    }
                    stamp(l, 11, grp);
                    stamp(l, 12, grp);
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    qsa_decode_attn_batch_rows(qcur_ + tb * NH * HD, pr, sel_ + (size_t) tb * cap_, step_ + tb * kStepCount,
                                               cap_, s, attn_scratch_ + (size_t) tb * attn_scratch_floats_,
                                               attn_ + tb * NH * HD, n_rows, cs);
                } else
                if (batch_rec_ && g_qsa_slots && !streamed) {
                    // the rows' block scores, top-k and attention, up to 8 rows per launch.  The rows only read
                    // their slots' keys and K/V here and write their own scores/sel/scratch/attn rows, so running
                    // each step for all rows before the next is the per-row loop's result
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                        stamp(l, 12, grp);
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = (std::min)(te - t0, kQsaAttnMaxSlots);
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) px.p[i] = qsa_attn_pools(slot_ss(t0 + i).qsa_states[qi]);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    } else {
                        if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            err = "verify: the queries' branch could not join";
                            return false;
                        }
                        for (int t0 = tb; t0 < te; t0 += kQsaAttnMaxSlots) {
                            const int m = (std::min)(te - t0, kQsaAttnMaxSlots);
                            const float* pooled[kQsaAttnMaxSlots];
                            const float* dead[kQsaAttnMaxSlots];
                            QsaAttnSlotPools px;
                            for (int i = 0; i < m; ++i) {
                                const QsaState& sx = slot_ss(t0 + i).qsa_states[qi];
                                pooled[i] = sx.idx_pooled;
                                dead[i] = sx.idx_dead;
                                px.p[i] = qsa_attn_pools(sx);
                            }
                            // a launcher that would not run the per-row call's kernel launches nothing: per-row calls
                            if (!qsa_block_scores_slots(pooled, dead, qidx_ + t0 * IQ * ID, step_ + t0 * kStepCount, m,
                                                        max_blocks_, s, scores_ + (size_t) t0 * max_blocks_, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_block_scores(pooled[t - t0], dead[t - t0], qidx_ + t * IQ * ID, step_ + t * kStepCount,
                                                     1, max_blocks_, s, scores_ + (size_t) t * max_blocks_, cs);
                            qsa_block_topk(scores_ + (size_t) t0 * max_blocks_, step_ + t0 * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) t0 * cap_, cs);
                            if (!qsa_decode_attn_slots(qcur_ + t0 * NH * HD, px, sel_ + (size_t) t0 * cap_,
                                                       step_ + t0 * kStepCount, cap_, s,
                                                       attn_scratch_ + (size_t) t0 * attn_scratch_floats_,
                                                       attn_ + t0 * NH * HD, m, cs))
                                for (int t = t0; t < t0 + m; ++t)
                                    qsa_decode_attn_batch(qcur_ + t * NH * HD, px.p[t - t0], sel_ + (size_t) t * cap_,
                                                          step_ + t * kStepCount, cap_, s,
                                                          attn_scratch_ + (size_t) t * attn_scratch_floats_,
                                                          attn_ + t * NH * HD, 1, cs);
                        }
                    }
                } else if (batch_rec_) {   // each slot's rows select and attend over its own K/V (slot_runs: a launch per run)
                    if (sidem) {
                        if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                            (void) cudaGetLastError();
                            err = "verify: the indexer's branch could not join";
                            return false;
                        }
                        stamp(l, 11, grp);
                    }
                    if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "verify: the queries' branch could not join";
                        return false;
                    }
                    for (int t = tb; t < te;) {
                        const int first = t;
                        const int run = run_end(first, te, slot_runs) - first;
                        const QsaState& sx = slot_ss(first).qsa_states[qi];
                        const int m = verify_kv_rows(run, sx.kv_mode, sx.n_slots, cap_, s.page_size, s.idx_block);
                        if (m < 1) { err = "verify: insufficient streamed KV slots for one batch row"; return false; }
                        t = first + m;
                        if (!sidem) {
                            qsa_block_scores(sx.idx_pooled, sx.idx_dead, qidx_ + first * IQ * ID, step_ + first * kStepCount, m,
                                             max_blocks_, s, scores_ + (size_t) first * max_blocks_, cs);
                            qsa_block_topk(scores_ + (size_t) first * max_blocks_, step_ + first * kStepCount, m, max_blocks_,
                                           cap_, s, sel_ + (size_t) first * cap_, cs);
                        }
#if defined(STRATA_USE_HIP)
                        if (strata::kernels::KvDiskRegistry::instance().active_count() > 0) {
                            if (const auto dref = strata::kernels::KvDiskRegistry::instance().find_layer(&sx); dref.valid())
                                strata::kernels::kv_stream_resolve_disk_dispatch(
                                    sx.map, qsa_attn_pools(sx), sx.host, dref.backing->dev_for_layer(dref.layer_id),
                                    dref.layer_id, sel_ + (size_t) first * cap_, step_ + first * kStepCount, m, cap_, s, cs);
                            else
                                qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, step_ + first * kStepCount, m, cap_, cs);
                        } else
#endif
                        qsa_kv_resolve(sx, *g_, sel_ + (size_t) first * cap_, step_ + first * kStepCount, m, cap_, cs);
                        const QsaAttnPools px = qsa_attn_pools(sx);
                        qsa_decode_attn_batch(qcur_ + first * NH * HD, px, sel_ + (size_t) first * cap_,
                                              step_ + first * kStepCount, cap_, s,
                                              attn_scratch_ + (size_t) first * attn_scratch_floats_,
                                              attn_ + first * NH * HD, m, cs);
                    }
                } else {
                if (!sidem) idx_select(cs);
                else if (cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "verify: the indexer's branch could not join";
                    return false;
                }
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "verify: the queries' branch could not join";
                    return false;
                }
                stamp(l, 11, grp);
                // A window can name disjoint high-scoring pages in adjacent rows.
                // Consume a bounded union on cs before the next resolve may evict it.
                const int run = verify_kv_rows(n, st.kv_mode, st.n_slots, cap_, s.page_size, s.idx_block);
                if (run < 1) { err = "verify: insufficient streamed KV slots for one row"; return false; }
                const QsaAttnPools pools = qsa_attn_pools(st);
                // A dense group's last row names the full union [0,n_kv).
                // All group appends are complete, one row fits by the run
                // check above, and no other resolve can evict a page before
                // the last consumer. Keep attention's original run sizes.
                const bool dense_kv = sel_dense_ && st.kv_mode == 1 && s.idx_block == 4 && s.page_size == 4;
                const bool sparse_page_scan = verify_swift_sparse_page_scan(
                    swift_sparse_page_resolve_, !sel_long_, !batch_rec_,
                    lb_ == 0 && le_ == g.n_layers && !hand_in_ && !hand_out_ && !next_ && !split_,
                    !sel_dense_, st.kv_mode, n, cap_, s.page_size, s.idx_block);
                if (sparse_page_scan)
                    strata::dispatch::note("verify: Swift streamed KV block-prefix page scan recorded");
#if defined(STRATA_USE_HIP)
                const auto disk_ref =
                    (strata::kernels::KvDiskRegistry::instance().active_count() > 0)
                        ? strata::kernels::KvDiskRegistry::instance().find_layer(&st)
                        : strata::kernels::KvDiskRegistry::LayerBinding{};
#endif
                if (dense_kv) {
#if defined(STRATA_USE_HIP)
                    if (disk_ref.valid())
                        strata::kernels::kv_stream_resolve_disk_dispatch(
                            st.map, pools, st.host, disk_ref.backing->dev_for_layer(disk_ref.layer_id),
                            disk_ref.layer_id, sel_ + (size_t) (te - 1) * cap_, step_ + (te - 1) * kStepCount,
                            1, cap_, s, cs);
                    else
#endif
                    kv_stream_resolve(st.map, pools, st.host, qsa_kv_format(st),
                                      sel_ + (size_t) (te - 1) * cap_, step_ + (te - 1) * kStepCount,
                                      1, cap_, s, cs, true);
                }
                for (int first = tb; first < te; first += run) {
                    const int m = (std::min)(run, te - first);
                    auto* ids = sel_ + (size_t) first * cap_;
                    auto* steps = step_ + first * kStepCount;
                    auto* scratch = attn_scratch_ + (size_t) first * attn_scratch_floats_;
                    auto* q = qcur_ + first * NH * HD;
                    auto* dst = attn_ + first * NH * HD;
#if defined(STRATA_USE_HIP)
                    if (!dense_kv && disk_ref.valid())
                        strata::kernels::kv_stream_resolve_disk_dispatch(
                            st.map, pools, st.host, disk_ref.backing->dev_for_layer(disk_ref.layer_id),
                            disk_ref.layer_id, ids, steps, m, cap_, s, cs);
                    else
#endif
                    if (sparse_page_scan)
                        kv_stream_resolve(st.map, pools, st.host, qsa_kv_format(st),
                                          ids, steps, m, cap_, s, cs, true);
                    else if (!dense_kv)
                        qsa_kv_resolve(st, *g_, ids, steps, m, cap_, cs);
                    if (first == tb) {
                        stamp(l, 12, grp);
                        if (qbr && !join(0)) return false;   // all queries
                    }
                    if (split_attn && qsa_decode_attn_split(q, pools, ids, steps, cap_, s, scratch,
                                                             (uint64_t) m * attn_scratch_floats_, dst, m, cs))
                        continue;
                    strata::dispatch::notef("qsa layer: decode attention batch kernels (split tensor-core attention off or declined) kv_rot=%ld", (long) st.kv_rot);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (page_asked && lb_ == 0 && next_ == nullptr) {
                        int actual = -1;
                        const bool used = try_qsa_decode_attn_page_wave(q, pools, ids, steps, cap_, s, scratch, dst, m, cs,
                                        sel_dense_ ? QsaIdLayout::dense_identity4 : QsaIdLayout::block_prefix4,
                                        page_wave ? &actual : nullptr);
                        if (page_wave) page_coverage.note(actual, m);
                        if (used) continue;
                    }
#endif
                    qsa_decode_attn_batch(q, pools, ids, steps, cap_, s, scratch, dst, m, cs);
                }
                }
                stamp(l, 13, grp);
                if (st.kv_rot || st.kv_hybrid) fwht256_inplace_cuda(attn_ + tb * NH * HD, (int64_t) n * NH, cs);   // back: H^-1 = H
                if (nat_qsa && try_qsa_gate_q8_1(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD,
                                                  attn32_ + tb * NH * HD, group_q8, (int) NH, (int) HD, n, cs)) {
                    il_ready = false;
                    stamp(l, 14, grp);
                } else {
                    if (qb) native_qsa_gate_apply(attn_ + tb * NH * HD, qfull_ + tb * NH * 2 * HD, attn32_ + tb * NH * HD,
                                                  (int) (n * NH), (int) HD, cs);
                    else
                    for (int t = tb; t < te; ++t) {
                        if (nat_qsa)
                            native_qsa_gate_apply(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, attn32_ + t * NH * HD,
                                                  (int) NH, (int) HD, cs);
                        else
                            qsa_gate_apply_f32(attn_ + t * NH * HD, qfull_ + t * NH * 2 * HD, s, attn32_ + t * NH * HD, cs);
                    }
                    stamp(l, 14, grp);
                    quant_in(attn32_ + tb * NH * HD, (int) (NH * HD));
                }
                mm(wo, bo_ + tb * N, (int) (NH * HD), (int) N);
