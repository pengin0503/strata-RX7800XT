// engine/src/prefill/prefill_run_qsa.inl - QSA projection, indexer, top-k selection, and prompt attention body for Prefill::run_impl.
                    // ======================= QSA =======================
                    const core::QsaState& st = ss.qsa_states[qsa_index];
                    // The identity selector never reads the indexer query (or its scores). On a fully dense
                    // chunk the indexer still appends its keys, but the query projection and norm/RoPE are dead.
#if !defined(STRATA_GPU_METAL)
                    const bool tp_on = strata::kernels::qsa_two_pass_on();
#else
                    constexpr bool tp_on = false;
#endif
                    const bool dense_qsa_all = run_dense_qsa_elide && dense_qsa_prefix >= T && !tp_on;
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
                    const bool state_only = kva_state_only || terminal.state_only(l);
                    if (!state_only) {
                        if (!native_proj(m.gemm, wq, m.mixed_h, m.Qf, T, ProjectionName(v, "attn_q.weight"), err)) return false;
                        if (l == terminal.layer) terminal_q = T;
                    }
                    pt.mark(kPfQsaIdxG, cs);   // STRATA_PREFILL_TIMING: "qsa proj" is the k, v and q projections
                    if (!bf16_proj(m.gemm, wik, m.mixed_bf, m.idx_raw, T, ProjectionName(v, "indexer.k_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    // Keys always cover the full chunk. For a mixed chunk the
                    // indexer query has no user before the first scored batch.
                    auto query = qsa_query_span(p0, T, dense_qsa_all ? T : 0, N, kIdxQW);
                    if (!state_only && !dense_qsa_all) {
                        bool projected = false;
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11) && defined(__linux__)
                        if (query_dead && !tp_on && m.mixed_bf && m.q_idx && wiq->resident && wiq->data &&
                            wiq->kind == core::WeightKind::Bf16InF32 &&
                            !wiq->hc_fp16 && !wiq->q8_scale && wiq->ne0 == N && wiq->ne1 == kIdxQW &&
                            wiq->elements == N * kIdxQW && wiq->bytes == N * kIdxQW * sizeof(uint16_t)) {
                            const int64_t skip = suffix_mode ? query_dead : 0;
                            const auto candidate = qsa_query_span(p0, T, skip, N, kIdxQW);
                            if (strata_wmma_qsa_query_bf16(m.mixed_bf + candidate.x0, (const uint16_t*) wiq->data,
                                                           m.q_idx + candidate.q0, candidate.rows, m.cs)) {
                                query = candidate;
                                projected = true;
                                std::fprintf(stderr, "strata prefill: QSA query suffix mode=%d layer=%lld pos=%lld rows=%lld "
                                                     "dead=%lld skipped=%lld projected=%lld\n",
                                             suffix_mode, (long long) qsa_index, (long long) p0, (long long) T,
                                             (long long) query_dead, (long long) skip, (long long) query.rows);
                            }
                        }
#endif
                        if (!projected && !bf16_proj(m.gemm, wiq, m.mixed_bf, m.q_idx, T,
                                                     ProjectionName(v, "indexer.q_proj.weight"), err, 0, m.mixed_bf_lo)) return false;
                    }
                    pt.mark(kPfQsaPrep, cs);
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (qsa_index == 0 && rope_observe && rope_pairs && T <= rope_rows_cap &&
                        enqueue_qsa_rope_chunk(rope_pairs.get(), p0, T, strata::kernels::rope_scaling(), m.cs))
                        rope_chunk = {rope_pairs.get(), p0, T};
#endif
                    if (run_qsa_fuse_nr) {
                        const auto path = rms_rope_rows(m.Kc, kKvW, kHeadDim, m.Kc, kKvW, (const float*) wkn->data,
                            T, kNKv, kHeadDim, EPS, p0, strata::kernels::rope_scaling(), m.cs, rope_chunk);
                        if (rope_observe) rope_use.note(path, T * kNKv);
                    } else {
                        rms_rows(m.Kc, (const float*) wkn->data, T * kNKv, kHeadDim, kHeadDim, EPS, m.cs);
                        rope(m.Kc, T, kNKv, kHeadDim, kKvW, p0, strata::kernels::rope_scaling(), m.cs);
                    }
                    // KV streaming: this layer's cells [0, p0) come in from the host copy to the staging pool, and the
                    // chunk's cells go to the host copy, the staging pool, and the VRAM slots of resident blocks
                    const bool staged = !m.kv_paged && st.kv_mode == 1;
#if defined(STRATA_USE_HIP)
                    const auto disk_ref =
                        (staged && strata::kernels::KvDiskRegistry::instance().active_count() > 0)
                            ? strata::kernels::KvDiskRegistry::instance().find_layer(&st)
                            : strata::kernels::KvDiskRegistry::LayerBinding{};
#endif
                    if (staged && terminal.needs_prefix(l, p0, s.page_size)) {
                        pt.mark(kPfKvStage, cs);
#if defined(STRATA_USE_HIP)
                        if (disk_ref.valid()) {
                            const int64_t n_prior = (p0 + s.page_size - 1) / s.page_size;
                            const strata::kernels::QsaAttnPools stage_pools = pools_of(m.stage, m.ident_table);
                            const auto ddev = disk_ref.backing->dev_for_layer(disk_ref.layer_id);
                            if (n_prior > 0) {
                                int64_t loaded = 0;
                                const int64_t chunk_cap = disk_ref.backing->staging_blocks();
                                while (loaded < n_prior) {
                                    const int64_t cnt = std::min(n_prior - loaded, chunk_cap);
                                    if (!disk_ref.backing->stage_to_device(disk_ref.layer_id, loaded, cnt,
                                                                           disk_ref.backing->staging_k_buf(),
                                                                           disk_ref.backing->staging_v_buf(), err))
                                        return false;
                                    strata::kernels::kv_disk_unpack_to_stage_dispatch(stage_pools, loaded, cnt, ddev, m.cs);
                                    loaded += cnt;
                                }
                            }
                        } else
#endif
                        if (kv_pending == qsa_index) {
                            if (cudaStreamWaitEvent(cs, m.kv_ready, 0) != cudaSuccess) {
                                err = "prefill: waiting for KV prefetch";
                                return false;
                            }
                            kv_pending = -1;
                        } else strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), st.host,
                                                            core::qsa_kv_format(st),
                                                            (p0 + s.page_size - 1) / s.page_size, s, m.cs);
                        pt.mark(kPfQsa, cs);
                        pf_step("reading the prompt (batched, step sync): the K/V staged from RAM at layer", l);
                    }
                    // #579 #613 (HIP, opt-in A/B, STRATA_KV_HOST_DMA=1): the append writes the staging pool and the
                    // resident slots only, and one DMA copies the chunk's blocks from the staging pool to the host copy
                    // - no kernel writes host memory over PCIe.  The bytes every reader sees are the same (the staged
                    // first block is complete; past the chunk's last cell nothing is read until a later append writes
                    // it).  CUDA: the default (core/kv_host_dma.hpp: the kernel's own stores to the host copy ran at
                    // about 0.24 GB/s, 50 us a prompt token); STRATA_KV_HOST_DMA=0 gives the kernel's stores back.
                    run_qsa_kv_append(m, st, s, T, p0, staged, cs);
#if defined(STRATA_USE_HIP)
                    if (disk_ref.valid()) {
                        const int64_t b0 = p0 / s.page_size;
                        const int64_t b_complete = (p0 + T) / s.page_size;
                        const int64_t cur_flushed = disk_ref.backing->flushed_blocks(disk_ref.layer_id);
                        if (b0 < cur_flushed) {
                            disk_ref.backing->rewind_blocks(disk_ref.layer_id, b0);
                        } else if (b0 > cur_flushed) {
                            if (!disk_ref.backing->flush_committed(disk_ref.layer_id, b0, 1, err)) return false;
                        }
                        const strata::kernels::QsaAttnPools stage_pools = pools_of(m.stage, m.ident_table);
                        const auto ddev = disk_ref.backing->dev_for_layer(disk_ref.layer_id);
                        if (b_complete > b0) {
                            int64_t written = b0;
                            const int64_t chunk_cap = disk_ref.backing->staging_blocks();
                            while (written < b_complete) {
                                const int64_t cnt = std::min(b_complete - written, chunk_cap);
                                strata::kernels::kv_disk_pack_from_stage_dispatch(stage_pools, written, cnt, ddev, m.cs);
                                if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                    err = "prefill: kv_disk pack stream sync failed";
                                    return false;
                                }
                                if (!disk_ref.backing->flush_from_stage(disk_ref.layer_id, written, cnt,
                                                                        disk_ref.backing->staging_k_buf(),
                                                                        disk_ref.backing->staging_v_buf(), err))
                                    return false;
                                written += cnt;
                            }
                        }
                        if ((p0 + T) % s.page_size != 0) {
                            strata::kernels::kv_disk_pack_from_stage_dispatch(stage_pools, b_complete, 1, ddev, m.cs);
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = "prefill: kv_disk tail pack sync failed";
                                return false;
                            }
                            if (!disk_ref.backing->copy_tail_block_to_ring(disk_ref.layer_id, b_complete,
                                                                           disk_ref.backing->staging_k_buf(),
                                                                           disk_ref.backing->staging_v_buf())) {
                                err = "prefill: kv_disk copy_tail_block_to_ring failed";
                                return false;
                            }
                        }
                    }
#endif
                    if (staged) pf_step("reading the prompt (batched, step sync): the K/V append at layer", l);
                    if (l == terminal.layer) terminal_kv = T;
                    if (!state_only) run_qsa_query_prep(m, st, wqn, wiqn, T, p0, cs, query,
                                                         rope_chunk, rope_observe ? &rope_use : nullptr);
                    if (!run_qsa_indexer_append(m, st, s, wikn, T, p0, cs, pt, err, {m.steps_host.data(), m.steps_dev},
                                                l, swift_index_wave, kv_compare_chunks)) return false;
                    if (l == terminal.layer) terminal_idx = T;
                    // Both state-only paths end here. Unlike KVA, the terminal
                    // path always uses the exact preceding block's residual.
                    if (state_only) {
                        ++qsa_index;
                        if (!kv_prefetch_after(l + 1, qsa_index)) return false;
                        release_skipped_layer(l);
                        break;
                    }
                    pt.mark(kPfQsaSel, cs);
#if !defined(STRATA_GPU_METAL)
                    // STRATA_SELECT_TWO_PASS=1 (qsa_two_pass.hpp): the tensor-core scorer's calls whose last query has
                    // STRATA_SELECT_TWO_PASS_MIN blocks or more score every block in single-pass TF32 and again in 3xTF32
                    // only where the error bound reaches the cut-off; qsa_block_topk below returns the same cells.  Its
                    // scratch is m.attn, which the attention below writes and nothing reads before; the key norms are
                    // this layer's and chunk's (the indexer appends above are complete)
                    const bool tp_check = tp_on && strata::kernels::qsa_two_pass_check_on();
                    const int64_t tp_min = strata::kernels::qsa_two_pass_min_blocks();
                    const uint64_t tp_bytes = (uint64_t) m.T * ZV * sizeof(float);
                    const int64_t tp_nbid = T > 0 ? (int64_t) m.steps_host[(size_t) ((T - 1) * strata::kernels::kStepCount +
                                                                                    strata::kernels::kStepNBid)] : 0;
                    const bool tp_ok = tp_on && tp_nbid + 1 >= tp_min &&
                                       strata::kernels::qsa_two_pass_keys(st.idx_pooled, tp_nbid, m.sel_batch, m.max_blocks,
                                                                          m.attn, tp_bytes, m.cs);
#endif
                    // the scores on tensor cores (3xTF32: FP32-level, not bitwise), below sm_80 the FP32 tiled kernel with STRATA_SELECT_SIMT=1;
                    // STRATA_SELECT_OLD=1: the warp kernel
                    const bool old_sel = run_select_old;
                    const int64_t identity_rows = tp_on ? 0 : dense_qsa_prefix;
                    const bool paged_trial = m.kv_paged && m.kv_strict_pages && s.page_size == 4 && s.idx_block == 4 &&
                        s.idx_top_k == 2048 && m.cap == 2051 && !st.host.cold.active();
                    const bool page_trial = qsa_prefill_wave_requested(page_wave_mode, T, run_prompt_attn_old) &&
                        (!m.kv_paged || paged_trial) && !tp_on && !st.kv_rot && !st.kv_hybrid && st.kv_int8 && !st.kv_q4;
                    const bool implicit_dense = page_trial && page_wave_mode == 1 && identity_rows > 0;
                    if (!implicit_dense) dense_qsa.emit(m, s, m.steps_dev, identity_rows);
#if !defined(STRATA_GPU_METAL)
                    // Opt-in STRATA_QSA_VERIFY_FUSED=1 (default OFF; port of llama-cpp-rdna-boosts PR #510 / c848c26c):
                    // For small verify-band chunks (scored rows <= 16), route QSA block scoring through the fused
                    // derived-key warp-row scorer (`qsa_block_scores_rows` in <=4-row bands, falling back to
                    // `qsa_block_scores(..., active_blocks=-1)` multi-query warp scorer) so each derived pooled
                    // indexer key block is read ONCE per warp across the verify band without redundant reloads.
                    // When STRATA_QSA_VERIFY_FUSED=0 (default), the original `qsa_select_tile` path is 100% untouched.
                    const bool run_qsa_verify_fused = env_cfg::qsa_verify_fused();
                    const int64_t verify_rows = T - identity_rows;
                    constexpr int64_t kQsaVerifyBandMax = 16;
                    const bool use_verify_fused = run_qsa_verify_fused && !old_sel && !tp_on &&
                                                  verify_rows > 0 && verify_rows <= kQsaVerifyBandMax;
#else
                    constexpr bool use_verify_fused = false;
#endif
                    for (int64_t next = identity_rows; next < T;) {
                        const int64_t t0 = next;
                        const auto tile = qsa_score_batch(m.score_slab, m.steps_host.data(), T, t0);
                        if (tile.rows < 1) { err = "prefill: QSA scores do not fit the planned slab"; return false; }
                        const int64_t nb = tile.rows;
                        const int64_t pitch = tile.pitch;
                        next += nb;
                        const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                        if (m.score_slab.compact) {
                            ++qsa_score_tiles;
                            qsa_score_peak_pitch = (std::max)(qsa_score_peak_pitch, pitch);
                        }
                        // C-1: the grid reaches the batch's last query's n_bid (they rise with the position)
                        const int64_t active = (int64_t) m.steps_host[(size_t) ((t0 + nb - 1) * strata::kernels::kStepCount +
                                                                                strata::kernels::kStepNBid)] + 1;
                        bool tp_call = false;
#if !defined(STRATA_GPU_METAL)
                        tp_call = tp_ok && !old_sel && active >= tp_min &&
                                  strata::kernels::qsa_block_scores_two_pass(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW,
                                                                             steps0, nb, m.sel_batch, pitch, s,
                                                                             m.sel_scores, m.attn, tp_bytes, m.cs, active);
#endif
                        bool fused_verify_scored = false;
#if !defined(STRATA_GPU_METAL)
                        if (use_verify_fused && !tp_call && nb > 0 && nb <= kQsaVerifyBandMax && active <= pitch) {
                            fused_verify_scored = true;
                            for (int64_t sub = 0; sub < nb;) {
                                const int64_t sub_nb = std::min<int64_t>(4, nb - sub);
                                const float* q_sub = m.q_idx + (t0 + sub) * kIdxQW;
                                const int32_t* steps_sub = steps0 + sub * strata::kernels::kStepCount;
                                float* scores_sub = m.sel_scores + sub * pitch;
                                if (!strata::kernels::qsa_block_scores_rows(st.idx_pooled, st.idx_dead, q_sub,
                                                                            steps_sub, sub_nb, pitch, s, scores_sub,
                                                                            m.cs)) {
                                    strata::kernels::qsa_block_scores(st.idx_pooled, st.idx_dead, q_sub, steps_sub,
                                                                      sub_nb, pitch, s, scores_sub, m.cs, -1);
                                }
                                sub += sub_nb;
                            }
                        }
#endif
                        qsa_select_tile(m, st, s, steps0, t0, nb, pitch, active, old_sel, tp_call || fused_verify_scored);
#if !defined(STRATA_GPU_METAL)
                        // STRATA_SELECT_TWO_PASS_CHECK=1 (diagnostic, one GPU): today's scores and ids for the same
                        // queries, compared with the two-pass ones (counts at the prompt's end).  Their buffers are the
                        // rest of m.attn past the two-pass scratch when it is large enough (the attention below writes
                        // m.attn after the comparison), else the stage's own buffers on its own card (freed with m.owned)
                        if (tp_call && tp_check) {
                            const size_t want_sc = (size_t) m.sel_batch * (size_t) pitch, want_ids = (size_t) m.sel_batch * (size_t) m.cap;
                            const uint64_t at = (strata::kernels::qsa_two_pass_scratch_bytes(m.sel_batch, pitch) + 255u) & ~uint64_t(255u);
                            const uint64_t at_ids = at + (((uint64_t) want_sc * 4u + 255u) & ~uint64_t(255u));
                            float* ref_sc = nullptr;
                            int32_t* ref_ids = nullptr;
                            if (at_ids + (uint64_t) want_ids * 4u <= tp_bytes) {
                                ref_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(m.attn) + at);
                                ref_ids = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(m.attn) + at_ids);
                            } else {
                                // a larger need takes a new pair; the smaller one stays in m.owned until release
                                if (want_sc > m.tp_ref_sc_n || want_ids > m.tp_ref_ids_n) {
                                    float* own_sc = nullptr;
                                    int32_t* own_ids = nullptr;
                                    const bool ok = cudaMalloc((void**) &own_sc, want_sc * 4) == cudaSuccess &&
                                                    cudaMalloc((void**) &own_ids, want_ids * 4) == cudaSuccess;
                                    if (own_sc) m.owned.push_back(own_sc);
                                    if (own_ids) m.owned.push_back(own_ids);
                                    if (!ok) {
                                        (void) cudaGetLastError();
                                        err = "STRATA_SELECT_TWO_PASS_CHECK: no room for its buffers";
                                        return false;
                                    }
                                    m.tp_ref_sc = own_sc;
                                    m.tp_ref_ids = own_ids;
                                    m.tp_ref_sc_n = want_sc;
                                    m.tp_ref_ids_n = want_ids;
                                }
                                ref_sc = m.tp_ref_sc;
                                ref_ids = m.tp_ref_ids;
                            }
                            if (!strata::kernels::qsa_block_scores_tc(st.idx_pooled, st.idx_dead, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                                      pitch, s, ref_sc, m.cs, active)) {
                                err = "STRATA_SELECT_TWO_PASS_CHECK: the tensor-core scorer did not run";
                                return false;
                            }
                            strata::kernels::qsa_block_topk(ref_sc, steps0, nb, pitch, m.cap, s, ref_ids, m.cs, active);
                            strata::kernels::qsa_two_pass_check(m.sel_scores, m.sel_ids + t0 * m.cap, ref_sc, ref_ids, steps0, nb,
                                                                m.sel_batch, pitch, m.cap, m.attn, m.cs);
                        }
#endif
                    }
                    // STRATA_SEL_OVERLAP (debug, D-1's question): how much do neighbouring queries' selections share?
                    // Per tile of 16 queries: the union of their selected cells against the sum of their widths.
                    if (run_sel_overlap && qsa_index == 0) {
                        std::vector<int32_t> ids((size_t) (T * m.cap));
                        if (cudaMemcpyAsync(ids.data(), m.sel_ids, ids.size() * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                            cudaStreamSynchronize(m.cs) != cudaSuccess) {
                            err = "STRATA_SEL_OVERLAP: D2H copy failed";
                            return false;
                        }
                        double sum_w = 0, sum_u = 0;
                        for (int64_t t0 = 0; t0 + 16 <= T; t0 += 16) {
                            std::vector<int32_t> u;
                            for (int64_t t = t0; t < t0 + 16; ++t) {
                                const int64_t raw_w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                                const int64_t w = std::max<int64_t>(0, std::min<int64_t>(m.cap, raw_w));
                                sum_w += (double) w;
                                u.insert(u.end(), ids.begin() + t * m.cap, ids.begin() + t * m.cap + w);
                            }
                            std::sort(u.begin(), u.end());
                            sum_u += (double) (std::unique(u.begin(), u.end()) - u.begin());
                        }
                        std::fprintf(stderr, "strata prefill: selection overlap at %lld: 16-query tiles read %.1f%% of the "
                                             "cells one query at a time does\n", (long long) p0, sum_w > 0 ? 100.0 * sum_u / sum_w : 0.0);
                    }
                    // STRATA_IDX_FP16_CHECK: would FP16 pooled indexer keys select the same cells? (the KV-streaming
                    // design's last question). Every query is selected again from the pooled keys and `dead` rounded
                    // to fp16 (exactly what an fp16 store reads back); the agreement with the fp32 selection is
                    // printed cumulatively after each chunk's last QSA layer. Debug: syncs per layer.
                    if (run_idx_fp16_check) {
                        auto& [probe_cs, pooled16, dead16, ids16, pooled16_cap, dead16_cap, ids16_cap,
                               shared, cells, queries, same, sel_queries] = index_probe;
                        (void) probe_cs;
                        const int64_t rows = st.idx_pooled_rows;
                        const size_t need_pooled = (size_t) rows * (size_t) s.idx_dim * 4u;
                        const size_t need_dead = (size_t) s.idx_dim * 4u;
                        const size_t need_ids = (size_t) std::max<int64_t>(m.T, T) * (size_t) m.cap * 4u;
                        auto ensure_buf = [&](void** ptr, size_t& cap, size_t need) -> bool {
                            if (*ptr != nullptr && cap >= need) return true;
                            if (*ptr != nullptr) {
                                (void) cudaStreamSynchronize(m.cs);
                                (void) cudaFree(*ptr);
                                *ptr = nullptr;
                                cap = 0;
                            }
                            if (cudaMalloc(ptr, need) != cudaSuccess) { (void) cudaGetLastError(); *ptr = nullptr; return false; }
                            cap = need;
                            return true;
                        };
                        if (!ensure_buf((void**) &pooled16, pooled16_cap, need_pooled) ||
                            !ensure_buf((void**) &dead16, dead16_cap, need_dead) ||
                            !ensure_buf((void**) &ids16, ids16_cap, need_ids)) {
                            err = "STRATA_IDX_FP16_CHECK: no room for its buffers";
                            return false;
                        }
                        round_f16(st.idx_pooled, pooled16, rows * s.idx_dim, m.cs);
                        round_f16(st.idx_dead, dead16, s.idx_dim, m.cs);
                        for (int64_t t0 = 0; t0 < T; t0 += m.sel_batch) {
                            const int64_t nb = (std::min)(m.sel_batch, T - t0);
                            const int32_t* steps0 = m.steps_dev + t0 * strata::kernels::kStepCount;
                            strata::kernels::qsa_block_scores(pooled16, dead16, m.q_idx + t0 * kIdxQW, steps0, nb,
                                                              m.max_blocks, s, m.sel_scores, m.cs);
                            strata::kernels::qsa_block_topk(m.sel_scores, steps0, nb, m.max_blocks, m.cap, s,
                                                            ids16 + t0 * m.cap, m.cs);
                        }
                        std::vector<int32_t> a((size_t) (T * m.cap)), b((size_t) (T * m.cap));
                        if (!finish_probe(
                                pf_copy_ok(cudaMemcpyAsync(a.data(), m.sel_ids, a.size() * 4, cudaMemcpyDeviceToHost, m.cs),
                                           err, "FP16 indexer reference") &&
                                pf_copy_ok(cudaMemcpyAsync(b.data(), ids16, b.size() * 4, cudaMemcpyDeviceToHost, m.cs),
                                           err, "FP16 indexer result"), "FP16 indexer check")) return false;
                        for (int64_t t = 0; t < T; ++t) {
                            const int64_t raw_w = m.steps_host[(size_t) (t * strata::kernels::kStepCount + strata::kernels::kStepWidth)];
                            const int64_t w = std::max<int64_t>(0, std::min<int64_t>(m.cap, raw_w));
                            const int32_t *x = a.data() + t * m.cap, *y = b.data() + t * m.cap;
                            int64_t i = 0, j = 0, c = 0;
                            while (i < w && j < w) {
                                if (x[i] == y[j]) { ++c; ++i; ++j; } else if (x[i] < y[j]) ++i; else ++j;
                            }
                            ++queries;
                            same += c == w;
                            if (p0 + t + 1 > m.cap) { ++sel_queries; shared += (double) c; cells += (double) w; }
                        }
                        if (qsa_index + 1 == g.n_qsa_layers())
                            std::fprintf(stderr, "strata prefill: FP16 indexer keys: %lld of %lld selections identical; "
                                                 "where the selection is sparse, %.4f%% of cells shared (%lld queries)\n",
                                         same, queries, cells > 0 ? 100.0 * shared / cells : 100.0, sel_queries);
                    }
                    // STRATA_QSA_DUMP=<file>: append every QSA layer's selected cells for the prompt's last
                    // STRATA_QSA_DUMP_LAST (4096) positions - records of int32 {qsa layer, pos0, T, cap} + T*cap cells,
                    // for tools/qsa_locality.py (how local the sparse attention's reads are: the KV-streaming question).
                    // STRATA_QSA_DUMP_LAYER=i: QSA layer i only; STRATA_QSA_DUMP_STEPS=1: each record then ends with the
                    // T * kStepCount steps too (tests/cuda/pa_bench.cpp replays such a record)
                    if (const char* dump = run_qsa_dump; dump != nullptr && dump[0] != '\0') {
                        const long long last = env_cfg::qsa_dump_last();
                        const int only = env_cfg::qsa_dump_layer();
                        if (p0 + T > pos0 + n - last && (only < 0 || only == (int) qsa_index)) {
                            std::vector<int32_t> h((size_t) (T * m.cap));
                            if (cudaMemcpyAsync(h.data(), m.sel_ids, h.size() * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                                cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = "STRATA_QSA_DUMP: D2H copy failed";
                                return false;
                            }
                            std::vector<int32_t> sv;
                            if (std::getenv("STRATA_QSA_DUMP_STEPS") != nullptr) {
                                sv.resize((size_t) (T * strata::kernels::kStepCount));
                                if (!pf_copy_ok(cudaMemcpyAsync(sv.data(), m.steps_dev, sv.size() * 4,
                                                               cudaMemcpyDeviceToHost, m.cs), err, "QSA dump steps") ||
                                    !pf_copy_ok(cudaStreamSynchronize(m.cs), err, "QSA dump steps")) return false;
                            }
                            std::FILE* f = std::fopen(dump, "ab");
                            if (!f) { err = "STRATA_QSA_DUMP: open failed"; return false; }
                            const int32_t hdr[4] = {(int32_t) qsa_index, (int32_t) p0, (int32_t) T, (int32_t) m.cap};
                            const bool wrote = std::fwrite(hdr, 4, 4, f) == 4 &&
                                std::fwrite(h.data(), 4, h.size(), f) == h.size() &&
                                (sv.empty() || std::fwrite(sv.data(), 4, sv.size(), f) == sv.size());
                            if (std::fclose(f) != 0 || !wrote) { err = "STRATA_QSA_DUMP: write failed"; return false; }
                        }
                    }
                    const strata::kernels::QsaAttnPools pools = staged ? pools_of(m.stage, m.ident_table)
                                                                       : core::qsa_attn_pools(st);
                    pt.mark(kPfQsaAttn, cs);
                    // perf-review D-1: the whole chunk on tensor cores, one block per (query, KV head), FP32-level
                    // accuracy but not bitwise (qsa_prompt_attn.hpp). Q4_0 KV, or STRATA_PROMPT_ATTN_OLD=1: the
                    // decode kernel, 32 queries at a time (K8V4 runs the tensor kernel's mode 3: INT8 K,
                    // V dequantized from its q4_0 blocks to fp16 at gather)
                    const bool old_attn = run_prompt_attn_old;
                    const int64_t ld_a = run_pf_pad && T >= std::max<int64_t>(run_pf_switch_min_t, 64) ? ZV + ZV_PAD : 0;
                    if (m.kv_paged) {
                        PagedQsaWave page_use{page_wave_mode, implicit_dense ? identity_rows : 0, &dense_qsa};
                        if (!run_qsa_paged_attn(m, st, s, T, p0, ld_a, old_attn, run_qsa_fuse_gate, true, cs, err,
                            {m.steps_host.data(), m.steps_dev}, page_trial ? &page_use : nullptr)) return false;
                        if (page_trial && kv_compare_chunks) {
                                std::fprintf(stderr, "strata prefill: QSA paged wave mode=%d layer=%lld pos=%lld rows=%lld "
                                                     "dense=%lld omitted=%lld groups=%lld ran=%lld covered=%lld gated=%d\n",
                                    page_wave_mode, (long long) l, (long long) p0, (long long) T,
                                    (long long) identity_rows, (long long) page_use.deferred, (long long) page_use.groups,
                                    (long long) page_use.ran, (long long) page_use.covered, int(run_qsa_fuse_gate));
                        }
                        pt.mark(kPfQsa, cs);
                    } else {
                        const bool gate_asked = (!st.kv_rot || st.kv_q4 || st.kv_hybrid) && run_qsa_fuse_gate;
                        const int64_t ld_o = ld_a > 0 ? ld_a : ZV;
                        const bool page_wave = page_trial && strata::kernels::qsa_prompt_attn_page_wave(
                            m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, gate_asked ? nullptr : m.attn, T, m.cs,
                            page_wave_mode, gate_asked ? m.Qf : nullptr, gate_asked ? m.attn_h : nullptr, gate_asked ? ld_o : 0);
                        if (page_wave) {
                            if (kv_compare_chunks)
                                std::fprintf(stderr, "strata prefill: QSA page wave mode=%d layer=%lld pos=%lld rows=%lld "
                                                     "dense=%lld omitted=%lld gated=%d\n",
                                    page_wave_mode, (long long) l, (long long) p0, (long long) T,
                                    (long long) identity_rows, (long long) (implicit_dense ? identity_rows : 0), int(gate_asked));
                        } else if (implicit_dense) {
                            // A declined or failed WMMA launch cannot leave
                            // the ordinary path with stale aliased IDs.
                            dense_qsa.emit(m, s, m.steps_dev, identity_rows);
                        }
                        const bool staged_identity = !old_attn && attn_identity_mode >= 0 && staged &&
                            !st.kv_rot && st.kv_int8 && !st.kv_hybrid && !st.kv_q4 &&
                            st.n_pages == m.ident_pages &&
                            strata::kernels::qsa_prompt_attn_identity_stage(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                gate_asked ? nullptr : m.attn, T, p0, {m.ident_table, m.ident_pages}, m.cs, attn_identity_mode,
                                gate_asked ? m.Qf : nullptr, gate_asked ? m.attn_h : nullptr, gate_asked ? ld_o : 0);
                        if (staged_identity)
                            std::fprintf(stderr, "strata prefill: QSA identity rows mode=%d layer=%lld pos=%lld rows=%lld pages=%lld gated=%d\n",
                                attn_identity_mode, (long long) l, (long long) p0, (long long) T, (long long) m.ident_pages, int(gate_asked));
                        bool stage_fast = false;
                        const bool shared_rows = stage_rows_mode >= 0 && !old_attn && !tp_on &&
                            T >= 256 && T <= 65535 && st.kv_int8 && !st.kv_rot && !st.kv_hybrid && !st.kv_q4 &&
                            strata::kernels::qsa_prompt_attn_staged_rows(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                gate_asked ? nullptr : m.attn, T, m.cs, stage_rows_mode,
                                gate_asked ? m.Qf : nullptr, gate_asked ? m.attn_h : nullptr, gate_asked ? ld_o : 0,
                                T, &stage_fast);
                        if (shared_rows && kv_compare_chunks) {
                                std::fprintf(stderr, "strata prefill: QSA staged rows mode=%d layer=%lld pos=%lld rows=%lld gated=%d fast=%d\n",
                                             stage_rows_mode, (long long) l, (long long) p0, (long long) T,
                                             int(gate_asked), int(stage_fast));
                        }
                        const bool gated = gate_asked && (page_wave || staged_identity || shared_rows ||
                            (!old_attn && strata::kernels::qsa_prompt_attn_batch_gated(m.q, pools, m.sel_ids, m.steps_dev,
                                m.cap, s, m.Qf, m.attn_h, ld_o, T, m.cs)));
                        {
                            static std::atomic<bool> told{false};   // once: which of the two fusions this run took
                            if (!told.exchange(true, std::memory_order_relaxed)) {
                                std::fprintf(stderr, "strata prefill: QSA layers: norm + rope in one pass %s, attention gate in the attention epilogue %s\n",
                                             run_qsa_fuse_nr ? "on" : "off", gated ? "on" : "off");
                            }
                        }
                        // STRATA_PATTN_SM60=1 (qsa_pattn.hpp, sm_6x, int8 K/V): the decode kernels' output bit for bit from a
                        // score kernel and a value kernel that merges as it folds (no partials, no merge kernel), ~100
                        // queries a batch in the same scratch; any refusal or launch failure runs the loop below
                        if (!page_wave && !staged_identity && !shared_rows && !gated && (old_attn || !strata::kernels::qsa_prompt_attn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s,
                                                                                            m.attn, T, m.cs)))
#if !defined(STRATA_GPU_METAL)   // qsa_pattn.cu is in the CUDA / HIP kernel library only
                            if (!(strata::kernels::pattn_mode() != 0 &&
                                  strata::kernels::qsa_pattn_batch(m.q, pools, m.sel_ids, m.steps_dev, m.cap, s, m.attn_scratch,
                                                                   (uint64_t) m.attn_batch *
                                                                       strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s),
                                                                   m.attn, T, m.cs)))
#endif
                            for (int64_t t0 = 0; t0 < T; t0 += m.attn_batch) {
                                const int64_t nb = (std::min)(m.attn_batch, T - t0);
                                strata::kernels::qsa_decode_attn_batch(m.q + t0 * kQW, pools, m.sel_ids + t0 * m.cap,
                                                                       m.steps_dev + t0 * strata::kernels::kStepCount, m.cap,
                                                                       s, m.attn_scratch, m.attn + t0 * kQW, nb, m.cs);
                            }
                        if (!gated && (st.kv_rot || st.kv_hybrid)) strata::kernels::fwht256_inplace_cuda(m.attn, T * kNHead, m.cs);
                        pt.mark(kPfQsa, cs);
                        if (!gated) gate_attn(m.attn, m.Qf, m.attn_h, T, m.cs, ld_a);
                    }
                    if (!native_proj(m.gemm, wo, m.attn_h, m.bo, T, ProjectionName(v, "attn_output.weight"), err, 0, ld_a)) return false;
                    ++qsa_index;
                    if (!kv_prefetch_after(l + 1, qsa_index)) return false;
