// Included by q36_engine.cu inside struct Engine.
// RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) forward & layer dispatch.

    /// One layer for T rows: x (the residual) += mixer(h); then MoE; x += moe; `hout` = rms(x) * wn (the next norm).
    /// `li` indexes the layer's state; positions *dpos .. + T - 1 (device), p0 the same on the host (eager grids);
    /// `verify`: a verify window - the GDN state is read, not written (commit() writes it for the kept rows).
    void layer(const Layer& L, size_t li, int T, int64_t p0, const int32_t* dpos, bool graph_mode, bool verify,
               const float* wn, float* hout) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k, FF = (int) g.n_ff, FS = (int) g.n_ff_shexp;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads;
        const int C = (int) g.ssm_conv_channels;
        const int H = (int) g.n_head, HKV = (int) g.n_head_kv, HD = (int) g.head_dim;
        if (!L.attn) {
            float* qkv_b = verify ? v_qkv[li] : qkv;
            float* hc_b = verify ? v_hc[li] : hc;
            float* al_b = verify ? v_alpha[li] : alpha;
            float* be_b = verify ? v_beta[li] : beta;
            prep_in(T);
            apply(L.qkv, xq, qkv_b, T);
            apply(L.zg, xq, z, T);
            if (T <= kGemmT) {
                k_gdn_ab<<<dim3(rows8(2 * HV), T), kThreads, 0, st>>>(L.alpha, L.beta, h, L.dt, L.ssm_a, al_b, be_b, N,
                                                                      HV);
            } else {
                f32mm(L.alpha, h, al_b, N, HV, T);
                f32mm(L.beta, h, be_b, N, HV, T);
                k_gdn_gb<<<grid1((int64_t) HV * T), kThreads, 0, st>>>(al_b, L.dt, L.ssm_a, be_b, HV, T);
            }
            if (rows_mode) {   // batch rows: a slot's rows (one, or a verify window's two) in sequence on its own state
                k_conv_seq<<<dim3(C / 128, rows_G), 128, 0, st>>>(nullptr, qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, 1,
                                                                  !verify, d_conv_tab + li * n_sess, d_gslot, d_grow0, d_gcnt);
                k_gdn_seq<<<dim3(HV, rows_G), dim3(128, 4), 0, st>>>(nullptr, hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps,
                                                                     gdn_y, HK, HV, 1, !verify, d_S_tab + li * n_sess,
                                                                     d_gslot, d_grow0, d_gcnt);
            } else {
                // one token, a window or a chunk: the same kernels (every token in one launch each), so a decode step and a
                // verify window compute bitwise the same rows and the MTP's greedy text is the plain greedy text.  (Strata's
                // fused single-token kernels are not used here: fused_gdn_conv_l2's 4-tap sum contracts into FMAs
                // differently from k_conv_seq's, a 1-ulp difference in h that the Q8_1 activation rounding can turn into a
                // flipped near-tie later; with them the KL is the same, 1.05x / 0.81x the floor, but MTP would not be exact.)
                // a prompt chunk: tiles of kConvTile tokens side by side (tile mode); else one block per head walks the tokens
                const int tiles = (fast_k && T > kGemmT && !verify) ? (T + kConvTile - 1) / kConvTile : 1;
                k_conv_seq<<<dim3(C / 128, tiles), 128, 0, st>>>(conv[li], qkv_b, L.conv, hc_b, C, 2 * HK, m->eps, T, !verify);
                if (T > kGemmT && !verify) {   // a prompt chunk: the column-split delta rule, then the norm
                    k_gdn_seq_cols<<<dim3(HV, kGdnColGroups), dim3(128 / kGdnColGroups, 16), 0, st>>>(S[li], hc_b, C, al_b,
                                                                                                      be_b, gdn_y, HK, HV, T);
                    k_gdn_norm<<<dim3(HV, T), 128, 0, st>>>(gdn_y, z, L.ssm_norm, m->eps, gdn_y, HV);
                } else {   // decode, verify windows and commits: one kernel, so a window's rows are a decode step's rows
                    k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[li], hc_b, C, al_b, be_b, z, L.ssm_norm, m->eps, gdn_y, HK, HV,
                                                           T, !verify);
                }
            }
            mm(L.ssm_out, gdn_y, y, T);
        } else {
            prep_in(T);
            apply(L.wq, xq, qg, T);
            apply(L.wk, xq, kx, T);
            apply(L.wv, xq, vx, T);
            RowSel rs;
            if (rows_mode) {
                rs.cell = d_rcell;
                rs.slot = d_rslot;
                rs.delta = d_rdelta;
                rs.kc = d_kc_tab + li * n_sess;
                rs.vc = d_vc_tab + li * n_sess;
                rs.ksc = d_ksc_tab ? d_ksc_tab + li * n_sess : nullptr;
                rs.vsc = d_vsc_tab ? d_vsc_tab + li * n_sess : nullptr;
            }
            // --kv picks the store's width; fp32 is the kernel that was always here
            if (kv_mode == KV_FP32)
                k_attn_prep<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                                                                   rows_mode ? nullptr : kc[li], rows_mode ? nullptr : vc[li],
                                                                   H, HKV, HD, m->n_rot, dpos, ctx, m->rope_base, m->eps,
                                                                   d_delta, mtab_now, rs);
            else if (kv_mode == KV_FP16)
                k_attn_prep_h<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                                                                     rows_mode ? nullptr : (__half*) kc[li],
                                                                     rows_mode ? nullptr : (__half*) vc[li], H, HKV, HD,
                                                                     m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta,
                                                                     mtab_now, rs);
            else if (kv_mode == KV_INT8)
                k_attn_prep_q8<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                                                                      rows_mode ? nullptr : (int8_t*) kc[li],
                                                                      rows_mode ? nullptr : (int8_t*) vc[li],
                                                                      rows_mode ? nullptr : ksc[li],
                                                                      rows_mode ? nullptr : vsc[li], H, HKV, HD, m->n_rot,
                                                                      dpos, ctx, m->rope_base, m->eps, d_delta, mtab_now, rs);
            else
                k_attn_prep_q4<<<dim3(H + HKV, T), kThreads, 0, st>>>(qg, kx, vx, L.q_norm, L.k_norm, q, gate,
                                                                      rows_mode ? nullptr : (int8_t*) kc[li],
                                                                      rows_mode ? nullptr : (int8_t*) vc[li],
                                                                      rows_mode ? nullptr : (__half*) ksc[li],
                                                                      rows_mode ? nullptr : (__half*) vsc[li], H, HKV, HD,
                                                                      m->n_rot, dpos, ctx, m->rope_base, m->eps, d_delta,
                                                                      mtab_now, rs);
            const float inv_sqrt_hd = 1.0f / sqrtf((float) HD);
            const int64_t n_attn_elems = (int64_t) T * H * HD;
            if (T > kGemmT) {
                // a prompt chunk: scores = Q K^T and out = P V as FP16 GEMMs (FP32 accumulation, FP32 scores) per KV
                // head (its query heads one strided batch over the shared K / V), the causal softmax in between writing
                // FP16 probabilities; the queries in slices whose scores fit
                const int P = (int) p0 + T;
                const int ldp = (P + 7) / 8 * 8;
                const int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (kAttScoreFloats / ((size_t) H * ldp))));
                const int G = H / HKV;
                const float one = 1.0f, zero = 0.0f;
                // the prompt attention's operands stay FP16: fp32 converts, fp16 copies the rows (the stride differs), int8
                // and fp4 dequantise into the same compact [kvh][P][HD] halves
                if (kv_mode == KV_FP32) {
                    k_kv_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>(kc[li], vc[li], k16, v16, ctx, P, HD, HKV);
                } else if (kv_mode == KV_FP16) {
                    CK(cudaMemcpy2DAsync(k16, (size_t) P * HD * 2, kc[li], (size_t) ctx * HD * 2, (size_t) P * HD * 2, HKV,
                                         cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpy2DAsync(v16, (size_t) P * HD * 2, vc[li], (size_t) ctx * HD * 2, (size_t) P * HD * 2, HKV,
                                         cudaMemcpyDeviceToDevice, st));
                } else if (kv_mode == KV_INT8) {
                    k_kv_i8_f16<<<grid1((int64_t) HKV * P * HD), kThreads, 0, st>>>((int8_t*) kc[li], (int8_t*) vc[li],
                                                                                    ksc[li], vsc[li], k16, v16, ctx, P, HD, HKV);
                } else {
                    k_kv_q4_f16<<<dim3((unsigned) (HKV * P)), 256, 0, st>>>((int8_t*) kc[li], (int8_t*) vc[li],
                                                                            (__half*) ksc[li], (__half*) vsc[li],
                                                                            k16, v16, ctx, P, HD, HKV);
                }
                k_to_f16<<<grid1(n_attn_elems), kThreads, 0, st>>>(q, q16, n_attn_elems);
                for (int t0 = 0; t0 < T; t0 += tq) {
                    const int nt = std::min(tq, T - t0);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Kh = k16 + (size_t) kvh * P * HD;
                        const __half* Qh = q16 + ((size_t) t0 * H + kvh * G) * HD;
                        float* Sh = att_s + (size_t) kvh * G * nt * ldp;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, P, nt, HD, &one, Kh, CUDA_R_16F, HD,
                                                       0, Qh, CUDA_R_16F, H * HD, HD, &zero, Sh, CUDA_R_32F, ldp,
                                                       (long long) nt * ldp, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention scores GEMM failed\n");
                            std::exit(1);
                        }
                    }
                    k_attn_softmax16<<<dim3(nt, H), kThreads, 0, st>>>(att_s, att_p16, ldp, nt, P, (int) p0 + t0,
                                                                       inv_sqrt_hd);
                    for (int kvh = 0; kvh < HKV; ++kvh) {
                        const __half* Vh = v16 + (size_t) kvh * P * HD;
                        const __half* Sh = att_p16 + (size_t) kvh * G * nt * ldp;
                        float* Oh = att + ((size_t) t0 * H + kvh * G) * HD;
                        if (cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, P, &one, Vh, CUDA_R_16F, HD,
                                                       0, Sh, CUDA_R_16F, ldp, (long long) nt * ldp, &zero, Oh, CUDA_R_32F,
                                                       H * HD, HD, G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) !=
                            CUBLAS_STATUS_SUCCESS) {
                            std::fprintf(stderr, "strata-q36: attention values GEMM failed\n");
                            std::exit(1);
                        }
                    }
                }
                k_gate_mul<<<grid1(n_attn_elems), kThreads, 0, st>>>(att, gate, n_attn_elems);
            } else {
                // split-K over 256-cell chunks; the chunk grid covers every cell a row can see (graph mode: the whole
                // context, past-the-end chunks return at once)
                const int rows_per = att_rows / H;
                for (int t0 = 0; t0 < T; t0 += rows_per) {
                    const int nt = std::min(rows_per, T - t0);
                    const int nc = graph_mode ? n_chunk
                                              : (int) std::min<int64_t>(n_chunk, (p0 + t0 + nt + kChunkCells - 1) / kChunkCells);
                    // --kv picks the reader that matches the store (fp32 is the original kernel)
                    if (kv_mode == KV_FP32)
                        k_attn_part<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : kc[li],
                                                                             rows_mode ? nullptr : vc[li], dpos, t0, H, HKV,
                                                                             ctx, inv_sqrt_hd, n_chunk, pacc, pm, pl, rs);
                    else if (kv_mode == KV_FP16)
                        k_attn_part16<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : (const __half*) kc[li],
                                                                                rows_mode ? nullptr : (const __half*) vc[li],
                                                                                dpos, t0, H, HKV, ctx, inv_sqrt_hd,
                                                                                n_chunk, pacc, pm, pl, rs);
                    else if (kv_mode == KV_INT8)
                        k_attn_part8<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : (const int8_t*) kc[li],
                                                                               rows_mode ? nullptr : (const int8_t*) vc[li],
                                                                               rows_mode ? nullptr : ksc[li],
                                                                               rows_mode ? nullptr : vsc[li], dpos, t0, H, HKV,
                                                                               ctx, inv_sqrt_hd, n_chunk, pacc, pm, pl, rs);
                    else
                        k_attn_part4<<<dim3(nc, nt * H), kChunkCells, 0, st>>>(q, rows_mode ? nullptr : (const int8_t*) kc[li],
                                                                               rows_mode ? nullptr : (const int8_t*) vc[li],
                                                                               rows_mode ? nullptr : (const __half*) ksc[li],
                                                                               rows_mode ? nullptr : (const __half*) vsc[li],
                                                                               dpos, t0, H, HKV, ctx, inv_sqrt_hd,
                                                                               n_chunk, pacc, pm, pl, rs);
                    k_attn_merge<<<nt * H, HD, 0, st>>>(pacc, pm, pl, gate, dpos, t0, H, n_chunk, att, rs);
                }
            }
            mm(L.wo, att, y, T);
        }
        add_rms_post(L, T);
        // routed experts (one token: the router and the shared expert's gate in one product, the gate its last row)
        const bool one = T == 1;
        // a decode batch of up to 8 rows takes the router and the shared expert's gate in one product too (rows of 257) when the fused
        // router follows; the prompt chunks and the checks keep the separate products
        const bool ext = one || (fast_k && !no_ext_step && !verify_k && T <= kGemmT && g.n_expert == 256 && Kp == 8);
        if (ext) f32mm(L.router_ext, h, logits_r, N, (int) g.n_expert + 1, T);
        else f32mm(L.router, h, logits_r, N, (int) g.n_expert, T);
        // the hybrid rows path: a batch of up to hybrid_t rows; when only the MTP block is hybrid, its every batch
        // (its prompt pass too: no staging buffers then)
        const bool hy_rows = lhy(li) && (T <= hybrid_t || !main_hybrid);
        const bool mmq_rows = !hy_rows && T > kGemmT && use_pf;
        if (!(!mmq_rows && route_group(L, hy_rows ? hy[li].slot_of_d : nullptr, T, ext ? (int) g.n_expert + 1 : (int) g.n_expert)))
            K::native_router_topk(logits_r, ids, ewts, (int) g.n_expert, Kp, T, st);
        const int64_t n_ent = (int64_t) T * Kp;
        const int32_t* prow = nullptr;
        if (hy_rows) {
            moe_hybrid_gpu(L, li, T);
        } else if (T > kGemmT && use_pf) {
            // a prompt chunk: each expert's weights read once for all its rows, on Strata's fused int8 kernels where they
            // cover the layer (fused_on), else on llama.cpp's MMQ.  In the hybrid mode the layer's experts come streamed
            // (stream_take); the routing counts feed the slots' scores there
            const int ne = (int) g.n_expert;
            // S4: the prompt path stays out of the peer tier's way.  A chunk has more rows than hybrid_t, so nothing of
            // it is routed (hy_rows is false above), peer_share() is never called for it, and every expert arrives in
            // card 0's staging buffer - from card 0's slots where it has one, from host RAM otherwise.  An expert the
            // peer holds has no card-0 slot, so it is staged from host RAM exactly once: no entry runs on two cards and
            // no peer row is read.  Say so once, with the price of it: this layer's peer-resident experts are the ones
            // whose card-1 copy sits idle while card 0 streams its own.
            ++prompt_chunks;
            if (peer.comp != nullptr && !prompt_tier_logged) {
                prompt_tier_logged = true;
                const size_t on_peer = li < peer.exp_in_slot.size() ? peer.exp_in_slot[li].size() : 0;
                std::fprintf(stderr, "strata-q36: prompt chunk (%d rows, layer %zu): the tier on HIP%d serves decode only - "
                             "the whole layer streams to HIP0, no peer row is read (%zu of %d experts sit on HIP%d, "
                             "staged from host RAM as in solo)\n",
                             T, li, peer.device, on_peer, ne, peer.device);
            }
            const bool fz = fused_on[li] != 0;
            const bool i8l = i8_on[li] != 0;   // our int8 kernels (no sorted-row tables: they collect their own groups)
            const bool mql = !fz && !i8l;       // MMQ
            int64_t maxr = 0;
            if (mql || lhy(li)) {
                CK(cudaMemsetAsync(rcnt, 0, (size_t) ne * 4, st));
                k_route_count<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, ne, rcnt);
            }
            if (mql) {
                // MMQ: the entries sorted by expert on the device, gate+up as one [2 FF] product per expert, SwiGLU, down
                // into rows the combine reads through entry -> sorted row
                k_route_scan<<<1, 32, 0, st>>>(rcnt, ne, rbounds, rcur, rmax);
                k_route_scatter<<<grid1(n_ent), kThreads, 0, st>>>(ids, (int) n_ent, ne, Kp, rcur, ent_dst, ent_tok, rinv);
                CK(cudaMemcpyAsync(hpin + 10, rmax, 4, cudaMemcpyDeviceToHost, st));
            }
            if (lhy(li)) CK(cudaMemcpyAsync(h_cnt + li * g.n_expert, rcnt, (size_t) ne * 4, cudaMemcpyDeviceToHost, st));
            if (mql || lhy(li)) {
                CK(cudaStreamSynchronize(st));
                if (lhy(li))
                    for (int x = 0; x < ne; ++x) hy[li].score[(size_t) x] += h_cnt[li * g.n_expert + x];
                if (mql) maxr = hpin[10];
            }
            const uint8_t* wbase = lhy(li) ? stream_take((int) li) : L.blobs;
            if (fz) {
                // the layer's input to int8 once per token, the rows of each expert grouped on the device (no host wait),
                // then per batch of experts gate/up + SwiGLU + H to int8 + down into the entries' rows (f_slot)
                FQ::quantize_act_native(h, T, N, f_xq, st);
                PF::group(ids, n_ent, Kp, ne, f_scr, f_slot, f_src, st);
                const FQ::NativeGeom ng{L.L.gu_type, L.L.d_type, L.L.gu_row, L.L.d_row, L.L.up_off, L.L.down_off};
                for (int e = 0; e < ne; e += FQ::kQ36MaxBatch) {
                    FQ::Batch b;
                    b.e0 = e;
                    b.e1 = std::min(ne, e + FQ::kQ36MaxBatch);
                    for (int x = b.e0; x < b.e1; ++x) b.blob[x - b.e0] = wbase + (size_t) x * L.stride;
                    FQ::experts_native_ext(b, ng, ne, n_ent, f_scr, f_xq, f_src, f_ha, eparts, st);
                }
                prow = f_slot;
            } else if (i8l) {
                // our int8 expert kernels: the layer's rows quantized once, the groups per expert (blobs from wbase: the streamed ring in the hybrid mode), gate/up + SwiGLU + H to int8 and
                // the down rows into eparts by entry (prow stays null, as the grouped kernels).  A chunk whose experts average few rows takes the grouped kernels (the few-rows route).
                group_entries(L, nullptr, T, wbase);
                if (K::q36_i8_chunk_takes(n_ent, ne, i8_few)) {
                    K::native_expert_i8_quantize(h, T, N, i8x, st);
                    K::native_expert_i8(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, i8x, escr, eparts, st);
                } else {
                    quant(h, N, T, xq);
                    K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
                }
            } else {
                MMQ::quantize(h, ent_tok, mq_x, L.L.gu_type, N, N, n_ent, st);
                MMQ::Product gu;
                gu.w = wbase; gu.type = L.L.gu_type; gu.w_rows = 2 * FF; gu.w_cols = N; gu.expert_bytes = L.stride;
                gu.n = ne; gu.xq = mq_x; gu.bounds = rbounds; gu.ids = ident; gu.total_rows = n_ent; gu.max_rows = maxr;
                gu.dst = mq_gu; gu.ld_dst = 2 * FF;
                mctx->run(gu, st);
                MMQ::swiglu(mq_gu, mq_h, n_ent, FF, false, st);
                MMQ::quantize(mq_h, nullptr, mq_hq, L.L.d_type, FF, FF, n_ent, st);
                MMQ::Product dn;
                dn.w = wbase + L.L.down_off; dn.type = L.L.d_type; dn.w_rows = N; dn.w_cols = FF;
                dn.expert_bytes = L.stride; dn.n = ne; dn.xq = mq_hq; dn.bounds = rbounds; dn.ids = ident;
                dn.total_rows = n_ent; dn.max_rows = maxr; dn.dst = eparts; dn.ld_dst = N;
                mctx->run(dn, st);
                prow = rinv;
            }
            if (lhy(li)) stream_done();
        } else {
            group_entries(L, nullptr, T);
            if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
            K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                     std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
        }
        // the shared expert, scaled by sigmoid(w . h)
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) N * T), kThreads, 0, st>>>(h, x16, (int64_t) N * T);
        if (T <= kGemmT) {
            if (!shared_gu(L, T)) {
                apply(L.sh_gate, xq, sg, T);
                apply(L.sh_up, xq, su, T);
                K::native_swiglu_quantize_q8_1(sg, su, q8, FS, T, st);   // SwiGLU and its q8_1 image in one launch
            }
            mmq(L.sh_down, q8, sy, T);
        } else {
            apply(L.sh_gate, xq, sg, T);
            apply(L.sh_up, xq, su, T);
            k_swiglu<<<grid1((int64_t) T * FS), kThreads, 0, st>>>(sg, su, shh, (int64_t) T * FS);
            mm(L.sh_down, shh, sy, T);
        }
        if (!ext) f32mm(L.sh_gate_inp, h, sgate, N, 1, T);
        if (hy_rows) moe_hybrid_cpu(li, T);   // the CPU pool's experts (while the GPU runs the rest), merged
        // the combine, the shared expert's gate, the residual add and the next norm in one launch
        moe_end(T, prow, sy, ext ? logits_r + g.n_expert : sgate, wn, hout, ext ? (int) g.n_expert + 1 : 1);
    }

    /// The main model over T rows (device `tok`, positions p0 .. p0 + T - 1, also at *pos0): hmain gets every row's
    /// final normed hidden; `heads` rows from the end get logits (rows [T - heads, T): logits row r - (T - heads)) and
    /// their greedy picks (`pick`).  `verify`: a verify window (the GDN state left for commit()).
    void forward(int T, int64_t p0, int heads, bool graph_mode, bool verify) {
        if (T <= 0) return;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeEnvBatchScope env_batch_scope;
#endif
        no_ext_step = q36_env_flag("STRATA_Q36_NO_EXT");
        peer_vs_c0_step = q36_env_peer_vs_c0();
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && T > hybrid_t && use_pf) {
            stream_seq_buf.clear();
            stream_seq_buf.reserve(m->layers.size());
            for (size_t l = 0; l < m->layers.size(); ++l)
                if (lhy(l)) stream_seq_buf.push_back((int) l);
            stream_begin(stream_seq_buf);
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(x, d_img, d_map, N);   // a picture's cells take its rows
        k_rms<<<T, kThreads, 0, st>>>(x, m->layers[0].attn_norm, h, N, m->eps);   // later layers: from k_moe_out
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const bool last = l + 1 == m->layers.size();
            layer(m->layers[l], l, T, p0, pos0, graph_mode, verify, last ? m->out_norm : m->layers[l + 1].attn_norm,
                  last ? hmain : h);
        }
        if (heads > 0 && heads <= T) head_rows(hmain + (size_t) (T - heads) * N, heads, logits, pick);
    }
    /// logits [n][V] = W_out hn rows, and each row's greedy pick.
    void head_rows(const float* hn, int n, float* lg, int32_t* pk) {
        const auto& g = m->g;
        mm(m->head, hn, lg, n);
        k_argmax<<<dim3(kArgBlocks, n), kThreads, 0, st>>>(lg, (int) g.n_vocab, pk, amv, ami, false);
        k_argmax<<<dim3(1, n), kThreads, 0, st>>>(lg, kArgBlocks, pk, amv, ami, true);
    }

    /// The draft head: the MTP block's pick over the first `draft_n` rows of the output matrix only (the lowest token ids are
    /// the most frequent ones).  A draft only proposes: the verify window decides, so a token outside the subset is a
    /// rejected draft and nothing else - the answer is the plain greedy answer whatever draft_n is.  0 = the whole vocabulary.
    int draft_n = 0;
    void head_draft(const float* hn) {
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        const Mat& hd = m->head;
        if (!fast_k || draft_n <= 0 || draft_n >= g.n_vocab || draft_n % 8 != 0 || hd.type != 8 || hd.n_in != N || N / 32 != 64) {
            head_rows(hn, 1, logits_m, pick_m);
            return;
        }
        quant(hn, N, 1, q8);
        const uint8_t* pk = nullptr;
        for (const auto& p : m->packed)
            if (std::get<0>(p) == hd.d) pk = std::get<1>(p);
        if (pk) {
            const half* dpl = reinterpret_cast<const half*>(pk + (size_t) hd.n_in * hd.n_out);
            q36k::launch_q8_rows<1, 2, true>(pk, dpl, q8, logits_m, 64, draft_n, st);
        } else {
            q36k::launch_q8_rows<1, 2, false>(hd.d, nullptr, q8, logits_m, 64, draft_n, st);
        }
        k_argmax<<<dim3(kArgBlocks, 1), kThreads, 0, st>>>(logits_m, draft_n, pick_m, amv, ami, false);
        k_argmax<<<dim3(1, 1), kThreads, 0, st>>>(logits_m, kArgBlocks, pick_m, amv, ami, true);
    }

    /// The MTP block over T rows: row t reads token tok_m[t] at position p0 + t (also at *pos0_m) and the seed hidden
    /// seeds[t] (the main model's normed hidden of the position before, or the block's own for a chained draft);
    /// hmtp gets each row's normed output.  `draft`: logits of the last row and its pick (`pick_m`).
    void forward_mtp(int T, int64_t p0, const float* seeds, bool draft, bool graph_mode) {
        if (T <= 0) return;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeEnvBatchScope env_batch_scope;
#endif
        no_ext_step = q36_env_flag("STRATA_Q36_NO_EXT");
        peer_vs_c0_step = q36_env_peer_vs_c0();
        const auto& g = m->g;
        const int N = (int) g.n_embd;
        if (main_hybrid && lhy(m->layers.size()) && T > hybrid_t && use_pf) stream_begin({(int) m->layers.size()});
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok_m, T, N, y, st);
        if (map_on) k_put_rows<<<T, kThreads, 0, st>>>(y, d_img, d_map, N);
        k_rms_ld<<<T, kThreads, 0, st>>>(y, N, m->mtp_enorm, mtp_cat, 2 * N, N, m->eps);              // [e | ...]
        k_rms_ld<<<T, kThreads, 0, st>>>(seeds, N, m->mtp_hnorm, mtp_cat + N, 2 * N, N, m->eps);      // [... | h]
        mm(m->eh_proj, mtp_cat, x, T);
        k_rms<<<T, kThreads, 0, st>>>(x, m->mtp.attn_norm, h, N, m->eps);
        layer(m->mtp, m->layers.size(), T, p0, pos0_m, graph_mode, false, m->mtp_shnorm, hmtp);
        if (draft) head_draft(hmtp + (size_t) (T - 1) * N);
    }

    /// After a verify window of T rows: the GDN state takes the first n_keep rows (conv history and recurrence run
    /// again over the rows' kept inputs).
    void commit(int n_keep) {
        if (n_keep <= 0) return;
        const auto& g = m->g;
        const int HK = (int) g.ssm_k_heads, HV = (int) g.ssm_v_heads, C = (int) g.ssm_conv_channels;
        for (size_t l = 0; l < m->layers.size(); ++l) {
            const Layer& L = m->layers[l];
            if (L.attn) continue;
            k_conv_seq<<<C / 128, 128, 0, st>>>(conv[l], v_qkv[l], L.conv, hc, C, 2 * HK, m->eps, n_keep, true);
            k_gdn_seq<<<HV, dim3(128, 4), 0, st>>>(S[l], v_hc[l], C, v_alpha[l], v_beta[l], z, L.ssm_norm, m->eps,
                                                   nullptr, HK, HV, n_keep, true);
        }
    }
