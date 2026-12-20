// engine/src/prefill/prefill_run_moe_peer.inl - Multi-GPU peer MoE execution and peer-ring slot release for Prefill::run_impl.
                        // multi-GPU: the peer's share, enqueued before the primary's own experts so both cards work at once
                        const bool peer_i8 = i8_l && !wmma_l && m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr;
                        peer_now = (use_mmq || peer_i8) && !order_peer.empty();
                        if (peer_now) {
                            PeerPrefill& P = *m.pp;
                            // the host route's copies beside the compute stream: the primary's own experts start at once
                            // (mixed_h and w are rewritten only after this layer's combine, which waits for the peer)
                            cudaStream_t xs = m.cs;
                            if (P.x_stream != nullptr) {
                                if (!pf_copy_ok(cudaEventRecord(P.ev_x, m.cs), err, "peer activation fence")) return false;
                                if (!pf_copy_ok(cudaStreamWaitEvent(P.x_stream, P.ev_x, 0), err, "peer activation wait")) return false;
                                xs = P.x_stream;
                            }
                            if (!P.p2p) {
                                const auto rc = P.f16
                                    ? cudaMemcpyAsync(P.host_x16, m.mixed_h, (size_t) T * N * 2, cudaMemcpyDeviceToHost, xs)
                                    : cudaMemcpyAsync(P.host_x, m.mixed, (size_t) T * N * 4, cudaMemcpyDeviceToHost, xs);
                                if (!pf_copy_ok(rc, err, "peer activation download")) return false;
                            }
                            if (P.sums) {   // the routing weights, and each peer row's routed pair (t * K + k)
                                if (!pf_copy_ok(cudaMemcpyAsync(P.host_w, m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, xs), err, "peer routing weight download")) return false;
                                for (int64_t i = 0; i < T * K; ++i) {
                                    const int32_t r = slot_h[(size_t) i];
                                    if (r >= peer_at) {
                                        const int64_t idx = (int64_t) r - peer_at;
                                        if (idx >= rows_peer) {
                                            err = "prefill peer: host_pair index out of bounds";
                                            return false;
                                        }
                                        P.host_pair[idx] = (int32_t) i;
                                    }
                                }
                            }
                            if (!pf_copy_ok(cudaEventRecord(P.ev_in, xs), err, "peer input fence")) return false;
                            PeerDevice peer_device;
                            if (!peer_device.enter(P.dev, err)) return false;
                            const int prevd = peer_device.previous;
                            const cudaStream_t ps = P.s;
                            if (!pf_copy_ok(cudaStreamWaitEvent(ps, P.ev_in, 0), err, "peer input wait")) return false;
                            if (P.out_pending) {
                                if (!pf_copy_ok(cudaStreamWaitEvent(ps, P.ev_done, 0), err, "peer output retirement")) return false;
                                P.out_pending = false;
                            }
                            pe.mark(kPeMoeIn, ps);
                            if (peer_i8) {
                                if (P.p2p) {
                                    if (!pf_copy_ok(cudaMemcpyPeerAsync(P.fr_xq, P.dev, m.fr_xq, prevd, (size_t) T * (((size_t) N + 31u) / 32u) * 36u, ps), err, "peer quantized activation transfer")) return false;
                                } else {
                                    if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                                    else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                                    if (i8_few) strata::kernels::quantize_q8_1_rows(P.mixed, T, N, P.fr_xq, ps);
                                    else strata::kernels::native_expert_i8_quantize(P.mixed, T, N, P.fr_xq, ps);
                                }
                            } else if (P.p2p) {
                                if (!pf_copy_ok(cudaMemcpyPeerAsync(P.mixed, P.dev, wmma_l ? (const void*) m.mixed_h : (const void*) m.mixed,
                                                                  prevd, (size_t) T * N * (wmma_l ? 2 : 4), ps), err, "peer activation transfer")) return false;
                            } else if (P.f16) f16_to_f32_wide(P.mixed, P.host_x16, T * N, ps);
                            else copy_f32_wide(P.mixed, P.host_x, T * N, ps);
                            P.back_at = peer_at;
                            P.back_rows = rows_peer;
                            if (P.p2p) {
                                // multi-GPU: the mapped table when on; src_host (a pageable vector) goes up from a pinned slot (#1996)
                                if ((grp_mapped ? cudaMemcpyAsync(P.src, src_h + peer_at, (size_t) rows_peer * 4,
                                                                  cudaMemcpyHostToDevice, ps)
                                                : P.up_ring.h2d(P.src, src_h + peer_at, (size_t) rows_peer * 4, ps)) !=
                                    cudaSuccess) {
                                    err = "prefill: the peer's routing table upload failed";
                                    return false;
                                }
                            } else {
                                std::memcpy(P.host_src, src_h + peer_at, (size_t) rows_peer * 4);
                                copy_i32(P.src, P.host_src, rows_peer, ps);
                            }
                            const size_t n = order_peer.size();
                            if (P.sums) {
                                copy_f32_wide(P.wk, P.host_w, T * K, ps);
                                copy_i32(P.pair, P.host_pair, rows_peer, ps);
                                if (!pf_copy_ok(cudaMemsetAsync(P.sum, 0, (size_t) T * N * 4, ps), err, "peer output reset")) return false;
                            }
                            if (P.compact) {
                                // groups of up to MMQ_GROUP experts and at most G rows, each computed from its own rows
                                const bool hold_streamed = peer_i8 || (tier_sort && lay.native);
                                if (!peer_group_plan(P.groups, order_peer, m.cnt, on_peer, P.G, MMQ_GROUP,
                                                     P.pseq, P.pk, l, (size_t) P.RP, hold_streamed)) {
                                    err = "prefill: invalid peer group rows or stream sequence";
                                    return false;
                                }
                                const size_t ng = P.groups.size();
                                // The absolute prefix is for host grouping only. The I8 route
                                // transmits only its launch record. For unusually many compact
                                // groups use a streamed 17-word table instead of overrunning
                                // a helper stage's borrowed bounds allocation.
                                const size_t words = peer_i8 ? 0 : ng * (MMQ_GROUP + 1);
                                const bool stream_bounds = words > P.bounds_capacity;
                                P.bounds_host.resize(n + 1 + words);
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                int32_t* const relative = P.bounds_host.data() + n + 1;
                                if (!peer_i8) {
                                    if (P.bounds_capacity < MMQ_GROUP + 1) { err = "prefill: peer group table too small"; return false; }
                                    for (size_t g2 = 0; g2 < ng; ++g2)
                                        for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                            relative[g2 * (MMQ_GROUP + 1) + i] =
                                                P.bounds_host[std::min(P.groups[g2].second, P.groups[g2].first + i)] -
                                                P.bounds_host[P.groups[g2].first];
                                    if (!stream_bounds) {
                                        if (P.p2p || words > PeerPrefill::kHostBounds) {
                                            if (!pf_copy_ok(P.up_ring.h2d(P.bounds, relative, words * 4, ps), err, "peer group bounds")) return false;
                                        } else {
                                            std::memcpy(P.host_bounds, relative, words * 4);
                                            copy_i32(P.bounds, P.host_bounds, (int64_t) words, ps);
                                        }
                                    }
                                }
                                if (P.sums && P.gather) {   // each group's tokens, their row lists in the experts' order
                                    P.adds_at.resize(ng);
                                    P.ntok.resize(ng);
                                    size_t at = 0;
                                    for (size_t g2 = 0; g2 < ng; ++g2) {
                                        const int32_t r0 = P.bounds_host[P.groups[g2].first], r1 = P.bounds_host[P.groups[g2].second];
                                        P.touched.clear();
                                        for (int32_t r = r0; r < r1; ++r) {
                                            const int32_t t = P.host_pair[r] / (int32_t) K;
                                            if (P.tcur[(size_t) t]++ == 0) P.touched.push_back(t);
                                        }
                                        const size_t nt = P.touched.size();
                                        const size_t need = 2 * nt + 1 + (size_t) (r1 - r0);
                                        if (at + need > P.adds_cap) {
                                            for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                            err = "prefill: the peer's group tables overflow";
                                            return false;
                                        }
                                        int32_t* a = P.host_adds + at;   // [tokens nt | starts nt + 1 | rows]
                                        a[nt] = 0;
                                        for (size_t i = 0; i < nt; ++i) {
                                            const int32_t t = P.touched[i];
                                            a[i] = t;
                                            a[nt + 1 + i] = a[nt + i] + P.tcur[(size_t) t];
                                            P.tcur[(size_t) t] = a[nt + i];   // the fill cursor
                                        }
                                        int32_t* list = a + 2 * nt + 1;
                                        for (int32_t r = r0; r < r1; ++r)
                                            list[P.tcur[(size_t) (P.host_pair[r] / (int32_t) K)]++] = r;
                                        for (int32_t t : P.touched) P.tcur[(size_t) t] = 0;
                                        P.adds_at[g2] = at;
                                        P.ntok[g2] = (int32_t) nt;
                                        at += need;
                                    }
                                    copy_i32(P.adds, P.host_adds, (int64_t) at, ps);
                                }
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t g2 = 0; g2 < ng; ++g2) {
                                    const size_t j0 = P.groups[g2].first, j1 = P.groups[g2].second;
                                    const int ngx = (int) (j1 - j0);
                                    int64_t maxr = 0;
                                    mmq::GatherGroup pgg{};
                                    const uint8_t* pblob[MMQ_GROUP] = {};
                                    constexpr int kPeerSlotMax = MMQ_GROUP > mmq::kGatherGroupMax ? MMQ_GROUP : mmq::kGatherGroupMax;
                                    int pgg_slots[kPeerSlotMax] = {};
                                    int pgg_nslots = 0;
                                    const bool pgg_now = !peer_i8 && tier_sort && lay.native && ngx <= mmq::kGatherGroupMax;
                                    for (size_t j = j0; j < j1; ++j) {
                                        const int32_t e = order_peer[j];
                                        maxr = std::max<int64_t>(maxr, m.cnt[(size_t) e]);
                                        const uint8_t* bd = nullptr;
                                        int psl = -1;
                                        if (on_peer[(size_t) e] == 2) {   // from the peer's ring
                                            if (!p_release_to(l, e, ps, pgg_nslots > 0)) return false;
                                            if (P.pk >= P.p_issued || P.pk >= P.pseq_start[(size_t) l + 1] || P.pseq[P.pk].e != e) {
                                                err = "prefill: a peer-streamed expert is not next in the peer's ring";
                                                return false;
                                            }
                                            psl = (int) (P.pk % (size_t) P.RP);
                                            if (!pf_copy_ok(cudaStreamWaitEvent(ps, P.pcopied[(size_t) psl], 0), err, "peer copied slot wait")) return false;
                                            bd = P.pstage[(size_t) psl];
                                            ++P.pk;
                                            ++P.ps_experts;
                                        } else {
                                            bd = P.peer->slot_ptr(l, e);
                                        }
                                        const size_t q = j - j0;
                                        if (peer_i8) {
                                            pblob[q] = bd;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (pgg_now) {
                                            pgg.blob[q] = bd;
                                            pgg.n = (int) q + 1;
                                            if (psl >= 0) pgg_slots[pgg_nslots++] = psl;
                                        } else if (lay.native) {
                                            mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                               P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        } else {
                                            mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                        }
                                        if (psl >= 0 && !pgg_now && !peer_i8) {   // the slot is free once gathered
                                            if (!pf_copy_ok(cudaEventRecord(P.pused[(size_t) psl], ps), err, "peer slot release")) return false;
                                            if (!p_issue_until(P.pk + (size_t) P.RP)) return false;
                                        }
                                    }
                                    if (pgg_now && pgg.n > 0) {
                                        if (!mmq::gather_native_group(pgg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, P.grp_gu,
                                                                      mmq_gub, P.grp_d, mmq_db, ps, f.tail_off, nullptr, MMQ_TAIL)) {
                                            for (int i = 0; i < pgg.n; ++i) {
                                                const uint8_t* b = pgg.blob[i];
                                                mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                                   P.grp_gu + (size_t) i * mmq_gub, P.grp_d + (size_t) i * mmq_db,
                                                                   ps, nullptr, nullptr, i + 1 == pgg.n ? MMQ_TAIL : 0);
                                            }
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            if (!pf_copy_ok(cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps), err, "peer slot release")) return false;
                                        if (pgg_nslots > 0 && !p_issue_until(P.pk + (size_t) P.RP)) return false;
                                    }
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j1] - r0;
                                    if (nr <= 0) {
                                        if (peer_i8) {
                                            for (int i = 0; i < pgg_nslots; ++i)
                                                if (!pf_copy_ok(cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps), err, "peer slot release")) return false;
                                            if (pgg_nslots > 0 && !p_issue_until(P.pk + (size_t) P.RP)) return false;
                                        }
                                        continue;
                                    }
                                    const size_t offset = g2 * (MMQ_GROUP + 1);
                                    if (stream_bounds && !pf_copy_ok(P.up_ring.h2d(P.bounds, relative + offset,
                                            (MMQ_GROUP + 1) * 4, ps), err, "peer group window")) return false;
                                    const int32_t* rel = peer_i8 ? nullptr : P.bounds + (stream_bounds ? 0 : offset);
                                    if (!pgg_now && !peer_i8) {
                                        if (!pf_copy_ok(cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps), err, "peer gate/up tail clear")) return false;
                                        if (!pf_copy_ok(cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps), err, "peer down tail clear")) return false;
                                    }
                                    const int b = (int) (g2 & 1);
                                    if (P.dm_live[b] && !pf_copy_ok(cudaStreamWaitEvent(ps, P.ev_dm[b], 0), err, "peer row reuse")) return false;   // its last rows have left
                                    if (peer_i8) {
                                        uint8_t rec_h[strata::prefill::i8grp::kRecBytes] = {};
                                        for (int i = 0; i < ngx; ++i) {
                                            const unsigned long long ptr = (unsigned long long) (uintptr_t) pblob[i];
                                            std::memcpy(rec_h + 8 * (size_t) i, &ptr, 8);
                                            const int32_t s_off = (int32_t) (P.bounds_host[j0 + (size_t) i] - r0);
                                            std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) i, &s_off, 4);
                                        }
                                        const int32_t s_end = (int32_t) nr;
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecStart + 4 * (size_t) ngx, &s_end, 4);
                                        std::memcpy(rec_h + strata::prefill::i8grp::kRecN, &ngx, 4);
                                        if (!strata::kernels::native_expert_i8_put_record(P.i8_rec, rec_h, strata::prefill::i8grp::kRecBytes, ps)) {
                                            err = "prefill: the peer int8 expert record upload failed";
                                            return false;
                                        }
                                        if (i8_few) {
                                            strata::kernels::native_expert_grouped(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        } else {
                                            strata::kernels::native_expert_i8(
                                                i8_L, (const unsigned long long*) P.i8_rec,
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecStart),
                                                (const int32_t*) (P.i8_rec + strata::prefill::i8grp::kRecN),
                                                P.ident, P.src + r0, ngx, nr, P.fr_xq, (void*) P.GU_g, P.Dm_b[b], ps);
                                        }
                                        for (int i = 0; i < pgg_nslots; ++i)
                                            if (!pf_copy_ok(cudaEventRecord(P.pused[(size_t) pgg_slots[i]], ps), err, "peer slot release")) return false;
                                        if (pgg_nslots > 0 && !p_issue_until(P.pk + (size_t) P.RP)) return false;
                                    } else if (wmma_l) {
                                        gather_rows16((const uint16_t*) P.mixed, P.src + r0, (uint16_t*) P.Xq_g, nr, N, ps);
                                        const bool ok1 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_gt, P.grp_gu, mmq_gub, kFF2, (int) N, (const uint16_t*) P.Xq_g, (int) N, rel,
                                            ngx, (int) maxr, P.GU_g, kFF2, ps);
                                        swiglu_split_f16(P.GU_g, (uint16_t*) P.H_g, nr, kFF, !lay.native, ps);
                                        const bool ok2 = strata::kernels::gemm_iq_f16_grouped(
                                            mmq_dt, P.grp_d, mmq_db, (int) N, kFF, (const uint16_t*) P.H_g, kFF, rel, ngx,
                                            (int) maxr, P.Dm_b[b], (int) N, ps);
                                        if (!ok1 || !ok2) {
                                            err = "prefill: the peer WMMA expert tiles could not launch";
                                            return false;
                                        }
                                    } else {
                                        mmq::quantize(P.mixed, P.src + r0, P.Xq_g, mmq_gt, N, N, nr, ps);
                                        mmq::Product gu;
                                        gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                        gu.n = ngx; gu.xq = P.Xq_g; gu.bounds = rel; gu.ids = P.ident;
                                        gu.total_rows = nr; gu.max_rows = maxr; gu.dst = P.GU_g; gu.ld_dst = kFF2;
                                        P.run_ctx->run(gu, ps);
                                        mmq::swiglu(P.GU_g, P.H_g, nr, kFF, !lay.native, ps);
                                        if (had_d)   // APR: folded down weights take H (s * h), on this card as on the primary
                                            strata::kernels::hadamard_rows(P.H_g, P.H_g, nr, kFF, had_block, P.had_sh[(size_t) l], ps);
                                        mmq::quantize(P.H_g, nullptr, P.Hq_g, mmq_dt, kFF, kFF, nr, ps);
                                        mmq::Product dn;
                                        dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                        dn.n = ngx; dn.xq = P.Hq_g; dn.bounds = rel;
                                        dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm_b[b];
                                        dn.ld_dst = N;
                                        P.run_ctx->run(dn, ps);
                                    }
                                    if (P.sums && P.gather) {   // into the per-token sums, one launch for the group
                                        const int32_t* a = P.adds + P.adds_at[g2];
                                        const int64_t nt = P.ntok[g2];
                                        peer_gather_add(P.sum, P.Dm_b[b], r0, P.wk, P.pair, a, a + nt, a + 2 * nt + 1, nt, ps);
                                        continue;
                                    }
                                    if (P.sums) {   // into the per-token sums on this stream: Dm_b[b] is free after it
                                        for (size_t j = j0; j < j1; ++j)
                                            peer_scatter_add(P.sum, P.Dm_b[b] + (size_t) (P.bounds_host[j] - r0) * N, P.wk,
                                                             P.pair + P.bounds_host[j], P.bounds_host[j + 1] - P.bounds_host[j], ps);
                                        continue;
                                    }
                                    if (!pf_copy_ok(cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps), err, "peer group fence")) return false;
                                    if (!pf_copy_ok(cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0), err, "peer group wait")) return false;
                                    if (P.p2p) {
                                        if (!pf_copy_ok(cudaMemcpyPeerAsync(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm_b[b], P.dev,
                                                            (size_t) nr * N * 4, P.s_out), err, "peer output transfer")) return false;
                                    } else {   // the primary reads them when it combines (below)
                                        if (!pf_copy_ok(cudaMemcpyAsync(P.host_rows + (size_t) r0 * N, P.Dm_b[b], (size_t) nr * N * 4,
                                                        cudaMemcpyDeviceToHost, P.s_out), err, "peer row download")) return false;
                                    }
                                    if (!pf_copy_ok(cudaEventRecord(P.ev_dm[b], P.s_out), err, "peer row retirement")) return false;
                                    P.dm_live[b] = true;
                                }
                            } else {
                                const size_t ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                                P.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                                for (size_t j = 0; j < n; ++j) P.bounds_host[j] = m.off[(size_t) order_peer[j]] - (int32_t) peer_at;
                                P.bounds_host[n] = (int32_t) rows_peer;
                                for (size_t g2 = 0; g2 < ng; ++g2)
                                    for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                        P.bounds_host[n + 1 + g2 * (MMQ_GROUP + 1) + i] =
                                            P.bounds_host[std::min(n, g2 * MMQ_GROUP + i)] - P.bounds_host[g2 * MMQ_GROUP];
                                if (P.bounds_host.size() > P.bounds_capacity) { err = "prefill: peer bounds capacity exceeded"; return false; }
                                if (P.p2p || P.bounds_host.size() > PeerPrefill::kHostBounds) {
                                    if (P.up_ring.h2d(P.bounds, P.bounds_host.data(), P.bounds_host.size() * 4, ps) != cudaSuccess) {   // #1996
                                        err = "prefill: the peer's group bounds upload failed";
                                        return false;
                                    }
                                } else {
                                    std::memcpy(P.host_bounds, P.bounds_host.data(), P.bounds_host.size() * 4);
                                    copy_i32(P.bounds, P.host_bounds, (int64_t) P.bounds_host.size(), ps);
                                }
                                mmq::quantize(P.mixed, P.src, P.Xq, mmq_gt, N, N, rows_peer, ps);
                                pe.mark(kPeMoeGemm, ps);
                                const auto& f = lay.fmt[(size_t) l];
                                for (size_t j = 0; j < n; ++j) {
                                    const int32_t e = order_peer[j];
                                    const uint8_t* bd = P.peer->slot_ptr(l, e);
                                    const size_t q = j % MMQ_GROUP;
                                    if (lay.native)
                                        mmq::gather_native(bd, bd + f.up_off, mmq_gub / 2, bd + f.down_off, mmq_db,
                                                           P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    else
                                        mmq::gather_strata_q2(bd, P.grp_gu + q * mmq_gub, P.grp_d + q * mmq_db, ps);
                                    if (q + 1 < MMQ_GROUP && j + 1 < n) continue;
                                    const size_t j0 = j - q, g2 = j0 / MMQ_GROUP;
                                    const int ngx = (int) (q + 1);
                                    const int64_t r0 = P.bounds_host[j0], nr = P.bounds_host[j + 1] - r0;
                                    int64_t maxr = 0;
                                    for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, m.cnt[(size_t) order_peer[i]]);
                                    if (!pf_copy_ok(cudaMemsetAsync(P.grp_gu + (size_t) ngx * mmq_gub, 0, MMQ_TAIL, ps), err, "peer gate/up tail clear")) return false;
                                    if (!pf_copy_ok(cudaMemsetAsync(P.grp_d + (size_t) ngx * mmq_db, 0, MMQ_TAIL, ps), err, "peer down tail clear")) return false;
                                    mmq::Product gu;
                                    gu.w = P.grp_gu; gu.type = mmq_gt; gu.w_rows = kFF2; gu.w_cols = N; gu.expert_bytes = mmq_gub;
                                    gu.n = ngx; gu.xq = P.Xq; gu.bounds = P.bounds + j0; gu.ids = P.ident;
                                    gu.total_rows = rows_peer; gu.max_rows = maxr; gu.dst = P.GU; gu.ld_dst = kFF2;
                                    P.run_ctx->run(gu, ps);
                                    mmq::swiglu(P.GU + r0 * kFF2, P.H + r0 * kFF, nr, kFF, !lay.native, ps);
                                    if (had_d)   // APR: as above
                                        strata::kernels::hadamard_rows(P.H + r0 * kFF, P.H + r0 * kFF, nr, kFF, had_block,
                                                                       P.had_sh[(size_t) l], ps);
                                    mmq::quantize(P.H + r0 * kFF, nullptr, P.Hq, mmq_dt, kFF, kFF, nr, ps);
                                    mmq::Product dn;
                                    dn.w = P.grp_d; dn.type = mmq_dt; dn.w_rows = N; dn.w_cols = kFF; dn.expert_bytes = mmq_db;
                                    dn.n = ngx; dn.xq = P.Hq; dn.bounds = P.bounds + n + 1 + g2 * (MMQ_GROUP + 1);
                                    dn.ids = P.ident; dn.total_rows = nr; dn.max_rows = maxr; dn.dst = P.Dm + r0 * N;
                                    dn.ld_dst = N;
                                    P.run_ctx->run(dn, ps);
                                    if (P.out_pipe && nr > 0) {   // this group's rows go back while the next group computes
                                        if (!pf_copy_ok(cudaEventRecord(P.ev_grp[g2 % PeerPrefill::kGrpEv], ps), err, "peer group fence")) return false;
                                        if (!pf_copy_ok(cudaStreamWaitEvent(P.s_out, P.ev_grp[g2 % PeerPrefill::kGrpEv], 0), err, "peer group wait")) return false;
                                        if (!pf_copy_ok(cudaMemcpyPeerAsync(m.Dm + (size_t) (peer_at + r0) * N, prevd, P.Dm + (size_t) r0 * N,
                                                            P.dev, (size_t) nr * N * 4, P.s_out), err, "peer output transfer")) return false;
                                    }
                                }
                            }
                            pe.mark(kPeMoeOut, ps);
                            if (P.sums) {   // the sums go back: T x N
                                if (P.f16) {
                                    sums_to_f16(P.sum, P.sum16, T * N, ps);
                                    if (!pf_copy_ok(cudaMemcpyAsync(P.host_sum16, P.sum16, (size_t) T * N * 2, cudaMemcpyDeviceToHost, ps), err, "peer FP16 sum download")) return false;
                                } else {
                                    if (!pf_copy_ok(cudaMemcpyAsync(P.host_sum, P.sum, (size_t) T * N * 4, cudaMemcpyDeviceToHost, ps), err, "peer sum download")) return false;
                                }
                                if (!pf_copy_ok(cudaEventRecord(P.ev_done, ps), err, "peer output fence")) return false;
                                P.out_pending = true;
                            } else if (P.out_pipe) {
                                if (!pf_copy_ok(cudaEventRecord(P.ev_done, P.s_out), err, "peer output fence")) return false;
                                P.out_pending = true;
                            } else {
                                if (!pf_copy_ok(cudaMemcpyPeerAsync(m.Dm + (size_t) peer_at * N, prevd, P.Dm, P.dev, (size_t) rows_peer * N * 4, ps), err, "peer output transfer")) return false;
                                if (!pf_copy_ok(cudaEventRecord(P.ev_done, ps), err, "peer output fence")) return false;
                            }
                            pe.mark(kPeIdle, ps);
                            if (!peer_device.restore(err)) return false;
                            ++P.layers;
                            P.experts += (int64_t) n;
                            P.rows += rows_peer;
                        }
                        if (ps_on) {   // multi-GPU: this layer's peer-ring entries the routing did not pick give their slots back
                            PeerDevice peer_device;
                            if (!peer_device.enter(m.pp->dev, err) ||
                                !p_release_to(l, (int32_t) m.g->n_expert, m.pp->s) ||
                                !peer_device.restore(err)) return false;
                        }
