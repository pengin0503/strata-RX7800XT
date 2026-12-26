// engine/src/prefill/prefill_run_moe_i8_prep.inl - MoE WMMA/I8/fused/MMQ activation quantization, group bounds, and weight-stationary prep.
                        // pf_wmma: this layer's groups on the FP16 tensor-core tiles (single GPU or P2P peer with compact buffers, native pack, Q2_0 / IQ4_NL down)
                        const bool wmma_l = use_mmq && pf_wmma() && !fused_l &&
                                            (on_peer.empty() || (m.pp && m.pp->p2p && m.pp->compact && !had_gu && !had_d)) &&
                                            lay.native && (mmq_dt == 42 || mmq_dt == 20) && !lay.fmt[(size_t) l].tail_off &&
                                            strata::kernels::iq_row_bytes(mmq_gt, N) > 0;
                        if (use_mmq && mmq_plan().wmma_only[(size_t) l] && !wmma_l) {
                            err = "prefill: an IQ1_M layer in the MMQ grouping needs the WMMA tiles, which this chunk cannot take";
                            return false;
                        }
                        const size_t mmq_gub = use_mmq ? mmq::matrix_bytes(mmq_gt, kFF2, N) : 0;
                        const size_t mmq_db = use_mmq ? mmq::matrix_bytes(mmq_dt, N, kFF) : 0;
                        bool ws_layer = false;   // STRATA_MMQ_WS: this layer's products weight-stationary (below)
                        ws::Layer wl;
                        pt.mark(kPfGather, cs);
                        // P4-SMALL: a staged chunk's (below stream_all_min()) MMQ groups of a native layer the fused kernels cover on this device
                        // run as the gathered-group entry (fused::group_bounds + experts_native on each expert where it is: its cache slot or its
                        // staging slot), in place of MMQ's per-row quantize, gather, gate/up, SwiGLU, quantize and down.  The activations go to int8
                        // ONCE PER TOKEN (quantize_act_native into Xq, where MMQ wrote a q8_1 copy for each of a token's K rows); the rows' tokens are
                        // src_dev, the groups' relative bounds MMQ's own, H into H, the down rows into Dm at the group's rows (the combine is MMQ's).
                        // The staging is the resident groups' (STAGE_GRP slots held until the group's launch).  Not (in a build with MMQ) with a layer the CPU share took experts of (share_own_rule.hpp), nor with a peer,
                        // STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4 tails, Hadamard-folded or nibble layers.
                        const bool fz_staged = !stream_all && strata::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) && lay.native && !fused_l && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) &&
                                               on_peer.empty() && !m.pp && m.group_cap == 0 && (!lay.fmt[(size_t) l].tail_off || fused::native_supported(mmq_gt, mmq_dt)) && ws::mode() == 0 &&   // (an NVFP4 tail: only where the fused kernels take the pair - they apply s_gate / s_up / s_down inside, so the entry needs no row_sd)
                                               !(m.cache && mmq_plan().direct[(size_t) l]) && staged_group_gather() && staged_group_entry_on() &&
                                               MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch &&
#if STRATA_EXPERT_NIBBLE_BUILT
                                               !nib_l.on &&
#endif
                                               fused::native_supported(mmq_gt, mmq_dt);
                        // OWN-I8 (STRATA_EXPERT_I8=1 on any card; unset: the default of the HIP cards gfx1030 / 1031 / 1032, i8_expert_rule.hpp; =0 off): the MMQ groups of a native layer on our own
                        // int8 dot-product kernels (native_expert_i8, src/kernels/cuda/i8_expert.cuh), where MMQ's gather, per-row quantize,
                        // gate/up, SwiGLU, quantize and down run.  The group's experts are read where they are (the cache slot or the ring slot:
                        // the gather's wait and slot release are kept, the copy is not made); the layer's tokens go to q8_1 ONCE per token (fr_xq,
                        // the few-row path's rows) in place of MMQ's per-row copy; SwiGLU and the q8_1 of H are inside the gate/up launch, down
                        // writes the rows of Dm the combine reads.  Not with a layer the fused kernels take (they are the faster path on the
                        // cards that have them), (in a build with MMQ) a layer the CPU share took experts of, a peer, STRATA_MMQ_DIRECT / _WS, the WMMA tiles, STRATA_PF_GROUP_SCRATCH, NVFP4
                        // tails, Hadamard-folded or nibble layers; and only for groups of 256 entries or more (native_expert_i8_prompt).
                        const bool i8_group_env = run_group_gather;   // the group walk's own switch: the I8 launches ride on it
                        strata::kernels::NativeExpertLayout i8_L{};
                        bool i8_l = false;
                        bool i8_few = false;   // the few-rows route: the layer's groups run on native_expert_grouped, the activations as quantize_q8_1_rows makes them
                        // (a build without MMQ has no use_mmq layer: the layers the fused kernels do not take come here too, as long as the buffers below exist)
                        const bool i8_peer_ok = on_peer.empty()
                                                    ? (!m.pp || (m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr))
                                                    : (m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr);
                        if (lay.native && strata::kernels::i8_order_allows(fused_l, fz_staged) && !wmma_l && !had_gu && !had_d && share_keeps_own_kernels(rows_cpu) && i8_peer_ok &&
                            m.group_cap == 0 && (!m.fused_bufs || !stream_all) && !lay.fmt[(size_t) l].tail_off && ws::mode() == 0 &&
                            !(m.cache && mmq_plan().direct[(size_t) l]) && i8_group_env && (!order.empty() || !order_peer.empty()) &&
                            (!strata::kernels::native_expert_i8_floor_gated() || strata::kernels::i8_chunk_default_allows(-1, true, true, (int64_t) T, stream_all_min())) &&   // the P100 class rule: from the stream floor up the unset default is the FP16 path (i8_expert_rule.hpp)
                            m.GU != nullptr && m.Dm != nullptr && m.src_dev != nullptr && m.ids_identity != nullptr &&
#if STRATA_EXPERT_NIBBLE_BUILT
                            !nib_l.on &&
#endif
                            true) {
                            const auto& f = lay.fmt[(size_t) l];
                            i8_L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
                            const int64_t i8_experts = (int64_t) order.size() + (int64_t) order_peer.size();
                            const int64_t i8_rows = rows_local + rows_peer;
                            const int64_t i8_groups = (i8_experts + MMQ_GROUP - 1) / MMQ_GROUP;
                            const bool i8_same = i8_L.up_off == f.up_off && i8_L.down_off == f.down_off && i8_L.bytes == f.bytes && f.n_embd == N && f.n_ff == kFF;
                            // The few-rows route (i8_expert_rule.hpp): with it, the size floor of the int8 kernel (256 entries a group) gives way to the crossing; a layer
                            // under it (average rows per expert, over the experts that have rows) runs on the grouped kernels in the same groups, from it up on the int8
                            // kernel.  A pair the grouped kernels do not have, or a group whose scratch would not fit the layer's GU rows, keeps the floor.
                            const int i8_fr = i8_same ? strata::kernels::native_expert_i8_few_rows_limit() : 0;
                            i8_l = i8_same && strata::kernels::native_expert_i8_prompt(i8_L, i8_fr > 0 ? strata::kernels::kI8MinGroupEntries : i8_rows / i8_groups);
                            if (i8_l && i8_fr > 0 && strata::kernels::i8_fewrows_takes(i8_fr, i8_rows, i8_experts)) {
                                int64_t max_rows = 0;   // the most rows one group of the walk launches with
                                for (size_t j = 0; j < order.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order.size(), j + (size_t) MMQ_GROUP) - 1;
                                    max_rows = std::max<int64_t>(max_rows, (int64_t) m.off[(size_t) order[je]] + m.cnt[(size_t) order[je]] - m.off[(size_t) order[j]]);
                                }
                                int64_t peer_max_rows = 0;
                                for (size_t j = 0; j < order_peer.size(); j += (size_t) MMQ_GROUP) {
                                    const size_t je = std::min(order_peer.size(), j + (size_t) MMQ_GROUP) - 1;
                                    peer_max_rows = std::max<int64_t>(peer_max_rows, (int64_t) m.off[(size_t) order_peer[je]] + m.cnt[(size_t) order_peer[je]] - m.off[(size_t) order_peer[j]]);
                                }
                                const bool peer_fit = order_peer.empty() ||
                                                      (m.pp && strata::kernels::native_expert_scratch_bytes(peer_max_rows, kFF) <= (size_t) m.pp->G * (size_t) kFF2 * sizeof(float));
                                if (strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff) &&
                                    (order.empty() || strata::kernels::native_expert_scratch_bytes(max_rows, kFF) <= (size_t) rows_local * (size_t) kFF2 * sizeof(float)) &&
                                    peer_fit)
                                    i8_few = true;
                                else
                                    i8_l = strata::kernels::native_expert_i8_prompt(i8_L, i8_rows / i8_groups);
                            }
                            if (i8_count_on() && i8_groups > 0) {
                                I8Count& c = i8_count();
                                c.min_avg = std::min<int64_t>(c.min_avg, i8_rows / i8_groups);
                                if (i8_l) c.groups_i8 += i8_groups;
                            }
                        }
                        if (i8_count_on()) {   // every layer that reaches here: its routed entries and where they ran
                            I8Count& c = i8_count();
                            ++c.layers;
                            c.ent += rows_local;
                            if (i8_l) { ++c.layers_i8; c.ent_i8 += rows_local; }
                            if (i8_few) { ++c.layers_few; c.ent_few += rows_local; }   // (the few-rows route's layers are counted in the int8 ones too)
                        }
                        // the routed experts' input: `mixed`, or (APR) its rotated copy, which the peer / the layer
                        // split's helper also take (one rotation for both cards; `mixed` itself feeds the shared expert)
                        const float* xsrc = m.mixed;
                        constexpr int kTypeNvfp4Staged = (int) strata::quant::Type::NVFP4;
                        const bool fz_fp4 = fz_staged && mmq_gt == kTypeNvfp4Staged && mmq_dt == kTypeNvfp4Staged && fp4_tc::wanted();
                        const bool staged_h11p = streamed_h11p_reads_fp16(T * K, kFF, m.H_bytes, fz_staged,
                            fz_staged && fused::h11p_takes_pair(mmq_gt, mmq_dt), fz_fp4, had_gu || had_d, m.mixed_h != nullptr);
                        if (swift_ffn_without_f32 && !staged_h11p) {
                            err = "prefill: Swift staged FP16 MoE route changed after HC";
                            return false;
                        }
                        if (fz_staged) {
                            fz_staged_l = true;
                            if (!use_mmq) {   // a fused-only layer (the class default, or STRATA_PF_STAGED_FO=1): said once
#if !defined(STRATA_PF_OWN_ONLY)   // a build without MMQ says it in its start-up line (own_only_line.hpp)
                                static std::atomic<bool> said_fo{false};
                                if (!said_fo.exchange(true, std::memory_order_relaxed)) {
                                    std::fprintf(stderr, "strata prefill: a layer with no MMQ tile reads prompt pieces below %lld tokens on the fused kernels' staged group "
                                                         "entry, routed experts only. STRATA_PF_STAGED_FO=0 keeps the old rule.\n", (long long) stream_all_min());
                                }
#endif
                            }
                            if (fz_fp4) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                            else if (!staged_h11p)
                                fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        }
                        if (i8_l) {   // the layer's T tokens as q8_1 rows, once (the grouped kernels' activations)
                            static std::atomic<bool> said{false};
                            if (!said.exchange(true, std::memory_order_relaxed)) {
                                if (strata::kernels::native_expert_i8_by_default()) {
#if !defined(STRATA_PF_OWN_ONLY)   // a build without MMQ says what runs in its start-up line (own_only_line.hpp), per chunk size: this one would be wrong above the P100's stream floor
                                    std::fprintf(stderr, "strata: prompt experts on our own int8 kernels (the default of this build or graphics card; STRATA_EXPERT_I8=0 goes back to the old kernels)\n");
#endif
                                } else
                                    std::fprintf(stderr, "strata: prompt experts on our own int8 dot-product kernels (STRATA_EXPERT_I8=1)\n");
                            }
                            if (m.fr_xq == nullptr || m.fr_xq_rows < T) {
                                if (m.fr_xq) {
                                    if (!pf_copy_ok(cudaStreamSynchronize(m.cs), err, "prefill: int8 experts: sync before realloc")) return false;
                                    (void) cudaFree(m.fr_xq);
                                }
                                m.fr_xq = nullptr;
                                m.fr_xq_rows = 0;
                                const size_t n_blocks = ((size_t) N + 31u) / 32u;
                                if (cudaMalloc(&m.fr_xq, (size_t) T * n_blocks * 36u) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    m.fr_xq = nullptr;
                                    err = "prefill: int8 experts: no memory for the activations";
                                    return false;
                                }
                                m.fr_xq_rows = T;
                            }
                            if (m.i8_rec == nullptr && cudaMalloc((void**) &m.i8_rec, strata::prefill::i8grp::kRecBytes) != cudaSuccess) {
                                (void) cudaGetLastError();
                                m.i8_rec = nullptr;
                                err = "prefill: int8 experts: no memory for the group record";
                                return false;
                            }
                            if (i8_few)   // the few-rows route: the grouped kernels read q8_1 with FP16 scales (the same 36 bytes a block)
                                strata::kernels::quantize_q8_1_rows(m.mixed, T, N, m.fr_xq, m.cs);
                            else
                                strata::kernels::native_expert_i8_quantize(m.mixed, T, N, m.fr_xq, m.cs);   // the kernels' own image (FP32 scales), 36 bytes per block as q8_1
                        }
                        if (use_mmq || fz_staged) {   // (fz_staged without use_mmq: a fused-only layer with the entry on (staged_fo_on(), staged_fo_rule.hpp); the block builds the group bounds)
                            // step 2b: the layer's activations as q8_1 rows in expert order, straight from `mixed` (APR:
                            // from its rotated copy `Xr`): each token quantized once and written to its K rows
                            // (slot_dev, the inverse of src_dev).
                            // NVFP4 w4a4 activations carry a per-row scale (Xscale): that mode keeps the gather.
                            if (wmma_l) {   // FP16 rows (pf_wmma); APR: Hadamard-folded gate/up take H, rotated in fp16 storage as the FP16 path does
                                gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                                if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                            } else {
                                if (had_gu) {
                                    strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                                    xsrc = m.Xr;
                                }
                                if (fz_staged) {
                                    // (P4-SMALL: Xq already holds the per-token int8 rows, above)
                                } else if (i8_l) {
                                    // (OWN-I8: the tokens' q8_1 rows are in fr_xq, above; MMQ's per-row copy is not made)
                                } else if (mmq::fp4_activations(mmq_gt))
                                    mmq::quantize(xsrc, m.src_dev, m.Xq, mmq_gt, N, N, T * K, m.cs, m.Xscale);
                                else
                                    mmq::quantize_scatter(xsrc, m.slot_dev, m.src_dev, m.Xq, mmq_gt, N, N, T, (int) K, m.cs);
                            }
                            // each group's rows: absolute bounds (gate/up reads the layer's rows), relative ones (down
                            // reads the group's own quantized H)
                            const size_t n = order.size(), ng = (n + MMQ_GROUP - 1) / MMQ_GROUP;
                            m.bounds_host.resize(n + 1 + ng * (MMQ_GROUP + 1));
                            for (size_t j = 0; j < n; ++j) m.bounds_host[j] = m.off[(size_t) order[j]];
                            m.bounds_host[n] = (int32_t) rows_local;
                            for (size_t g = 0; g < ng; ++g)
                                for (size_t i = 0; i <= MMQ_GROUP; ++i)
                                    m.bounds_host[n + 1 + g * (MMQ_GROUP + 1) + i] =
                                        m.bounds_host[std::min(n, g * MMQ_GROUP + i)] - m.bounds_host[g * MMQ_GROUP];
                            // STRATA_PF_GROUP_SCRATCH: a group whose rows pass the scratch's cap runs as sub-ranges of
                            // its experts, each with its own relative bounds (appended); every expert fits alone
                            m.sub_first.assign(ng, -1);
                            m.sub.clear();
                            if (m.group_cap > 0) {
                                for (size_t g = 0; g < ng; ++g) {
                                    const size_t j0 = g * MMQ_GROUP, j1 = std::min(n, j0 + MMQ_GROUP);
                                    if (m.bounds_host[j1] - m.bounds_host[j0] <= m.group_cap) continue;
                                    m.sub_first[g] = (int32_t) m.sub.size();
                                    for (size_t a = j0; a < j1;) {
                                        size_t b = a + 1;
                                        while (b < j1 && m.bounds_host[b + 1] - m.bounds_host[a] <= m.group_cap) ++b;
                                        const int32_t rel = (int32_t) m.bounds_host.size();
                                        for (size_t i = a; i <= b; ++i) m.bounds_host.push_back(m.bounds_host[i] - m.bounds_host[a]);
                                        m.sub.push_back({(int32_t) a, (int32_t) b, rel});
                                        a = b;
                                    }
                                }
                            }
                            if (m.bounds_host.size() > bounds_ints(m.g->n_expert)) {
                                err = "prefill: group bounds table overflowed";
                                return false;
                            }
                            if (grp_mapped) {
                                int32_t* bh = m.grp_host + 3 * m.grp_tk;
                                std::memcpy(bh, m.bounds_host.data(), m.bounds_host.size() * 4);
                                copy_i32(m.bounds_dev, m.grp_dev + 3 * m.grp_tk, (int64_t) m.bounds_host.size(), m.cs);
                            } else {
                                if (m.up_ring.h2d(m.bounds_dev, m.bounds_host.data(), m.bounds_host.size() * 4, m.cs) != cudaSuccess) {   // #1996
                                    err = "prefill: the group bounds' upload failed";
                                    return false;
                                }
                            }
                            // STRATA_MMQ_WS=1 (moe_ws.hpp, GP100): a layer whose routed experts are ALL resident, on this
                            // GPU alone (no peer, CPU or streamed share), runs gate/up and down as one weight-stationary
                            // launch each, with ONE swiglu_quant over all its rows in between, instead of a gate/up,
                            // swiglu and down MMQ launch per 16-expert group - the same GU, H and Dm bits.  The experts
                            // are read where they lie in the expert cache (offsets from its base).  Only where both
                            // products beat the per-group MMQ at this layer's rows per expert, H can be q8_1 in one pass
                            // (no Hadamard, NVFP4 or FP4 rows; not STRATA_DBG_NAN, which reads H in floats), and not the
                            // fused layout (its Hq holds stream_all_min() - 1 tokens' rows).
                            const bool ws_dbg = dbg_nan;
                            const double ws_u = n > 0 ? (double) rows_local / (double) n : 0.0;
                            if (ws::mode() != 0 && m.xoff_dev != nullptr && m.ws_chunks != nullptr && n > 0 && !ws_dbg &&
                                lay.native && m.cache != nullptr && m.host_res != nullptr && !wmma_l &&
                                !mmq_plan().direct[(size_t) l] && lay.fmt[(size_t) l].up_off == mmq_gub / 2 &&
                                order_peer.empty() && rows_cpu == 0 && rows_local == T * K && !m.fused_bufs && m.group_cap == 0 &&
                                (!stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1]) && !had_gu && !had_d &&
                                !lay.fmt[(size_t) l].tail_off && !mmq::fp4_activations(mmq_gt) &&
                                !mmq::fp4_activations(mmq_dt) && mmq::swiglu_quant_ok(mmq_dt) &&
                                ws::supported(mmq_gt, mmq_dt) && ws::faster(mmq_gt, ws_u) && ws::faster(mmq_dt, ws_u)) {
                                const uint8_t* ip_base = m.cache->device_slot(0);
                                m.xoff_host.assign(n, -1);
                                bool all = true;   // every expert resident
                                uint64_t at = 0;   // their offsets' low bits
                                for (size_t j = 0; j < n && all; ++j) {
                                    const int32_t s = m.host_res[(size_t) l * m.g->n_expert + order[j]];
                                    if (s < 0) { all = false; break; }
                                    m.xoff_host[j] = (int64_t) (m.cache->device_slot(s) - ip_base);
                                    at |= (uint64_t) m.xoff_host[j];
                                }
                                ws_layer = all && ((uint64_t) (uintptr_t) ip_base | at | lay.fmt[(size_t) l].down_off) % ws::kAlign == 0;
                                if (ws_layer) {
                                    static std::atomic<bool> said_ws{false};
                                    if (!said_ws.exchange(true, std::memory_order_relaxed)) {
                                        std::fprintf(stderr, "strata prefill: a resident layer's experts weight-stationary, one "
                                                             "launch per product (STRATA_MMQ_WS=1)\n");
                                    }
                                    // the offsets after the bounds in the mapped table, the chunks after them (16-byte
                                    // aligned); or the host copies through pinned slots
                                    const size_t xo = 3 * m.grp_tk + bounds_ints(m.g->n_expert);
                                    ws::Chunk* ch = nullptr;
                                    if (grp_mapped) {
                                        int32_t* xh = m.grp_host + xo;
                                        std::memcpy(xh, m.xoff_host.data(), n * sizeof(int64_t));
                                        copy_i32((int32_t*) m.xoff_dev, m.grp_dev + xo, (int64_t) (2 * n), m.cs);
                                        ch = (ws::Chunk*) (m.grp_host + (xo + 2 * m.g->n_expert + 3) / 4 * 4);
                                    } else {
                                        m.ws_chunks_host.resize(ws::max_chunks(T * K, m.g->n_expert));
                                        ch = m.ws_chunks_host.data();
                                    }
                                    wl.nchunks = (int64_t) ws::chunks(order.data(), n, m.cnt.data(), m.bounds_host.data(), ch);
                                    if (grp_mapped) {
                                        copy_i32((int32_t*) m.ws_chunks, m.grp_dev + ((int32_t*) ch - m.grp_host), 4 * wl.nchunks, m.cs);
                                    } else if (m.up_ring.h2d(m.xoff_dev, m.xoff_host.data(), n * sizeof(int64_t), m.cs) != cudaSuccess ||
                                               m.up_ring.h2d(m.ws_chunks, ch, (size_t) wl.nchunks * sizeof(ws::Chunk), m.cs) != cudaSuccess) {
                                        err = "prefill: the weight-stationary tables' upload failed";
                                        return false;
                                    }
                                    wl.gu_type = mmq_gt; wl.d_type = mmq_dt; wl.w = ip_base; wl.xoff = m.xoff_dev;
                                    wl.down_off = (int64_t) lay.fmt[(size_t) l].down_off; wl.chunks = m.ws_chunks;
                                    wl.rows = T * K; wl.n = (int) n; wl.xq = m.Xq; wl.gu = m.GU; wl.hq = m.Hq; wl.dm = m.Dm;
                                }
                            }
                        } else if (i8_l) {
                            // (the int8 kernels read the tokens' q8_1 rows through src_dev: no per-row copy at all)
                        } else {
                            gather_rows16(m.mixed_h, m.src_dev, m.Xs, T * K, N, m.cs);
                            // APR: Hadamard-folded gate/up take H (s * x); Xs is this layer's private gathered copy
                            // (rotated in fp16 storage, fp32 arithmetic: see the down projection's note below)
                            if (had_gu) strata::kernels::hadamard_rows_f16(m.Xs, T * K, N, had_block, had_sx, m.cs);
                        }
