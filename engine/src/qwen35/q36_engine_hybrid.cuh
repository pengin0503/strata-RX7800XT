// Included by q36_engine.cu inside struct Engine.
// Hybrid & graph execution (supports both RX 7800 XT gfx1101 HIP and CUDA sm_86+).
    // ---- the hybrid mode
    const Layer& layer_at(int li) const { return li < (int) m->layers.size() ? m->layers[(size_t) li] : m->mtp; }

    bool stream_all = false;
    /// A streamed forward over the state indices `seq`: the first two layers' experts start copying now.
    void stream_begin(const std::vector<int>& seq) {
        stream_seq = seq;
        stream_pos = 0;
        stream_all = q36_env_flag("STRATA_Q36_STREAM_ALL");   // hoisted per forward pass (dynamic, zero static const)
        for (int i = 0; i < 2 && i < (int) seq.size(); ++i) stream_kick(i);
    }
    void stream_kick(int i) {   // the i-th layer of the sequence into staging buffer i & 1, after its last reader
        const int b = i & 1;
        const Layer& L = layer_at(stream_seq[(size_t) i]);
        CK(cudaStreamWaitEvent(cst, ev_used[b], 0));
        // the experts with a VRAM slot come from it (device to device, at VRAM speed), only the others over PCIe; runs
        // of consecutive experts from the same source in one copy each.  STRATA_Q36_STREAM_ALL=1: the whole layer from
        // host memory (the first version: PCIe-bound)
        const bool all = stream_all;
        const int ne = (int) m->g.n_expert;
        const Hy& H = hy[(size_t) stream_seq[(size_t) i]];
        // fewer than half the experts resident: one whole-layer H2D copy beats many small fragmented transfers
        if (all || 2 * L.n_slots < ne) {
            CK(cudaMemcpyAsync(stage[b], L.hblobs, L.stride * (size_t) ne, cudaMemcpyHostToDevice, cst));
        } else {
            for (int x = 0; x < ne;) {
                const bool dev = H.slot_of[(size_t) x] >= 0;
                int y = x + 1;
                if (dev)   // consecutive slots holding consecutive experts
                    while (y < ne && H.slot_of[(size_t) y] == H.slot_of[(size_t) y - 1] + 1) ++y;
                else
                    while (y < ne && H.slot_of[(size_t) y] < 0) ++y;
                const size_t n = (size_t) (y - x) * L.stride;
                if (dev)
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.blobs + (size_t) H.slot_of[(size_t) x] * L.stride,
                                       n, cudaMemcpyDeviceToDevice, cst));
                else
                    CK(cudaMemcpyAsync(stage[b] + (size_t) x * L.stride, L.hblobs + (size_t) x * L.stride, n,
                                       cudaMemcpyHostToDevice, cst));
                x = y;
            }
        }
        CK(cudaEventRecord(ev_copy[b], cst));
    }
    const uint8_t* stream_take(int li) {
        if (stream_pos >= (int) stream_seq.size() || stream_seq[(size_t) stream_pos] != li) {
            std::fprintf(stderr, "strata-q36: the expert stream is out of step (layer %d)\n", li);
            std::exit(1);
        }
        const int b = stream_pos & 1;
        CK(cudaStreamWaitEvent(st, ev_copy[b], 0));
        return stage[b];
    }
    void stream_done() {
        const int b = stream_pos & 1;
        CK(cudaEventRecord(ev_used[b], st));
        if (stream_pos + 2 < (int) stream_seq.size()) stream_kick(stream_pos + 2);
        ++stream_pos;
    }

    /// The GPU half of a hybrid MoE: the routing to the host, the resident experts' entries grouped and run.
    void moe_hybrid_gpu(const Layer& L, size_t li, int T) {
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int64_t n_ent = (int64_t) T * Kp;
        cudaStream_t copy_st = cst ? cst : st;
        if (cst) {
            CK(cudaEventRecord(ev_route_ready, st));
            CK(cudaStreamWaitEvent(cst, ev_route_ready, 0));
        }
        CK(cudaMemcpyAsync(h_ids, ids, (size_t) n_ent * 4, cudaMemcpyDeviceToHost, copy_st));
        CK(cudaMemcpyAsync(h_h, h, (size_t) T * N * 4, cudaMemcpyDeviceToHost, copy_st));
        CK(cudaEventRecord(ev_route, copy_st));
        group_entries(L, hy[li].slot_of_d, T);
        if (!xq_post) quant(h, N, T, xq);   // the experts' and the shared expert's input
        K::native_expert_grouped(L.L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                 std::min<int64_t>(n_ent, g.n_expert), n_ent, xq, escr, eparts, st);
    }
    /// --peer-device, the batch path (S3): the entries whose expert lives on the second card are computed there.
    /// kind[] says who takes each entry of the batch - 0 card 0's slot, 1 the CPU pool, 2 the second card.  A card-0
    /// slot always wins, so no entry is computed twice and a peer-resident expert is never re-staged from host RAM;
    /// a peer miss is kind 1 and falls through to the pool unchanged.  The peer's entries are grouped per expert, the
    /// tables go up, and the same kernels card 0 runs (card 0's q8_1 activation image + native_expert_grouped) write
    /// their rows into the pinned rows the pool fills.  Returns the entries it took (0: the pool keeps all of them).
    int peer_share(size_t li, int T) {
        PeerTier& P = peer;
        if (P.comp == nullptr || li >= m->layers.size() || li >= P.slot_of.size()) return 0;
        // S4: a prompt chunk never comes here.  Its rows exceed hybrid_t, so `hy_rows` in layer() keeps it on the prompt
        // path (card 0, every expert staged once); the tier's tables are sized for a batch of hybrid_t rows and its work
        // would be a second copy of the same rows.  The check is here so a future caller cannot hand it one.
        if (T > hybrid_t) {
            if (peer_prompt_refusals++ == 0)
#if defined(STRATA_USE_HIP)
                std::fprintf(stderr, "strata-q36: a prompt chunk (%d rows, layer %zu) was offered to the tier on HIP%d: "
                             "kept on card 0 (the tier serves decode only)\n", T, li, P.device);
#else
                std::fprintf(stderr, "strata-q36: a prompt chunk (%d rows, layer %zu) was offered to the tier on CUDA%d: "
                             "kept on card 0 (the tier serves decode only)\n", T, li, P.device);
#endif
            return 0;
        }
        const auto& g = m->g;
        const int Kp = (int) m->top_k;
        const int64_t ne = (int64_t) g.n_expert;
        const int n_ent = T * Kp;
        if ((int64_t) n_ent > P.cap_ent) return 0;
        const Layer& L = m->layers[li];
        // the rotation's sign vectors and the 4-bit slot form are card 0's: those layers keep the pool for every entry
        if (L.L.had_block != 0 || L.L.gu_nib) return 0;
        const std::vector<int>& slot0 = hy[li].slot_of;
        const bool vs_c0 = peer_vs_c0_step;        // hoisted per-forward STRATA_Q36_PEER_VS_C0
        const auto t_launch = Clock::now();   // S7: the host's own share of a launch (grouping, copies, kernels)
        h_kind.resize((size_t) n_ent);
        std::vector<int>& ent = peer_ent;
        ent.clear();
        long long miss = 0;
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (x < 0 || (size_t) x >= slot0.size()) {
                h_kind[(size_t) e] = 0;
                continue;
            }
            const int8_t k = slot0[(size_t) x] >= 0 ? (vs_c0 && P.has((int) li, x) ? 2 : 0) : (P.has((int) li, x) ? 2 : 1);
            h_kind[(size_t) e] = k;
            if (k == 2) ent.push_back(e);
            else if (k == 1) ++miss;   // no slot on either card: the CPU pool's row
        }
        tier_misses += miss;
        const int n_peer = (int) ent.size();
        if (n_peer == 0) {
            tier_launch_ms += ms_since(t_launch);
            return 0;
        }
        // the kernel reads a group's entries as a run of [grp_start[g], grp_start[g + 1]): sort by expert, keep the
        // batch's entry order inside each expert (a stable sort, so the rows land where the entries were)
        std::stable_sort(ent.begin(), ent.end(), [&](int a, int b) { return h_ids[a] < h_ids[b]; });
        uint8_t* const tabH = (uint8_t*) P.tab_h;
        int32_t* const gsH = (int32_t*) (tabH + P.off_gs);
        int32_t* const edH = (int32_t*) (tabH + P.off_ed);
        int32_t* const etH = (int32_t*) (tabH + P.off_et);
        unsigned long long* const gpH = (unsigned long long*) (tabH + P.off_gp);
        int ng = 0;
        for (int i = 0; i < n_peer;) {
            const int x = h_ids[ent[(size_t) i]];
            gsH[ng] = i;
            gpH[ng] = (unsigned long long) (uintptr_t) P.slot_ptr((int) li, x);   // the expert's blob on that card
            ++ng;
            while (i < n_peer && h_ids[ent[(size_t) i]] == x) {
                edH[i] = ent[(size_t) i];        // the entry's own row of cpu_out: the graph's row for that entry
                etH[i] = ent[(size_t) i] / Kp;   // and the token whose activation it reads
                ++i;
            }
        }
        gsH[ng] = n_peer;
        ((int32_t*) tabH)[0] = ng;
        // Wait via ROCr HSA signal instead of busy-polling hipEventQuery (avoids burning a CPU core and mutex contention).
        CK(cudaEventSynchronize(P.ev_xq));
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        CK(cudaSetDevice(P.device));
        CK(cudaMemcpyAsync(P.tab, P.tab_h, P.off_et + 4 * (size_t) n_peer, cudaMemcpyHostToDevice, P.comp));
        CK(cudaMemcpyAsync((uint8_t*) P.tab + P.off_gp, tabH + P.off_gp, 8 * (size_t) ng, cudaMemcpyHostToDevice, P.comp));
        {
            const size_t xb = P.xq_bytes * (size_t) T;
            if (P.xq_peer_copy) {
                if (cudaMemcpyPeerAsync(P.xq, P.device, xq, prev, xb, P.comp) != cudaSuccess) {
                    (void) cudaGetLastError();
                    P.xq_peer_copy = false;
                }
            }
            if (!P.xq_peer_copy) {   // these cards cannot copy to each other: the image goes through the host
                CK(cudaSetDevice(prev));
                CK(cudaMemcpyAsync(P.xq_stage, xq, xb, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaSetDevice(P.device));
                CK(cudaMemcpyAsync(P.xq, P.xq_stage, xb, cudaMemcpyHostToDevice, P.comp));
            }
        }
        K::native_expert_grouped(L.L, (const unsigned long long*) ((uint8_t*) P.tab + P.off_gp),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_gs),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ng),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_ed),
                                 (const int32_t*) ((uint8_t*) P.tab + P.off_et), std::min<int64_t>(n_peer, ne),
                                 n_peer, P.xq, P.escr, cpu_out, P.comp);
        CK(cudaEventRecord(P.ev_done, P.comp));
        CK(cudaSetDevice(prev));
        P.entries += n_peer;
        ++P.launches;
        // S7: the launch's bill - the activation image and the tables across PCIe, the rows back, and the expert-blob
        // bytes card 1 read for them out of its own VRAM
        tier_hits += n_peer;
        tier_in += (unsigned long long) P.xq_bytes * (unsigned long long) T + (unsigned long long) P.off_et +
                   4 * (unsigned long long) n_peer + 8 * (unsigned long long) ng;
        tier_out += (unsigned long long) n_peer * (unsigned long long) g.n_embd * 4;
        tier_blob += (unsigned long long) ng * (unsigned long long) L.L.bytes;
        tier_launch_ms += ms_since(t_launch);
        return n_peer;
    }
    /// The CPU half: the entries without a slot on either card (ggml-cpu's arithmetic for the layer's formats), their
    /// rows uploaded and merged into the entries' rows.  The second card's entries are launched first and land in the
    /// same pinned rows, so this side is unchanged: it skips them and the upload waits on the peer's event.
    void moe_hybrid_cpu(size_t li, int T) {
#if defined(STRATA_Q36_CPU_POOL)
        namespace C = strata::kernels::cpu;
        const auto& g = m->g;
        const int N = (int) g.n_embd, Kp = (int) m->top_k;
        const int n_ent = T * Kp;
        Hy& H = hy[li];
        const Layer& L = layer_at((int) li);
        // HSA signal wait instead of busy-polling hipEventQuery (preserves CPU cores for the MoE worker pool).
        CK(cudaEventSynchronize(ev_route));
        const auto t0 = Clock::now();
        // --peer-device (S3): the second card's share of this layer, launched before the pool so the two run side by
        // side; ev_xq is card 0's promise that xq holds this layer's image.
        const bool peer_on = peer.comp != nullptr && li < m->layers.size();
        if (peer_on) CK(cudaEventRecord(peer.ev_xq, st));
        const int n_peer = peer_on ? peer_share(li, T) : 0;
        // the missed entries per expert (up to MAXT tokens per job)
        if (T <= 0) return;
        jobs.clear();
        hy_quantized.assign((size_t) T, 0);
        if (hy_open_slot.size() < (size_t) g.n_expert) hy_open_slot.assign((size_t) g.n_expert, -1);
        for (int tx : hy_open_touched) {
            if (tx >= 0 && (size_t) tx < hy_open_slot.size()) hy_open_slot[(size_t) tx] = -1;
        }
        hy_open_touched.clear();
        struct HySlotResetGuard {
            std::vector<int>& slot;
            std::vector<int>& touched;
            ~HySlotResetGuard() {
                for (int tx : touched) {
                    if (tx >= 0 && (size_t) tx < slot.size()) slot[(size_t) tx] = -1;
                }
                touched.clear();
            }
        } hy_slot_guard{hy_open_slot, hy_open_touched};
        int n_cpu = 0;
        const bool defer = rows_deferred && li < m->layers.size();
        if (defer) {
            if (row_ids.size() < m->layers.size()) row_ids.resize(m->layers.size());
            row_ids[li].assign(h_ids, h_ids + n_ent);
        }
        for (int e = 0; e < n_ent; ++e) {
            const int x = h_ids[e];
            if (x < 0 || x >= (int) g.n_expert || (size_t) x >= H.slot_of.size() || (size_t) x >= H.score.size()) {
                h_miss[e] = 0;
                continue;
            }
            if (!defer) H.score[(size_t) x] += 1.0;
            // Only read h_kind when peer_share populated it (n_peer > 0); otherwise fall back cleanly to card-0/CPU split.
            const int8_t k = n_peer > 0 ? h_kind[(size_t) e] : (int8_t) (H.slot_of[(size_t) x] < 0 ? 1 : 0);
            h_miss[e] = k != 0;
            if (k == 0) continue;
            if (k == 2 && cpu_chk == nullptr) continue;   // the second card computes this entry's row
            if (k != 2) ++n_cpu;
            const int t = e / Kp;
            if (!hy_quantized[(size_t) t]) {
                C::native_quant_act(H.fmt, h_h + (size_t) t * N, acts + (size_t) t * C::kNativeActBytes);
                hy_quantized[(size_t) t] = 1;
            }
            int slot_j = hy_open_slot[(size_t) x];
            if (slot_j < 0 || jobs[(size_t) slot_j].nt == C::MAXT) {
                if (slot_j < 0) hy_open_touched.push_back(x);
                C::ExpertJobMulti j;
                j.blob = L.hblobs + (size_t) x * L.stride;
                slot_j = (int) jobs.size();
                jobs.push_back(j);
                hy_open_slot[(size_t) x] = slot_j;
            }
            C::ExpertJobMulti& j = jobs[(size_t) slot_j];
            j.nact[j.nt] = acts + (size_t) t * C::kNativeActBytes;
            j.out[j.nt] = (k == 2 ? cpu_chk : cpu_out) + (size_t) e * N;
            ++j.nt;
        }
        hy_cpu += n_cpu;
        hy_gpu += n_ent - n_cpu - n_peer;
        if (!jobs.empty()) pool->run_split_multi_native(H.fmt, jobs.data(), (int) jobs.size());
        hy_cpu_ms += ms_since(t0);
        if (n_peer > 0) {   // S7: this is the host blocked on card 1 (the rows it writes into cpu_out)
            const auto w0 = Clock::now();
            CK(cudaEventSynchronize(peer.ev_done));   // the upload below reads the peer's rows
            tier_wait_ms += ms_since(w0);
        }
        if (n_cpu == 0 && n_peer == 0) return;
        cudaStream_t copy_st = cst ? cst : st;
        CK(cudaMemcpyAsync(ecpu, cpu_out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, copy_st));
        CK(cudaMemcpyAsync(d_miss, h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, copy_st));
        if (cst) {
            CK(cudaEventRecord(ev_cpu_up, cst));
            CK(cudaStreamWaitEvent(st, ev_cpu_up, 0));
        }
        k_merge_cpu<<<n_ent, kThreads, 0, st>>>(eparts, ecpu, d_miss, N);
        if (n_peer > 0 && cpu_chk != nullptr) {
            const bool vs_c0 = peer_vs_c0_step;
            int bad = 0, n_cmp = 0;
            if (vs_c0) {
                // STRATA_Q36_PEER_VS_C0: the rows both cards computed, the peer's against card 0's, bit for bit
                CK(cudaMemcpyAsync(cpu_chk, eparts, (size_t) n_ent * N * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaStreamSynchronize(st));
            }
            for (int e = 0; e < n_ent; ++e) {
                const int xe = h_ids[e];
                if (xe < 0 || (size_t) xe >= H.slot_of.size()) continue;
                if (h_kind[(size_t) e] != 2 || (vs_c0 && H.slot_of[(size_t) xe] < 0)) continue;
                ++n_cmp;
                const float* pa = cpu_out + (size_t) e * N;
                const float* pb = cpu_chk + (size_t) e * N;
                bool diff = false;
                for (int i = 0; i < N; ++i)
                    if (pa[i] != pb[i]) { diff = true; chk_max = std::max(chk_max, (double) std::fabs(pa[i] - pb[i])); }
                if (diff) ++bad;
            }
            chk_rows += n_cmp;
            chk_bad += bad;
            static int shown = 0;
            if (bad != 0 || shown < 8) {
                std::fprintf(stderr, "strata-q36: peer rows L%zu: %d entries%s, %d differ (max %.3g); total %lld of %lld "
                             "rows\n", li, n_cmp, vs_c0 ? " on both cards" : "", bad, chk_max, chk_bad, chk_rows);
                ++shown;
            }
        }
#else
        (void) li;
        (void) T;
#endif
    }

    /// The slots to the experts the routing used most (the counts halved each time): at most max_swaps replacements
    /// over all layers, between forwards (the copies are on the engine's stream).
    /// The routing counts as an STRP v1 profile (what tools/make_profile.py writes and --expert-profile reads):
    /// every (layer, expert) pair, most counted first, the untouched ones last. Written atomically at each rebalance.
    void dump_expert_profile() {
        if (dump_profile.empty() || !m) return;
        const int64_t ne = (int64_t) m->g.n_expert;
        const size_t nl = m->layers.size();
        std::vector<std::pair<double, std::pair<uint16_t, uint16_t>>> pairs;
        pairs.reserve(nl * (size_t) ne);
        for (size_t li = 0; li < nl; ++li)
            for (int64_t x = 0; x < ne; ++x) {
                const double sc = li < hy.size() && (size_t) x < hy[li].score.size() ? hy[li].score[(size_t) x] : 0.0;
                pairs.push_back({sc, {(uint16_t) li, (uint16_t) x}});
            }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        uint32_t slot_total = 0;
        for (const auto& H : hy) slot_total += (uint32_t) H.exp_in_slot.size();
        const std::string tmp = dump_profile + ".partial";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "strata-q36: cannot write %s\n", tmp.c_str()); return; }
        const char magic[4] = {'S', 'T', 'R', 'P'};
        const uint32_t hdr[5] = {1u, (uint32_t) nl, (uint32_t) ne, slot_total, (uint32_t) pairs.size()};
        bool write_ok = (std::fwrite(magic, 1, 4, f) == 4) &&
                        (std::fwrite(hdr, sizeof(uint32_t), 5, f) == 5);
        for (const auto& pr : pairs) {
            if (!write_ok) break;
            const uint16_t e[2] = {pr.second.first, pr.second.second};
            write_ok = (std::fwrite(e, sizeof(uint16_t), 2, f) == 2);
        }
        if (std::ferror(f)) write_ok = false;
        if (std::fclose(f) != 0) write_ok = false;
        if (!write_ok) {
            std::remove(tmp.c_str());
            std::fprintf(stderr, "strata-q36: write failed for %s\n", tmp.c_str());
            return;
        }
        if (std::rename(tmp.c_str(), dump_profile.c_str()) != 0)
            std::fprintf(stderr, "strata-q36: cannot rename %s\n", tmp.c_str());
    }

    void rebalance(int max_swaps) {
        const bool off = q36_env_flag("STRATA_Q36_FIXED_SLOTS");   // the slots as placed (tests)
        if (!m->hybrid || off || warming) return;
        const int64_t ne = m->g.n_expert;
        int left = max_swaps;
        dump_expert_profile();
        for (size_t li = 0; li < hy.size() && left > 0; ++li) {
            Hy& H = hy[li];
            const Layer& L = layer_at((int) li);
            const int S = L.n_slots;
            if (S <= 0 || S >= ne) continue;
            std::vector<int> order((size_t) ne);
            for (int x = 0; x < ne; ++x) order[(size_t) x] = x;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return H.score[(size_t) a] > H.score[(size_t) b]; });
            // residents outside the top S, lowest score first: the slots to give away
            std::vector<int> victims;
            victims.reserve((size_t) S);
            for (int s = 0; s < S; ++s) victims.push_back(s);
            std::sort(victims.begin(), victims.end(), [&](int a, int b) {
                return H.score[(size_t) H.exp_in_slot[(size_t) a]] < H.score[(size_t) H.exp_in_slot[(size_t) b]];
            });
            size_t vi = 0;
            bool changed = false;
            for (int i = 0; i < S && left > 0; ++i) {
                const int x = order[(size_t) i];
                if (H.slot_of[(size_t) x] >= 0) continue;
                // S6: an expert the tier already holds is on a GPU anyway, and a second copy would keep a tier slot the
                // pool then never asks for (a card-0 slot wins the entry), so the tier keeps its claim
                if (peer.comp != nullptr && peer.has((int) li, x)) continue;
                while (vi < victims.size()) {
                    const int s = victims[vi];
                    const int y = H.exp_in_slot[(size_t) s];
                    if (H.score[(size_t) y] >= H.score[(size_t) x]) { vi = victims.size(); break; }
                    // y must not be in the top S itself
                    ++vi;
                    H.slot_of[(size_t) y] = -1;
                    H.slot_of[(size_t) x] = s;
                    H.exp_in_slot[(size_t) s] = x;
                    CK(cudaMemcpyAsync(L.blobs + (size_t) s * L.stride, L.hblobs + (size_t) x * L.stride, L.L.bytes,
                                       cudaMemcpyHostToDevice, st));
                    --left;
                    ++hy_swaps;
                    changed = true;
                    break;
                }
                if (vi >= victims.size()) break;
            }
            if (changed)
                CK(cudaMemcpyAsync(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice, st));
            for (double& v : H.score) v *= 0.5;
        }
        CK(cudaStreamSynchronize(st));   // slot_of's host copy is pageable: the upload is done before it changes
    }

    /// S6 --peer-device: the tier follows the conversation the way card 0's slots do.  Same ledger, no new accounting:
    /// `hy[li].score` (routing counts, halved by rebalance()).  At each boundary the most-routed experts that NEITHER
    /// card holds take the slots of the tier's least-counted residents of that layer, up to --peer-swaps per layer; a
    /// swap is one blob copy from the pinned host arena into that slot of the peer's arena, at that layer's own stride,
    /// so a layer only ever trades with itself and its slots keep their blob size.  The copy is issued on the peer's
    /// stream, behind its own launches, and only from after_rows(): between forwards, never inside a verify window or a
    /// decode step.  Nothing on card 0 moves; `slot_of` is host state that the next peer_share() reads, and the peer has
    /// no device slot table, so there is nothing else to publish.  STRATA_Q36_PEER_FIXED: the tier as the profile left it.
    void peer_rebalance(int max_swaps) {
        PeerTier& P = peer;
        if (m == nullptr || !m->hybrid) return;
        if (P.comp == nullptr || P.arena == nullptr || P.slots <= 0 || P.slot_of.size() < m->layers.size()) return;
        if (q36_env_flag("STRATA_Q36_PEER_FIXED") || warming || rows_deferred) return;
        const int per_layer = std::max(0, q36_env_int("STRATA_Q36_PEER_SWAPS", 4));
        const long long mib_cap = (long long) std::max(0, q36_env_int("STRATA_Q36_PEER_SWAP_MIB", 512)) << 20;
        const int per = std::min(max_swaps, per_layer);
        if (per <= 0) return;
        long long budget = mib_cap;
        const bool show = !q36_env_flag("STRATA_Q36_PEER_SWAP_QUIET");   // one line per swap
        const int64_t ne = m->g.n_expert;
        int prev = 0;
        if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
        if (cudaSetDevice(P.device) != cudaSuccess) { (void) cudaGetLastError(); return; }
        int swaps = 0;
        int layers_touched = 0;
        for (size_t li = 0; li < m->layers.size(); ++li) {
            const Layer& L = m->layers[li];
            if (li >= hy.size()) break;
            const Hy& H = hy[li];
            std::vector<int>& so = P.slot_of[li];
            std::vector<int>& es = P.exp_in_slot[li];
            const int S = (int) es.size();
            if (S <= 0 || so.size() != (size_t) ne) continue;
            // the most-routed experts neither card holds, most counted first (the ones the conversation keeps wanting
            // and that no GPU has a blob of)
            std::vector<int> cand;
            cand.reserve((size_t) ne);
            for (int64_t x = 0; x < ne; ++x)
                if (so[(size_t) x] < 0 && H.slot_of[(size_t) x] < 0 && H.score[(size_t) x] > 0.0)
                    cand.push_back((int) x);
            if (cand.empty()) continue;
            std::sort(cand.begin(), cand.end(), [&](int a, int b) {
                return H.score[(size_t) a] != H.score[(size_t) b] ? H.score[(size_t) a] > H.score[(size_t) b] : a < b;
            });
            // this layer's least-counted residents, lowest first: the slots to give away
            std::vector<int> vic((size_t) S);
            for (int s = 0; s < S; ++s) vic[(size_t) s] = s;
            std::sort(vic.begin(), vic.end(), [&](int a, int b) {
                const double sa = H.score[(size_t) es[(size_t) a]], sb = H.score[(size_t) es[(size_t) b]];
                return sa != sb ? sa < sb : a < b;
            });
            size_t vi = 0;
            int mine = 0;
            for (size_t ci = 0; ci < cand.size() && mine < per && vi < vic.size(); ++ci) {
                const int x = cand[ci];
                const int s = vic[vi];
                const int y = es[(size_t) s];
                if (H.score[(size_t) y] >= H.score[(size_t) x]) break;   // nothing left in this layer worth moving
                ++vi;
                so[(size_t) y] = -1;
                so[(size_t) x] = s;
                es[(size_t) s] = x;
                CK(cudaMemcpyAsync(P.arena + P.off[li] + (size_t) s * P.stride[li],
                                   L.hblobs + (size_t) x * L.stride, L.L.bytes, cudaMemcpyHostToDevice, P.comp));
                budget -= (long long) L.L.bytes;
                ++mine;
                ++swaps;
                ++P.swaps;
                P.swap_bytes += (long long) L.L.bytes;
                if (show)
                    std::fprintf(stderr, "strata-q36: peer swap L%zu: expert %d into slot %d, expert %d out "
                                 "(counts %.1f vs %.1f)\n", li, x, s, y, H.score[(size_t) x], H.score[(size_t) y]);
            }
            if (mine > 0) ++layers_touched;
            if (budget <= 0) break;
        }
        CK(cudaSetDevice(prev));
        if (swaps > 0) {
            const long long n = tier_hits + tier_misses;
            std::fprintf(stderr, "strata-q36: peer tier: %d swap(s) over %d layer(s) at position %lld, %.1f MiB copied, "
                         "%lld in all; hits so far %lld of %lld entries (%.1f%%)\n", swaps, layers_touched, (long long) pos,
                         (double) P.swap_bytes / (double) (1 << 20), P.swaps, tier_hits, n,
                         n ? 100.0 * (double) tier_hits / (double) n : 0.0);
        }
    }

    void shrink_att(size_t floats) {
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(att_s));
        CK(cudaFree(att_p16));
        kAttScoreFloats = floats;
        att_s = dalloc(kAttScoreFloats);
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
    }
    void reset_graphs() {
        for (GSet& gset : gsets) {
            for (cudaGraphExec_t* g : {&gset.g1, &gset.gm1})
                if (*g) { CK(cudaGraphExecDestroy(*g)); *g = nullptr; }
            for (auto& g : gset.gv)
                if (g) { CK(cudaGraphExecDestroy(g)); g = nullptr; }
        }
        for (auto& kv : row_graphs)
            if (kv.second) CK(cudaGraphExecDestroy(kv.second));
        row_graphs.clear();
        graph_sig_set = false;
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        const bool cur_no_ext = q36_env_flag("STRATA_Q36_NO_EXT");
        const uint64_t cur_sig = (cur_no_ext ? 1ULL : 0ULL) | (static_cast<uint64_t>(static_cast<uint32_t>(draft_n)) << 1u);
        if (graph_sig_set && graph_sig != cur_sig) {
            CK(cudaStreamSynchronize(st));
            reset_graphs();
        }
        graph_sig = cur_sig;
        graph_sig_set = true;
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            try {
                body();
            } catch (...) {
                (void) cudaStreamEndCapture(st, &graph);
                if (graph != nullptr) (void) cudaGraphDestroy(graph);
                throw;
            }
            const cudaError_t ec = cudaStreamEndCapture(st, &graph);
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
            constexpr cudaError_t null_graph = hipErrorUnknown;
#else
            constexpr cudaError_t null_graph = cudaErrorUnknown;
#endif
            const cudaError_t ei = (ec != cudaSuccess) ? ec : (graph != nullptr ? cudaGraphInstantiate(&gx, graph, 0) : null_graph);
            if (graph != nullptr) (void) cudaGraphDestroy(graph);
            if (ei != cudaSuccess) {
                gx = nullptr;
                if (strata::core::volta_forever_active()) {
                    (void) cudaGetLastError();
                    std::fprintf(stderr, "strata-q36: CUDA Graph instantiate returned %s under volta-forever "
                                         "(sm_70 512-thread graph limit); running stream launches\n",
                                 cudaGetErrorString(ei));
                    use_graph = false;
                    body();
                    return;
                }
                CK(ei);
            }
        }
        CK(cudaGraphLaunch(gx, st));
    }
