// engine/src/prefill/prefill_run_moe_prep.inl - MoE host grouping, CPU-share scheduling, peer partitioning, and resident/tier sort for Prefill::run_impl.
                        // group the (token, k) pairs by expert on the host
                        pt.mark(kPfHostGroup, cs);
                        // (the sync below also orders this layer's writes of slot/src/bounds after the previous
                        // layer's kernels that read them)
                        const bool grp_mapped = m.grp_host != nullptr;
                        int32_t* ids_h = grp_mapped ? m.grp_host : m.ids_host.data();
                        int32_t* slot_h = grp_mapped ? m.grp_host + m.grp_tk : m.slot_host.data();
                        int32_t* src_h = grp_mapped ? m.grp_host + 2 * m.grp_tk : m.src_host.data();
                        if (grp_mapped) {
                            if (direct_ids != 1) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
                        } else if (m.up_ring.d2h_sync(m.ids_host.data(), m.ids, (size_t) T * K * 4, m.cs) != cudaSuccess) {
                            err = "prefill: the routed ids' download failed";   // #1996
                            return false;
                        }
                        bool cpu_maybe = pool_hold.held && !stream_all && m.src != nullptr && !m.cpu_dead &&
                                         lay.native && (!m.pp || run_pf_peer_cpu) && !lay.fmt.empty();
                        // The share's two pinned buffers are small (~50 MB) but are had mid-request, when the host may have
                        // nothing left (0.1.41 report: tight RAM, chats failing).  A buffer that cannot be had ends the share
                        // for this engine - the GPU takes every expert, as with STRATA_PREFILL_CPU_SHARE=0 - instead of
                        // failing the request.
                        auto cpu_share_off = [&](const char* what) {
                            m.cpu_dead = true;
                            cpu_maybe = false;
                            std::fprintf(stderr, "prefill: the CPU share is off for this run: the host could not give %s "
                                                 "(RAM is short); the GPU streams every expert\n", what);
                        };
                        // auto shares only while the layers that share cost less per non-resident expert than their
                        // neighbours that do not.  #1282 (RX 7900 GRE + 5700X3D): every share lost, auto's 0.47 by
                        // 4.5%, the host's issue time per streamed expert rising 107 -> 200 us with the CPU busy -
                        // a cost g / (c + g) cannot see, as both sides are measured with the share on.  The first
                        // eligible layers alternate, without first, until CPU_MIN_RATIOS ratios are in; then the
                        // cheaper arm, and every CPU_PROBE-th layer the other one (a prime: the probes move across
                        // the layers from one chunk to the next), so both stay measured.
                        if (cpu_maybe && run_cpu_share_env < 0.0) {
                            constexpr int64_t CPU_PROBE = 29;
                            constexpr int CPU_MIN_RATIOS = 3;
                            const int64_t i = m.cpu_layers++;
                            cpu_arm = m.cpu_nratio < CPU_MIN_RATIOS ? (i & 1) != 0 : (i % CPU_PROBE == 0) != m.cpu_gate;
                            if (m.cpu_first_l < 0) m.cpu_first_l = l;
                            cpu_cold = l == m.cpu_first_l;
                            if (m.cpu_wall[0] == nullptr) {
                                for (cudaEvent_t& e : m.cpu_wall) {
                                    if (e == nullptr) (void) cudaEventCreate(&e);
                                }
                            }
                            cpu_set = (int) (i & 1);
                            if (m.cpu_wall[2 * cpu_set] != nullptr)
                                (void) cudaEventRecord(m.cpu_wall[2 * cpu_set], m.cs);
                        }
                        if (cpu_maybe && cpu_arm) {
                            const size_t want = (size_t) T * N;
                            if (m.cpu_x_n < want) {
                                cpu_cold = true;
                                if (!grow_host_pinned(m.cpu_x, m.cpu_x_n, want))
                                    cpu_share_off("the activation buffer");
                            }
                            if (cpu_maybe) {
                                if (m.cpu_x_stream != nullptr && m.cpu_x_ready != nullptr && m.cpu_x_done != nullptr) {
                                    if (!pf_copy_ok(cudaEventRecord(m.cpu_x_ready, m.cs), err, "CPU input ready")) return false;
                                    if (!pf_copy_ok(cudaStreamWaitEvent(m.cpu_x_stream, m.cpu_x_ready, 0), err, "CPU input wait")) return false;
                                    if (!pf_copy_ok(cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_x_stream), err, "CPU input side copy")) return false;
                                    if (!pf_copy_ok(cudaEventRecord(m.cpu_x_done, m.cpu_x_stream), err, "CPU input fence")) return false;
                                    cpu_x_async = true;
                                } else {
                                    if (!pf_copy_ok(cudaMemcpyAsync(m.cpu_x, m.mixed, want * sizeof(float), cudaMemcpyDeviceToHost, m.cs), err, "CPU input copy")) return false;
                                }
                            }
                        }
                        // #579: a stall here is the GPU (this layer's attention and router, or the previous layer's
                        // work), not the host: the watchdog's report says so (only its text changes)
                        core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                                          l, p0);
                        const auto ids_sync = cudaStreamSynchronize(m.cs);
                        if (ids_sync != cudaSuccess) {
                            err = direct_ids >= 0 ? "prefill: MoE direct IDs synchronization failed"
                                                  : "prefill: MoE routing synchronization failed";
                            return false;
                        }
                        if (direct_ids >= 0 && kv_compare_chunks)
                            std::fprintf(stderr, "strata prefill: MoE direct IDs mode=%d layer=%lld pos=%lld rows=%lld\n",
                                         direct_ids, (long long) l, (long long) p0, (long long) T);
                        core::progress_at("reading the prompt (batched): layer", l, p0);
                        if (on_routes) on_routes(l, ids_h, T * K);   // 149-prefetch: the RAM policy's prompt seed
                        if (cpu_maybe) {   // the rows buffer, once, at its largest (an expert takes at most MAXT tokens' rows)
                            const size_t cap = (size_t) std::min<int64_t>(T * K, (int64_t) strata::kernels::cpu::MAXT * m.g->n_expert) * N;
                            if (!grow_host_pinned(m.cpu_rows, m.cpu_rows_n, cap))
                                cpu_share_off("the rows buffer");
                        }
                        if (m.cpu_pend) {   // the measured share: the last CPU-sharing layer's GPU time is final now
                            m.cpu_pend = false;
                            float g_ms = 0;
                            if (m.pend_n_cpu > 0 && m.pend_n_gpu > 0 && m.cpu_ev[0] != nullptr && m.cpu_ev[1] != nullptr &&
                                cudaEventElapsedTime(&g_ms, m.cpu_ev[0], m.cpu_ev[1]) == cudaSuccess) {
                                constexpr double a = 0.25;
                                const double c = m.pend_cpu_ms / (double) m.pend_n_cpu, g = g_ms / (double) m.pend_n_gpu;
                                m.cpu_c_ms = m.cpu_c_ms > 0 ? m.cpu_c_ms + a * (c - m.cpu_c_ms) : c;
                                m.cpu_g_ms = m.cpu_g_ms > 0 ? m.cpu_g_ms + a * (g - m.cpu_g_ms) : g;
                                const double denom = m.cpu_c_ms + m.cpu_g_ms;
                                if (denom > 0.0 && std::isfinite(denom)) {
                                    m.cpu_share_now = std::clamp(m.cpu_g_ms / denom, 0.05, 0.9);
                                    stats_.cpu_share_balanced = m.cpu_share_now;
                                    ++stats_.cpu_share_readings;
                                }
                            }
                        }
                        if (m.pend_wall) {   // the last eligible layer's wall, and its ratio to the one before it
                            float w_ms = 0;
                            if (m.pend_wall_n > 0 && m.cpu_wall[2 * m.pend_set] != nullptr &&
                                m.cpu_wall[2 * m.pend_set + 1] != nullptr &&
                                cudaEventElapsedTime(&w_ms, m.cpu_wall[2 * m.pend_set], m.cpu_wall[2 * m.pend_set + 1]) == cudaSuccess) {
                                const double w = w_ms / (double) m.pend_wall_n;
                                if (m.last_arm != 0 && m.last_arm != m.pend_wall && m.pend_l > m.last_l && w > 0.0 && m.last_w > 0.0) {   // same chunk
                                    std::rotate(m.cpu_ratio, m.cpu_ratio + 1, m.cpu_ratio + Impl::CPU_RATIOS);
                                    m.cpu_ratio[Impl::CPU_RATIOS - 1] = m.pend_wall == 2 ? w / m.last_w : m.last_w / w;
                                    m.cpu_nratio = std::min(m.cpu_nratio + 1, Impl::CPU_RATIOS);
                                    double v[Impl::CPU_RATIOS];
                                    std::copy(m.cpu_ratio + Impl::CPU_RATIOS - m.cpu_nratio, m.cpu_ratio + Impl::CPU_RATIOS, v);
                                    std::nth_element(v, v + m.cpu_nratio / 2, v + m.cpu_nratio);   // even: the upper one
                                    m.cpu_gate = v[m.cpu_nratio / 2] < 1.0;
                                }
                                // debug: STRATA_DBG_CPU_GATE=1 prints each reading and what the next layers do
                                if (run_dbg_cpu_gate)
                                    std::fprintf(stderr, "cpu gate: layer %d %s, %lld non-resident, %.2f ms (%.4f a expert) -> %s\n",
                                                 m.pend_l, m.pend_wall == 2 ? "shared" : "not shared", (long long) m.pend_wall_n,
                                                 w_ms, w, m.cpu_gate ? "share" : "do not share");
                                m.last_arm = m.pend_wall;
                                m.last_l = m.pend_l;
                                m.last_w = w;
                            }
                            m.pend_wall = 0;
                        }
                        pt.fold();
                        if (pe.on && m.pp != nullptr) {   // the peer's marks so far are done: the primary waited for its last rows
                            int pd = 0; const bool have_pd = cudaGetDevice(&pd) == cudaSuccess; if (cudaSetDevice(pe.dev) == cudaSuccess) { (void) cudaStreamSynchronize(m.pp->s); pe.fold(); } if (have_pd) (void) cudaSetDevice(pd);
                        }
                        if (defer_shared) {
                            pt.mark(kPfRouter, cs);   // keep the existing router+shared timing attribution
                            if (!shared_expert()) return false;
                            pt.mark(kPfHostGroup, cs);
                        }
                        std::fill(m.cnt.begin(), m.cnt.end(), 0);
                        const auto* ids8 = reinterpret_cast<const uint8_t*>(ids_h);
                        if (byte_ids) {
                            // All byte values are legal in the 256-expert roster.
                            for (int64_t i = 0; i < T * K; ++i) ++m.cnt[ids8[i]];
                        } else for (int64_t i = 0; i < T * K; ++i) {
                            const int32_t e = ids_h[(size_t) i];
                            if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
                            ++m.cnt[(size_t) e];
                        }
                        // STRATA_PREFILL_ROUTED_STREAM: this layer's routing to the issuer (it drops the unrouted entries
                        // it has not issued yet; the walk below gives every unrouted entry back without reading it)
                        if (rs_on) rs_gate.publish(l, m.cnt.data());
                        const bool pre_mmq = use_mmq;
                        const bool pre_peer_i8 = m.pp && m.pp->compact && m.pp->fr_xq != nullptr && m.pp->i8_rec != nullptr &&
                                                 !fused_l && peer_layer_i8_ok(l);
                        const bool pre_peer = pre_mmq || pre_peer_i8;
                        // STRATA_PF_PEER_CPU: an expert the peer computes below (streamed to it, or held by it) is not
                        // the CPU's to take, nor one the primary would stream
                        auto peer_takes = [&](int32_t e) -> bool {
                            if (!m.pp || !pre_peer) return false;
                            const size_t i = (size_t) l * m.g->n_expert + e;
                            if (!m.pp->ps_flag.empty() && m.pp->ps_flag[i]) return true;
                            return m.pp->peer != nullptr && m.pp->peer->has(l, e);
                        };
                        if (cpu_maybe) {
                            cand.clear();   // (tokens, expert)
                            int64_t nstream = 0;
                            const int share_nt = run_cpu_share_nt;
                            const double share_env = run_cpu_share_env;
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0))
                                    continue;
                                if (peer_takes(e)) continue;
                                ++nstream;
                                // a blob the CPU reads from RAM: page-locked, or any other that is not assembled into a
                                // short-lived buffer (the arena's unpinned part, the mapped experts.bin's pages)
                                if (c <= share_nt && (m.src->pinned(l, e) || !m.src->transient(l, e)))
                                    cand.emplace_back(c, e);
                            }
                            const double share = share_env >= 0.0 ? share_env : cpu_arm ? m.cpu_share_now : 0.0;
                            const size_t take = std::min(cand.size(), (size_t) std::llround(share * (double) nstream));
                            if (take) std::sort(cand.begin(), cand.end());
                            n_stream = nstream;
                            // The CPU thread touches no ExpertSource (its blob() counts reads without a lock, and its
                            // calls race with this thread's own blob_stable()/pinned() ones): the pointers are taken
                            // here, and an expert without a stable blob stays on the GPU.
                            for (size_t i = 0; i < cand.size() && n_cpu < (int64_t) take; ++i) {
                                const int32_t e = cand[i].second;
                                if (rows_cpu + cand[i].first > kShareRowsMax) break;   // (only a wide group, STRATA_PREFILL_CPU_SHARE_NT, gets near it)
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (b == nullptr) continue;
                                if (on_cpu.empty()) {
                                    on_cpu.assign((size_t) m.g->n_expert, 0);
                                    cpu_blob.assign((size_t) m.g->n_expert, nullptr);
                                }
                                on_cpu[(size_t) e] = 1;
                                cpu_blob[(size_t) e] = b;
                                rows_cpu += cand[i].first;
                                ++n_cpu;
                            }
                        }
                        // multi-GPU: the rows of the experts the peer computes go last, as one block [peer_at, T*K)
                        on_peer.clear();
                        int64_t rows_local = T * K, rows_peer = 0;
                        if (m.pp && pre_peer) {
                            on_peer.assign((size_t) m.g->n_expert, 0);
                            for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                const int32_t c = m.cnt[(size_t) e];
                                if (c > 0 && !m.pp->ps_flag.empty() && m.pp->ps_flag[(size_t) l * m.g->n_expert + e]) {   // peer-streamed
                                    on_peer[(size_t) e] = 2;
                                    rows_peer += c;
                                    continue;
                                }
                                if (c == 0 || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) ||
                                    !m.pp->peer || !m.pp->peer->has(l, e))
                                    continue;
                                if (rows_peer + c > m.pp->cap_rows) { ++m.pp->over_cap; continue; }
                                on_peer[(size_t) e] = 1;
                                rows_peer += c;
                            }
                            rows_local = T * K - rows_peer;
                        }
                        // STRATA_PF_PEER_CPU: beside the peer the CPU's block goes before the peer's, which stays the tail
                        // (its combine takes every row from back_at on); alone, last as before
                        const bool tier_sort = run_mmq_tier_sort;
                        const bool cpu_mid = !on_peer.empty() && !on_cpu.empty();
                        order_peer_res.clear();
                        if (tier_sort && pre_peer && !on_peer.empty()) {
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if (m.cnt[(size_t) e] > 0 && on_peer[(size_t) e] == 1) order_peer_res.push_back(e);
                            std::sort(order_peer_res.begin(), order_peer_res.end(), [&](int32_t a, int32_t b) {
                                if (m.cnt[(size_t) a] != m.cnt[(size_t) b]) return m.cnt[(size_t) a] < m.cnt[(size_t) b];
                                return a < b;
                            });
                        }
                        {
                            int32_t r = 0;
                            for (int32_t e = 0; e < m.g->n_expert; ++e)
                                if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                    m.off[(size_t) e] = r;
                                    r += m.cnt[(size_t) e];
                                }
                            for (int32_t e = 0; e < m.g->n_expert && cpu_mid; ++e)   // the CPU's block, before the peer's
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            // the peer's rows in order_peer's order (peer-held, then peer-streamed): its groups need them contiguous
                            if (!order_peer_res.empty()) {
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 1 && m.cnt[(size_t) e] == 0) m.off[(size_t) e] = r;
                                for (int32_t e : order_peer_res) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                                for (int32_t e = 0; e < m.g->n_expert; ++e)
                                    if (on_peer[(size_t) e] == 2) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            } else {
                                for (int kind = 1; kind <= 2 && !on_peer.empty(); ++kind)
                                    for (int32_t e = 0; e < m.g->n_expert; ++e)
                                        if (on_peer[(size_t) e] == kind) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            }
                            for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty() && !cpu_mid; ++e)   // the CPU's block, last
                                if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
                            m.off[(size_t) m.g->n_expert] = r;
                            rows_local -= rows_cpu;
                        }
                        cpu_at = cpu_mid ? rows_local : T * K - rows_cpu;              // the CPU's first row
                        const int64_t peer_at = cpu_mid ? rows_local + rows_cpu : rows_local;       // the peer's first row
                        // the experts, in id order: resident ones from VRAM, the others through the staging ring
                        order.clear();
                        order_peer.clear();
                        if (!order_peer_res.empty()) order_peer = order_peer_res;
                        for (int32_t e = 0; e < m.g->n_expert; ++e)
                            if (m.cnt[(size_t) e] > 0 && (on_peer.empty() || on_peer[(size_t) e] != 2) &&
                                (on_cpu.empty() || !on_cpu[(size_t) e])) {
                                if (!on_peer.empty() && on_peer[(size_t) e]) {
                                    if (order_peer_res.empty()) order_peer.push_back(e);
                                } else {
                                    order.push_back(e);
                                }
                            }
                        for (int32_t e = 0; e < m.g->n_expert && !on_peer.empty(); ++e)   // the peer-streamed ones last:
                            if (on_peer[(size_t) e] == 2) order_peer.push_back(e);        // their copies get the most time
                        // Aurora (STRATA_MMQ_RESIDENT_SORT_NE=1, opt-in) and GPUOS tiered sort (STRATA_MMQ_TIER_SORT=1,
                        // opt-in): MMQ groups take experts partitioned by readiness tier (VRAM resident -> pinned RAM ->
                        // unpinned/file stager) and sorted by row count within each tier, so each 16-expert group's
                        // max_rows (its padded tile rows) is close to its experts' own while ready tiers launch before
                        // host-staged ones; slot/src/off are rebuilt coherently before the upload, and the routed ids,
                        // weights and within-expert row order stay as they are.
                        // STRATA_MMQ_GROUP_SORT=1 (opt-in, exact): the same order for the full groups only, where each
                        // tile is one block's whole K (MmqPlan::group_sort); the partial group keeps its ID order and bits.
                        // STRATA_MMQ_RESIDENT_SORT_NE=1 / STRATA_MMQ_TIER_SORT=1 take precedence (sorting the partial group too).
                        const bool sort_all = run_mmq_resident_sort || tier_sort;
                        const bool sort_full = !sort_all && use_mmq && mmq_plan().group_sort[(size_t) l] &&
                                               order.size() >= (size_t) MMQ_GROUP;
                        const int32_t* layer_res = m.host_res && m.cache ? m.host_res + (size_t) l * m.g->n_expert : nullptr;
                        if (detail::mmq_resident_sort_eligible(tier_sort || ((sort_all || sort_full) && on_peer.empty()), use_mmq, lay.native,
                                m.cache != nullptr, layer_res, m.g->n_expert, stream_all,
                                !stream_all || seq_start[(size_t) l] == seq_start[(size_t) l + 1], tier_sort)) {
                            layer_pin.clear();
                            if (tier_sort && !stream_all && m.src != nullptr) {
                                layer_pin.assign((size_t) m.g->n_expert, 0);
                                for (int32_t e : order)
                                    if (!layer_res || layer_res[(size_t) e] < 0)
                                        layer_pin[(size_t) e] = m.src->pinned(l, e) ? 1 : 0;
                            }
                            detail::mmq_resident_sort_order(T * K, m.cnt, m.off, order,
                                                            detail::mmq_resident_sort_span(order.size(), MMQ_GROUP, sort_full),
                                                            tier_sort ? layer_res : nullptr,
                                                            layer_pin.empty() ? nullptr : layer_pin.data());
                        }
                        // A mapped, single-GPU permutation needs no host inverse. Peer
                        // and CPU paths consume src_h directly; leave both tables intact.
                        int inverse = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                        if (run_moe_inverse >= 0 && !run_moe_copy_pair && !run_dbg_feat_path && !run_dbg_route_ovr_path &&
                            m.slot_dev && m.src_dev &&
                            moe_inverse_eligible(T, (int64_t) m.grp_tk, (int) m.g->n_expert, (int) K, moe_metadata_gfx1101(),
                                                 grp_mapped && m.grp_dev, m.pp != nullptr, rows_cpu != 0))
                            inverse = run_moe_inverse;
                        if (inverse == 1) {
                            if (byte_ids) detail::mmq_scatter_slots(ids8, (int32_t) (T * K), m.off, fill, slot_h);
                            else detail::mmq_scatter_slots(ids_h, (int32_t) (T * K), m.off, fill, slot_h);
                            expand_moe_slots(m.slot_dev, m.src_dev, m.grp_dev + m.grp_tk, (int32_t) (T * K), m.cs);
                        }
                        if (inverse >= 0 && kv_compare_chunks)
                            std::fprintf(stderr, "strata prefill: MoE slot inverse mode=%d layer=%lld pos=%lld rows=%lld slot_bits=%d\n",
                                         inverse, (long long) l, (long long) p0, (long long) T,
                                         inverse && moe_slot16(T * K) ? 16 : 32);
#endif
                        if (inverse != 1) {
                            if (byte_ids) detail::mmq_scatter_rows(ids8, T, (int32_t) K, m.off, fill, slot_h, src_h);
                            else detail::mmq_scatter_rows(ids_h, T, (int32_t) K, m.off, fill, slot_h, src_h);
                        }
                        if (grp_mapped && inverse != 1) {
                            int pair = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                            if ((size_t) (T * K) <= m.grp_tk)
                                pair = copy_i32_pair(run_moe_copy_pair, m.slot_dev, m.grp_dev + m.grp_tk,
                                                     m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
#endif
                            if (pair != 1) {
                                copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
                                copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
                            }
                            if (pair >= 0 && kv_compare_chunks)
                                std::fprintf(stderr, "strata prefill: MoE group copy pair mode=%d layer=%lld pos=%lld rows=%lld\n",
                                             pair, (long long) l, (long long) p0, (long long) T);
                        } else if (!grp_mapped) {
                            if (m.up_ring.h2d(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess ||   // #1996
                                m.up_ring.h2d(m.src_dev, m.src_host.data(), (size_t) T * K * 4, m.cs) != cudaSuccess) {
                                err = "prefill: the routing tables' upload failed";
                                return false;
                            }
                        }
                        // Diagnostics: STRATA_DUMP_MOE_INPUT=path, STRATA_DUMP_MOE_LAYER=l - the first chunk's MoE input
                        // of layer l ({T, N, K} int64, T x N floats, T x K expert ids) for testing products on real rows
                        const char* dump_moe = run_dump_moe;
                        static bool dumped_moe = false;
                        // STRATA_DUMP_MOE_LAYER=all (research): every layer of the process's first chunk, layer l into <path>.L<l> (the layers come in order; the second chunk and later
                        // requests are not dumped)
                        const bool dump_all = run_dump_moe_all;
                        const int dump_moe_idx = run_dump_moe_idx;
                        static int dump_next = 0;
                        const bool dump_this = dump_moe != nullptr && (dump_all ? l == dump_next
                                                                               : (!dumped_moe && l == dump_moe_idx));
                        if (dump_this) {
                            dumped_moe = true;
                            if (dump_all) ++dump_next;
                            std::vector<float> x((size_t) (T * N));
                            if (cudaMemcpyAsync(x.data(), m.mixed, x.size() * sizeof(float), cudaMemcpyDeviceToHost, m.cs) == cudaSuccess &&
                                cudaStreamSynchronize(m.cs) == cudaSuccess) {
                                const std::string dump_path = dump_all ? std::string(dump_moe) + ".L" + std::to_string(l) : std::string(dump_moe);
                                if (std::FILE* f = std::fopen(dump_path.c_str(), "wb")) {
                                    const int64_t hdr[3] = {(int64_t) T, (int64_t) N, (int64_t) K};
                                    bool wr_ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                                                 std::fwrite(x.data(), sizeof(float), x.size(), f) == x.size();
                                    if (wr_ok) {
                                        if (byte_ids) {
                                            std::vector<int32_t> ids32((size_t) (T * K));
                                            for (size_t j = 0; j < ids32.size(); ++j) ids32[j] = (int32_t) ids8[j];
                                            wr_ok = std::fwrite(ids32.data(), sizeof(int32_t), ids32.size(), f) == ids32.size();
                                        } else {
                                            wr_ok = std::fwrite(ids_h, sizeof(int32_t), (size_t) (T * K), f) == (size_t) (T * K);
                                        }
                                    }
                                    (void) wr_ok;
                                    (void) std::fclose(f);
                                }
                            }
                        }
                        n_order = order.size();
                        // set_cpu_pool: the CPU's experts on a thread while this one streams and runs the GPU's; their
                        // unweighted rows land in Dm's row order, so the combine weights them as any other row
                        if (rows_cpu > 0) {
                            const size_t want = (size_t) rows_cpu * N;
                            if (m.cpu_rows_n < want) {
                                cpu_cold = true;
                                const size_t cap_rows = (size_t) rows_cpu * 2;   // headroom: few reallocations
                                if (!grow_host_pinned_cap(m.cpu_rows, m.cpu_rows_n, want, cap_rows * N, false)) {
                                    err = "prefill: cannot allocate the CPU experts' rows";
                                    return false;
                                }
                            }
                            // this fork (NVFP4): row_sd 1 for the CPU's rows, which carry s_down already - sized on its
                            // own, as the rows buffer is now taken once at its largest above (0.1.42)
                            if (m.cpu_ones_n < (size_t) rows_cpu) {
                                const size_t n1 = std::max<size_t>((size_t) rows_cpu * 2, m.cpu_rows_n / N);
                                if (!grow_host_pinned_cap(m.cpu_ones, m.cpu_ones_n, (size_t) rows_cpu, n1, false)) {
                                    err = "prefill: cannot allocate the CPU experts' row scales";
                                    return false;
                                }
                                std::fill(m.cpu_ones, m.cpu_ones + n1, 1.0f);
                            }
                            const int64_t r0c = cpu_at;
                            const strata::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
                            if (run_cpu_share_env < 0.0) {
                                if (m.cpu_ev[0] == nullptr) (void) cudaEventCreate(&m.cpu_ev[0]);
                                if (m.cpu_ev[1] == nullptr) (void) cudaEventCreate(&m.cpu_ev[1]);
                                if (m.cpu_ev[0] != nullptr) (void) cudaEventRecord(m.cpu_ev[0], m.cs);
                            }
                            cpu_fut = std::async(std::launch::async, [&m, &on_cpu, &cpu_blob, &cf, &cpu_ms, src_h, l, T, r0c, cpu_x_async, this]() -> bool {
                                const auto t0 = std::chrono::steady_clock::now();
                                constexpr size_t AB = strata::kernels::cpu::kNativeActBytes;
                                // a Q2_0 layer (gate/up on the pool's Q2_0 kernels): ActQ activations, as decode's
                                const bool q2 = strata::kernels::cpu::q2_native_kernels(cf.gu_type);
                                if (q2 && m.cpu_actq.size() < (size_t) T) m.cpu_actq.resize((size_t) T);
                                if (!q2 && m.cpu_nact.size() < (size_t) T * AB) m.cpu_nact.resize((size_t) T * AB);
                                std::vector<char> need((size_t) T, 0);
                                std::vector<int32_t> need_toks;
                                need_toks.reserve((size_t) T);
                                for (int32_t e = 0; e < m.g->n_expert; ++e)   // the tokens the CPU's experts read
                                    if (on_cpu[(size_t) e])
                                        for (int32_t r = 0; r < m.cnt[(size_t) e]; ++r) {
                                            const int32_t tok = src_h[(size_t) m.off[(size_t) e] + (size_t) r];
                                            if (!need[(size_t) tok]) { need[(size_t) tok] = 1; need_toks.push_back(tok); }
                                        }
                                if (cpu_x_async) {
                                    if (m.device >= 0 && cudaSetDevice(m.device) != cudaSuccess) return false;
                                    if (cudaEventSynchronize(m.cpu_x_done) != cudaSuccess) return false;
                                }
                                const int n_need = (int) need_toks.size();
                                if (n_need >= 64 && cpu_pool_->workers() > 1) {
                                    constexpr int kTokChunk = 32;
                                    const int n_tasks = (n_need + kTokChunk - 1) / kTokChunk;
                                    struct QuantCtx {
                                        const int32_t* toks;
                                        int n_need;
                                        bool q2;
                                        const strata::kernels::cpu::NativeFmt* cf;
                                        const float* cpu_x;
                                        strata::kernels::cpu::ActQ* actq;
                                        uint8_t* nact;
                                    } qctx{need_toks.data(), n_need, q2, &cf, m.cpu_x,
                                           q2 ? m.cpu_actq.data() : nullptr,
                                           q2 ? nullptr : m.cpu_nact.data()};
                                    cpu_pool_->run_range(n_tasks, [](void* vp, int tidx) {
                                        const auto* c = static_cast<const QuantCtx*>(vp);
                                        const int i0 = tidx * kTokChunk;
                                        const int i1 = std::min(c->n_need, i0 + kTokChunk);
                                        for (int i = i0; i < i1; ++i) {
                                            const int64_t t = c->toks[i];
                                            if (c->q2)
                                                strata::kernels::cpu::act_quant_any(c->cpu_x + (size_t) t * N, (int) N, c->actq[(size_t) t]);
                                            else
                                                strata::kernels::cpu::native_quant_act(*c->cf, c->cpu_x + (size_t) t * N,
                                                                                       c->nact + (size_t) t * AB);
                                        }
                                    }, &qctx);
                                } else {
                                    for (int i = 0; i < n_need; ++i) {
                                        const int64_t t = need_toks[i];
                                        if (q2)
                                            strata::kernels::cpu::act_quant_any(m.cpu_x + (size_t) t * N, (int) N, m.cpu_actq[(size_t) t]);
                                        else
                                            strata::kernels::cpu::native_quant_act(cf, m.cpu_x + (size_t) t * N,
                                                                                   m.cpu_nact.data() + (size_t) t * AB);
                                    }
                                }
                                m.cpu_jobs.clear();
                                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                                    if (!on_cpu[(size_t) e]) continue;
                                    // an expert of more than MAXT tokens (STRATA_PREFILL_CPU_SHARE_NT): jobs of MAXT tokens that share its blob; each token's row is the same bits whatever its job
                                    for (int r0j = 0; r0j < m.cnt[(size_t) e]; r0j += strata::kernels::cpu::MAXT) {
                                        strata::kernels::cpu::ExpertJobMulti j;
                                        j.blob = cpu_blob[(size_t) e];
                                        j.nt = std::min<int>(strata::kernels::cpu::MAXT, m.cnt[(size_t) e] - r0j);
                                        for (int r = 0; r < j.nt; ++r) {
                                            const int64_t p = (int64_t) m.off[(size_t) e] + r0j + r;
                                            if (q2) j.act[r] = &m.cpu_actq[(size_t) src_h[(size_t) p]];
                                            else j.nact[r] = m.cpu_nact.data() + (size_t) src_h[(size_t) p] * AB;
                                            j.out[r] = m.cpu_rows + (size_t) (p - r0c) * N;
                                        }
                                        m.cpu_jobs.push_back(j);
                                    }
                                }
                                cpu_pool_->run_split_multi_native(cf, m.cpu_jobs.data(), (int) m.cpu_jobs.size());
                                cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                                return true;
                            });
                        }
