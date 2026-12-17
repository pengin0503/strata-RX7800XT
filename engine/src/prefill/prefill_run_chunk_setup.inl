// engine/src/prefill/prefill_run_chunk_setup.inl - Per-chunk setup, embedding/PLE staging, and KV prefetch lambdas for Prefill::run_impl.
        T = chunk_len_at(c0);
        if (should_stop && should_stop()) { err = "cancelled"; return false; }
        // the first stage: end the run before this chunk (every chunk before it is handed on; the caller's drain
        // waits for the later stages to read them)
        if (c0 > 0 && hand_in_ == nullptr && !remote_consumer && stop_at_chunk && stop_at_chunk()) {
            stopped_at_ = c0;
            break;
        }
        if (run_trace) {
            static const Clock::time_point t0 = Clock::now();   // process-wide (C++11 thread-safe init across stages)
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::fprintf(stderr, "strata trace: prompt chunk %lld of %lld stage [%lld,%lld) %.1f ms\n", (long long) c0,
                         (long long) n, (long long) stage_lb_, (long long) stage_le_, ms);
            std::fflush(stderr);
        }
        const int64_t p0 = pos0 + c0;
        // A fused layout carved with a tail (relayout's `tail`, loan_rules.hpp) holds MMQ's rows for that many tokens of a
        // chunk below the stream floor: a longer one would overrun GU / H / Xq / Hq (an illegal access, or a hang).  The
        // lend sizes the tail from the segment, so this is the clean error for anything that drifts from it.
        if (m.fused_bufs && T < stream_all_min() && T > tail_room()) {
            err = "prefill: a chunk of " + std::to_string((long long) T) + " tokens below the stream floor does not fit the fused layout's tail of " +
                  std::to_string((long long) tail_room()) + " tokens";
            return false;
        }
        // STRATA_KVA: this chunk is approximated in the layers at and after the split when its last position is
        // before the request's full-computation suffix; a chunk in the suffix runs the ordinary path everywhere.
        const bool kva_approx = kva_run && (p0 + T <= kva_frontier);
        if (kva_approx) {
            kva_positions += T;
            ++kva_chunks;
            kva_floor_ = p0 + T;   // the chunks are a prefix of the run: this is the first position with real rows
        }
        core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);   // #251
#if defined(STRATA_HAVE_DFLASH2)
        // DFlash2 prompt taps: the rows of this chunk at positions >= tap_first_ (the drafter looks back one window)
        const int64_t tap_t0 = tap_dev_ != nullptr && !tap_local_.empty() ? std::min<int64_t>(T, std::max<int64_t>(0, tap_first_ - p0)) : T;
        const int64_t tap_rows = T - tap_t0;
        if (tap_rows > tap_cap_) { err = "prefill: the DFlash2 tap staging is smaller than the chunk's tapped rows"; return false; }
#else
        const int64_t tap_t0 = 0, tap_rows = 0;
#endif
#if defined(STRATA_USE_HIP)
        // The actual prompt or final tail need not equal --prefill; memoize per-run so identical-T chunks skip lookups.
        if (T != last_warm_T && N == 2048 && g.n_head == 16 && g.n_head_kv == 2 && g.n_ff_shexp == 512) {
            m.gemm.warm_swift_hipblaslt(T);
            last_warm_T = T;
        }
#endif
        ++stats_.chunks;
        pt.mark(kPfStart, cs);
        const auto tsetup = Clock::now();
        // ---- embeddings, broadcast to the four streams - or, in a later stage of a layer split, the rows the
        // previous stage handed on
#if defined(STRATA_MIXED_SPLIT)
        if (remote_consumer) {
            const int64_t cap = remote_cap_ > 0 ? std::min(m.T, remote_cap_) : m.T;
            if (!mixed_prefill_span(0, T, cap)) {
                err = "prefill: Swift mixed-stage chunk exceeds the local or shared buffers";
                return false;
            }
            const bool last = T == n - c0;
            int64_t next_n = 0;
            if (!last && !stop_at_chunk && remote_cap_ > 0 && run_mixed_pf_ahead) {
                const int64_t floor = m.fused_bufs ? stream_all_min() : 0;
                const int64_t tail = m.fused_bufs ? tail_room() : 0;
                next_n = mixed_prefill_next_rows(c0, T, n, cap, floor, tail, chunk_len_at);
            }
            // PfWait returns only after the front's D2H is complete. Any
            // read ahead must use the other slot; our H2D must finish before
            // this iteration lets the producer reuse the present slot.
            const float* rows = remote_fill_(tokens + c0, T, p0, last, next_n, err);
            if (!rows) {
                if (err.empty()) err = "prefill: Swift mixed-stage producer returned no rows";
                return false;
            }
            if (T > 0 && (!pf_copy_ok(cudaMemcpyAsync(m.R, rows, size_t(T) * kMixedPrefillRowBytes,
                                            cudaMemcpyHostToDevice, m.cs), err, "mixed prefill H2D") ||
                !pf_copy_ok(cudaStreamSynchronize(m.cs), err, "mixed prefill H2D fence"))) return false;
            if (kv_compare_chunks)
                std::fprintf(stderr, "strata prefill: Swift mixed hand-off input pos=%lld rows=%lld bytes=%zu\n",
                             (long long) p0, (long long) T, size_t(T) * kMixedPrefillRowBytes);
        } else
#endif
        if (hand_in_ != nullptr && hand_ev_ != nullptr && hand_pieces_ > 0) {
            // STRATA_HANDOFF_PIPE: each piece's upload waits on the GPU for its download on the stage before.  The
            // stage before split the chunk it handed on (n rows); one chunk here is all of it, otherwise (a smaller
            // chunk here) every piece is waited for before the one copy.
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            const bool whole = c0 == 0 && T == n;
            bool ok = true;
            for (int i = 0; ok && i < hand_pieces_; ++i) {
                int64_t r0 = 0, nr = 0;
                handoff_piece(n, hand_pieces_, i, r0, nr);
                ok = cudaStreamWaitEvent(m.cs, ev[i], 0) == cudaSuccess;
                if (ok && whole && nr > 0)
                    ok = cudaMemcpyAsync(m.R + (size_t) r0 * D, hand_in_ + (size_t) r0 * D, (size_t) nr * D * 4,
                                         cudaMemcpyHostToDevice, m.cs) == cudaSuccess;
            }
            if (ok && !whole && T > 0)
                ok = cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice,
                                     m.cs) == cudaSuccess;
            if (!ok) {
                err = std::string("prefill: the layer split's hand-off upload failed (STRATA_HANDOFF_PIPE): ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ == m.R && hand_ev_ != nullptr) {
            // Async NVLink P2P stage hand-off: wait on the previous stage's copy event on the GPU stream
            const auto* ev = static_cast<const cudaEvent_t*>(hand_ev_);
            if (cudaStreamWaitEvent(m.cs, *ev, 0) != cudaSuccess) {
                err = std::string("prefill: the layer split's P2P hand-off wait failed: ") +
                      cudaGetErrorString(cudaGetLastError());
                return false;
            }
        } else if (hand_in_ != nullptr && hand_in_ != m.R && T > 0) {
            if (cudaMemcpyAsync(m.R, hand_in_ + (size_t) c0 * D, (size_t) T * D * 4, cudaMemcpyHostToDevice, m.cs) !=
                cudaSuccess) {
                err = "prefill: the layer split's hand-off upload failed";
                return false;
            }
        }
        // C-4: the whole chunk's rows in one gather (the same per-element arithmetic as the per-token path, so the
        // same bits); a chunk with picture rows, or a token outside the table, takes the per-token path
        bool batched = false, embed_residual = false;
        const bool embed_local = hand_in_ == nullptr && !remote_consumer;
        if (!try_batched_embed_gather(m, g, tokens, c0, T, p0, embd_rows, embed_local, m.cs, batched,
                                       embed_residual, swift_embed, err))
            return false;
        for (int64_t t = 0; embed_local && !batched && t < T;) {
            const float* row = embd_rows ? embd_rows[p0 + t] : nullptr;
            if (row) {
                // #1996: the picture's rows live in the caller's (pageable) memory.  A run of consecutive rows is
                // gathered into one pinned slot and goes up as one copy; the slot is guarded by its event.
                const int64_t row_bytes = N * 4, run_max = row_bytes > 0 ? std::max<int64_t>(1, (4 << 20) / row_bytes) : 1;
                int64_t t1 = t + 1;
                while (t1 < T && t1 - t < run_max && embd_rows[p0 + t1]) ++t1;
                void* stage = m.up_ring.acquire((size_t) ((t1 - t) * row_bytes));
                cudaError_t e = cudaSuccess;
                if (stage != nullptr) {
                    for (int64_t r = t; r < t1; ++r)
                        std::memcpy((char*) stage + (size_t) ((r - t) * row_bytes), embd_rows[p0 + r], (size_t) row_bytes);
                    e = m.up_ring.submit(m.emb + t * N, stage, (size_t) ((t1 - t) * row_bytes), m.cs);
                } else {   // no pinned RAM: row by row from the caller's memory, each waited for
                    for (int64_t r = t; r < t1 && e == cudaSuccess; ++r)
                        e = core::PinnedRing::direct(m.emb + r * N, embd_rows[p0 + r], (size_t) row_bytes, m.cs);
                }
                if (e != cudaSuccess) {
                    err = "prefill: the image embedding upload failed";
                    return false;
                }
                t = t1;
            } else {
                if (!core::embed_row(*m.wt, g, tokens[c0 + t], m.emb + t * N, m.cs, err)) return false;
                ++t;
            }
        }
        if (embed_local && !embed_residual) gr_broadcast(m.emb, m.R, T, m.cs);
        // ---- the PLE rows of the whole chunk, one batched SSD request on a thread (see ple_gather).  A later chunk's
        // were read ahead during the previous chunk; the first chunk's are read beside layer 0 - they are needed from
        // layer 1 on, and gathering them here first left the GPU idle for the whole read (~0.4 s of a 32K prompt)
        if (ple_on && !ple_next.valid())
            ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c0, T, b = ple_buf] {
                strata::aux_cpus::pin_current_thread();
                return ple_gather(c0, T, b, ple_next_err);
            });
        bool ple_pending = ple_on;
        bool ple_uploaded = false;
        bool ple_used_side = false;
        bool ple_used_side_generic = false;
        bool ple_q8_chunk = false, ple_early = false;
        size_t ple_upload_bytes = 0, ple_chunk_groups = 0;
        long long ple_host_wait_us = 0;
        // T4-4: two-phase async PLE H2D upload. When the gather thread has already finished before layer 0 (always
        // true for chunks >= 1 in multi-chunk 16K-192K prefills, and for chunk 0 when STRATA_PLE_PREISSUE finishes
        // during setup), kick the pinned H2D DMA on m.ple_copy BEFORE layer 0 without blocking m.cs; then ple_land()
        // at layer 1 only waits on m.ple_copied[ple_buf] right before run_ple_block and launches the next gather.
        auto ple_start_upload = [&](bool wait_gather) -> bool {
            if (!ple_on || ple_uploaded) return true;
            const bool can_side_now = m.ple_copy != nullptr && m.ple_raw_free != nullptr &&
                                      m.ple_pageable[ple_buf].empty() &&
                                      (ple_copy_generic || (run_ple_compact && m.ple_raw_dev != nullptr));
            if (!wait_gather) {
                if (!can_side_now || !ple_next.valid() ||
                    ple_next.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
                    return true;
            }
            const auto wait_start = ple_probe ? Clock::now() : Clock::time_point{};
            if (!ple_next.get()) {
                err = ple_next_err;
                return false;
            }
            if (ple_probe)
                ple_host_wait_us = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - wait_start).count();
            ple_early = !wait_gather;
            // Snapshot the layout now: ple_land starts the next gather and rotates ple_buf before projection.
            ple_q8_chunk = ple_packed[ple_buf];
            ple_chunk_groups = ple_slot_groups[ple_buf];
            if (ple_chunk_groups && (!ple_q8_chunk || !ple_group_transfer ||
                                     !strata::kernels::ple_q8_groups::valid(T, ple_chunk_groups))) {
                err = "prefill: invalid PLE group upload layout";
                return false;
            }
            ple_upload_bytes = ple_chunk_groups ? strata::kernels::ple_q8_groups::payload(T, ple_chunk_groups)
                                 : (size_t) T * (ple_q8_chunk ? strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES_Q8_0
                                             : m.ple_compact[ple_buf] ? strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES
                                                                      : N * sizeof(float));
            const bool ple_side_compact = m.ple_compact[ple_buf] && m.ple_copy != nullptr && m.ple_raw_free != nullptr;
            const bool ple_side_generic = !m.ple_compact[ple_buf] && ple_copy_generic &&
                                          m.ple_copy != nullptr && m.ple_raw_free != nullptr &&
                                          m.ple_pageable[ple_buf].empty();
            const bool ple_side = ple_side_compact || ple_side_generic;
            const cudaStream_t ple_up = ple_side ? m.ple_copy : m.cs;
            if (ple_side) ple_drain.active = true;
            if ((ple_side && cudaStreamWaitEvent(m.ple_copy, m.ple_raw_free, 0) != cudaSuccess) ||
                (ple_upload_bytes > 0 &&
                 (m.ple_compact[ple_buf]
                      ? cudaMemcpyAsync(m.ple_raw_dev, m.ple_emb_host[ple_buf], ple_upload_bytes, cudaMemcpyHostToDevice, ple_up)
                      : m.ple_pageable[ple_buf].empty()
                      ? cudaMemcpyAsync(m.ple_emb, m.ple_emb_host[ple_buf], ple_upload_bytes, cudaMemcpyHostToDevice, ple_up)
                      : m.up_ring.h2d(m.ple_emb, m.ple_emb_host[ple_buf], ple_upload_bytes, m.cs)) !=
                     cudaSuccess) ||
                cudaEventRecord(m.ple_copied[ple_buf], ple_up) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            ple_uploaded = true;
            ple_used_side = ple_side;
            ple_used_side_generic = ple_side_generic;
            return true;
        };
        if (ple_on && !ple_start_upload(false)) return false;
        // the chunk's rows onto the device just before layer 1 reads them, and the next chunk's gather started
        auto ple_land = [&]() -> bool {
            if (!ple_pending) return true;
            const auto tp = Clock::now();
            if (!ple_start_upload(true)) return false;
            ple_pending = false;
            if (ple_used_side && cudaStreamWaitEvent(m.cs, m.ple_copied[ple_buf], 0) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (m.ple_compact[ple_buf]) {
                strata::kernels::ple_iq4nl_dequant(m.ple_raw_dev, T * strata::kernels::PLE_N_HEADS, m.ple_emb, m.cs);
                if (ple_used_side && cudaEventRecord(m.ple_raw_free, m.cs) != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }
            if (c0 + T < n) {
                // the other buffer's upload (a chunk ago) is done before the SSD thread refills it
                const cudaError_t pq = cudaEventQuery(m.ple_copied[ple_buf ^ 1]);
                if (pq == cudaErrorNotReady) {
                    if (cudaEventSynchronize(m.ple_copied[ple_buf ^ 1]) != cudaSuccess) {
                        err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                } else if (pq != cudaSuccess) {
                    err = std::string("prefill: the PLE rows' upload failed: ") + cudaGetErrorString(pq);
                    return false;
                }
                const int64_t c1 = c0 + T;
                const int64_t T1 = chunk_len_at(c1);
                ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, c1, T1, b = ple_buf ^ 1] {
                    strata::aux_cpus::pin_current_thread();
                    return ple_gather(c1, T1, b, ple_next_err);
                });
            }
            ple_buf ^= 1;
            stats_.ms_ple += ms_since(tp);
            return true;
        };
        if (tokens != nullptr && T > 0) {
            if (T >= 2) {
                prev[0] = (int32_t) tokens[c0 + T - 2];
                prev[1] = (int32_t) tokens[c0 + T - 1];
            } else {
                prev[0] = prev[1];
                prev[1] = (int32_t) tokens[c0];
            }
        }
        // ---- the QSA step records of every position in the chunk (skipped when this stage has no QSA layers)
        int64_t dense_qsa_prefix = 0;
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11) && defined(__linux__)
        // Explicit 0/1 probes use the same WMMA variant in both arms.
        // Unset, fully dense, non-Swift, split and diagnostic runs retain
        // the existing path. The Shelf gate already checked the device.
        const int suffix_mode = run_qsa_suffix_mode;
        int64_t query_dead = 0;
#endif
        if (stage_has_qsa && T > 0) {
            fill_prefill_qsa_steps(m.steps_host.data(), p0, T, s, strata::kernels::qsa_step_fill);
            dense_qsa_prefix = run_dense_qsa_elide
                    ? qsa_dense_batches(m.score_slab, m.steps_host.data(), T, m.cap) : 0;
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11) && defined(__linux__)
            query_dead = suffix_mode >= 0 && !kva_run && !kva.capture && !m.f16_io && !m.mixed_bf_lo &&
                    N == 2048 && kIdxQHeads == 4 && kIdxK == 128 && m.cap == 2051 && !run_cold_trace
                ? qsa_query_dead_rows(T, dense_qsa_prefix) : 0;
#endif
            if (!m.steps_up.upload(m.steps_dev, m.steps_host.data(), (size_t) T * strata::kernels::kStepCount, m.cs)) {
                err = "prefill: the QSA step records' upload failed";
                return false;
            }
        }

        int64_t qsa_index = stage_qsa_index0, gdn_index = stage_gdn_index0;
        int64_t kv_pending = -1;
        auto kv_prefetch_after = [&](int64_t layer, int64_t ordinal) -> bool {
            if (!kv_prefetch || p0 <= 0) return true;
            if (kv_pending >= 0) return true;   // one staging pool: the pending prefetch has not been consumed yet
            for (int64_t l = layer; l < LE; ++l) {
                if (!core::is_qsa_layer(g, l)) continue;
                const core::QsaState& state = ss.qsa_states[ordinal];
                if (state.kv_mode != 1 || !terminal.needs_prefix(l, p0, s.page_size)) { ++ordinal; continue; }
                // Reuse one KV pool only after its last attention reader completes. The next layer's
                // [0, p0) host prefix is immutable throughout this chunk; its new rows are appended later.
                if (cudaEventRecord(m.kv_released, cs) != cudaSuccess ||
                    cudaStreamWaitEvent(m.kv_copy, m.kv_released, 0) != cudaSuccess) {
                    err = "prefill: releasing KV staging pool";
                    return false;
                }
                kv_drain.active = true;
                strata::kernels::kv_stage_from_host(pools_of(m.stage, m.ident_table), state.host,
                    core::qsa_kv_format(state), (p0 + s.page_size - 1) / s.page_size, s, m.kv_copy);
                if (cudaPeekAtLastError() != cudaSuccess ||
                    cudaEventRecord(m.kv_ready, m.kv_copy) != cudaSuccess) {
                    err = "prefill: enqueueing KV prefetch";
                    return false;
                }
                kv_pending = ordinal;
                ++kv_prefetches;
                break;
            }
            return true;
        };
        if (!kv_prefetch_after(LB, qsa_index)) return false;
        // step 3: this chunk's stream - every non-resident expert of every layer, layer by layer in id order (entry
        // k lands in ring slot k % ring); a copy is issued once the entry `ring` before it is consumed (its slot's
        // `used` event recorded), so the copy stream never waits on an event that is not queued yet
        const strata::kernels::cpu::ExpertLayout& lay0 = strata::kernels::cpu::expert_layout();
        const bool stream_all = m.ring > STAGE && T >= stream_all_min() && m.src != nullptr;
        // the CPU share: this chunk takes the pool if no other stage of a layer split has it now (released at the end
        // of the chunk, after the last layer's CPU thread is joined)
        struct PoolHold {
            bool held = false;
            ~PoolHold() { if (held) g_cpu_pool_busy.store(false, std::memory_order_release); }
        } pool_hold;
        if (!remote_prefill() && cpu_pool_ != nullptr && run_cpu_share_env != 0.0 && !stream_all && !pipe_chunked &&
            !g_share_blocked.load(std::memory_order_acquire)) {
            bool expect = false;
            pool_hold.held = g_cpu_pool_busy.compare_exchange_strong(expect, true, std::memory_order_acq_rel);
        }
        const bool ps_on = stream_all && m.pp && m.pp->ps_frac > 0.0;
        if (m.pp && !ps_on) m.pp->ps_flag.clear();
        // multi-GPU: the peer's ring - issue its copies up to `limit` / give entries back (the peer device is current)
        // Every peer early return must restore the original device before
        // the enclosing stream guards and future joins run.
        struct PeerDevice {
            int previous = -1;
            bool enter(int dev, std::string& error) {
                int current = -1;
                if (!pf_copy_ok(cudaGetDevice(&current), error, "peer current device") ||
                    !pf_copy_ok(cudaSetDevice(dev), error, "peer select device")) return false;
                previous = current;
                return true;
            }
            bool restore(std::string& error) {
                if (!pf_copy_ok(cudaSetDevice(previous), error, "peer restore device")) return false;
                previous = -1;
                return true;
            }
            ~PeerDevice() { if (previous >= 0) (void) cudaSetDevice(previous); }
        };
        auto p_issue_until = [&](size_t limit) -> bool {
            if (!m.pp || m.pp->RP <= 0) return true;
            PeerPrefill& P = *m.pp;
            limit = std::min(limit, P.pseq.size());
            while (P.p_issued < limit) {
                const PeerPrefill::PsEntry& en = P.pseq[P.p_issued];
                const size_t sl = P.p_issued % (size_t) P.RP;
                if (P.plive[sl] && !pf_copy_ok(cudaStreamWaitEvent(P.s_cp, P.pused[sl], 0), err, "peer slot wait")) return false;
                const size_t blob_bytes = (size_t) lay0.blob_bytes(en.l);
                if ((blob_bytes > 0 && !pf_copy_ok(cudaMemcpyAsync(P.pstage[sl], en.blob, blob_bytes,
                                                cudaMemcpyHostToDevice, P.s_cp), err, "peer expert H2D")) ||
                    !pf_copy_ok(cudaEventRecord(P.pcopied[sl], P.s_cp), err, "peer expert copy fence")) return false;
                P.plive[sl] = 1;
                ++P.p_issued;
            }
            return true;
        };
        auto p_release_to = [&](int64_t l, int32_t e_stop, cudaStream_t ps, bool held = false) -> bool {
            if (!m.pp || m.pp->RP <= 0) return true;
            PeerPrefill& P = *m.pp;
            const size_t p_end = std::min(P.pseq_start[(size_t) l + 1], P.pseq.size());
            while (P.pk < p_end && P.pseq[P.pk].e < e_stop) {
                if (!pf_copy_ok(cudaEventRecord(P.pused[P.pk % (size_t) P.RP], ps), err, "peer skipped slot release")) return false;
                ++P.pk;
                // A gap inside the open group must not advance the refill
                // frontier past its earliest still-live slot.
                if (!held && !p_issue_until(P.pk + (size_t) P.RP)) return false;
            }
            return true;
        };
