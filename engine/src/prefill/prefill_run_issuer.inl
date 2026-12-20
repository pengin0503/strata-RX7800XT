// engine/src/prefill/prefill_run_issuer.inl - Stream-all expert sequence builder and threaded copy-stream issuer for Prefill::run_impl.
        seq.clear();
        seq_start.clear();
        size_t issued = 0, consumed = 0;
        if (stream_all) {
            if (LE > LB && m.g->n_expert > 0) seq.reserve((size_t) (LE - LB) * (size_t) m.g->n_expert);
            seq_start.assign((size_t) g.n_layers + 1, 0);
            stager_jobs.clear();
            auto& js = stager_jobs;
            if (ps_on) {
                m.pp->pseq.clear();
                m.pp->pseq_start.assign((size_t) g.n_layers + 1, 0);
                m.pp->ps_flag.assign((size_t) g.n_layers * m.g->n_expert, 0);
                m.pp->p_issued = m.pp->pk = 0;
            }
            double ps_acc = 0.0;
            // STRATA_KVA: a layer that will not run its MoE half must not queue expert transfers either - the
            // transfer plan is where the avoidable cost lives (the research handoff's "expert transfers must be
            // skipped too").  `kva_skips_layer` is the one place the two conditions meet.
            auto kva_skips_layer = [&](int64_t l) {
                return kva_approx && l >= kva_split &&
                       (kva.only == KvaConfig::Only::All ||
                        (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            };
            for (int64_t l = LB; l < LE; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
                if (terminal.state_only(l) || kva_skips_layer(l)) continue;   // no transfer for a layer whose MoE half is skipped
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.pp && m.pp->peer && m.pp->peer->has(l, e)) continue;   // multi-GPU: computed on (or read from) the peer
                    int job = -1;
                    const uint8_t* b = nullptr;
                    if (m.src->transient(l, e)) {   // CS-T: copied by the source into the stager's buffer
                        job = (int) js.size();
                        js.push_back({nullptr, (size_t) lay0.blob_bytes(l), m.src, (int32_t) l, e});
                    } else {
                        b = m.src->blob_stable(l, e);
                        if (!b) { err = "prefill: expert source has no blob"; return false; }
                        if (ps_on && m.src->pinned(l, e)) {   // multi-GPU: every ps_frac-th one goes to the peer's ring
                            ps_acc += m.pp->ps_frac;
                            if (ps_acc >= 1.0) {
                                ps_acc -= 1.0;
                                m.pp->pseq.push_back({(int32_t) l, e, b});
                                m.pp->ps_flag[(size_t) l * m.g->n_expert + e] = 1;
                                continue;
                            }
                        }
                        if (!m.src->pinned(l, e)) {
                            job = (int) js.size();
                            js.push_back({b, (size_t) lay0.blob_bytes(l)});
                        }
                    }
                    seq.push_back({(int32_t) l, e, b, job});
                }
            }
            for (int64_t l = LE; l <= g.n_layers; ++l) {
                seq_start[(size_t) l] = seq.size();
                if (ps_on) m.pp->pseq_start[(size_t) l] = m.pp->pseq.size();
            }
            m.stager->start(std::move(js));
            stager_jobs.clear();
        }
        struct StagerDone {
            Stager* st;
            ~StagerDone() { if (st) st->finish(); }
        } chunk_stager_done{stream_all ? m.stager.get() : nullptr};
        // Written only on the issuer side. Readers acquire a_stop (or join)
        // before touching the message, including inline and routed walks.
        std::string issue_error;
        std::atomic<bool> a_stop{false};
        auto stop_issue = [&] { a_stop.store(true, std::memory_order_release); };
        auto issue_ok = [&] {
            if (!a_stop.load(std::memory_order_acquire)) return true;
            err = issue_error.empty() ? "prefill: expert issuer stopped" : issue_error;
            return false;
        };
        auto issue_direct = [&](const StreamEntry& en, int sl) {
            if (m.stage_live[sl] && !pf_copy_ok(cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0),
                                               issue_error, "expert slot wait")) return false;
            return pf_submit_blob(m, sl, en.blob, en.job, (size_t) lay0.blob_bytes(en.l), true, issue_error);
        };
        auto issue_until = [&](size_t limit) {
            if (m.ring <= 0 || a_stop.load(std::memory_order_acquire)) return;
            limit = std::min(limit, seq.size());
            while (issued < limit) {
                const StreamEntry& en = seq[issued];
                const int sl = (int) (issued % (size_t) m.ring);
                const auto th = Clock::now();
                if (!issue_direct(en, sl)) { stop_issue(); return; }
                if (en.job < 0) ++stats_.experts_dma;
                m.stage_live[sl] = true;
                stats_.ms_experts_host += ms_since(th);
                ++stats_.experts_streamed;
                ++issued;
            }
        };
        // D-5: the stream is issued by its own host thread, so the thread launching the layers' kernels never waits
        // behind a host copy of an unpinned blob (that wait left the GPU idle: the 'wait copy' / 'dequant' time of the
        // i-quant prompts).  The same copies in the same order into the same slots, and a slot is refilled only once
        // the compute stream has recorded that it is done with it: the same results.  STRATA_PREFILL_ISSUER=0: inline.
        const bool issuer_on = env_cfg::prefill_issuer_on();
        const int copy_event_every = [] {
            const char* v = std::getenv("STRATA_PREFILL_COPY_EVENT_EVERY");
            return strata::prefill::copy_event_every_from(pf_env::parse_int(v, 1));
        }();
        // STRATA_PREFILL_ROUTED_STREAM=1 (opt-in, routed_stream.hpp): the issuer keeps at most a few copies queued
        // ahead of the link (STRATA_PREFILL_ROUTED_STREAM_DEPTH, default 16), each layer's routing is published once
        // its router has run (host grouping below), and an entry not yet issued that no token of the chunk routes to
        // is dropped.  Routed entries are copied as below, into the same slots: the same bits.  The threaded issuer
        // on one GPU only (no peer prompt ring), and not with STRATA_PREFILL_COPY_EVENT_EVERY > 1 or
        // STRATA_PREFILL_COPY_WAIT_DEDUPE=1, whose copy records the routed walk does not write (routed_stream::eligible);
        // unset, nothing here runs and the loop below is the walk.  Declared
        // before the issuer thread, so they outlive it on every return (IssuerJoin joins it first).
        const bool rs_env = routed_stream::enabled_from(std::getenv("STRATA_PREFILL_ROUTED_STREAM"));
        const bool copy_wait_dedupe = env_cfg::prefill_copy_wait_dedupe(rs_env);
        const int rs_depth = routed_stream::depth_from(std::getenv("STRATA_PREFILL_ROUTED_STREAM_DEPTH"));
        const bool rs_on = rs_env && m.ring > 0 && routed_stream::eligible(
            stream_all, issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe);
        routed_stream::RouteGate rs_gate;
        size_t rs_dropped = 0;
        if (rs_on) {
            rs_gate.reset(g.n_layers, (int32_t) m.g->n_expert);
            static std::atomic<bool> said{false};
            if (!said.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1: a streamed prompt chunk drops the experts no token "
                                     "routes to before they are copied (at most %d copies queued ahead of the link)\n", rs_depth);
            }
        } else if (rs_env && stream_all) {
            static std::atomic<bool> said_off{false};
            if (!said_off.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: STRATA_PREFILL_ROUTED_STREAM=1 is not used: %s\n",
                             routed_stream::held_off(issuer_on, m.pp != nullptr, copy_event_every, copy_wait_dedupe));
            }
        }
        std::atomic<size_t> a_issued{0}, a_consumed{0};
        double iss_ms = 0;
        int64_t iss_streamed = 0, iss_dma = 0;
        std::thread issuer;
        const bool threaded_issue = stream_all && issuer_on && m.ring > 0;
        // Opt-in, the threaded issuer only: under WDDM every cudaEventRecord and cross-stream wait is a
        // submission of its own (~80 / ~45 us each on a 6900 XT under Windows 11, ~3 / ~0 us on Linux), and the
        // streamed walk paid one record and one wait per expert although a group gathers after ONE wait on its last
        // copy and is released by ONE event.  STRATA_PREFILL_COPY_EVENT_EVERY=N records the copied event every N-th
        // entry (and before the issuer waits, and on the last), and the consumer waits on the first recorded entry at or
        // after the one it needs (the copy stream is in order).  STRATA_PREFILL_COPY_WAIT_DEDUPE=1 skips the copy
        // stream's wait on a slot's release event when the previous slot was released by the same event (one flush).
        // The same copies into the same slots: the same bytes.
        const bool sparse_copied = threaded_issue && copy_event_every > 1;
        if (threaded_issue && (sparse_copied || copy_wait_dedupe)) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: prompt copies: a copied event every %d streamed experts "
                                     "(STRATA_PREFILL_COPY_EVENT_EVERY), %s (STRATA_PREFILL_COPY_WAIT_DEDUPE)\n",
                             copy_event_every, copy_wait_dedupe ? "one wait per release event" : "a wait per slot");
            }
        }
        std::vector<std::atomic<int64_t>> rec_of(sparse_copied ? (size_t) m.ring : 0);   // the entry a slot's event marks
        for (auto& r : rec_of) r.store(-1, std::memory_order_relaxed);
        std::atomic<size_t> a_rec{0};   // 1 + the last entry whose copied event is recorded
        int64_t iss_waits = 0, iss_dedup = 0;
        // Destruction is in reverse declaration order. Join before rec_of,
        // a_rec or any of the counters captured by reference can be destroyed.
        struct IssuerJoin {
            std::atomic<bool>* stop;
            std::thread* t;
            ~IssuerJoin() { if (t->joinable()) { stop->store(true, std::memory_order_release); t->join(); } }
        } issuer_join{&a_stop, &issuer};
        if (threaded_issue) {
            issuer = std::thread([&] {
                strata::platform::name_this_thread("strata-issue");
                strata::aux_cpus::pin_current_thread();
                const core::OnDevice od(m.device);
                if (rs_on) {
                    auto ops = routed_stream::make_ops(
                        [&] { return a_consumed.load(std::memory_order_acquire); },
                        [&] { return a_stop.load(std::memory_order_acquire); },
                        [&](int sl) {
                            const auto rc = cudaEventQuery(m.copied[sl]);
                            if (rc == cudaErrorNotReady) return false;
                            if (!pf_copy_ok(rc, issue_error, "routed DMA query")) { stop_issue(); return false; }
                            return true;
                        },
                        [](const StreamEntry& en) { return en.job < 0; },
                        [&](size_t idx, int sl) {   // the copy of the loop below, unchanged
                            const StreamEntry& en = seq[idx];
                            const auto th = Clock::now();
                            if (!issue_direct(en, sl)) { stop_issue(); return; }
                            if (en.job < 0) ++iss_dma;
                            m.stage_live[sl] = true;
                            iss_ms += ms_since(th);
                            ++iss_streamed;
                        },
                        [] { std::this_thread::yield(); });
                    rs_dropped = routed_stream::issue_walk(seq, (size_t) m.ring, rs_depth, rs_gate, a_issued, ops).dropped;
                    return;
                }
                int64_t last_rec = -1;   // sparse_copied: the last entry whose copied event is recorded
                int prev_rel = -1;       // dedupe: the release event the copy stream waited on for the previous entry
                auto record = [&](size_t i) {
                    if (!pf_copy_ok(cudaEventRecord(m.copied[i % (size_t) m.ring], m.copy),
                                    issue_error, "sparse copied fence")) { stop_issue(); return; }
                    rec_of[i % (size_t) m.ring].store((int64_t) i, std::memory_order_release);
                    a_rec.store(i + 1, std::memory_order_release);
                    last_rec = (int64_t) i;
                };
                // before the issuer waits: what it issued is covered, so no consumer waits on an entry with no event
                auto cover = [&](size_t idx) { if (sparse_copied && idx > 0 && last_rec < (int64_t) idx - 1) record(idx - 1); };
                for (size_t idx = 0; idx < seq.size(); ++idx) {
                    if (a_stop.load(std::memory_order_acquire)) return;
                    while (idx >= a_consumed.load(std::memory_order_acquire) + (size_t) m.ring) {
                        cover(idx);
                        if (a_stop.load(std::memory_order_acquire)) return;
                        std::this_thread::yield();
                    }
                    const StreamEntry& en = seq[idx];
                    const int sl = (int) (idx % (size_t) m.ring);
                    const auto th = Clock::now();
                    const size_t bytes = (size_t) lay0.blob_bytes(en.l);
                    if (m.stage_live[sl]) {
                        // Both this slot and the previous one must have been released in THIS walk (idx - 1 >= ring: the
                        // previous slot's event of an earlier walk could be re-recorded by this walk's first flush), and
                        // the ring must be longer than one MMQ group (a flush of a whole ring would re-record the event
                        // after the previous slot's wait).  Then the same event means the same flush, and the wait for
                        // the previous slot already covers this one.
                        const int rel = m.used_of[sl];
                        if (copy_wait_dedupe && strata::prefill::copy_wait_dedupe_ok(idx, m.ring, MMQ_GROUP, rel, prev_rel)) {
                            ++iss_dedup;
                        } else {
                            if (!pf_copy_ok(cudaStreamWaitEvent(m.copy, m.used[rel], 0), issue_error,
                                            "expert slot wait")) { stop_issue(); return; }
                            ++iss_waits;
                        }
                        prev_rel = rel;
                    } else {
                        prev_rel = -1;
                    }
                    if (en.job >= 0) {
                        cover(idx);   // the stager may make the issuer wait
                        if (a_stop.load(std::memory_order_acquire)) return;
                    }
                    if (!pf_submit_blob(m, sl, en.blob, en.job, bytes, !sparse_copied, issue_error)) {
                        stop_issue(); return;
                    }
                    if (en.job < 0) ++iss_dma;
                    if (sparse_copied && strata::prefill::copy_event_due(idx, seq.size(), copy_event_every)) {
                        record(idx);
                        if (a_stop.load(std::memory_order_acquire)) return;
                    }
                    m.stage_live[sl] = true;
                    iss_ms += ms_since(th);
                    ++iss_streamed;
                    a_issued.store(idx + 1, std::memory_order_release);
                }
            });
        } else if (stream_all) {
            issue_until((size_t) m.ring);   // layer 0's first experts, behind the embedding and the PLE
        }
        // the consumer's side: entry k's copy is on the copy stream (the thread issued it), then k is given back
        auto wait_issued = [&](size_t k) {
            if (!threaded_issue) return issue_ok();
            while (a_issued.load(std::memory_order_acquire) <= k && !a_stop.load(std::memory_order_acquire))
                std::this_thread::yield();
            return issue_ok();
        };
        // the compute stream waits for entry k's copy: on its slot's event (`slot`, as before this switch existed), or
        // (sparse_copied) on the first recorded entry at or after it.  That event's slot cannot be re-recorded before k
        // is given back (the issuer stays a ring ahead).
        auto wait_copied = [&](size_t k, size_t slot) {
            if (!sparse_copied) {
                return pf_copy_ok(cudaStreamWaitEvent(m.cs, m.copied[slot], 0), err, "expert copy wait");
            }
            while (a_rec.load(std::memory_order_acquire) <= k && !a_stop.load(std::memory_order_acquire))
                std::this_thread::yield();
            const size_t hi = a_rec.load(std::memory_order_acquire);
            if (!issue_ok()) return false;
            if (hi <= k || m.ring <= 0) { err = "prefill: missing expert copy fence"; return false; }
            // (hi - 1 is always recorded, so the last entry is only the fallback that covers k all the same)
            const size_t r = strata::prefill::copy_event_entry(k, hi, [&](size_t e) {
                return rec_of[e % (size_t) m.ring].load(std::memory_order_acquire) == (int64_t) e;
            });
            return pf_copy_ok(cudaStreamWaitEvent(m.cs, m.copied[r % (size_t) m.ring], 0), err, "sparse copy wait");
        };
        size_t given_upto = 0;   // STRATA_I8_DEFER: the last count handed back to the stager
        auto give_back = [&](size_t upto) {
            given_upto = upto;
            if (threaded_issue) a_consumed.store(upto, std::memory_order_release);
            else issue_until(upto + (size_t) m.ring);
        };
        // A state-only layer reserved no expert slots. Staged chunks
        // don't build seq_start at all, even for a skipped layer.
        auto release_skipped_layer = [&](int64_t layer) {
            if (!stream_all) return;
            consumed = std::max(consumed, seq_start[(size_t) layer + 1]);
            give_back(consumed);
        };
        if (ps_on && m.pp != nullptr && m.pp->RP > 0) {
            PeerDevice peer_device;
            if (!peer_device.enter(m.pp->dev, err) || !p_issue_until((size_t) m.pp->RP) ||
                !peer_device.restore(err)) return false;
        }
        host_setup_ms += ms_since(tsetup);
        bool normed = false;   // F-2: the previous half's write already normed R for this half (grs, xn16)
        // #579 #613 (opt-in diagnosis, STRATA_PF_STEP_SYNC=1): the compute and copy streams are waited for after each
        // step named below, a step that took over 250 ms is logged, and a stall's report names the step it is in.
        // Slower (a sync per step); the bytes are the same.
