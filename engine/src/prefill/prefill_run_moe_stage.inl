// engine/src/prefill/prefill_run_moe_stage.inl - MoE expert staging, stage_one, and group-gather flush lambdas for Prefill::run_impl.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        const bool group_env = run_group_gather;
                        const bool group_gather = group_env && stream_all && lay.native && ((use_mmq && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        // The staged walk (a short prompt) groups too, resident and staged experts alike: its ring is
                        // then STAGE_GRP slots, two groups, and it stages no further ahead than the open group allows,
                        // so a group's staged slots stay unread-over until its flush (one wait on the last copy, one
                        // event releasing them all, as in the streamed walk).
                        const bool group_resident = group_env && !stream_all && lay.native && (((use_mmq || fz_staged) && MMQ_GROUP <= mmq::kGatherGroupMax) || i8_l);
                        const bool gg_now = group_gather || group_resident;
                        const int stage_n = group_resident ? STAGE_GRP : STAGE;
                        // Stage ahead: the copy stream moves blobs host -> device while the compute stream works.
                        int stage_next = 0;
                        stage_of.assign(order.size(), -1);
                        // the unpinned ones are copied to pinned buffers by the stager's threads, in this order
                        job_of.assign(order.size(), -1);
                        if (!stream_all) {
                            std::vector<Stager::Job> js;
                            for (size_t j = 0; j < order.size(); ++j) {
                                const int32_t e = order[j];
                                if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                                if (m.src->pinned(l, e)) continue;
                                job_of[j] = (int) js.size();
                                if (m.src->transient(l, e)) {   // CS-T: copied by the source
                                    js.push_back({nullptr, (size_t) lay.blob_bytes(l), m.src, (int32_t) l, e});
                                    continue;
                                }
                                const uint8_t* b = m.src->blob_stable(l, e);
                                if (!b) { err = "prefill: expert source has no blob"; return false; }
                                js.push_back({b, (size_t) lay.blob_bytes(l)});
                            }
                            if (m.warmer) {
                                std::vector<int64_t> cur;
                                for (size_t j = 0; j < order.size(); ++j)
                                    if (job_of[j] >= 0) cur.push_back(order[j]);
                                m.warm_prev[(size_t) l] = cur;
                                m.warmer->submit(l, std::move(cur));
                                if (l + 1 < m.g->n_layers && !terminal.state_only(l + 1)) {
                                    std::vector<int64_t> nxt;
                                    for (int64_t e : m.warm_prev[(size_t) (l + 1)]) {
                                        if (m.host_res && m.cache && m.host_res[(size_t) (l + 1) * m.g->n_expert + e] >= 0)
                                            continue;
                                        if (m.src->pinned(l + 1, (int32_t) e)) continue;
                                        nxt.push_back(e);
                                    }
                                    m.warmer->submit(l + 1, std::move(nxt));
                                }
                            }
                            m.stager->start(std::move(js));
                        }
                        StagerDone stager_done{stream_all ? nullptr : m.stager.get()};
                        auto stage_one = [&](size_t j) -> bool {
                            const int32_t e = order[j];
                            const bool resident = m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0;
                            if (resident) return true;
                            const int sl = stage_next;
                            stage_next = (stage_next + 1) % stage_n;
                            const auto th = Clock::now();
                            const bool pinned = m.src->pinned(l, e);   // pinned: never transient
                            const uint8_t* b = pinned ? m.src->blob_stable(l, e) : nullptr;
                            if (pinned && !b) { err = "prefill: expert source has no blob"; return false; }
                            if (pinned) {
                                // DMA straight from the page-locked arena: the copy stream only waits for the slot
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], b, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                ++stats_.experts_dma;
                            } else {
                                // copied to a pinned buffer by the stager (waits only if it is behind), then DMA
                                const uint8_t* hb = m.stager->wait(job_of[j]);
                                if (m.stage_live[sl]) cudaStreamWaitEvent(m.copy, m.used[m.used_of[sl]], 0);
                                cudaMemcpyAsync(m.stage_dev[sl], hb, (size_t) lay.blob_bytes(l), cudaMemcpyHostToDevice, m.copy);
                                m.stager->issued_one(job_of[j], m.copy);
                            }
                            cudaEventRecord(m.copied[sl], m.copy);
                            m.stage_live[sl] = true;
                            stage_of[j] = sl;
                            stats_.ms_experts_host += ms_since(th);
                            ++stats_.experts_streamed;
                            return true;
                        };
                        // In the streamed walk an MMQ group is gathered in ONE launch, after ONE wait on its last
                        // streamed copy (the copy stream is in order), and its ring slots are released by ONE event.  A
                        // wait and a record per expert put ~10 us of GPU bubble each on the compute stream under WDDM
                        // (226 ms of a 32K prompt on an NVFP4 pack).  The same bytes into the same group slots.  A ring
                        // entry the routing skipped inside an open group first gathers what the group holds so far
                        // (`flush`), so no more than a group's entries are ever held back from the issuer.
                        // STRATA_PREFILL_GROUP_GATHER=0: one gather, one wait and one record per expert.
                        mmq::GatherGroup gg;
                        int gg_slots[MMQ_GROUP];
                        size_t gg_ents[MMQ_GROUP];   // the streamed walk: their entries (wait_copied)
                        int gg_nslots = 0;   // ring slots gathered by the next flush
                        size_t cur_entry = 0;   // the streamed walk: the entry compute() is given
                        strata::prefill::i8grp::Group g8;   // OWN-I8: the open group of the int8 kernels (i8_group.hpp), for a layer with i8_l
                        // P4-SMALL (fz_staged): the open group's expert pointers and the layer's native geometry
                        // The layer's tables are built once (fused::group_bounds over every routed expert's rows, below); the experts then
                        // launch in batches: the open batch (fz_b, local experts [fz_j0, ..)) closes at kMaxBatch experts, at MMQ_GROUP experts
                        // from the staging ring (their slots stay held until the launch; the ring has STAGE_GRP), or at the layer's last expert.
                        // Resident experts take no slot, so a layer whose experts all sit in the cache launches ceil(n / kMaxBatch) pairs.
                        fused::Batch fz_b;
                        size_t fz_j0 = 0;
                        fused::NativeGeom fz_geom{};
                        if (fz_staged) {
                            const auto& f = lay.fmt[(size_t) l];
                            fz_geom = fused::NativeGeom{f.gu_type, f.d_type, f.gu_row, f.d_row, f.up_off, f.down_off};
                        }
                        // STRATA_MMQ_DIRECT=1: a resident expert with guard room in its slot is not gathered - the
                        // group's pointer tables give MMQ each expert's own address (group position q), the others are
                        // gathered at compact positions c = 0..ns-1 of the group buffers, as before (same bytes)
                        const bool direct = use_mmq && lay.native && m.cache && mmq_plan().direct[(size_t) l] && !wmma_l;
                        mmq::WeightTab tgu, td;
                        mmq::GuardTab gd;
                        int ns = 0;
                        // `zero`: the MMQ tail zeroed after the gathered experts (the group's last flush); a direct
                        // group's tail is zeroed by prep_group
                        auto flush = [&](size_t zero) {
                            if (i8_l ? !g8.open() : gg.n <= gg.first) return;
                            const auto& f = lay.fmt[(size_t) l];
                            if (gg_nslots > 0) {   // the copies land in order: the last one covers the others
                                pt.mark(kPfWaitCopy, cs);
                                wait_copied(gg_ents[gg_nslots - 1], (size_t) gg_slots[gg_nslots - 1]);
                                pt.mark(kPfDequant, cs);
                            }
                            if (i8_l) {
                                // OWN-I8 (i8_group.hpp): the open group's experts [g8.first, g8.n) run here as one launch pair on native_expert_i8, each read
                                // where it is (a flush in the middle of a group, for a skipped ring entry, runs the experts it holds so far as a group of
                                // their own).  Their rows are contiguous: bounds relative to the first row go up with the blob pointers; the rows' tokens are
                                // src_dev from there, the rows' places in Dm are the identity from there; H as q8_1 lives in the group's own rows of GU
                                // (the rows of an MMQ gate/up output, unused here: 5,120 bytes a row against the 720 + a few bytes of H that this needs)
                                int64_t i8_nr = 0;
                                int i8_ne = 0;
                                pt.mark(kPfGemmGU, cs);
                                if (!strata::prefill::i8grp::run(i8_L, g8, order.data(), m.off.data(), m.cnt.data(),
                                                                 // TUNE-0216: the record is written by a one-block kernel that takes it as its argument (native_expert_i8_put_record),
                                                                 // not copied up: a host-to-device copy on the compute stream queued behind the streamed experts' copies in the
                                                                 // copy engine, so every group's launch waited for the experts in flight and copies and products ran one after the
                                                                 // other (Tesla V100, experts streamed: 2,048 / 8,192-token prompts 1.6 / 1.4 times 0.1.58's time, STRATA_PREFILL_TIMING
                                                                 // "gemm gate/up" 2,753 ms at 2,047 tokens against MMQ's 1,201 ms; MMQ uploads nothing per group).  Same bytes.
                                                                 [&](const void* h, size_t bytes) { return strata::kernels::native_expert_i8_put_record(m.i8_rec, h, bytes, m.cs); },
                                                                 m.i8_rec, m.ids_identity, m.src_dev, m.fr_xq, m.GU, kFF2, m.Dm, N, m.cs, &i8_nr, &i8_ne,
                                                                 i8_few, (size_t) rows_local * (size_t) kFF2 * sizeof(float))) {
                                    std::fprintf(stderr, "prefill: int8 experts: the group's record could not be made (%lld rows, %d experts)\n", (long long) i8_nr, i8_ne);
                                    std::exit(1);   // (flush cannot return an error: as the gather's own failure path, the engine stops)
                                }
                                if (gg_nslots > 0) {   // the group's staged blobs are read: one event releases their slots
                                    const int rel = gg_slots[gg_nslots - 1];
                                    cudaEventRecord(m.used[rel], m.cs);
                                    for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                                }
                                gg_nslots = 0;
                                g8.launched();
                                return;
                            }
#if STRATA_EXPERT_NIBBLE_BUILT
                            if (nib_l.on) {   // the GGUF blocks rebuilt from the 4-bit slots: the bytes the copy gives
                                if (const int rc = core::nibble::gather_gguf(nib_l, gg.blob, gg.first, gg.n, m.grp_gu, mmq_gub,
                                                                             m.grp_d, mmq_db, zero, m.cs); rc != 0)
                                    core::nibble::fatal(l, "the prompt path's group gather", cudaGetErrorString((cudaError_t) rc));
                            } else
#endif
                            // NVFP4: each expert's scales go next to its group slot in the same launch
                            if (!mmq::gather_native_group(gg, f.up_off, mmq_gub / 2, f.down_off, mmq_db, m.grp_gu, mmq_gub,
                                                          m.grp_d, mmq_db, m.cs, f.tail_off,
                                                          f.tail_off ? m.grp_tail : nullptr, zero)) {
                                for (int i = gg.first; i < gg.n; ++i) {   // not 16-byte aligned: one at a time
                                    const uint8_t* b = gg.blob[i];
                                    mmq::gather_native(b, b + f.up_off, mmq_gub / 2, b + f.down_off, mmq_db,
                                                       m.grp_gu + i * mmq_gub, m.grp_d + i * mmq_db, m.cs,
                                                       f.tail_off ? b + f.tail_off : nullptr,
                                                       f.tail_off ? m.grp_tail + i * 4 : nullptr, i + 1 == gg.n ? zero : 0);
                                }
                            }
                            if (gg_nslots > 0) {
                                const int rel = gg_slots[gg_nslots - 1];
                                cudaEventRecord(m.used[rel], m.cs);
                                for (int i = 0; i < gg_nslots; ++i) m.used_of[gg_slots[i]] = rel;
                            }
                            gg_nslots = 0;
                            gg.first = gg.n;
                        };
