// engine/src/prefill/prefill_run_moe_fused.inl - Fused MoE expert path (FP4/FP8/native fused kernels) for Prefill::run_impl.
                        constexpr int kTypeNvfp4 = (int) strata::quant::Type::NVFP4;
                        const bool fp4_nat = fused_nat && !had_gu && !had_d && mmq_gt == kTypeNvfp4 &&
                                             mmq_dt == kTypeNvfp4 && fp4_tc::wanted();
                        const bool fp8_nat = !fp4_nat && fused_nat && !had_gu && !had_d &&
                                             fp8_mxf_tc::wanted(mmq_gt, mmq_dt);
                        if (fp4_nat) {
                            if (static std::atomic<bool> said_fp4{false};
                                !said_fp4.load(std::memory_order_relaxed) && !said_fp4.exchange(true, std::memory_order_relaxed)) {
                                std::fprintf(stderr, "strata: prompt NVFP4 experts on the Blackwell mxf4nvf4 tensor-core "
                                                     "kernels (STRATA_PREFILL_NVFP4=w4a4)\n");
                            }
                        } else if (fp8_nat) {
                            if (static std::atomic<bool> said_fp8{false};
                                !said_fp8.load(std::memory_order_relaxed) && !said_fp8.exchange(true, std::memory_order_relaxed)) {
                                std::fprintf(stderr, "strata: prompt experts on the Blackwell mxf8f6f4 tensor-core "
                                                     "kernels (STRATA_PF_MXFP8_MOE=0 disables)\n");
                            }
                        } else if (static std::atomic<bool> said{false};
                                !said.load(std::memory_order_relaxed) && !said.exchange(true, std::memory_order_relaxed)) {
                            std::fprintf(stderr, "strata: prompt experts on the fused int8 kernels (STRATA_PF_FUSED=1, "
                                                 "#136)\n");
                        }
                        pt.mark(kPfGather, cs);
                        // STRATA_PF_BATCH=N (opt-in): experts per launch (the same rows, so the same bits; a launch is one
                        // persistent grid, so fewer launches leave fewer grid tails) - at most kMaxBatch, or up to
                        // kBatchRoom in a WideBatch on the native NT = 256 kernels (STRATA_PF_FUSED_NT=256 or _F16=1) or
                        // the warp-specialized kernel (STRATA_PF_FUSED_WS=1)
                        const int pf_batch_ov = run_pf_batch_ov;
                        const int pf_batch = pf_batch_ov > 0 ? std::min(pf_batch_ov, fused::kBatchRoom) : fused::kMaxBatch;
                        const bool wide = fused_nat && !fp4_nat && !fp8_nat && pf_batch > fused::kMaxBatch && fused::native_wide();
                        const int per_launch = wide ? pf_batch : std::min(pf_batch, fused::kMaxBatch);
                        const bool h11p_wanted_now = fused::h11p_wanted();
                        // gfx11 native_h11p_kernel reads FP16 layer input (m.mixed_h) directly and never reads m.Xq;
                        // skip the unused per-layer FP32->int8 activation quantization launch ONLY when h11p takes the layer
                        // (WideBatch does not dispatch h11p and always reads m.Xq).
                        const bool h11p_layer = streamed_h11p_reads_fp16(T * K, kFF, m.H_bytes, fused_nat,
                            h11p_wanted_now && fused::h11p_takes_pair(mmq_gt, mmq_dt), wide || fp4_nat || fp8_nat,
                            had_gu || had_d, m.mixed_h != nullptr);
                        if (swift_ffn_without_f32 && !h11p_layer) {
                            err = "prefill: Swift streamed FP16 input no longer covers routed experts";
                            return false;
                        }
                        // the layer's input to NVFP4 (Blackwell w4a4), MXFP8 (Blackwell mxf8f6f4), or int8 once per token
                        if (fp4_nat) fp4_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fp8_nat) fp8_mxf_tc::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        else if (fused_nat && had_gu) {   // (a folded trellis gate/up: its input rotated, as the MMQ path's xsrc = m.Xr)
                            strata::kernels::hadamard_rows(m.mixed, m.Xr, T, N, had_block, had_sx, m.cs);
                            fused::quantize_act_native(m.Xr, T, N, m.Xq, m.cs);
                        } else if (fused_nat && !h11p_layer) fused::quantize_act_native(m.mixed, T, N, m.Xq, m.cs);
                        else if (!fused_nat) fused::quantize_act(m.mixed, T, N, m.Xq, m.cs);
                        // (a folded trellis down: H rotated inside experts_native; off again after the layer's launches)
                        if (fused_nat && had_d) fused::set_down_rotation(true, had_sh);
                        // STRATA_PF_P1A=1 (gfx1151) / STRATA_PF_F16=2 (gfx1101 h11p): hoist per-layer env query once (zero static const)
                        const bool p1a_now = fused_nat && !fp4_nat && !fp8_nat && fused::p1a_wanted();
                        if (fused_nat && !fp4_nat && !fp8_nat && (p1a_now || h11p_wanted_now)) {
                            fused::p1a_input(had_gu ? nullptr : m.mixed_h, m.H_bytes);
                        }
                        // These are thread-local input views, not layer-owned
                        // buffers. Never leak them into the next run on error.
                        struct ResetFusedViews {
                            bool rotate, input;
                            ~ResetFusedViews() {
                                if (rotate) fused::set_down_rotation(false, nullptr);
                                if (input) fused::p1a_input(nullptr, 0);
                            }
                        } reset_views{fused_nat && had_d, fused_nat && !fp4_nat && !fp8_nat && (p1a_now || h11p_wanted_now)};
                        bool p1a_layer = false;
#if defined(STRATA_USE_HIP) && defined(__linux__) && defined(STRATA_PREFILL_FUSED)
                        if (byte_ids)
                            fused::group_swift_bytes(reinterpret_cast<const uint8_t*>(m.ids), T * K, m.GU, m.slot_dev, m.src_dev, m.cs);
                        else
#endif
                            fused::group(m.ids, T * K, (int) K, (int) m.g->n_expert, m.GU, m.slot_dev, m.src_dev, m.cs);
                        // launches over the experts in id order, each at most kMaxBatch experts (STRATA_PF_BATCH: below)
                        // of which at most a third of the ring streamed: the next batch's blobs arrive while one computes.
                        // An expert the routing did not pick has no tiles; its ring slot is given back with its batch.
                        const size_t per = (size_t) std::max(1, m.ring / 3);
                        size_t k = seq_start[(size_t) l];
                        const size_t kend = seq_start[(size_t) l + 1];
                        const bool pf_batch_rel = run_pf_batch_rel;
                        if (fused_nat && !fp4_nat && !fp8_nat) {
                            fused::want_dm_f16(run_pf_dm16 && ((reinterpret_cast<uintptr_t>(m.shared) | reinterpret_cast<uintptr_t>(m.bo)) & 15) == 0);
                        }
                        const fused::NativeGeom layer_ng = fused_nat
                            ? fused::NativeGeom{lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type,
                                                lay.fmt[(size_t) l].gu_row, lay.fmt[(size_t) l].d_row,
                                                lay.fmt[(size_t) l].up_off, lay.fmt[(size_t) l].down_off}
                            : fused::NativeGeom{};
                        for (int32_t e = 0; e < m.g->n_expert;) {
                            fused::Batch b;
                            std::optional<fused::WideBatch> wb;   // wide: the launch's pointers (b keeps e0 / e1)
                            if (wide) wb.emplace();
                            const uint8_t** blob = wb ? wb->blob : b.blob;
                            b.e0 = e;
                            const size_t k0 = k;
                            for (; e < m.g->n_expert && e - b.e0 < per_launch; ++e) {
                                if (k < kend && seq[k].e == e) {
                                    if (k - k0 == per) break;
                                    blob[e - b.e0] = m.stage_dev[k % (size_t) m.ring];
                                    ++k;
                                } else {                  // not streamed: resident (the walk streams all others)
                                    blob[e - b.e0] = m.cache->device_slot(m.host_res[(size_t) l * m.g->n_expert + e]);
                                    // counted whether routed or not (the routing stays on the GPU): at a streamed
                                    // chunk's size (>= 1024 tokens x 10 of 512) nearly every expert is routed
                                    ++stats_.experts_resident;
                                }
                            }
                            b.e1 = e;
                            if (k > k0) {
                                // one copy stream, in order: the batch's last blob covers the others
                                pt.mark(kPfWaitCopy, cs);
                                if (!wait_issued(k - 1) || !wait_copied(k - 1, (k - 1) % (size_t) m.ring)) return false;
                            }
                            pt.mark(kPfGemmGU, cs);
                            if (fp4_nat) {
                                fp4_tc::experts(b, layer_ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            } else if (fp8_nat) {
                                fp8_mxf_tc::experts(b, layer_ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            } else if (fused_nat) {
                                if (wb) {
                                    wb->e0 = b.e0;
                                    wb->e1 = b.e1;
                                    fused::experts_native(*wb, layer_ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev,
                                                          m.H, m.Dm, m.cs);
                                } else {
                                    fused::experts_native(b, layer_ng, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H,
                                                          m.Dm, m.cs);
                                }
                                dm16_used = fused::dm_f16_used();
                                p1a_layer = p1a_layer || fused::p1a_used();
                            } else {
                                fused::experts(b, (int) m.g->n_expert, T * K, m.GU, m.Xq, m.src_dev, m.H, m.Dm, m.cs);
                            }
                            if (pf_batch_rel && k > k0) {
                                const int rel = (int) ((k - 1) % (size_t) m.ring);
                                if (!pf_copy_ok(cudaEventRecord(m.used[rel], m.cs), err, "expert slot release")) return false;
                                for (size_t kk = k0; kk < k; ++kk) m.used_of[kk % (size_t) m.ring] = rel;
                            } else {
                                for (size_t kk = k0; kk < k; ++kk) {
                                    if (!pf_copy_ok(cudaEventRecord(m.used[kk % (size_t) m.ring], m.cs), err, "expert slot release")) return false;
                                    m.used_of[kk % (size_t) m.ring] = (int) (kk % (size_t) m.ring);
                                }
                            }
                            if (k > k0) {
                                consumed = k;
                                give_back(consumed);
                            }
                        }
                        if (p1a_now) p1a_report(lay.fmt, (size_t) l, p1a_layer);
