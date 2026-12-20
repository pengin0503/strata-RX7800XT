// engine/src/prefill/prefill_run_handoff.inl - Chunk epilogue: PLE release, issuer join, pipeline handoff, and diagnostics for Prefill::run_impl.
        if (!ple_land()) return false;   // a stage that ends before layer 1: the rows land anyway, the next gather starts
        // Defensive fallback: normally ple_raw_free was already recorded right after run_ple_block at layer 1.
        if (ple_used_side_generic && m.ple_copy != nullptr && m.ple_raw_free != nullptr) {
            if (cudaEventRecord(m.ple_raw_free, m.cs) != cudaSuccess) {
                err = std::string("prefill: the PLE rows' release event failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            ple_used_side_generic = false;
        }
        if (issuer.joinable()) {
            issuer.join();
            stats_.ms_experts_host += iss_ms;
            stats_.experts_streamed += iss_streamed;
            stats_.experts_dma += iss_dma;
            if (rs_on && env_cfg::trace()) {
                std::fprintf(stderr, "strata trace: routed stream: chunk from token %lld (%lld tokens): %lld of %zu ring entries "
                                     "copied, %zu dropped (no token routes to them), depth %d\n", (long long) p0, (long long) T,
                             (long long) iss_streamed, seq.size(), rs_dropped, rs_depth);
                std::fflush(stderr);
            }
            if (copy_wait_dedupe && pt.on)
                std::fprintf(stderr, "strata prefill copies: %lld slot waits, %lld skipped as the same release event\n",
                             (long long) iss_waits, (long long) iss_dedup);
        }
        if (!issue_ok()) return false;
        stats_.tokens += T;
        core::progress_at("reading the prompt (batched): finishing the chunk from token", p0);
        pt.mark(kPfStart, cs);
#if defined(STRATA_MIXED_SPLIT)
        if (remote_producer) {
            if (!mixed_prefill_span(c0, T, remote_cap_)) {
                err = "prefill: Swift mixed-stage output exceeds the shared host buffer";
                return false;
            }
            auto* dst = reinterpret_cast<uint8_t*>(remote_out_) + size_t(c0) * kMixedPrefillRowBytes;
            if (!pf_copy_ok(cudaMemcpyAsync(dst, m.R, size_t(T) * kMixedPrefillRowBytes,
                                            cudaMemcpyDeviceToHost, m.cs), err, "mixed prefill D2H") ||
                !pf_copy_ok(cudaStreamSynchronize(m.cs), err, "mixed prefill D2H fence")) return false;
            if (kv_compare_chunks)
                std::fprintf(stderr, "strata prefill: Swift mixed hand-off output pos=%lld rows=%lld bytes=%zu\n",
                             (long long) p0, (long long) T, size_t(T) * kMixedPrefillRowBytes);
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            continue;
        }
#endif
        if (next_ != nullptr) {
            // The current hand-off slot was used two chunks ago.
            float* h = m.hand[hand_buf_];
            const int hp = m.hand_pieces;
            bool p2p_stage = false;
            if (hp == 0 && run_mmq_tier_sort && next_->impl_ != nullptr && next_->impl_->device != m.device &&
                next_->impl_->R != nullptr && T <= next_->impl_->T) {
                int can01 = 0, can10 = 0;
                if (cudaDeviceCanAccessPeer(&can01, m.device, next_->impl_->device) == cudaSuccess &&
                    cudaDeviceCanAccessPeer(&can10, next_->impl_->device, m.device) == cudaSuccess && can01 && can10) {
                    int prevd = 0;
                    const bool have_prev = cudaGetDevice(&prevd) == cudaSuccess;
                    cudaError_t pe0 = cudaErrorUnknown;
                    cudaError_t pe1 = cudaErrorUnknown;
                    if (cudaSetDevice(m.device) == cudaSuccess) {
                        pe0 = cudaDeviceEnablePeerAccess(next_->impl_->device, 0);
                        if (pe0 != cudaSuccess) (void) cudaGetLastError();
                    }
                    if (cudaSetDevice(next_->impl_->device) == cudaSuccess) {
                        pe1 = cudaDeviceEnablePeerAccess(m.device, 0);
                        if (pe1 != cudaSuccess) (void) cudaGetLastError();
                    }
                    if (have_prev) (void) cudaSetDevice(prevd);
                    p2p_stage = (pe0 == cudaSuccess || pe0 == cudaErrorPeerAccessAlreadyEnabled) &&
                                (pe1 == cudaSuccess || pe1 == cudaErrorPeerAccessAlreadyEnabled);
                }
            }
            if (hp > 0) {
                // STRATA_HANDOFF_PIPE: the pieces' downloads stay queued; the host waits for the chunk's work only (the
                // state on_stage_chunk saves, the error check), the next stage's uploads wait on the pieces' events
                bool ok = cudaEventRecord(m.hand_done[hand_buf_], m.cs) == cudaSuccess;
                for (int i = 0; ok && i < hp; ++i) {
                    int64_t r0 = 0, nr = 0;
                    handoff_piece(T, hp, i, r0, nr);
                    if (nr > 0)
                        ok = cudaMemcpyAsync(h + (size_t) r0 * D, m.R + (size_t) r0 * D, (size_t) nr * D * 4,
                                             cudaMemcpyDeviceToHost, m.cs) == cudaSuccess;
                    ok = ok && cudaEventRecord(m.hand_ev[hand_buf_][i], m.cs) == cudaSuccess;
                }
                if (!ok || cudaEventSynchronize(m.hand_done[hand_buf_]) != cudaSuccess) {
                    err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (p2p_stage) {
                if (on_stage_chunk && cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off sync: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (cudaMemcpyAsync(h, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                       cudaStreamSynchronize(m.cs) != cudaSuccess) {
                err = std::string("prefill: the layer split's hand-off: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            // Wait only for the DIRECT successor's previous chunk. That successor
            // may already have forwarded its older chunk to later GPUs.
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (next_run_.valid() && !next_run_.get()) { err = next_err_; return false; }
            next_err_.clear();
            if (p2p_stage) {
                if (!m.p2p_ev && cudaEventCreateWithFlags(&m.p2p_ev, cudaEventDisableTiming) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off event: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                if (cudaMemcpyPeerAsync(next_->impl_->R, next_->impl_->device, m.R, m.device, (size_t) T * D * 4, m.cs) != cudaSuccess ||
                    cudaEventRecord(m.p2p_ev, m.cs) != cudaSuccess) {
                    err = std::string("prefill: the layer split's P2P hand-off copy: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                next_->hand_in_ = next_->impl_->R;
            } else {
                next_->hand_in_ = h;
            }
            next_->hand_ev_ = hp > 0 ? static_cast<const void*>(m.hand_ev[hand_buf_])
                                     : (p2p_stage ? static_cast<const void*>(&m.p2p_ev) : nullptr);
            next_->hand_pieces_ = hp;
            next_->single_chunk_ = single_chunk;
            next_->pipe_chunked_ = pipe_chunked;
            if (handoff_pipe_worker()) {
                if (!m.hand_worker) m.hand_worker = std::make_unique<HandWorker>();
                next_run_ = m.hand_worker->submit(std::packaged_task<bool()>([this, tokens, c0, T, p0] {
                    const bool r = next_->run_impl(tokens + c0, T, p0, next_err_);
                    (void) cudaGetLastError();   // clear what a thread's end cleared (std::async)
                    return r;
                }));
            } else
            next_run_ = std::async(std::launch::async, [this, tokens, c0, T, p0] {
                strata::aux_cpus::pin_current_thread();
                return next_->run_impl(tokens + c0, T, p0, next_err_);
            });
            hand_buf_ ^= 1;
            continue;   // the last stage reports the chunk (on_chunk)
        }
        if (i8_count_on()) {   // STRATA_I8_COUNT=1: this chunk's entries by path (the counters restart for the next chunk)
            I8Count& c = i8_count();
            std::fprintf(stderr, "strata i8-count: chunk of %lld tokens: %lld layers reached the group walk, %lld on native_expert_i8; routed entries %lld, on native_expert_i8 %lld (%.2f %%), "
                                 "elsewhere in the walk %lld; i8 groups %lld; smallest group average seen %lld entries; few-rows route (grouped kernels, counted in the int8 ones): %lld layers, %lld entries\n",
                         (long long) T, (long long) c.layers, (long long) c.layers_i8, (long long) c.ent, (long long) c.ent_i8, c.ent > 0 ? 100.0 * (double) c.ent_i8 / (double) c.ent : 0.0,
                         (long long) (c.ent - c.ent_i8), (long long) c.groups_i8, (long long) (c.min_avg == INT64_MAX ? -1 : c.min_avg), (long long) c.layers_few,
                         (long long) c.ent_few);
            c = I8Count{};
        }
        if (!dump_final_residuals_64(m.R, T, p0, c0, cs, err)) return false;
        if (const char* const dump = env_cfg::prefill_dump_r_all_path(); dump && *dump) {
            // S25 (draft-layer distillation data, opt-in): every position's final multi-stream residual as BF16
            // (round-to-nearest-even), rows in position order, appended across chunks and requests: [n][hc*n_embd]
            if (!pf_copy_ok(cudaStreamSynchronize(m.cs), err, "full residual dump fence")) return false;
            if (!write_prefill_dump(dump, "ab", "STRATA_PREFILL_DUMP_R_ALL", err, [&](std::FILE* f) {
                constexpr int64_t kRows = 512;
                std::vector<float> rows((size_t) (kRows * D));
                std::vector<uint16_t> out((size_t) (kRows * D));
                for (int64_t t0 = 0; t0 < T; t0 += kRows) {
                    const int64_t nr = std::min<int64_t>(kRows, T - t0);
                    const auto words = (size_t) (nr * D);
                    if (!pf_copy_ok(cudaMemcpy(rows.data(), m.R + t0 * D, words * sizeof(float), cudaMemcpyDeviceToHost),
                                    err, "full residual dump readback")) return false;
                    for (int64_t i = 0; i < nr * D; ++i) {
                        uint32_t u;
                        std::memcpy(&u, &rows[(size_t) i], 4);
                        if ((u & 0x7fffffffu) > 0x7f800000u) {      // a NaN stays a quiet NaN (bf16_bits.hpp)
                            out[(size_t) i] = (uint16_t) ((u >> 16) | 64u);
                            continue;
                        }
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[(size_t) i] = (uint16_t) (u >> 16);
                    }
                    if (std::fwrite(out.data(), sizeof(uint16_t), words, f) != words) return false;
                }
                return true;
            })) return false;
        }
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_rows > 0 && on_taps) {
            if (cudaStreamSynchronize(m.cs) != cudaSuccess) { err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError()); return false; }
            if (!on_taps(tap_dev_, tap_rows, p0 + tap_t0, err)) return false;
        }
#endif
