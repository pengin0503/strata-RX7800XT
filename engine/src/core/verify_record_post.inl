// Split from verify.cpp: Verifier::record_window::post, layer/Alesha loops, and head.
    // ---------------------------------------------------------------- post(l, group): experts, combine
    const bool fuse_head_gr_env =
        strata::core::resolve_fusion_flag("STRATA_FUSE_HEAD_GR", /*fallback_mega_fuse=*/false) ||
        strata::core::resolve_fusion_flag("STRATA_DECODE_HC_WRITE_NORM_FUSE", /*fallback_mega_fuse=*/true);
    const bool fuse_head_gr = fuse_head_gr_env && (le_ == g.n_layers) && (head_ != nullptr && head_->loaded()) &&
                              !cvec().covers(g.n_layers - 1);
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // Capture-time policy, independent of the model/quantization name.
    const bool rank_direct_env = env_opt_bool("STRATA_MOE_RANK_DIRECT") == 1;
#endif
    auto post = [&](int64_t l, int grp, int64_t step_idx) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        const uint32_t ring = (uint32_t) (step_idx * G + grp + 1);
        const int64_t cap = (int64_t) n * K, capx = (int64_t) max_t_ * K;
        int32_t* pl = plan_ + (size_t) grp * (size_t) (plan_i32_ + 16);
        const int32_t* p_counts = pl;
        const int32_t* p_start = pl + 4;
        const int32_t* p_dst = p_start + capx + 1;
        const int32_t* p_tok = p_dst + capx;
        const int64_t ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        auto* p_ptr = reinterpret_cast<unsigned long long*>(pl + ptr_off);
        auto* p_ptr2 = p_ptr + capx;
        const int32_t* p_start2 = pl + ptr_off + 4 * capx;
        float* hit_out = hit_out_ + (size_t) tb * K * N;
        float* parts_out = parts_ + (size_t) tb * K * N;
        const auto& lay = strata::kernels::cpu::expert_layout();
        // plan v0.3 P6: the VRAM groups now; the PCIe groups once the copy engine has landed them in staging.
        // `gy`: the native launch's groups side by side (0: cap, one block row per possible group).
        // `vram`: the groups point into this GPU's expert slots - a layer STRATA_EXPERT_NIBBLE converted holds its
        // gate/up there as 4-bit codes (expert_nibble.hpp); the PCIe share's blobs (host memory, staging) never do.
        auto grouped = [&](const unsigned long long* gp, const int32_t* gs, const int32_t* gn, int64_t gy, float* dst_buf,
                           bool vram) {
            if (lay.native) {
                // the layer's GGUF formats (i-quant gate/up, Q2_0 / IQ4_NL down)
                const auto& f = lay.fmt[(size_t) l];
#if STRATA_EXPERT_NIBBLE_BUILT
                NativeExpertLayout L = vram && strata::core::nibble::layer(l).on
                                           ? native_expert_layout_nib(f.gu_type, f.d_type, f.n_embd, f.n_ff)
                                           : native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#else
                (void) vram;
                NativeExpertLayout L = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
#endif
#if defined(STRATA_HIP_NIBBLE_MIRROR)
                // A mirror is not an ExpertCache layout. No CPU, PCIe or
                // prompt path reads it; raw down data stays at L.down_off.
                if (const uint8_t* mirror_ptr = vram ? strata::core::swift_nibble::codes_for(l) : nullptr) {
                    L.gu_nib = true;
                    L.gu_mirror = mirror_ptr;
                    L.gu_ids = ids_ + tb * K;
                    L.gu_dst = p_dst;
                }
#endif
                if (f.had_d) { L.had_block = f.had_block; L.d_signs = had_sh_; }   // APR: h is rotated in there
                native_expert_grouped(L, gp, gs, gn, p_dst, p_tok, cap, cap,
                                      nat_xq_ + (size_t) tb * (N / 32) * 36, hit_scratch_, dst_buf, cs, gy);
            } else {
                moe_grouped_s2_window(gp, gs, gn, p_dst, p_tok, cap, cap, hit_xq_ + (size_t) tb * (N / 32) * 34,
                                      hit_xs_ + (size_t) tb * (N / 32), hit_scratch_, dst_buf, cs, n);   // (a group holds <= n entries)
            }
        };
        bool hits_in_combine = false;
        bool rank_direct = false;
        bool l2pf_forked = false;
        const auto can_rank_direct = [&] {
#if defined(STRATA_USE_HIP) && defined(__linux__)
            // Both device-hit and host plans list local GPU-written ranks
            // in p_dst[0, counts[1]). The host plan appends PCIe ranks after
            // resident ranks. Only the existing fused-hit arithmetic is
            // eligible; leave split, bypass, adaptive and peer scatter alone.
            return rank_direct_env && hits_in_combine && G == 1 && !batch_rec_ &&
                   lb_ == 0 && le_ == g.n_layers && next_ == nullptr &&
                   !always_publish_ && !adapt_gate_ && !p2p_scatter_ &&
                   !env_nonzero("STRATA_P2P_DECODE_SCATTER") && m_bal_ == nullptr &&
                   m_ymiss_ && hit_out && ((uintptr_t) hit_out & 15u) == 0 &&
                   native_moe_combine_hits_supported(m_ymiss_ + (size_t) tb * K * N,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n);
#else
            return false;
#endif
        };
        if (ar_on()) {
            strata::dispatch::note("experts layer: all-resident device plan, grouped experts straight into the parts (no doorbell, no CPU rows)");
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, parts_out, true);
            stamp(l, 20, grp);
        } else if (dev_hits) {
            strata::dispatch::note("experts layer: partial residency, device_hits_plan (--pcie-frac 0: no flagA/flagB spins, no PCIe staging)");
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
            if (!l2pf.empty() && !prof_on_ && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                if (!fork_shared()) return false;
#if defined(STRATA_USE_HIP)
                // The GPU's hit count (entries, not groups) remains live until ev_join_.
                // stage_inputs() resets m_flag_ before each graph launch; sample it on replay.
                if (swift_mall_)
                    strata::kernels::swift_mall_prefetch(l2pf[(size_t) (l + 1)], p_counts + 1, (int) cap,
                                                         m_flag_, ring, mall_stats_, sh_cs_);
                else
#endif
                    strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                if (!finish_shared()) return false;
                l2pf_forked = true;
            }
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= 8 &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            rank_direct = can_rank_direct();
            if (rank_direct) {
                wait_flag_ge(m_flag_, ring, cs);
                stamp(l, 23, grp);
                strata::dispatch::note("experts layer: rank-owned direct combine (no CPU parts copy)");
            } else {
                const bool fuse_rows = fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;
                if (!fuse_rows) wait_flag_ge(m_flag_, ring, cs);
                stamp(l, 23, grp);
                if (fuse_rows)
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
                if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
            }
        } else {
            strata::dispatch::notef("experts layer: partial residency, plan from %ld (1 = device plan, 0 = host pool), pcie_mode=%ld, remote_opt=%ld", (long) device_plan_, (long) sink_.pcie_mode, (long) (remote_opt_ != nullptr));
            if (device_plan_) {   // E-6: skipped when the device planned this group (all its experts resident)
                wait_flag_ge_or(m_flagA_, ring, skip_ + grp, cs);
                copy_i32_from_mapped_unless(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, skip_ + grp, ring, cs);
            } else {
                if (fuse_wait_on() && !prof_on_ && m_bal_ == nullptr) {   // 143-amdk: one launch for the wait and the copy
                    wait_copy_i32_from_mapped(m_flagA_, ring, pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                } else {
                if (m_bal_ != nullptr)   // set_pcie_balance: the GPU's share starts as the plan arrives
                    wait_flag_ge_stamped(m_flagA_, ring, nullptr, m_bal_ + ((l - lb_) * 2 + grp) * 4, cs);
                else
                    wait_flag_ge(m_flagA_, ring, cs);              // the pool published this group's GPU plan
                copy_i32_from_mapped(pl, m_plan_ + (size_t) grp * (size_t) plan_i32_, plan_i32_, cs);
                }
            }
            stamp(l, 19, grp);
            grouped(p_ptr, p_start, p_counts, 0, hit_out, true);
            stamp(l, 20, grp);
            if (device_plan_) wait_flag_ge_or(m_flagB_, ring, skip_ + grp, cs);
            else if (m_bal_ != nullptr)   // set_pcie_balance: the PCIe part starts
                wait_flag_ge_stamped(m_flagB_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 1, nullptr, cs);
            else wait_flag_ge(m_flagB_, ring, cs);                 // the PCIe share is in staging (DMA) or mapped
            if (sink_.pcie_mode == 2) {                            // stage it with a copy kernel, then point at staging
                const int64_t per = G == 2 ? kStagingBlobs / 2 : kStagingBlobs;
                uint8_t* stage = staging_ + (size_t) (grp * per) * lay.max_blob;
                const unsigned long long* p_dst2 = (const unsigned long long*) (pl + dst2_off_);   // STRATA_ADAPT_FETCH
                // The resident grouped work has consumed p_ptr on cs. Reuse its capx
                // entries as a disjoint destination; p_ptr2 must remain immutable until
                // every CTA has fetched its stripe. The next host plan overwrites both.
                const auto bytes = static_cast<int64_t>(lay.blob_bytes(l));
#if defined(STRATA_USE_HIP) && defined(__linux__)
                if (fetch_rebase_ && !no_pcie_share_ && !batch_rec_ && G == 1 &&
                    lb_ == 0 && le_ == g.n_layers && !next_ && !remote_opt_ && !always_publish_ &&
                    fetch_blobs_rebased(p_ptr2, p_counts + 2, stage, bytes, p_dst2, p_ptr, cs)) {
                    p_ptr2 = p_ptr;
                } else
#endif
                {
                    fetch_blobs(p_ptr2, p_counts + 2, stage, bytes, (int) per, cs, p_dst2);
                    rebase_ptrs(p_ptr2, p_counts + 2, stage, bytes, cs, p_dst2);
                }
            }
            stamp(l, 21, grp);
            // the PCIe share is pcie_frac of the misses: a few groups when the cache is cold, usually none (always none at
            // pcie_frac 0), so its launch is kPcieGroupRows block rows striding over the groups, not cap of them
            grouped(p_ptr2, p_start2, p_counts + 2, kPcieGroupRows, hit_out, false);
            stamp(l, 22, grp);
            if (!l2pf.empty() && !prof_on_ && !device_plan_ && l + 1 < le_ && l2pf[(size_t) (l + 1)].n > 0 && sh_cs_ != nullptr &&
                ev_fork_ != nullptr && ev_join_ != nullptr) {
                // BW-5: the wait for the CPU's rows starts here: pull the next layer's dense weights into L2 meanwhile (joined
                // below the CPU rows via ev_join_, independent of sh_stream_on())
                if (!fork_shared()) return false;
                strata::kernels::l2_prefetch_ranges(l2pf[(size_t) (l + 1)], sh_cs_);
                if (!finish_shared()) return false;
                l2pf_forked = true;
            }
            hits_in_combine = fuse_hits_on() && !prof_on_ && !remote_opt_ && !sg_gated_[grp] && dec_batch && n > 1 &&
                              native_moe_combine_enabled() && n <= 8 &&
                              native_moe_combine_hits_supported(parts_ + (size_t) tb * K * N, shared_ + tb * N, bo_ + tb * N, N, K, n);
            rank_direct = can_rank_direct();
            const bool fuse_rows = !rank_direct && !device_plan_ && fuse_rows_on() && !prof_on_ && !remote_opt_ && dec_batch && m_bal_ == nullptr;   // 143-amdk
            if (rank_direct) {
                // GPU resident and staged groups above are stream-ordered.
                // Keep the CPU release/acquire boundary (skipped on device-planned 0-miss layers), omit the row copy.
                if (device_plan_)
                    wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                else
                    wait_flag_ge(m_flag_, ring, cs);
                stamp(l, 23, grp);
                strata::dispatch::note("experts layer: rank-owned direct combine (no CPU parts copy)");
            } else if (device_plan_) {   // no CPU share when the device planned the group: its rows are zeros
                wait_flag_ge_or(m_flag_, ring, skip_ + grp, cs);
                copy_or_zero_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (long long) n * K * N,
                                         skip_ + grp, ring, cs);
            } else {
                if (!fuse_rows) {
                    if (m_bal_ != nullptr)   // set_pcie_balance: ... and ends as it waits for the CPU's rows
                        wait_flag_ge_stamped(m_flag_, ring, m_bal_ + ((l - lb_) * 2 + grp) * 4 + 2, nullptr, cs);
                    else
                        wait_flag_ge(m_flag_, ring, cs);           // the CPU's share is in the mapped rows
                }
                stamp(l, 23, grp);
                if (remote_opt_)   // #578: the helper's rows come back reduced; skip them as well
                    remote_opt_->copy_rows(parts_out, m_ymiss_ + (size_t) tb * K * N, tb, n, p_dst, p_counts + 1, cs);
                else if (fuse_rows)   // the wait folded into the copy's blocks
                    copy_rows_from_mapped_after(m_flag_, ring, parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                                p_dst, p_counts + 1, cs);
                else if (dec_batch)   // only the CPU rows cross PCIe (p_dst[0, counts[1]) = the GPU's own rows)
                    copy_rows_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K, N,
                                          p_dst, p_counts + 1, cs);
                else
                    copy_from_mapped(parts_out, m_ymiss_ + (size_t) tb * K * N, (int64_t) n * K * N, cs);
            }
            // The direct or fused combine consumes the hit rows without a
            // separate add. The baseline still materializes parts first.
            strata::dispatch::notef("experts layer: cpu rows via %ld (2 = direct, 1 = fused wait+copy, 0 = wait then copy), hits in combine=%ld", (long) (rank_direct ? 2 : fuse_rows ? 1 : 0), (long) hits_in_combine);
            if (!hits_in_combine) moe_hit_add(parts_out, hit_out, p_dst, p_counts + 1, cap, N, cs);
        }
        // Wait when either the shared-expert fork or the L2 prefetch fork ran on sh_cs_ (graph capture requires
        // every forked side stream to join back into cs before cudaStreamEndCapture).
        if (sh_fork || l2pf_forked) {
            if (cudaStreamWaitEvent(cs, ev_join_, 0) != cudaSuccess) {
                err = "verify: side stream join wait failed";
                return false;
            }
        }
        strata::dispatch::notef("combine layer: kind %ld (0 per-token, 1 multi, 2 multi+hits, 3 multi+hits gated, 4 rank-direct)", (long) (sg_gated_[grp] ? 3 : rank_direct ? 4 : hits_in_combine ? 2 : (dec_batch && n > 1 && native_moe_combine_enabled()) ? 1 : 0));
        if (sg_gated_[grp]) {   // STRATA_LFUSE: the shared expert's gate was not applied: the combine applies it (all rows are hits)
            try {
                native_moe_combine_multi_hits_gated(parts_out, w_ + tb * K, shared_ + tb * N, sh_g_ + tb, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (rank_direct) {
            try {
                native_moe_combine_multi_rank_direct(m_ymiss_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1,
                                                     w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify rank-direct combine: " + std::string(e.what()); return false; }
        } else
#endif
        if (hits_in_combine) {
            try {
                native_moe_combine_multi_hits_added(parts_ + (size_t) tb * K * N, hit_out, p_dst, p_counts + 1, w_ + tb * K,
                                                    shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        if (dec_batch && n > 1 && native_moe_combine_enabled()) {   // one launch for the window's rows
            try {
                native_moe_combine_multi(parts_ + (size_t) tb * K * N, w_ + tb * K, shared_ + tb * N, bo_ + tb * N, N, K, n, cs);
            } catch (const std::exception& e) { err = "verify combine: " + std::string(e.what()); return false; }
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.weights = w_ + t * K; mb.shared = shared_ + t * N;
            if (!moe_combine_parts(g, l, K, mb, parts_ + (size_t) t * K * N, bo_ + t * N, cs, err)) return false;
        }
        if (remote_opt_) remote_opt_->combine(bo_ + tb * N, y_dummy_ + tb * N, tb, n,
                              device_plan_ ? skip_ + grp : nullptr, ring, cs);
        stamp(l, 24, grp);
        if (tap_on_ && tap_dev_ != nullptr && !tap_block_input_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            // the layer's completed output: R with this FFN half's write applied (the next layer's read would fold it), the mean of
            // the hc streams, all rows of the group in one launch
            const int64_t nt = (int64_t) tap_layers_.size();
#if defined(STRATA_HAVE_DFLASH2)
            strata::kernels::df2_tap_gr(Rt(tb), HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N,
                                        nt * N, n, N, (int) HC, cs);
#else   // builds without the DFlash2 kernels (Metal, SYCL): the research dump's per-row path
            for (int t = tb; t < te; ++t) {
                if (cudaMemcpyAsync(tap_scratch_, Rt(t), (size_t) HC * N * 4, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                    err = "verify: tap residual copy failed";
                    return false;
                }
                gr_write(tap_scratch_, bo_ + t * N, inj2_ + t * HC, gs, tap_scratch_, cs);
                hc_mean_streams(tap_scratch_, tap_dev_ + ((size_t) t * nt + (size_t) tap_slot_[(size_t) l]) * N, N, (int) HC, cs);
            }
#endif
        }
        if (l == g.n_layers - 1) {
            if (!fuse_head_gr) {
                if (dec_batch && !g_no_multi_gr) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
                else for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                if (cvec().covers(l)) cvec_apply(Rt(tb), l, n, HC * N, nullptr, 0, nullptr, 0, false, cs);
            }
        } else if (cvec().covers(l)) {
            cvec_apply(Rt(tb), l, n, HC * N, bo_ + tb * N, N, inj2_ + tb * HC, HC, true, cs);
        }
        return true;
    };

    const bool alesha_active =
        ss.alesha_loop != nullptr && ss.alesha_loop->is_active() &&
        ss.alesha_gpu != nullptr && ss.alesha_gpu->base != nullptr &&
        lb_ == 0 && le_ == g.n_layers && !batch_rec_ &&
        g.n_layers == strata::loop::alesha_v3::kNumLayers &&
        g.hc == strata::loop::alesha_v3::kNumStreams &&
        g.n_embd == strata::loop::alesha_v3::kHiddenDim;

    if (!alesha_active) {
        for (int grp = 0; grp < G; ++grp)
            if (!pre(lb_, grp, 0)) return false;
        for (int64_t l = lb_; l < le_; ++l)
            for (int grp = 0; grp < G; ++grp) {
                if (!post(l, grp, l - lb_)) return false;
                if (l + 1 < le_ && !pre(l + 1, grp, l + 1 - lb_)) return false;
            }
    } else {
        const int T_passes = ss.alesha_loop->passes();
        const auto& cfg = ss.alesha_loop->adapter().config();
        const size_t r_bytes = static_cast<size_t>(strata::loop::alesha_v3::kStateDim) * sizeof(float);
        if (alesha_a_prelude_ == nullptr || alesha_s_prev_ == nullptr) {
            err = "verify: alesha-v3 scratch buffers not allocated";
            return false;
        }
        const int total_steps = strata::loop::alesha_v3::kCoreStartLayer +
                                T_passes * strata::loop::alesha_v3::kCoreNumLayers +
                                (strata::loop::alesha_v3::kNumLayers - strata::loop::alesha_v3::kCoreEndLayer);
        std::fprintf(stderr, "strata verify: alesha-v3 loop ACTIVE (T_window=%d, passes=%d, total_steps=%d)\n",
                     T, T_passes, total_steps);
        auto flush_pending = [&]() {
            if (dec_batch && !g_no_multi_gr && T > 1)
                gr_write_multi(Rt(0), bo_, inj2_, gs, Rt(0), T, cs);
            else
                for (int t = 0; t < T; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
        };
        int64_t step = 0;
        // Prelude: layers 0..9
        for (int64_t l = 0; l < strata::loop::alesha_v3::kCoreStartLayer; ++l) {
            for (int grp = 0; grp < G; ++grp) {
                if (!pre(l, grp, step, false)) return false;
                if (!post(l, grp, step)) return false;
            }
            ++step;
        }
        flush_pending();
        if (cudaMemcpyAsync(alesha_a_prelude_, Rt(0), (size_t) T * r_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "verify: alesha-v3 prelude copy failed";
            return false;
        }
        // Looped core: layers 10..29 repeated T_passes times
        for (int pass = 0; pass < T_passes; ++pass) {
            if (pass >= 1) {
                for (int t = 0; t < T; ++t) {
                    if (!strata::kernels::alesha_v3_gpu_workspace_entry(
                            *ss.alesha_gpu, cfg,
                            alesha_s_prev_ + (size_t) t * strata::loop::alesha_v3::kStateDim,
                            alesha_a_prelude_ + (size_t) t * strata::loop::alesha_v3::kStateDim,
                            pass, T_passes, Rt(t), cs, err))
                        return false;
                }
            }
            bool next_clear = true;
            for (int64_t l = strata::loop::alesha_v3::kCoreStartLayer; l < strata::loop::alesha_v3::kCoreEndLayer; ++l) {
                for (int grp = 0; grp < G; ++grp) {
                    if (!pre(l, grp, step, next_clear)) return false;
                    if (!post(l, grp, step)) return false;
                }
                ++step;
                next_clear = false;
                if (pass >= 1) {
                    const int mixer_idx = strata::loop::alesha_v3::mixer_index_for_layer(static_cast<int>(l));
                    if (mixer_idx >= 0) {
                        flush_pending();
                        for (int t = 0; t < T; ++t) {
                            if (!strata::kernels::alesha_v3_gpu_cross_pass_mixer(
                                    *ss.alesha_gpu, cfg, mixer_idx, Rt(t),
                                    alesha_s_prev_ + (size_t) t * strata::loop::alesha_v3::kStateDim,
                                    pass, T_passes, Rt(t), cs, err))
                                return false;
                        }
                        next_clear = true;
                    }
                }
            }
            if (!next_clear) flush_pending();
            if (cudaMemcpyAsync(alesha_s_prev_, Rt(0), (size_t) T * r_bytes, cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "verify: alesha-v3 state copy failed";
                return false;
            }
        }
        // Coda: layers 30..39
        for (int64_t l = strata::loop::alesha_v3::kCoreEndLayer; l < strata::loop::alesha_v3::kNumLayers; ++l) {
            const bool cp = (l == strata::loop::alesha_v3::kCoreEndLayer);
            for (int grp = 0; grp < G; ++grp) {
                if (!pre(l, grp, step, cp)) return false;
                if (!post(l, grp, step)) return false;
            }
            ++step;
        }
    }
    if (le_ < g.n_layers) {   // a layer split's earlier stage: hand the residual on, no head
        float* hout = hand_out_ + (size_t) hrow0 * HB;
        if (hflag_out_d_ != nullptr && !batch_rec_) {   // the overlapped split: payload + the next stage's flag
            handoff_publish(hout, R_, (int64_t) T * HC * N, bo_, (int64_t) T * N, inj2_, (int64_t) T * HC, hcount_d_,
                            hflag_out_d_, cs, g_test_drop > 0 ? hdrop_d_ : nullptr);   // the test word only with the hook on
            return true;
        }
        const MappedCopy ranges[3] = {
            {hout, R_, (int64_t) T * HC * N},
            {hout + (size_t) T * HC * N, bo_, (int64_t) T * N},
            {hout + (size_t) T * (HC + 1) * N, inj2_, (int64_t) T * HC}};
        copy_split_handoff(ranges, cs, multi_handoff);
        return true;
    }

    // ---- the head, T columns, and the argmax of each.  The final mixer and the head matvec take at most
    // kFusedGrMaxT columns a launch: a longer window (--lookup-max-t) runs them in chunks of that many columns (one
    // chunk - the same launches as before - for every window up to kFusedGrMaxT tokens)
    stamp(g.n_layers, 0, 0);
    {
        const WeightRef *hn = wt.find("output_hc_norm.weight"), *hd = wt.find("output_hc_down.weight"),
                        *hu = wt.find("output_hc_up.weight");
        if (!hn || !hd || !hu) { err = "verify: an output_hc_* weight is missing"; return false; }
        const bool logits_dump = std::getenv("STRATA_LOGITS_DUMP") != nullptr;
        const bool use_bitplane = head_ != nullptr && head_->loaded() && head_->bitplane() != nullptr &&
                                  T <= 16 && (head_->type() == 8 || T >= 4) && !logits_dump && !lm_head_lora_runtime().ready;
        // Only materialized, unsplit logits reach this path. Direct
        // bitplane and sharded heads own their picks and guards as before.
        auto pick_head = [&](const float* logits, int count, int32_t* picks, uint32_t* flags) {
            if (argmax_rows_wanted()) {
#if defined(STRATA_USE_HIP)
                if (flags && try_guarded_argmax_rows(logits, count, (int) n_vocab_, arg_scratch_, picks, flags, cs)) return;
#endif
                argmax_rows(logits, count, (int) n_vocab_, arg_scratch_, picks, cs);
            } else {
                SamplerParams sp;
                sp.greedy = true;
                sp.temperature = 0.0f;
                sample_tokens(logits, count, (int) n_vocab_, nullptr, 0, sp, picks, cs);
            }
            if (flags) strata::kernels::logits_nonfinite_rows(logits, count, (int) n_vocab_, flags, cs);
        };
      for (int h0 = 0; h0 < T; h0 += kFusedGrMaxT) {
        const int HT = std::min(T - h0, kFusedGrMaxT);   // this chunk's columns: h0 .. h0 + HT
        // S25 (STRATA_HC_Q8=1): the final mixer from the GGUF's Q8_0 projections too, through the same multi read
        // (no pending write, no inject)
        const bool mix_q8 = hd->hc_q8 != nullptr && hu->hc_q8 != nullptr && head_ != nullptr && head_->loaded();
        bool q8_head = false;   // the fused read wrote the head's q8_1 activation image (xq_) itself
        strata::dispatch::notef("head: final mixer q8=%ld fuse_head_gr=%ld native_head=%ld", (long) mix_q8, (long) fuse_head_gr, (long) (head_ != nullptr && head_->loaded()));
        if (head_ != nullptr && head_->loaded())   // the head matrix itself is counted by native_mmvq / native_mmvq_il (n_out = the vocabulary)
            strata::dispatch::notef("head: type %ld, T=%ld columns, vocabulary %ld", (long) head_->type(), (long) T, (long) n_vocab_);
        if (mix_q8) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = fuse_head_gr;
                if (fuse_head_gr) {
                    a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                    a.inject_out = head_inj_;
                }
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.w_inject = nullptr;
                a.q8_down = (const uint8_t*) hd->hc_q8; a.q8_up = (const uint8_t*) hu->hc_q8;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        }
        else if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = true;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj2_ + t * HC;
                a.w_norm = (const float*) hn->data;
                a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data;
                a.w_inject = nullptr;
                a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr;
                a.rs = rs_ + t * HC;
                a.inject_out = head_inj_;
                a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr && head_ != nullptr && head_->loaded()) {
                    a.q8_cnt = qcnt_;
                    a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36;
                }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else if (head_mix_multi_enabled() && head_ != nullptr && head_->loaded()) {
            // the final mixer, the window's tokens in one read (fused_gr_read_multi without the pending write: the
            // last layer's write was done above; its sums are gr_read's)
            if (hn->kind != WeightKind::F32 || hd->kind != WeightKind::Bf16InF32 || hu->kind != WeightKind::Bf16InF32) {
                err = "verify: the output_hc_* weights have the wrong engine forms";
                return false;
            }
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = h0; t < h0 + HT; ++t) {
                FusedGrArgs& a = fa[t - h0];
                a.R = Rt(t); a.R_out = Rt(t); a.apply = false;
                a.w_norm = (const float*) hn->data; a.w_down = (const uint16_t*) hd->data;
                a.w_up = (const uint16_t*) hu->data; a.eps = EPS;
                a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC; a.mixed = head_mixed_ + t * N;
                if (qcnt_ != nullptr) { a.q8_cnt = qcnt_; a.q8_mixed = xq_ + (size_t) (t - h0) * (N / 32) * 36; }
            }
            q8_head = fused_gr_read_multi(fa, HT, xn_ + (size_t) h0 * HC * N, cs);
        } else {
            for (int t = h0; t < h0 + HT; ++t) {
                BlockBuffers bb = ss.block;
                bb.R = Rt(t);
                bb.mixed = head_mixed_ + t * N;
                if (head_ != nullptr && head_->loaded()) {
                    if (!lm_head_mix(wt, g, bb, cs, err)) return false;
                } else if (!lm_head(wt, g, bb, head_logits_ + (size_t) t * n_vocab_, cs, err)) {
                    return false;
                }
            }
        }
        if (head_ != nullptr && head_->loaded()) {
            try {
                float* const hl = head_logits_ + (size_t) h0 * (size_t) n_vocab_;
                if (!q8_head) native_quantize_q8_1(head_mixed_ + (size_t) h0 * N, xq_, (int) N, HT, cs);   // (else the fused read wrote this chunk's image at xq_)
                uint32_t* const nf_dst = nan_guard_on() && m_nf_ != nullptr
                                             ? m_nf_ + (size_t) h0 * strata::kernels::kNonfiniteBlocks
                                             : nullptr;
                if (head_->is_split() && T <= head_->max_split_t()) {
                    head_->run_verify_split(xq_, xil_, head_logits_, h0, HT, mmvq_il, arg_scratch_, m_out_ + h0,
                                            nf_dst, cs);
                } else if (head_->head_screen_2bit() != nullptr && HT <= 6 && !logits_dump &&
                           !lm_head_lora_runtime().ready && argmax_rows_wanted() &&
                           (sampling_.greedy || sampling_.temperature <= 0.f) &&
                           strata::kernels::head_screen_2bit_argmax(
                               head_->head_screen_2bit(), nullptr, xq_, (int) HT,
                               m_out_ + h0, cs, nf_dst, strata::kernels::kNonfiniteBlocks,
                               h0 == 0 && HT == T && !batch_rec_ ? head_screen : nullptr)) {
                    if (!bitplane && h0 > 0) {
                        pick_head(head_logits_, h0, m_out_, nan_guard_on() ? m_nf_ : nullptr);
                    }
                    bitplane = true;
                } else if (use_bitplane && strata::kernels::vhead_bitplane_argmax(head_->bitplane(), xq_, HT, m_out_ + h0, cs,
                                                                           nf_dst, strata::kernels::kNonfiniteBlocks)) {
                    if (!bitplane && h0 > 0) {
                        pick_head(head_logits_, h0, m_out_, nan_guard_on() ? m_nf_ : nullptr);
                    }
                    bitplane = true;
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
                } else if (T == 1 && env_opt_bool("STRATA_Q6_HEAD_REDUCE") == 1 &&
                           head_->type() == 14 && !head_->is_split() && !head_->on_host() && !head_->bitplane() &&
                           !batch_rec_ && !always_publish_ && lb_ == 0 && !next_ && !remote_opt_ &&
                           !lm_head_lora_runtime().ready && !q8_head && nf_dst && argmax_rows_wanted() &&
                           (sampling_.greedy || sampling_.temperature <= 0.f) &&
                           !(mmvq_il && native_mmvq_il_supported(14, 1, (int) n_vocab_)) &&
                           try_q6_head_reduce(head_->weights(), xq_, hl, (int) N, (int) n_vocab_, T, m_out_, nf_dst, cs)) {
                    // Like bitplane, this graph writes the pick + every guard, not logits.
                    // ReplayHeads forces materialization for any later consumer (including
                    // a dump or a change of sampler), using this same unfused Q8_1 input.
                    static_assert(strata::kernels::kNonfiniteBlocks == strata::kernels::guarded_head::stripes);
                    bitplane = true;
#endif
                } else {
                    if (mmvq_il && strata::kernels::native_mmvq_il_supported(head_->type(), (int) HT, (int) n_vocab_)) {
                        if (HT >= 2) strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, (int) HT, cs);
                        strata::kernels::native_mmvq_il(head_->type(), head_->weights(), xq_, xil_, hl, (int) N,
                                                        (int) n_vocab_, (int) HT, cs);
                    } else {
                        // Only witness the complete native Swift target head. Neither a draft
                        // subset nor quantized/partial logits from another dispatch can count.
                        if (q6_wide && h0 == 0 && HT == T && head_->type() == 14 &&
                            !head_->is_split() && !head_->on_host() && !batch_rec_ &&
                            lb_ == 0 && !next_ && N == q6_head_reduce::width && n_vocab_ == q6_head_reduce::vocab && T <= 3) {
                            q6_head_reduce::ObserveWideRoute observer(q6_wide);
                            native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                        } else {
                            native_mmvq(head_->type(), head_->weights(), xq_, hl, (int) N, (int) n_vocab_, HT, cs);
                        }
                    }
                    // If an earlier chunk used bitplane argmax directly into m_out_ and this chunk fell back to logits,
                    // finalize argmax/nan-guard for this chunk so m_out_ + h0 is never left unpopulated.
                    if (bitplane) {
                        pick_head(hl, HT, m_out_ + h0, nf_dst);
                    }
                }
            } catch (const std::exception& e) {
                err = std::string("verify head: ") + e.what();
                return false;
            }
        }
      }   // the head's column chunks
        // Greedy, the default, is recorded here as before (no extra launch or sync per window). A request that
        // samples or penalizes is sampled again host-side after the replay (run()) with its own parameters and a
        // fresh draw counter: a captured sampler would bake them in and replay the same draws forever.
        if (!bitplane && !(head_ != nullptr && head_->loaded() && head_->is_split() && T <= head_->max_split_t())) {
            pick_head(head_logits_, T, m_out_, nan_guard_on() ? m_nf_ : nullptr);
        }
    }
    stamp(g.n_layers, 1, 0);
    if (tap_on_ && !batch_rec_ && tap_file_ != nullptr && !tap_split_ && tap_dev_ != nullptr && m_tap_ != nullptr)
        copy_from_mapped(m_tap_, tap_dev_, (int64_t) T * (int64_t) tap_layers_.size() * N, cs);
    if ((page_wave || wide_masks) && lb_ == 0 && le_ == g.n_layers && nQall == 10 &&
        g.n_layers == 40 && ss.alesha_loop == nullptr) {
        if (page_wave) *page_wave = page_coverage.complete(nQall * T, sel_dense_);
        if (wide_masks) *wide_masks = masks_coverage.complete(nQall * T, false);
    }
    if (hc_folded) *hc_folded = request_fold && fold_receipt.complete(G);
    if (hc_input) {
        *hc_input = 0;
        if (request_input && input_receipt.complete(G)) {
            *hc_input = HcInputStage::kInput;
            if (down_pair_receipt.complete(G)) *hc_input |= HcInputStage::kDownPair;
            if (local_q8_receipt.complete(G)) *hc_input |= HcInputStage::kLocalQ8;
            if (exact_down_receipt.complete(G)) *hc_input |= HcInputStage::kExactDown;
        }
    }
    return true;
