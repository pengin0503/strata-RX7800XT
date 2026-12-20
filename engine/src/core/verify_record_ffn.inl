// Split from verify.cpp: FFN read, router, shared expert, and quantization inside Verifier::record_window::pre.
        stamp(l, 16, grp);
        const bool q8_ffn = gr_read_group(1, true, inj_, inj2_);   // true: nat_xq_ holds the MoE input's q8_1 (STRATA_QFUSE)
        stamp(l, 32, grp);   // the profile only: the FFN-side read ends here, the router starts
        // with CPU experts in the window the shared expert forks off once the doorbell is published (it no longer
        // competes with it for the GPU's first microseconds); STRATA_SH_FORK_LATE=0 forks at the top as before
        cudaStream_t sh_stream = sh_fork ? sh_cs_ : cs;
        if (sh_fork && !sh_fork_late && !fork_shared()) return false;
        // the window's rows routed in 2 launches (one router GEMV reading the weight once, one
        // top-10) instead of 2 per token; every row's arithmetic is the single-token call's (STRATA_DEC_BATCH=0: old)
        const WeightRef* w_router = v.get("ffn_gate_inp.weight");
        // S26 STRATA_LFUSE=1: the shared expert's gate row rides in the router GEMV launch, its sigmoid + row scale
        // move into the combine, gate + up share one launch (all bitwise; resident combine path, 2-8 rows only)
        const WeightRef* w_sgi = lfuse_gate && n > 1 && n <= 8 ? v.get("ffn_gate_inp_shexp.weight") : nullptr;
        bool sg_ready = false;
        const bool native_router_256 = use_router_256 &&
                                       w_router != nullptr && w_router->kind == WeightKind::Bf16InF32 &&
                                       native_router_topk_supported((int) NE, (int) K);
        const bool native_router_batched = dec_batch && n > 1 && w_router != nullptr && native_router_enabled() &&
                                           ((NE == 512 && K == 10) || native_router_256);
        bool fused_router_plan_done = false;
        const bool swift_solo = (swift_router_t1_plan_ || swift_resident_plan_mask_) &&
            !batch_rec_ && !always_publish_ && !rs_on_ && !prof_on_ && !remote_opt_ &&
            lb_ == 0 && le_ == g.n_layers && next_ == nullptr && hand_in_ == nullptr && hand_out_ == nullptr &&
            hits_.d_res != nullptr && !(dev_hits && swift_resident_margin_ > 0.f);
        if (swift_router_t1_plan_ && swift_solo && ar_on() && m_plan_err_ && T == 1 && n == 1) {
            // Keep the actual T1 projection, PR18 hooks and dynamic router
            // fallbacks in moe_route; change only the post-projection launch.
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + tb * NE;
            mb.ids = ids_ + tb * K;
            mb.weights = w_ + tb * K;
            SwiftRouterT1Plan plan{hits_.d_res + l * NE, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, m_plan_err_};
            if (!moe_route(wt, g, l, K, mb, mixed_ + tb * N, cs, err, nullptr, &plan)) return false;
            fused_router_plan_done = plan.used;
            if (plan.used) strata::dispatch::note("router: Swift T1 resident fused");
        } else if (native_router_batched) {
            if (w_router->data == nullptr) {
                err = "verify: router weight has null data";
                return false;
            }
            try {
                if (w_sgi != nullptr && w_sgi->data != nullptr)
                    sg_ready = bf16_gemv_fp32_mmvf_multi_aux(mixed_ + tb * N, N, (const uint16_t*) w_router->data,
                                                             logits_ + tb * NE, NE, N, NE, n,
                                                             (const uint16_t*) w_sgi->data, sh_g_ + tb, 1, cs);
                if (!sg_ready)
                bf16_gemv_fp32_mmvf_multi(mixed_ + tb * N, N, (const uint16_t*) w_router->data, logits_ + tb * NE, NE, N,
                                          NE, n, cs);
                if (NE == 512 && K == 10)
                    native_router_top10_multi(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n, cs);
                else {
                    const bool can_fuse_rp = ar_on() && hits_.d_res != nullptr &&
                                             !(rs_on_ && G == 1 && n <= 16 && T <= 16) &&
                                             !(dev_hits && swift_resident_margin_ > 0.f) &&
                                             router_plan_arrivals_ != nullptr;
                    if (can_fuse_rp) {
                        fused_router_plan_done = router_top10_resident_plan(
                            logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K,
                            hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                            plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, m_plan_err_,
                            router_plan_arrivals_ + grp, cs);
                    }
                    if (!fused_router_plan_done)
                        // Match T=1 moe_route() bit-for-bit (Wave32 1-wave double-precision router_top10_w32_256_kernel
                        // on gfx1101) so speculative T>1 windows never diverge from plain T=1 decode.
                        router_top10(logits_ + tb * NE, n, (int) NE, (int) K, ids_ + tb * K, w_ + tb * K, cs);
                }
            } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
        } else if (dec_batch && route_window_on()) {
            // a router the native one does not take (it is 512 x 10 only: the Coder's 256 experts) for the whole
            // window in one multi-column BF16 projection and one top-k, bitwise the per-token calls
            // (route_window_parity).  gfx906: ~3 ms of a ~55 ms verify window on 2x MI50; gfx1201 (R9700, Coder
            // IQ1_M, --spec 4): the routing 3.34 -> 1.39 ms a window, decode +9%.  STRATA_ROUTE_PER_TOKEN=1 or
            // STRATA_ROUTE_WIN=0: the per-token calls.
            if (!moe_route_window(wt, g, l, K, ss.moe, mixed_ + tb * N, logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, n,
                                  cs, err))
                return false;
        } else
        for (int t = tb; t < te; ++t) {
            MoEBuffers mb = ss.moe;
            mb.logits = logits_ + t * NE; mb.ids = ids_ + t * K; mb.weights = w_ + t * K;
            if (!moe_route(wt, g, l, K, mb, mixed_ + t * N, cs, err, nullptr)) return false;
        }
        stamp(l, 33, grp);   // the routing (projection + top-k) done; what follows in 17 is the plan / doorbell
        strata::dispatch::notef("router layer: batched native router=%ld, shared-expert gate in the router launch=%ld, route_prior=%ld", (long) native_router_batched, (long) sg_ready, (long) (route_prior > 0.0f));
        // STRATA_ROUTE_PRIOR=lambda (changes the output): the top-10 picked again with a logit bonus for the resident
        // experts; the weights stay the router's (route_prior.cu).  g_route_prior() above: off unless STRATA_ROUTE_PRIOR is set
        // (measured on an RTX 3060 12 GB at 2.0: story +37.6%, code +35.2%; on an RTX PRO 5000 72 GB -1.9% / -0.5%, on 2x RTX A4000
        // -4.2% / +11.0%, so it only helps a card that streams most experts).
        if (route_prior > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr)
            route_prior_top10(logits_ + tb * NE, hits_.d_res + l * g.n_expert, route_prior, ids_ + tb * K, w_ + tb * K, n, cs);
        const auto& rr_cfg = route_resident_cfg();
        if (rr_cfg.margin > 0.0f && NE == 512 && K == 10 && hits_.d_res != nullptr) {
            // STRATA_ROUTE_RESIDENT: after the router, before the plan/doorbell read ids_/w_ (opt-in, changes the output)
            try {
                native_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n,
                                      rr_cfg.margin, rr_cfg.lo, rr_cfg.hi,
                                      rr_stats_ != nullptr ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify route-resident: " + std::string(e.what()); return false; }
        }
#if defined(STRATA_USE_HIP)
        // All three projection paths above publish logits. Resolve the swaps
        // before either the GPU hit plan or the CPU doorbell sees a row.
        if (dev_hits && swift_resident_margin_ > 0.f) {
            if (l == 0 && grp == 0)
                std::fprintf(stderr, "strata verify: experimental Swift resident routing ranks 7..8, margin=%g T=%d, changes output\n",
                             (double) swift_resident_margin_, T);
            try {
                native_swift_route_resident(logits_ + tb * NE, ids_ + tb * K, w_ + tb * K,
                                            hits_.d_res + l * NE, n, swift_resident_margin_,
                                            rr_stats_ ? rr_stats_ + (n <= 8 ? 4 : 0) : nullptr, cs);
            } catch (const std::exception& e) { err = "verify Swift resident: " + std::string(e.what()); return false; }
        }
#endif
        if (rs_on_ && G == 1 && n <= 16 && T <= 16)
            strata::kernels::route_marginal_stats(ids_ + tb * K, n, (int) K, rs_dev_ + ((size_t) T * (size_t) g.n_layers + (size_t) l) * 16, cs);
        const int tail_rank = tail_renorm_env ? strata::core::tail_skip_rank() : 0;
        if (tail_rank > 0 && !ar_on() && !batch_rec_ && remote_opt_ == nullptr && hits_.d_res != nullptr) {
            route_tail_renorm(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K, (int) g.n_expert,
                              tail_rank, cs);
        }
        // Phase C1 (standalone opt-in STRATA_COLD_DYNAMIC_TOPK=1, default OFF): prunes up to max_cold_drops low-weight
        // CPU-offloaded cold tail experts per token while preserving 100% of VRAM-resident hot experts and renormalizing.
        if (cold_topk_cfg.enabled && !ar_on() && !batch_rec_ && remote_opt_ == nullptr && hits_.d_res != nullptr) {
            route_cold_dynamic_topk(ids_ + tb * K, w_ + tb * K, hits_.d_res + l * g.n_expert, n, (int) K,
                                    (int) g.n_expert, cold_topk_cfg.max_cold_drops, cold_topk_cfg.min_active_experts,
                                    static_cast<float>(cold_topk_cfg.weight_threshold), cs);
        }
        auto mask_plan = [&](bool all) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if (swift_resident_plan_mask_ && swift_solo && n >= 4 && n <= 8 &&
                try_swift_resident_plan_mask(ids_ + tb * K, n * (int) K,
                    hits_.d_res + l * NE, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                    plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, m_plan_err_, all, cs)) {
                strata::dispatch::note(all ? "router: Swift resident mask groups" : "router: Swift partial-hit mask groups");
                return true;
            }
#else
            (void) all;
#endif
            return false;
        };
        if (ar_on()) {
            if (!fused_router_plan_done && !mask_plan(true)) {
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, nullptr, 0, cs, m_plan_err_);
            }
        } else {
            const bool swift_mid = dev_hits && swift_topk_.enabled() && SwiftMidTopK::middle(l);
#if defined(STRATA_USE_HIP)
            if (swift_mid) {
                if (l == 6 && grp == 0)
                    std::fprintf(stderr, "strata verify: experimental Swift top-k layers 6..33, mass=%g (0=fixed 6), T=%d, changes output\n",
                                 (double) swift_topk_.mass, T);
                swift_mid_hits_plan(ids_ + tb * K, w_ + tb * K, swift_topk_.mass, n,
                                    hits_.d_res + l * g.n_expert, hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                    plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
            } else
#endif
            if (dev_hits) {
                if (!mask_plan(false))
                    resident_hits_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                                       hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                                       plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, cs);
            } else if (device_plan_)   // E-6: every routed expert resident: this group's plan without the host
                resident_plan(ids_ + tb * K, n * (int) K, (int) K, hits_.d_res + l * g.n_expert, (int) g.n_expert,
                              hits_.cache_base, slot_off_d_, (long long) hits_.blob,
                              plan_ + (size_t) grp * (size_t) (plan_i32_ + 16), (long long) max_t_ * K, skip_ + grp,
                              (uint32_t) (step_idx * G + grp + 1), cs);
#if defined(STRATA_USE_HIP)
            if (g_doorbell_store)   // #649 A/B: the step's ring stored, not incremented over PCIe
                doorbell_publish_value(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                       m_ids_ + tb * K, m_w_ + tb * K, m_seq_, (uint32_t) (step_idx * G + grp + 1), cs);
            else
#endif
            // #578: the helper GPUs reduce with the routing weights - publish them; set_always_publish: the rows
            // whatever the device's residency table says (pipelined windows)
            // Swift publishes the actual post-pruning zeroes; host and GPU never decide K independently.
            if (remote_opt_ || always_publish_ || swift_mid)
                doorbell_publish(xm, ids_ + tb * K, w_ + tb * K, (int64_t) n * N, (int64_t) n * K, m_x_ + tb * N,
                                 m_ids_ + tb * K, m_w_ + tb * K, m_seq_, cs);
            else {
                const int32_t* layer_res = hits_.d_res != nullptr ? (hits_.d_res + l * g.n_expert) : nullptr;
                doorbell_publish_res(xm, ids_ + tb * K, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                                     m_x_ + tb * N, m_ids_ + tb * K, m_seq_, cs);
            }
            if (sh_fork_late && !fork_shared()) return false;
        }
        stamp(l, 17, grp);
        const auto& exp_lay = strata::kernels::cpu::expert_layout();
        bool qdedup = false;   // STRATA_VERIFY_QDEDUP took effect: the experts' q8_1 image of xm is already made
        {
            const WeightRef *wgi = w_sgi != nullptr ? w_sgi : need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                            *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
            if (!wgi || !wsg || !wsu || !wsd) return false;
            if (wgi->data == nullptr) { err = "verify: shared expert gate input weight has null data"; return false; }
            if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
                !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
                return false;
            NativeSharedWeights nsw;
            nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
            nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
            nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
            nsw.q8_1 = sh_fork ? sh_xq_ : xq_;
            nsw.q8_1_il = (sh_fork || !mmvq_il) ? nullptr : xil_;
            // STRATA_VERIFY_QDEDUP=1 (not with the forked shared-expert stream, which quantizes into its own buffer): the
            // experts' q8_1 image of xm is made first and the shared expert's gate/up read it (quantize_q8_1_rows and
            // native_quantize_q8_1 write the same bytes)
            qdedup = qdedup_enabled && !sh_fork && exp_lay.native;
            // When STRATA_SH_STREAM=1 and STRATA_QFUSE_HC=1 both fire on a non-Hadamard layer, nat_xq_ already
            // holds xm's q8_1 image before ev_fork_ and is read-only for the rest of the layer.
            const bool sh_q8_reuse = sh_reuse_enabled && q8_ffn && exp_lay.native && !exp_lay.fmt[(size_t) l].had_gu;
            if (qdedup && !q8_ffn) quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            if (!shared_expert_native_bf16_enabled()) {
                // Rows [tb, te) are contiguous in mixed_ and sh_bf16_; one bulk launch avoids n-1 extra launches
                f32_to_bf16_bulk(mixed_ + tb * N, sh_bf16_ + tb * N, (int64_t) n * N, sh_stream);
            }
            try {
                shared_expert_multi(n, xm, sh_bf16_ + tb * N, nsw, (const uint16_t*) wgi->data, sh_gate_ + (size_t) tb * g.n_ff,
                                    sh_up_ + (size_t) tb * g.n_ff, sh_g_ + tb, shared_ + tb * N, N, g.n_ff, sh_stream,
                                    (qdedup || sh_q8_reuse) ? (const void*) (nat_xq_ + (size_t) tb * (N / 32) * 36) : nullptr,
                                    (sg_ready ? 1 : 0) | (lfuse_pair && n > 1 && n <= 8 ? 2 : 0));
                sg_gated_[grp] = sg_ready;
            } catch (const std::exception& e) {
                err = std::string("verify shared expert: ") + e.what();
                return false;
            }
            if (sh_fork && !finish_shared()) return false;
        }
        if (exp_lay.native) {
            // APR: Hadamard-folded gate/up take H (s * x); xm itself stays as it is (the shared expert above and the
            // doorbell copy for the CPU pool, which rotates its own in native_quant_act). The q8_1 image of xm that
            // STRATA_QFUSE / STRATA_VERIFY_QDEDUP may already have written is of the unrotated input, so a folded layer
            // always rewrites it from the rotated rows (same stream, after the shared expert has read it).
            const auto& f = exp_lay.fmt[(size_t) l];
            if (f.had_gu) {   // nat_xr_ exists: init carved it because this layer is folded (had_gu_any)
                hadamard_rows(xm, nat_xr_ + (size_t) tb * N, n, N, f.had_block, had_sx_, cs);
                quantize_q8_1_rows(nat_xr_ + (size_t) tb * N, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            } else if (!qdedup && !q8_ffn) {
                quantize_q8_1_rows(xm, n, N, nat_xq_ + (size_t) tb * (N / 32) * 36, cs);
            }
        } else
            quantize_q8_0_scaled(xm, hit_xq_ + (size_t) tb * (N / 32) * 34, hit_xs_ + (size_t) tb * (N / 32), (int64_t) n * N, cs);
        stamp(l, 18, grp);
        return true;
