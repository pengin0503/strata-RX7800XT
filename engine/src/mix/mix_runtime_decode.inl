// Extracted from mix_main.cpp (MixRuntime decode & speculative verify/commit loops).
    void hc_read(const strata::core::Mix1HcWeights& hw) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, 1, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_f32(
            hw.up.d_w, d_t, d_hn, d_x, kHc, kD, kHcRank, stream);
    }

    void hc_read_batch(const strata::core::Mix1HcWeights& hw, int N) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, N, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_batch_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, N, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_batch_f32(
            hw.up.d_w, d_t, d_hn, d_x, N, kHc, kD, kHcRank, stream);
    }

    void apply_lm_head_loras(int N) const {
        if (N <= 0 || lm_head_loras.empty()) return;
        const auto& head = model.lm_head();
        for (const auto& lp : lm_head_loras) {
            if (lp.scale == 0.0f) continue;
            if (lp.A && lp.B && lp.rank > 0) {
                strata::kernels::mix_lm_head_lora_add_f16_f32(
                    lp.A, lp.B, d_x, d_lora_z, d_logits, N, head.N, lp.rank, head.K, lp.scale, stream);
            }
        }
    }

#if defined(__HIP_PLATFORM_AMD__)
    // Opt-in Track 2/8 small-batch (B <= 16) Wave32 bitmask CSR + dedup router hook.
    // Default-OFF unless STRATA_MOE_BITMASK_CSR=1 AND caller supplies a preallocated workspace.
    bool try_dispatch_moe_bitmask_csr_route_and_pack(
        int B,
        int eff_top_k,
        bool norm_topk,
        float scale,
        strata::kernels::gfx1101_moe::MoeBitmaskCsrWorkspace* ws) const noexcept {
        if (!ws || B < 1 || B > strata::kernels::gfx1101_moe::kMaxSmallBatch || B > kMaxN) return false;
        if (!strata::kernels::gfx1101_moe::moe_bitmask_csr_enabled()) return false;
        return strata::kernels::gfx1101_moe::dispatch_moe_route_and_pack_dedup_wave32(
            d_rlog, d_ridx, d_rw, *ws, B, kNExp, eff_top_k, norm_topk, scale, stream);
    }
#endif

    void enqueue_40l_verify_body(int N, const DecodeStepEnvSnapshot* pre_env = nullptr,
                                 strata::kernels::gfx1101_moe::MoeBitmaskCsrWorkspace* bitmask_csr_ws = nullptr) {
        if (N <= 0 || N > kMaxN) return;
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        runtime_err_.clear();
        strata::q4lite::gpu::hc_repeat(d_embed, N, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                // Overlap norm_query(d_h) on stream2 with key+value GEMV + norm_key on stream.
                (void)hipEventRecord(ev_fork, stream);
                (void)hipStreamWaitEvent(stream2, ev_fork, 0);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, N, kHc, kD, kEps, d_ple_qn, stream2);
                (void)hipEventRecord(ev_join, stream2);
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, N, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, N, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, N, L.ple.value.N, L.ple.value.K, stream);
                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, N, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, N, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_only(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist,
                                                   N, kHD, kPleConvK, kNgram, stream);
            }

            hc_read_batch(L.hc_attn, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            if (!L.is_qsa) {
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_pair_batch_f32(
                        L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, gdn_vb[il].qkv, L.gdn.qkv.N,
                        L.gdn.z.d_codes, L.gdn.z.d_scale, gdn_vb[il].z, L.gdn.z.N,
                        d_xr, N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, gdn_vb[il].qkv,
                                                             N, L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, gdn_vb[il].z,
                                                             N, L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                             kMadA, kMadB, stream);
                }
                if (has_layer_lora) {
                    apply_gdn_qkv_z_lora(layer_loras[il], d_x, d_layer_lora_z,
                                         gdn_vb[il].qkv, gdn_vb[il].z, N, L.gdn.qkv.N, L.gdn.z.N, kD, stream);
                }
                if (use_micro_fuse) {
                    strata::kernels::mix_gdn_ab_gates_batch_f32(
                        L.gdn.a, L.gdn.b, d_x, L.gdn.dt_bias, L.gdn.ssm_a,
                        gdn_vb[il].gate, gdn_vb[il].beta, N, gdn_shape.hv, kD, stream);
                } else {
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, N, d_a, d_b, stream);
                    strata::kernels::mix_gdn_gates_f32(d_a, d_b, L.gdn.dt_bias, L.gdn.ssm_a,
                                                       gdn_vb[il].gate, gdn_vb[il].beta, gdn_shape.hv, N, stream);
                }
                strata::kernels::gdn_conv_l2_multi(gdn_states[il].hist, gdn_vb[il].qkv, L.gdn.conv, gdn_vb[il].h,
                                                   gdn_shape.conv_dim(), 2 * gdn_shape.hk, kEps, N, stream);
                strata::kernels::gdn_step_norm_multi(gdn_states[il].S, gdn_vb[il].h, gdn_shape.conv_dim(),
                                                     gdn_vb[il].gate, gdn_vb[il].beta, gdn_vb[il].z, L.gdn.norm,
                                                     kEps, d_mix_out, gdn_shape.hk, gdn_shape.hv, N, nullptr, stream);
                gdn_vb[il].n = N;
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                         N, L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, N, kD, 4096, stream);
                }
            } else {
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_triple_batch_f32(
                        L.attn.q.d_codes, L.attn.q.d_scale, d_qkv, L.attn.q.N,
                        L.attn.k.d_codes, L.attn.k.d_scale, d_k, L.attn.k.N,
                        L.attn.v.d_codes, L.attn.v.d_scale, d_v, L.attn.v.N,
                        d_xr, N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                             N, L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                             N, L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                             N, L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                             kMadA, kMadB, stream);
                }
                if (has_layer_lora) {
                    apply_dense_lora_list(layer_loras[il].attn_q, d_x, d_layer_lora_z, d_qkv, N, L.attn.q.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_k, d_x, d_layer_lora_z, d_k, N, L.attn.k.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_v, d_x, d_layer_lora_z, d_v, N, L.attn.v.N, kD, stream);
                }
                strata::kernels::mix_bf16_gemv_batch_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, N, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_win_dev, attn_vb[il],
                                                     N, d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, runtime_err_, /*preserve_tail=*/true)) {
                    (void)hipGetLastError();
                    std::fprintf(stderr, "ERROR: attn_window_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                         N, L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, N, kD, 4096, stream);
                }
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, N, kHc, kD, stream);

            hc_read_batch(L.hc_mlp, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            if (use_fuse_dense_proj) {
                strata::kernels::mix_mad1_gemv_pair_batch_f32(
                    L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_sh_g, L.moe.sh_gate.N,
                    L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_sh_u, L.moe.sh_up.N,
                    d_xr, N, L.moe.sh_gate.K, L.moe.sh_gate.bits, L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            } else {
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                         N, L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                         L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                         N, L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                         L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            }
            if (has_layer_lora) {
                apply_dense_lora_list(layer_loras[il].sh_gate, d_x, d_layer_lora_z2, d_sh_g, N, kIShared, kD, stream2);
                apply_dense_lora_list(layer_loras[il].sh_up, d_x, d_layer_lora_z2, d_sh_u, N, kIShared, kD, stream2);
            }
            const bool need_sh_lora = (has_layer_lora && has_active_lora(layer_loras[il].sh_down));
            if (use_micro_fuse && !need_sh_lora) {
                strata::kernels::mix_swiglu_fwht128_batch_f32(d_sh_g, d_sh_u, d_sh_ar, N, kIShared, stream2);
            } else {
                strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, N * kIShared, stream2);
                strata::kernels::mix_fwht128_batch_f32(d_sh_a, d_sh_ar, N, kIShared, stream2);
            }
            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                                     N, L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                                     L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            if (need_sh_lora) {
                apply_dense_lora_list(layer_loras[il].sh_down, d_sh_a, d_layer_lora_z2, d_sh_y, N, kD, kIShared, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);
            if (l2pf_cfg.enabled() && il + 1 < kLayers && l2pf_sets[il + 1].n > 0) {
                strata::kernels::l2_prefetch_ranges(l2pf_sets[il + 1], stream2);
            }

            const int eff_top_k = step_env.top_k_for_layer(il);
            const bool need_mass_prune = (step_env.mass_th > 0.0f && il >= 6 && il <= 35);
            const bool vc_has_moe_lora = has_layer_lora &&
                (has_active_lora(layer_loras[il].moe_gate) ||
                 has_active_lora(layer_loras[il].moe_up) ||
                 has_active_lora(layer_loras[il].moe_down));
            const bool use_dedup_here = (use_dedup_moe && N >= 2 && N <= 4) || (vc_has_moe_lora && N >= 1 && N <= kMaxN);
            const bool fuse_dedup_in_router = use_dedup_here && !need_mass_prune &&
                strata::q4lite::gpu::router_fused_builds_dedup_plan(N, eff_top_k);
            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, eff_top_k, /*norm_topk=*/true, N,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream,
                                              fuse_dedup_in_router ? static_cast<void*>(d_dedup_plan) : nullptr);
            if (need_mass_prune) {
                strata::kernels::mix_router_prune_mass_f32(d_ridx, d_rw, N, eff_top_k, step_env.mass_min_k, step_env.mass_th, stream);
            }

#if defined(__HIP_PLATFORM_AMD__)
            // Optional Track 2/8 small-batch (B <= 16) CSR dispatch using caller-owned workspace.
            // Zero hipMalloc, zero static scratch, default-OFF (STRATA_MOE_BITMASK_CSR=0|unset).
            if (bitmask_csr_ws != nullptr && !need_mass_prune &&
                N >= 1 && N <= strata::kernels::gfx1101_moe::kMaxSmallBatch &&
                strata::kernels::gfx1101_moe::moe_bitmask_csr_enabled()) {
                (void)strata::kernels::gfx1101_moe::dispatch_moe_smallbatch_csr_wave32(
                    d_ridx, *bitmask_csr_ws, N * eff_top_k, kNExp, stream);
            }
#else
            (void)bitmask_csr_ws;
#endif

            if (use_dedup_here) {
                const int32_t* plan_top_ids = fuse_dedup_in_router ? nullptr : d_ridx;
                if (vc_has_moe_lora) {
                    strata::kernels::mix_mad1_moe_topk_dedup_gate_up_batch_f32(
                        L.d_gate_up_table, plan_top_ids, /*d_x=*/nullptr, d_xr,
                        d_gu, d_dedup_plan, N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                    apply_moe_gate_up_lora(layer_loras[il], d_x, d_ridx, d_gu, N, eff_top_k, stream);
                    strata::kernels::mix_mad1_moe_topk_dedup_down_batch_f32(
                        L.d_down_table, d_gu, d_hrot, d_down_tmp, d_dedup_plan,
                        N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                    apply_moe_down_lora(layer_loras[il], d_gu, d_ridx, d_down_tmp, N, eff_top_k, stream);
                } else {
                    strata::kernels::mix_mad1_moe_topk_dedup_batch_f32(
                        L.d_gate_up_table, L.d_down_table, plan_top_ids, /*d_x=*/nullptr, d_xr,
                        d_gu, d_hrot, d_down_tmp, d_dedup_plan, N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                }

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, N, eff_top_k, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_batch_f32(L.d_gate_up_table, L.d_down_table,
                                                             d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                             N, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, N, kHc, kD, stream);
            }
        }

        hc_read_batch(model.mixer(), N);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_batch_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, N, head.N, head.K, stream);
        apply_lm_head_loras(N);
    }

    void enqueue_40l_commit_only(int N, const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (N <= 0 || N > kMaxN) return;
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        runtime_err_.clear();
        // Commit accepted prefix (1..N) across PLE + 30 GDN + 10 QSA layers in parallel on stream + stream2.
        (void)hipEventRecord(ev_fork, stream);
        (void)hipStreamWaitEvent(stream2, ev_fork, 0);
        if (has_ple) {
            strata::q4lite::gpu::ple_hist_commit(d_ple_gvn, d_ple_hist, d_ple_tmp, d_keep, kHD, kPleConvK, kNgram, stream2);
        }
        int gdn_seen = 0;
        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];
            if (!L.is_qsa) {
                const bool use_s2 = step_env.gdn_commit_state_only && ((gdn_seen & 1) == 1) && (gdn_seen < 24);
                ++gdn_seen;
                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_commit_dev(gdn_shape, gw, gdn_states[il], gdn_scratch, gdn_vb[il], N, d_keep, use_s2 ? stream2 : stream, runtime_err_)) {
                    (void)hipGetLastError();
                    std::fprintf(stderr, "ERROR: gdn_commit_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
            } else {
                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_commit_dev(attn_shape, aw, attn_states[il], attn_win_dev, attn_vb[il], N, d_keep, stream2, runtime_err_, /*tail_preserved=*/true)) {
                    (void)hipGetLastError();
                    std::fprintf(stderr, "ERROR: attn_window_commit_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
            }
        }
        (void)hipEventRecord(ev_join, stream2);
        (void)hipStreamWaitEvent(stream, ev_join, 0);
    }

    void enqueue_40l_verify_commit(int N, const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (N <= 0 || N > kMaxN) return;
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        enqueue_40l_verify_body(N, &step_env);
        strata::q4lite::gpu::argmax_rows_q4(d_logits, N, kV, d_argmax, 0, stream);
        strata::q4lite::gpu::spec_accept(d_argmax, d_win_ids, N, d_keep, stream);
        enqueue_40l_commit_only(N, &step_env);
    }

    void prepare_verify_inputs(const int32_t* win_ids, int N) {
        if (!win_ids || N <= 0 || N > kMaxN) return;
        if (step_h2d_inflight) {
            sync_event_query_first(ev_step_h2d, "verify wait step h2d");
            step_h2d_inflight = false;
        }
        runtime_err_.clear();
        for (int i = 0; i < N; ++i) {
            model.embed_row_f32(win_ids[i], h_embed_pinned + static_cast<size_t>(i) * kD);
        }
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, static_cast<size_t>(N) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "verify emb H2D");
        if (has_ple && ple_table) {
            int32_t tmp_ctx[2] = {ple_ctx[0], ple_ctx[1]};
            uint32_t rows[kMaxN * 16];
            ple_hash.rows(win_ids, N, tmp_ctx, rows);
            if (!ple_table->gather_batch(rows, N, h_ple_pinned, runtime_err_)) {
                std::fprintf(stderr, "ERROR: PLE verify gather: %s\n", runtime_err_.c_str());
                std::exit(1);
            }
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, static_cast<size_t>(N) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "verify ple H2D");
        }
        strata::q4lite::attn_win_set_pos(attn_shape, attn_win_dev, pos, N, stream);
    }

    // Wave 18/19 (Muse #8 SPEC_PROB): run 40-layer forward + lm_head for N window tokens and D2H copy logits.
    void verify_logits_step(const int32_t* win_ids, int N, float* h_logits_out,
                            const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (!win_ids || !h_logits_out || N <= 0) return;
        N = std::clamp(N, 1, kMaxN);
        prepare_verify_inputs(win_ids, N);
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/2, N, pos + N, step_env,
                                          verify_body_warmed[N], verify_body_graph_exec[N], verify_body_graph_sig[N],
                                          [&]() { enqueue_40l_verify_body(N, &step_env); }, "vbgraph");
        } else {
            enqueue_40l_verify_body(N, &step_env);
        }
        check_hip(hipMemcpyAsync(h_logits_out, d_logits,
                                 static_cast<size_t>(N) * static_cast<size_t>(kV) * sizeof(float),
                                 hipMemcpyDeviceToHost, stream),
                  "verify_logits D2H");
        sync_stream_query_first(stream, "verify_logits sync");
    }

    // Wave 18/19 (Muse #8 SPEC_PROB): commit host-selected keep count across PLE + GDN + QSA layers.
    void commit_accepted(const int32_t* win_ids, int N, int keep,
                         const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (!win_ids || N <= 0 || keep <= 0) return;
        N = std::clamp(N, 1, kMaxN);
        keep = std::clamp(keep, 1, N);
        *h_keep_pinned = keep;
        check_hip(hipMemcpyAsync(d_keep, h_keep_pinned, sizeof(int32_t), hipMemcpyHostToDevice, stream), "commit keep H2D");
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/3, N, pos + N, step_env,
                                          commit_warmed[N], commit_graph_exec[N], commit_graph_sig[N],
                                          [&]() { enqueue_40l_commit_only(N, &step_env); }, "cgraph");
        } else {
            enqueue_40l_commit_only(N, &step_env);
        }
        for (int i = 0; i < keep; ++i) {
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += keep;
    }

    void verify_step(const int32_t* win_ids, int N, int32_t* out_am, int& out_keep,
                     const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (!win_ids || !out_am || N <= 0) {
            out_keep = 0;
            return;
        }
        N = std::clamp(N, 1, kMaxN);
        prepare_verify_inputs(win_ids, N);
        std::memcpy(h_win_ids_pinned, win_ids, static_cast<size_t>(N) * sizeof(int32_t));
        check_hip(hipMemcpyAsync(d_win_ids, h_win_ids_pinned, static_cast<size_t>(N) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "verify win_ids H2D");
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/1, N, pos + N, step_env,
                                          verify_warmed[N], verify_graph_exec[N], verify_graph_sig[N],
                                          [&]() { enqueue_40l_verify_commit(N, &step_env); }, "vgraph");
        } else {
            enqueue_40l_verify_commit(N, &step_env);
        }
        check_hip(hipMemcpyAsync(h_spec_out_pinned, d_spec_out, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t), hipMemcpyDeviceToHost, stream), "verify spec_out D2H");
        sync_stream_query_first(stream, "verify sync");
        const int keep = std::clamp(*h_keep_pinned, 1, N);
        for (int i = 0; i < keep; ++i) {
            out_am[i] = h_argmax_pinned[i];
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += keep;
        out_keep = keep;
    }

    void enqueue_40l_body(bool use_dev_pos, bool want_next, const DecodeStepEnvSnapshot* pre_env = nullptr) {
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        runtime_err_.clear();
        strata::q4lite::gpu::hc_repeat(d_embed, 1, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                strata::kernels::mix_bf16_gemv_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, 1, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, L.ple.value.N, L.ple.value.K, stream);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, 1, kHc, kD, kEps, d_ple_qn, stream);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, 1, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, 1, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_add(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                  1, kHD, kPleConvK, kNgram, stream);
            }

            hc_read(L.hc_attn);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            if (!L.is_qsa) {
                strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                   L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                   L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora) {
                    apply_gdn_qkv_z_lora(layer_loras[il], d_x, d_layer_lora_z,
                                         d_qkv, d_z, 1, L.gdn.qkv.N, L.gdn.z.N, kD, stream);
                }
                strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);

                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                             d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, runtime_err_)) {
                    (void)hipGetLastError();
                    std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, 1, kD, 4096, stream);
                }
            } else {
                strata::kernels::mix_mad1_gemv_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                   L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                   L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                   L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora) {
                    apply_dense_lora_list(layer_loras[il].attn_q, d_x, d_layer_lora_z, d_qkv, 1, L.attn.q.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_k, d_x, d_layer_lora_z, d_k, 1, L.attn.k.N, kD, stream);
                    apply_dense_lora_list(layer_loras[il].attn_v, d_x, d_layer_lora_z, d_v, 1, L.attn.v.N, kD, stream);
                }
                strata::kernels::mix_bf16_gemv_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                const bool ok = use_dev_pos
                    ? strata::q4lite::attn_decode_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_dec_dev,
                                                      d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, runtime_err_)
                    : strata::q4lite::attn_run(attn_shape, aw, attn_states[il], attn_scratch,
                                               d_qkv, d_k, d_v, d_ixqk, 1, pos, d_mix_out, stream, runtime_err_);
                if (!ok) {
                    (void)hipGetLastError();
                    std::fprintf(stderr, "ERROR: attn L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                   L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                   kMadA, kMadB, stream);
                if (has_layer_lora && !layer_loras[il].attn_out.empty()) {
                    apply_dense_lora_list(layer_loras[il].attn_out, d_mix_out, d_layer_lora_z, d_y, 1, kD, 4096, stream);
                }
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);

            hc_read(L.hc_mlp);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                               L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                               L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                               L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                               L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            if (has_layer_lora) {
                apply_dense_lora_list(layer_loras[il].sh_gate, d_x, d_layer_lora_z2, d_sh_g, 1, kIShared, kD, stream2);
                apply_dense_lora_list(layer_loras[il].sh_up, d_x, d_layer_lora_z2, d_sh_u, 1, kIShared, kD, stream2);
            }
            strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream2);
            strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                               L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                               L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            if (has_layer_lora && !layer_loras[il].sh_down.empty()) {
                apply_dense_lora_list(layer_loras[il].sh_down, d_sh_a, d_layer_lora_z2, d_sh_y, 1, kD, kIShared, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);
            if (l2pf_cfg.enabled() && il + 1 < kLayers && l2pf_sets[il + 1].n > 0) {
                strata::kernels::l2_prefetch_ranges(l2pf_sets[il + 1], stream2);
            }

            const int eff_top_k = step_env.top_k_for_layer(il);
            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, eff_top_k, /*norm_topk=*/true, 1,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);
            if (step_env.mass_th > 0.0f && il >= 6 && il <= 35) {
                strata::kernels::mix_router_prune_mass_f32(d_ridx, d_rw, 1, eff_top_k, step_env.mass_min_k, step_env.mass_th, stream);
            }

            const bool dec_has_moe_lora = has_layer_lora &&
                (has_active_lora(layer_loras[il].moe_gate) ||
                 has_active_lora(layer_loras[il].moe_up) ||
                 has_active_lora(layer_loras[il].moe_down));
            if (dec_has_moe_lora) {
                strata::kernels::mix_mad1_moe_topk_dedup_gate_up_batch_f32(
                    L.d_gate_up_table, d_ridx, /*d_x=*/nullptr, d_xr,
                    d_gu, d_dedup_plan, 1, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                apply_moe_gate_up_lora(layer_loras[il], d_x, d_ridx, d_gu, 1, eff_top_k, stream);
                strata::kernels::mix_mad1_moe_topk_dedup_down_batch_f32(
                    L.d_down_table, d_gu, d_hrot, d_down_tmp, d_dedup_plan,
                    1, eff_top_k, kD, kIMoe, kMadA, kMadB, stream);
                apply_moe_down_lora(layer_loras[il], d_gu, d_ridx, d_down_tmp, 1, eff_top_k, stream);
                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, 1, eff_top_k, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_f32(L.d_gate_up_table, L.d_down_table,
                                                       d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                       eff_top_k, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, kHc, kD, stream);
            }
        }

        if (want_next) {
            hc_read(model.mixer());
            const auto& head = model.lm_head();
            strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, head.N, head.K, stream);
            apply_lm_head_loras(1);
            strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        }
    }

    void prepare_single_token_inputs(int32_t token_id) {
        if (step_h2d_inflight) {
            sync_event_query_first(ev_step_h2d, "step wait prev h2d");
            step_h2d_inflight = false;
        }
        runtime_err_.clear();
        model.embed_row_f32(token_id, h_embed_pinned);
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, kD * sizeof(float), hipMemcpyHostToDevice, stream), "embed H2D");

        if (has_ple && ple_table) {
            uint32_t rows16[16];
            ple_hash.rows(&token_id, 1, ple_ctx, rows16);
            if (!ple_table->gather_batch(rows16, 1, h_ple_pinned, runtime_err_)) {
                std::fprintf(stderr, "ERROR: PLE gather: %s\n", runtime_err_.c_str());
                std::exit(1);
            }
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = token_id;
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "ple H2D");
        }
    }

    int step(int32_t token_id, bool want_next, bool debug = false,
             const DecodeStepEnvSnapshot* pre_env = nullptr) {
        prepare_single_token_inputs(token_id);

        // Only query STRATA_MIX_EAGER_STEP_SYNC when !want_next to avoid per-decode-token getenv overhead.
        bool eager_step_sync = false;
        if (!want_next) {
            eager_step_sync = env_flag_enabled("STRATA_MIX_EAGER_STEP_SYNC");
            if (!eager_step_sync && ev_step_h2d) {
                check_hip(hipEventRecord(ev_step_h2d, stream), "step record h2d");
                step_h2d_inflight = true;
            }
        }

        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();

        if (use_graph && want_next && !debug) {
            strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
            run_or_capture_bucketed_graph(/*mode_tag=*/0, /*batch_n=*/1, pos + 1, step_env,
                                          decode_warmed, decode_graph_exec, decode_graph_sig,
                                          [&]() { enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true, &step_env); }, "graph");
            ++pos;
            check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
            sync_stream_query_first(stream, "graph step sync");
            return *h_argmax_pinned;
        }

        (void)debug;
        enqueue_40l_body(/*use_dev_pos=*/false, want_next, &step_env);
        ++pos;
        if (!want_next) {
            if (eager_step_sync || !ev_step_h2d) {
                sync_stream_query_first(stream, "prefill step sync");
            }
            return -1;
        }
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        sync_stream_query_first(stream, "step sync");
        return *h_argmax_pinned;
    }

    void step_logits(int32_t token_id, float* h_logits_out,
                     const DecodeStepEnvSnapshot* pre_env = nullptr) {
        if (!h_logits_out) return;
        prepare_single_token_inputs(token_id);
        const DecodeStepEnvSnapshot step_env = pre_env ? *pre_env : DecodeStepEnvSnapshot::capture();
        if (use_graph) {
            strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
            run_or_capture_bucketed_graph(/*mode_tag=*/0, /*batch_n=*/1, pos + 1, step_env,
                                          decode_warmed, decode_graph_exec, decode_graph_sig,
                                          [&]() { enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true, &step_env); }, "graph");
        } else {
            enqueue_40l_body(/*use_dev_pos=*/false, /*want_next=*/true, &step_env);
        }
        ++pos;
        check_hip(hipMemcpyAsync(h_logits_out, d_logits, static_cast<size_t>(kV) * sizeof(float), hipMemcpyDeviceToHost, stream), "step_logits D2H");
        sync_stream_query_first(stream, "step_logits sync");
    }

    static bool gpu_autonomous_decode_enabled() noexcept {
        return env_flag_enabled("STRATA_GPU_AUTONOMOUS_DECODE");
    }

    int step_greedy_burst(int32_t first_token_id, int max_steps, int32_t eos_id, int32_t* out_tokens) {
        if (max_steps <= 0 || !out_tokens) return 0;
        const DecodeStepEnvSnapshot step_env = DecodeStepEnvSnapshot::capture();
        if (!gpu_autonomous_decode_enabled() || has_ple || !use_graph) {
            int produced = 0;
            int32_t cur = first_token_id;
            for (int s = 0; s < max_steps; ++s) {
                const int32_t next_tok = step(cur, /*want_next=*/true, /*debug=*/false, &step_env);
                out_tokens[produced++] = next_tok;
                cur = next_tok;
                if (eos_id >= 0 && next_tok == eos_id) break;
            }
            return produced;
        }

        // Advance device decode pos in-place via attn_decode_inc_pos with env captured once per burst.
        int produced = 0;
        int32_t cur = first_token_id;
        for (int s = 0; s < max_steps; ++s) {
            prepare_single_token_inputs(cur);
            if (s == 0) {
                strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
            } else {
                strata::q4lite::attn_decode_inc_pos(attn_shape, attn_dec_dev, stream);
            }
            run_or_capture_bucketed_graph(/*mode_tag=*/0, /*batch_n=*/1, pos + 1, step_env,
                                          decode_warmed, decode_graph_exec, decode_graph_sig,
                                          [&]() { enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true, &step_env); }, "graph");
            ++pos;
            check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
            sync_stream_query_first(stream, "burst graph step sync");
            const int32_t next_tok = *h_argmax_pinned;
            out_tokens[produced++] = next_tok;
            cur = next_tok;
            if (eos_id >= 0 && next_tok == eos_id) break;
        }
        return produced;
    }
