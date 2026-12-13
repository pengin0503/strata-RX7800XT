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

    void enqueue_40l_verify_body(int N) {
        runtime_err_.clear();
        strata::q4lite::gpu::hc_repeat(d_embed, N, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, N, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, N, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, N, L.ple.value.N, L.ple.value.K, stream);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, N, kHc, kD, kEps, d_ple_qn, stream);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, N, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, N, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_only(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist,
                                                   N, kHD, kPleConvK, kNgram, stream);
            }

            hc_read_batch(L.hc_attn, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            if (!L.is_qsa) {
                // Zero-copy GDN verify: write QKV and Z directly into gdn_vb[il], eliminating 60 D2D memcpys/round.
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
                if (has_layer_lora && layer_loras[il].attn_r > 0) {
                    strata::kernels::mix_dense_lora_add_f16_f32(
                        layer_loras[il].attn_A, layer_loras[il].attn_B, d_mix_out, d_layer_lora_z, d_y,
                        N, kD, layer_loras[il].attn_r, 4096, layer_lora_scale, stream);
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
                strata::kernels::mix_bf16_gemv_batch_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, N, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_win_dev, attn_vb[il],
                                                     N, d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, runtime_err_, /*preserve_tail=*/true)) {
                    std::fprintf(stderr, "ERROR: attn_window_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                         N, L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && layer_loras[il].attn_r > 0) {
                    strata::kernels::mix_dense_lora_add_f16_f32(
                        layer_loras[il].attn_A, layer_loras[il].attn_B, d_mix_out, d_layer_lora_z, d_y,
                        N, kD, layer_loras[il].attn_r, 4096, layer_lora_scale, stream);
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
            const bool need_sh_lora = (has_layer_lora && layer_loras[il].sh_r > 0);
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
                strata::kernels::mix_dense_lora_add_f16_f32(
                    layer_loras[il].sh_A, layer_loras[il].sh_B, d_sh_a, d_layer_lora_z2, d_sh_y,
                    N, kD, layer_loras[il].sh_r, kIShared, layer_lora_scale, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);
            if (l2pf_cfg.enabled() && il + 1 < kLayers && l2pf_sets[il + 1].n > 0) {
                strata::kernels::l2_prefetch_ranges(l2pf_sets[il + 1], stream2);
            }

            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, N,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);

            if (use_dedup_moe && N >= 2 && N <= 4) {
                strata::kernels::mix_mad1_moe_topk_dedup_batch_f32(
                    L.d_gate_up_table, L.d_down_table, d_ridx, /*d_x=*/nullptr, d_xr,
                    d_gu, d_hrot, d_down_tmp, d_dedup_plan, N, kTopK, kD, kIMoe, kMadA, kMadB, stream);
                if (has_layer_lora && layer_loras[il].moe_r == 2) {
                    strata::kernels::mix_moe_lora_down_r2_add_f16_f32(
                        layer_loras[il].moe_A, layer_loras[il].moe_B, d_gu, d_ridx, d_down_tmp,
                        N, kTopK, kIMoe, kD, layer_lora_scale, stream);
                }

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, N, kTopK, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_batch_f32(L.d_gate_up_table, L.d_down_table,
                                                             d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                             N, kTopK, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, N, kHc, kD, stream);
            }
        }

        // Final mixer + lm_head (+ optional GPU LoRA) + argmax + greedy accept on device
        hc_read_batch(model.mixer(), N);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_batch_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, N, head.N, head.K, stream);
        if (d_lora_A && d_lora_B && lora_rank > 0) {
            strata::kernels::mix_lm_head_lora_add_f16_f32(
                d_lora_A, d_lora_B, d_x, d_lora_z, d_logits, N, head.N, lora_rank, head.K, lora_eff_scale, stream);
        }
    }

    void enqueue_40l_commit_only(int N) {
        runtime_err_.clear();
        // Commit accepted prefix (1..N) across PLE + 30 GDN + 10 QSA layers
        if (has_ple) {
            strata::q4lite::gpu::ple_hist_commit(d_ple_gvn, d_ple_hist, d_ple_tmp, d_keep, kHD, kPleConvK, kNgram, stream);
        }
        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];
            if (!L.is_qsa) {
                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_commit_dev(gdn_shape, gw, gdn_states[il], gdn_scratch, gdn_vb[il], N, d_keep, stream, runtime_err_)) {
                    std::fprintf(stderr, "ERROR: gdn_commit_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
            } else {
                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_commit_dev(attn_shape, aw, attn_states[il], attn_win_dev, attn_vb[il], N, d_keep, stream, runtime_err_, /*tail_preserved=*/true)) {
                    std::fprintf(stderr, "ERROR: attn_window_commit_dev L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
            }
        }
    }

    void enqueue_40l_verify_commit(int N) {
        enqueue_40l_verify_body(N);
        strata::q4lite::gpu::argmax_rows_q4(d_logits, N, kV, d_argmax, 0, stream);
        strata::q4lite::gpu::spec_accept(d_argmax, d_win_ids, N, d_keep, stream);
        enqueue_40l_commit_only(N);
    }

    template <typename Fn>
    void run_or_capture_graph(bool& warmed, hipGraphExec_t& exec, Fn&& body_fn, const char* tag) {
        if (!warmed) {
            body_fn();
            warmed = true;
            return;
        }
        if (!exec) {
            check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), tag);
            hipGraph_t g = nullptr;
            try {
                body_fn();
            } catch (...) {
                (void)hipStreamEndCapture(stream, &g);
                if (g) (void)hipGraphDestroy(g);
                throw;
            }
            const hipError_t end_err = hipStreamEndCapture(stream, &g);
            if (end_err != hipSuccess) {
                if (g) (void)hipGraphDestroy(g);
                check_hip(end_err, tag);
            }
            hipGraphExec_t inst = nullptr;
            const hipError_t inst_err = hipGraphInstantiate(&inst, g, nullptr, nullptr, 0);
            if (g) (void)hipGraphDestroy(g);
            check_hip(inst_err, tag);
            exec = inst;
        }
        check_hip(hipGraphLaunch(exec, stream), tag);
    }

    uint64_t universal_graph_topology_sig(int kv_fmt) const noexcept {
        uint64_t h = 0x517cc1b727220a95ULL;
        h = UniversalGraphBucketCache::hash_mix(h, universal_graph_buckets.generation);
        const uint64_t flags =
            (has_ple ? 1ULL : 0ULL) |
            (use_fuse_dense_proj ? 2ULL : 0ULL) |
            (use_micro_fuse ? 4ULL : 0ULL) |
            (use_dedup_moe ? 8ULL : 0ULL) |
            (has_layer_lora ? 16ULL : 0ULL) |
            (l2pf_cfg.enabled() ? 32ULL : 0ULL);
        h = UniversalGraphBucketCache::hash_mix(h, flags);
        h = UniversalGraphBucketCache::hash_mix(h, static_cast<uint64_t>(lora_rank));
        h = UniversalGraphBucketCache::hash_mix(h, static_cast<uint64_t>(kv_fmt));
        return h;
    }

    void reset_universal_graph_buckets() {
        universal_graph_buckets.invalidate(stream);
    }

    template <typename Fn>
    void run_or_capture_bucketed_graph(uint8_t mode_tag, int batch_n, int kv_len,
                                       bool& fallback_warmed, hipGraphExec_t& fallback_exec,
                                       Fn&& body_fn, const char* tag) {
        if (!UniversalGraphBucketCache::enabled()) {
            run_or_capture_graph(fallback_warmed, fallback_exec, std::forward<Fn>(body_fn), tag);
            return;
        }
        const int kv_fmt = strata::q4lite::attn_kv_format();
        if (kv_fmt == strata::q4lite::kKvFp8) {
            run_or_capture_graph(fallback_warmed, fallback_exec, std::forward<Fn>(body_fn), tag);
            return;
        }
        UniversalGraphBucketKey key{};
        key.mode_tag = mode_tag;
        key.kv_format = static_cast<uint8_t>(kv_fmt & 0xFF);
        key.batch_n = static_cast<uint16_t>(std::clamp(batch_n, 1, 65535));
        key.kv_bucket = UniversalGraphBucketCache::quantize_kv_bucket(kv_len, max_ctx);
        key.topology_sig = universal_graph_topology_sig(kv_fmt);
        universal_graph_buckets.run_or_capture(key, stream, std::forward<Fn>(body_fn), tag);
    }

    // Wave 18/19 (Muse #8 SPEC_PROB): run 40-layer forward + lm_head for N window tokens and D2H copy logits.
    void verify_logits_step(const int32_t* win_ids, int N, float* h_logits_out) {
        if (!win_ids || !h_logits_out) return;
        N = std::clamp(N, 1, kMaxN);
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "verify_logits wait step h2d");
            step_h2d_inflight = false;
        }
        runtime_err_.clear();
        for (int i = 0; i < N; ++i) {
            model.embed_row_f32(win_ids[i], h_embed_pinned + static_cast<size_t>(i) * kD);
        }
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, static_cast<size_t>(N) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "verify_logits emb H2D");
        if (has_ple && ple_table) {
            int32_t tmp_ctx[2] = {ple_ctx[0], ple_ctx[1]};
            uint32_t rows[kMaxN * 16];
            ple_hash.rows(win_ids, N, tmp_ctx, rows);
            if (!ple_table->gather_batch(rows, N, h_ple_pinned, runtime_err_)) {
                std::fprintf(stderr, "ERROR: PLE verify_logits gather: %s\n", runtime_err_.c_str());
                std::exit(1);
            }
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, static_cast<size_t>(N) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "verify_logits ple H2D");
        }
        strata::q4lite::attn_win_set_pos(attn_shape, attn_win_dev, pos, N, stream);
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/2, N, pos + N,
                                          verify_body_warmed[N], verify_body_graph_exec[N],
                                          [&]() { enqueue_40l_verify_body(N); }, "vbgraph");
        } else {
            enqueue_40l_verify_body(N);
        }
        check_hip(hipMemcpyAsync(h_logits_out, d_logits,
                                 static_cast<size_t>(N) * static_cast<size_t>(kV) * sizeof(float),
                                 hipMemcpyDeviceToHost, stream),
                  "verify_logits D2H");
        check_hip(hipStreamSynchronize(stream), "verify_logits sync");
    }

    // Wave 18/19 (Muse #8 SPEC_PROB): commit host-selected keep count across PLE + GDN + QSA layers.
    void commit_accepted(const int32_t* win_ids, int N, int keep) {
        if (!win_ids) return;
        N = std::clamp(N, 1, kMaxN);
        keep = std::clamp(keep, 1, N);
        *h_keep_pinned = keep;
        check_hip(hipMemcpyAsync(d_keep, h_keep_pinned, sizeof(int32_t), hipMemcpyHostToDevice, stream), "commit keep H2D");
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/3, N, pos + N,
                                          commit_warmed[N], commit_graph_exec[N],
                                          [&]() { enqueue_40l_commit_only(N); }, "cgraph");
        } else {
            enqueue_40l_commit_only(N);
        }
        for (int i = 0; i < keep; ++i) {
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += keep;
    }

    void verify_step(const int32_t* win_ids, int N, int32_t* out_am, int& out_keep) {
        if (!win_ids || !out_am) {
            out_keep = 0;
            return;
        }
        N = std::clamp(N, 1, kMaxN);
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "verify wait step h2d");
            step_h2d_inflight = false;
        }
        runtime_err_.clear();
        for (int i = 0; i < N; ++i) {
            model.embed_row_f32(win_ids[i], h_embed_pinned + static_cast<size_t>(i) * kD);
            h_win_ids_pinned[i] = win_ids[i];
        }
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, static_cast<size_t>(N) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "verify emb H2D");
        check_hip(hipMemcpyAsync(d_win_ids, h_win_ids_pinned, static_cast<size_t>(N) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "verify ids H2D");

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
        if (use_graph) {
            run_or_capture_bucketed_graph(/*mode_tag=*/1, N, pos + N,
                                          verify_warmed[N], verify_graph_exec[N],
                                          [&]() { enqueue_40l_verify_commit(N); }, "vgraph");
        } else {
            enqueue_40l_verify_commit(N);
        }

        // Wave 13a: single coalesced D2H DMA for d_argmax[0..kMaxN-1] + d_keep (24 bytes).
        check_hip(hipMemcpyAsync(h_spec_out_pinned, d_spec_out,
                                 static_cast<size_t>(kMaxN + 1) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "spec_out D2H");
        check_hip(hipStreamSynchronize(stream), "verify sync");

        out_keep = std::clamp(*h_keep_pinned, 1, N);
        for (int i = 0; i < N; ++i) out_am[i] = h_argmax_pinned[i];
        // Advance ple_ctx & pos by the exact accepted prefix (win_ids[0..out_keep-1])
        for (int i = 0; i < out_keep; ++i) {
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += out_keep;
    }

    void enqueue_40l_body(bool use_dev_pos, bool want_next) {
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
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_pair_batch_f32(
                        L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_qkv, L.gdn.qkv.N,
                        L.gdn.z.d_codes, L.gdn.z.d_scale, d_z, L.gdn.z.N,
                        d_xr, 1, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                       L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                       kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                       L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                       kMadA, kMadB, stream);
                }
                if (use_micro_fuse) {
                    strata::kernels::mix_gdn_ab_gates_batch_f32(
                        L.gdn.a, L.gdn.b, d_x, L.gdn.dt_bias, L.gdn.ssm_a,
                        gdn_scratch.gate, gdn_scratch.beta, 1, gdn_shape.hv, kD, stream);
                    strata::kernels::fused_gdn_conv_l2(
                        gdn_states[il].hist, d_qkv, L.gdn.conv, gdn_scratch.h,
                        gdn_shape.conv_dim(), 2 * gdn_shape.hk, kEps, stream);
                    strata::kernels::fused_gdn_step_norm(
                        gdn_states[il].S, gdn_scratch.h,
                        gdn_scratch.h + static_cast<size_t>(gdn_shape.hk) * gdn_shape.S,
                        gdn_scratch.h + static_cast<size_t>(2 * gdn_shape.hk) * gdn_shape.S,
                        gdn_scratch.gate, gdn_scratch.beta, d_z, L.gdn.norm, kEps,
                        d_mix_out, gdn_shape.hk, gdn_shape.hv, stream);
                } else {
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);

                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                                 d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, runtime_err_)) {
                        std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, runtime_err_.c_str());
                        std::exit(1);
                    }
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
            } else {
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_triple_batch_f32(
                        L.attn.q.d_codes, L.attn.q.d_scale, d_qkv, L.attn.q.N,
                        L.attn.k.d_codes, L.attn.k.d_scale, d_k, L.attn.k.N,
                        L.attn.v.d_codes, L.attn.v.d_scale, d_v, L.attn.v.N,
                        d_xr, 1, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16, kMadA, kMadB, stream);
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
                }
                strata::kernels::mix_bf16_gemv_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                const bool ok = use_dev_pos
                    ? strata::q4lite::attn_decode_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_dec_dev,
                                                      d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, runtime_err_)
                    : strata::q4lite::attn_run(attn_shape, aw, attn_states[il], attn_scratch,
                                               d_qkv, d_k, d_v, d_ixqk, 1, pos, d_mix_out, stream, runtime_err_);
                if (!ok) {
                    std::fprintf(stderr, "ERROR: attn L%d: %s\n", il, runtime_err_.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                   L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                   kMadA, kMadB, stream);
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);

            hc_read(L.hc_mlp);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            // Fork shared expert onto stream2 in parallel with router + routed top-8 MoE on stream
            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            if (use_fuse_dense_proj) {
                strata::kernels::mix_mad1_gemv_pair_batch_f32(
                    L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_sh_g, L.moe.sh_gate.N,
                    L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_sh_u, L.moe.sh_up.N,
                    d_xr, 1, L.moe.sh_gate.K, L.moe.sh_gate.bits, L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            } else {
                strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                   L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                   L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
                strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                   L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                   L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            }
            if (use_micro_fuse) {
                strata::kernels::mix_swiglu_fwht128_batch_f32(d_sh_g, d_sh_u, d_sh_ar, 1, kIShared, stream2);
            } else {
                strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream2);
                strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream2);
            }
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                               L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                               L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            (void)hipEventRecord(ev_join, stream2);
            if (l2pf_cfg.enabled() && il + 1 < kLayers && l2pf_sets[il + 1].n > 0) {
                strata::kernels::l2_prefetch_ranges(l2pf_sets[il + 1], stream2);
            }

            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, 1,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);

            strata::kernels::mix_mad1_moe_topk_f32(L.d_gate_up_table, L.d_down_table,
                                                   d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                   kTopK, kD, kIMoe, kMadA, kMadB, stream);

            (void)hipStreamWaitEvent(stream, ev_join, 0);
            strata::kernels::mix_moe_add_shared_hc_inject_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, kHc, kD, stream);
        }

        if (want_next) {
            hc_read(model.mixer());
            const auto& head = model.lm_head();
            strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, head.N, head.K, stream);
            if (d_lora_A && d_lora_B && lora_rank > 0) {
                strata::kernels::mix_lm_head_lora_add_f16_f32(
                    d_lora_A, d_lora_B, d_x, d_lora_z, d_logits, 1, head.N, lora_rank, head.K, lora_eff_scale, stream);
            }
            strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        }
    }

    void prepare_single_token_inputs(int32_t token_id) {
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "step wait prev h2d");
            step_h2d_inflight = false;
        }
        runtime_err_.clear();
        // Wave 21: Issue Direct-IO NVMe PLE reads before CPU embed + H2D to overlap latency.
        uint32_t rows16[16];
        const bool ple_async = (has_ple && ple_table && ple_table->mode() == strata::kernels::PleIo::Direct);
        bool ple_issued = false;
        if (ple_async) {
            ple_hash.rows(&token_id, 1, ple_ctx, rows16);
            ple_issued = ple_table->issue(rows16);
        }

        // 1. Host embed dequant + H2D
        model.embed_row_f32(token_id, h_embed_pinned);
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, kD * sizeof(float), hipMemcpyHostToDevice, stream), "embed H2D");

        // 2. Host PLE collect/gather + H2D (if enabled)
        if (has_ple && ple_table) {
            if (ple_issued) {
                if (!ple_table->collect(h_ple_pinned, runtime_err_)) {
                    std::fprintf(stderr, "ERROR: PLE collect: %s\n", runtime_err_.c_str());
                    std::exit(1);
                }
            } else {
                if (!ple_async) ple_hash.rows(&token_id, 1, ple_ctx, rows16);
                if (!ple_table->gather_batch(rows16, 1, h_ple_pinned, runtime_err_)) {
                    std::fprintf(stderr, "ERROR: PLE gather: %s\n", runtime_err_.c_str());
                    std::exit(1);
                }
            }
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = token_id;
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "ple H2D");
        }
    }

    void launch_decode_graph_or_body() {
        strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
        run_or_capture_bucketed_graph(/*mode_tag=*/0, /*batch_n=*/1, pos + 1,
                                      decode_warmed, decode_graph_exec,
                                      [&]() { enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true); }, "graph");
    }

    int step(int32_t token_id, bool want_next, bool debug = false) {
        prepare_single_token_inputs(token_id);

        // Wave 15a: For want_next==false (eager prefill), guard pinned H2D buffers with a
        // lightweight event instead of stalling the entire GPU stream on every token.
        // Only query STRATA_MIX_EAGER_STEP_SYNC when !want_next to avoid per-decode-token getenv overhead.
        bool eager_step_sync = false;
        if (!want_next) {
            eager_step_sync = (getenv_int("STRATA_MIX_EAGER_STEP_SYNC", 0) != 0);
            if (!eager_step_sync && ev_step_h2d) {
                check_hip(hipEventRecord(ev_step_h2d, stream), "step record h2d");
                step_h2d_inflight = true;
            }
        }

        // Fast HIP Graph decode path (opt-in --graph 1, want_next == true, !debug)
        if (use_graph && want_next && !debug) {
            launch_decode_graph_or_body();
            ++pos;
            check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
            check_hip(hipStreamSynchronize(stream), "graph step sync");
            return *h_argmax_pinned;
        }

        // Eager path (prefill or --graph 0)
        (void)debug;
        enqueue_40l_body(/*use_dev_pos=*/false, want_next);
        ++pos;
        if (!want_next) {
            if (eager_step_sync || !ev_step_h2d) {
                check_hip(hipStreamSynchronize(stream), "prefill step sync");
            }
            return -1;
        }
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        check_hip(hipStreamSynchronize(stream), "step sync");
        return *h_argmax_pinned;
    }

    // Wave 19: Fused single-token decode + pinned logits D2H + single sync (non-spec sampling path).
    void step_logits(int32_t token_id, float* h_logits_out) {
        if (!h_logits_out) return;
        prepare_single_token_inputs(token_id);
        if (use_graph) {
            launch_decode_graph_or_body();
        } else {
            enqueue_40l_body(/*use_dev_pos=*/false, /*want_next=*/true);
        }
        ++pos;
        check_hip(hipMemcpyAsync(h_logits_out, d_logits, static_cast<size_t>(kV) * sizeof(float), hipMemcpyDeviceToHost, stream), "step_logits D2H");
        check_hip(hipStreamSynchronize(stream), "step_logits sync");
    }

    // Batched Prefill (Wave 4E): chunked C<=2048 tokens using mix.mad1 -> FP16 dequant + RDNA3 WMMA GEMM.
    // Allocates temporary workspace on entry and frees it immediately on exit so decode VRAM is untouched.
    // Supports Avalon dynamic ubatch (STRATA_MIX_DYNAMIC_UBATCH=1 or max_chunk == -1) clamped to OS safe cap.
