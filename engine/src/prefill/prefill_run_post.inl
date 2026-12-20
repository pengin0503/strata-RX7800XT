// engine/src/prefill/prefill_run_post.inl - Post-chunk synchronization, two-pass stats, timing/KVA summary, and GDN state hash.
    if (dbg_nan && debug_tail.row >= 0) {   // state left by the last completed chunk, not a reserved slack row
        if (!pf_copy_ok(cudaStreamSynchronize(m.cs), err, "prompt non-finite check fence")) return false;
        struct NonFinite { int64_t count = 0; float max_abs = 0.0f; };
        auto read_bad = [&](const float* d, uint64_t count, NonFinite& out) -> bool {
            std::vector<float> h((size_t) count);
            if (!pf_copy_ok(cudaMemcpy(h.data(), d, h.size() * sizeof(float), cudaMemcpyDeviceToHost), err,
                            "prompt non-finite check readback")) return false;
            for (float v : h) {
                out.count += !std::isfinite(v);
                if (std::isfinite(v)) out.max_abs = (std::max)(out.max_abs, std::fabs(v));
            }
            return true;
        };
        const bool has_ple = ss.ple.ready();
        const bool has_gdn = ss.gdn_alloc > 0 && ss.gdn_state && gdn_floats > 0;
        NonFinite residual, ple, gdn;
        if (!read_bad(m.R + debug_tail.row * D, D, residual) ||
            (has_ple && !read_bad(ss.ple.hist, uint64_t(strata::kernels::NG_HIST) * strata::kernels::NG_HC_DIM, ple)) ||
            (has_gdn && !read_bad(ss.gdn_state, std::min<uint64_t>(gdn_floats, 64 * 1024), gdn)))
            return false;
        auto print_bad = [](const NonFinite& v) {
            std::fprintf(stderr, " %lld non-finite (max |x| %.3g)", (long long) v.count, v.max_abs);
        };
        std::fprintf(stderr, "strata dbg: prompt end: last residual row at position %lld", (long long) debug_tail.pos);
        print_bad(residual);
        if (has_ple) { std::fprintf(stderr, "; PLE history"); print_bad(ple); }
        if (has_gdn) { std::fprintf(stderr, "; GDN state 0"); print_bad(gdn); }
        std::fprintf(stderr, "\n");
    }
    if (const cudaError_t cst = cudaStreamSynchronize(m.cs); cst != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cst);
        return false;
    }
    // (PR #121) an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (kv_prefetch) {
        if (const cudaError_t cst = cudaStreamSynchronize(m.kv_copy); cst != cudaSuccess) {
            err = std::string("prefill: KV prefetch stream: ") + cudaGetErrorString(cst);
            return false;
        }
        std::fprintf(stderr, "strata KV prefetch: %lld layer prefixes, single existing staging pool\n",
                     (long long) kv_prefetches);
    }
    if (m.kv_paged && !check_paged_kv(ss, err)) return false;
    if (mmq_identity_mode >= 0 && kv_compare_chunks && m.ids_identity)
        std::fprintf(stderr, "strata prefill: Swift MMQ identity mode=%d path=chunk launches=%d entries=%zu\n",
                     mmq_identity_mode, int(mmq_identity.written),
                     mmq_identity.written ? mmq_ids_rows(size_t(m.T)) : size_t(0));
    report_qsa_score_slab(m.score_slab, qsa_score_tiles, qsa_score_peak_pitch);
    if (kv_compare_chunks && !kv_chunk_shape.empty()) {
        std::string seq;
        for (int64_t t : kv_chunk_shape) {
            if (!seq.empty()) seq += ',';
            seq += std::to_string(t);
        }
        std::fprintf(stderr, "strata prefill: KV comparison chunks=%s\n", seq.c_str());
    }
    stats_.ms_total += ms_since(t_start);
#if !defined(STRATA_GPU_METAL)
    if (strata::kernels::qsa_two_pass_on()) {   // STRATA_SELECT_TWO_PASS: what the two-pass scorer did in this prompt
        namespace tp = strata::kernels::two_pass;
        unsigned long long c[tp::kStatCount] = {};
        if (strata::kernels::qsa_two_pass_stats(c, true, m.cs) && c[tp::kStCalls] > 0) {
            const unsigned long long sparse = c[tp::kStQueries], kept = sparse - c[tp::kStFull];
            std::fprintf(stderr, "strata prefill: two-pass QSA select: %llu calls, %llu queries (%llu blocks) in single-pass TF32, "
                                 "%llu blocks again in 3xTF32 (%.1f per query, max %llu), %llu queries flagged (%llu "
                                 "16-query tiles in full), %llu selecting every cell; candidates %.0f per query (max %llu)\n",
                         c[tp::kStCalls], sparse, c[tp::kStBlocks], c[tp::kStBand], kept ? (double) c[tp::kStBand] / kept : 0.0,
                         c[tp::kStBandMax], c[tp::kStFull], c[tp::kStFullTiles], c[tp::kStIdentity],
                         kept ? (double) c[tp::kStCand] / kept : 0.0, c[tp::kStCandMax]);
            if (c[tp::kChkQueries] > 0) {
                const uint32_t rb = (uint32_t) c[tp::kChkRatioMax];
                float ratio = 0.0f;
                std::memcpy(&ratio, &rb, 4);
                std::fprintf(stderr, "strata prefill: two-pass check: %llu queries, %llu with ids not the 3xTF32 scorer's (%llu ids); "
                                     "scored again: %llu of %llu blocks not the 3xTF32 score bit for bit; kept: %llu of %llu "
                                     "single-pass scores outside the bound, the largest |S1 - S3| / bound %.4g\n",
                             c[tp::kChkQueries], c[tp::kChkIdQueries], c[tp::kChkIdEntries], c[tp::kChkRescoredDiff],
                             c[tp::kChkRescored], c[tp::kChkKeptOut], c[tp::kChkKept], (double) ratio);
            }
        }
    }
#endif
    {
        const bool f16_range = env_cfg::f16_range();
        float xm = 0.0f, wy[2] = {0.0f, 0.0f}; unsigned long long xo = 0, wyo[2] = {0, 0};
        if (f16_range && f16_range_read(xm, xo, true) && gemm_f16_range_read(wy, wyo, true))
            std::fprintf(stderr, "strata f16 range: %lld tokens: activation images max |x| %.1f (%llu beyond 65504 or NaN), "
                                 "BF16 weights max |w| %.3f (%llu), FP16 GEMM outputs max |y| %.1f (%llu not finite)\n",
                         (long long) n, xm, xo, wy[0], wyo[0], wy[1], wyo[1]);
    }
    if (pt.on) {
        pt.fold();
        double total = 0.0;
        const std::string line = pt.format_phases(kPfNames, total);
        char b[96];
        std::fprintf(stderr, "strata prefill timing: %lld tokens, GPU timeline %.0f ms, wall %.0f ms, host staging %.0f ms:%s\n",
                     (long long) n, total, ms_since(t_start), stats_.ms_experts_host, line.c_str());
        std::fprintf(stderr, "strata prefill timing: host: chunk setup (PLE rows, the expert stream plan) %.0f ms, "
                             "waiting for each chunk %.0f ms, after each chunk (the draft layer, progress) %.0f ms, "
                             "PLE %.0f ms\n", host_setup_ms, host_sync_ms, host_chunk_ms, stats_.ms_ple);
        if (pe.on) {
            int pd = 0; const bool have_pd = cudaGetDevice(&pd) == cudaSuccess; if (cudaSetDevice(pe.dev) == cudaSuccess) { (void) cudaStreamSynchronize(m.pp->s); pe.fold(); } if (have_pd) (void) cudaSetDevice(pd);
            std::string pl;
            for (int i = 0; i < kPeCount; ++i) {
                std::snprintf(b, sizeof b, " %s %.0f", kPeNames[i], pe.ms[i]);
                pl += b;
            }
            std::fprintf(stderr, "strata prefill timing (peer GPU, ms):%s; MoE layers %lld, rows/layer %.0f of %lld cap, experts/layer %.0f, "
                                 "over the cap %lld\n", pl.c_str(), (long long) m.pp->layers,
                         m.pp->layers ? (double) m.pp->rows / m.pp->layers : 0.0, (long long) m.pp->cap_rows,
                         m.pp->layers ? (double) m.pp->experts / m.pp->layers : 0.0, (long long) m.pp->over_cap);
            if (m.pp->ps_frac > 0.0)
                std::fprintf(stderr, "strata prefill timing: peer-streamed experts %lld (%.0f per MoE layer)\n",
                             (long long) m.pp->ps_experts, m.pp->layers ? (double) m.pp->ps_experts / m.pp->layers : 0.0);
        }
    }
    if (kva_run || kva.capture) {
        const char* mode = kva.skip == KvaConfig::Skip::Moe ? "moe-skip"
                         : kva.mode == KvaConfig::Mode::Oracle ? "oracle"
                         : kva.mode == KvaConfig::Mode::Linear ? "linear" : "identity";
        const char* only = kva.only == KvaConfig::Only::Gdn ? ", gdn layers only"
                         : kva.only == KvaConfig::Only::Qsa ? ", qsa layers only" : "";
        std::fprintf(stderr, "strata prefill: KVA %s: split %lld, suffix %lld, approximated %lld of %lld positions "
                             "in %lld of %lld chunks, mode %s%s%s\n",
                     kva_run ? "on" : "off (capture)", (long long) kva_split, (long long) kva_suffix,
                     (long long) kva_positions, (long long) n, (long long) kva_chunks,
                     (long long) (n > 0 && m.T > 0 ? (n + m.T - 1) / m.T : 0), mode, only,
                     kva.capture ? ", capturing the late layers' inputs" : "");
        if (kva_positions > 0) {
            // What a later turn does with this state (serve): it continues from the live session or a checkpoint of
            // it and reads only the new tokens, exactly, over the cells this read left; nothing is approximated twice.
            // The answer quality of those turns is that of this read.  STRATA_KVA=0 reads exactly.
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "strata prefill: KVA: the late layers (%lld and up) hold approximated cells for "
                                     "the first %lld positions of this prompt; a follow-up turn that continues from "
                                     "this state reads its new tokens exactly on top of them (nothing is approximated "
                                     "twice); STRATA_KVA=0 reads every prompt exactly\n",
                             (long long) kva_split, (long long) kva_positions);
        }
    } else if (kva.on && (kva.explicit_on || (n >= kva.min_prompt && !kva_routine && kva_eng.blocked.empty()))) {
        // KVA-8 (observability): a run that was configured for KVA but fell back completely must say so and why,
        // or an operator cannot tell it apart from a run where the feature was never asked for.  (KVA only runs
        // when STRATA_KVA=1 asked for it, so every reason is worth a line.)
        if (kva_why_not == kKvaShapeReason)
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: this model's shape (%lld layers, %lld experts) "
                                 "is not one KVA was measured on (STRATA_KVA_ANY_MODEL=1 allows it)\n",
                         (long long) g.n_layers, (long long) g.n_expert);
        else
            std::fprintf(stderr, "strata prefill: KVA configured but NOT applied: %s (prompt %lld positions, "
                                 "min_prompt %lld, suffix %lld, split %lld)\n",
                         kva_why_not != nullptr ? kva_why_not : "not applicable", (long long) n, (long long) kva.min_prompt,
                         (long long) kva_suffix, (long long) kva_split);
    }
    if (env_cfg::state_hash_gdn()) {   // debug: the GDN states as the prompt path leaves them
        if (!pf_copy_ok(cudaStreamSynchronize(m.cs), err, "prompt GDN hash fence")) return false;
        std::vector<uint8_t> b((size_t) gdn_floats * 4);
        std::string line;
        char h[8];
        for (int64_t i = 0; i < ss.gdn_alloc; ++i) {
            if (!pf_copy_ok(cudaMemcpy(b.data(), ss.gdn_state + (size_t) i * gdn_floats, b.size(),
                                       cudaMemcpyDeviceToHost), err, "prompt GDN hash readback")) return false;
            uint64_t x = 1469598103934665603ull;
            for (uint8_t c : b) x = (x ^ c) * 1099511628211ull;
            std::snprintf(h, sizeof(h), "%04llx ", (unsigned long long) (x & 0xffff));
            line += h;
        }
        std::fprintf(stderr, "strata prefill: GDN_HASH %s\n", line.c_str());
    }
