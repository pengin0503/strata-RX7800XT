// engine/src/prefill/prefill_run.inl - Prefill::run_impl outer driver including modular chunk/mixer/MoE/epilogue blocks.
// Supports both RX 7800 XT (gfx1101 / ROCm HIP via hip_compat/cuda_runtime.h) and NVIDIA CUDA (sm_60..sm_120):
// zero per-chunk/per-half host heap allocations, native async stream transfers.
bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err, Output output) {
    err.clear();
    // force_chunk is for this run only: taken before any early return can leave it to the next one
    const int64_t forced = hand_in_ == nullptr ? std::exchange(force_chunk_, 0) : 0;
    const bool forced_single = force_single_, forced_planned = force_planned_;
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    PrefillCopyGuard copy_guard{m.cs, m.copy, m.cpu_x_stream};
    // the stall report asks this stream (the one the waits below block on) whether its work is done (#5718 follow-up)
    const core::WatchedStream watched("the prompt's GPU work", (void*) m.cs, m.device);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    const auto t_start = Clock::now();
    const int64_t LB = stage_lb_, LE = stage_le_;
#if defined(STRATA_MIXED_SPLIT)
    const auto remote_role = mixed_prefill_stage(LB, LE, g.n_layers,
                                                 bool(remote_fill_), remote_out_ != nullptr, next_ != nullptr);
    const bool remote_producer = remote_role == MixedPrefillStage::producer;
    const bool remote_consumer = remote_role == MixedPrefillStage::consumer;
    if (remote_lb_ >= 0 && ((!remote_out_ && !remote_fill_) || LB != remote_lb_ || LE != remote_le_)) {
        err = "prefill: the Swift mixed-stage layout changed after initialization";
        return false;
    }
    if (remote_prefill() &&
        (remote_lb_ != LB || remote_le_ != LE || remote_role == MixedPrefillStage::invalid || hand_in_ || helper_ || m.pp || !tokens ||
         !strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g) ||
         n <= 0 || pos0 < 0 || n > INT64_MAX - pos0 || embd_rows || !tap_layers_.empty() ||
         (remote_producer && (n > m.T || !mixed_prefill_span(0, n, remote_cap_))))) {
        err = "prefill: invalid Swift mixed-stage request or hand-off capacity";
        return false;
    }
#else
    constexpr bool remote_producer = false, remote_consumer = false;
#endif
    // STRATA_KVA: the approximate-prefix plan of this run, if it qualifies.
    const KvaConfig& kva = kva_config();
    if (remote_prefill() && (kva.on || kva.capture)) {
        err = "prefill: Swift mixed stages do not support KVA approximation or capture";
        return false;
    }
    const KvaEngine& kva_eng = kva_engine();
    const int64_t kva_suffix = kva.effective_suffix();
    bool kva_routine = false;
    const char* kva_why_not = kva.decline(kva_eng, pos0, n, LB, LE < 0 ? -1 : LE, (int64_t) g.n_layers,
                                          embd_rows != nullptr, !tap_layers_.empty(), &kva_routine,
                                          g.n_layers != 48 || g.n_expert != 512);
    if (kva_why_not == nullptr && (g.n_layers != 48 || g.n_expert != 512)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "strata prefill: WARNING: STRATA_KVA_ANY_MODEL=1: KVA was only measured on Qwen3.8-Flash-Next "
                                 "(48 layers, 512 experts); this model has %lld layers and %lld experts\n",
                         (long long) g.n_layers, (long long) g.n_expert);
    }
    const bool kva_run = kva_why_not == nullptr;
    const int64_t kva_split = std::min<int64_t>(std::max<int64_t>(kva.split, 1), g.n_layers);
    const int64_t kva_frontier = std::max<int64_t>(0, n - kva_suffix);
    static KvaTap kva_capture;
    static KvaTap kva_oracle;
    int64_t kva_positions = 0, kva_chunks = 0;
    kva_floor_ = 0;
    if (kva.capture && kva_capture.f.empty()) kva_capture.open(kva.capture_dir, kva.capture_fp32);
    if (kva.capture && pos0 == 0 && hand_in_ == nullptr) kva_capture.begin_prompt();
    if (kva_run && kva.mode == KvaConfig::Mode::Oracle && kva_oracle.f.empty())
        kva_oracle.open(kva.oracle_dir, kva.oracle_fp32);
    double host_sync_ms = 0, host_chunk_ms = 0, host_setup_ms = 0;
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    // STRATA_KV_PREFETCH=1/0: the next streamed layer's KV prefix is staged on its own stream (dynamically read per run)
    const bool kv_prefetch = !m.kv_paged && env_cfg::kv_prefetch();
    if (kv_prefetch) {
        if ((!m.kv_copy && cudaStreamCreateWithFlags(&m.kv_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.kv_released && cudaEventCreateWithFlags(&m.kv_released, cudaEventDisableTiming) != cudaSuccess) ||
            (!m.kv_ready && cudaEventCreateWithFlags(&m.kv_ready, cudaEventDisableTiming) != cudaSuccess)) {
            if (m.kv_ready) { (void) cudaEventDestroy(m.kv_ready); m.kv_ready = nullptr; }
            if (m.kv_released) { (void) cudaEventDestroy(m.kv_released); m.kv_released = nullptr; }
            if (m.kv_copy) { (void) cudaStreamDestroy(m.kv_copy); m.kv_copy = nullptr; }
            (void) cudaGetLastError();
            err = "prefill: KV prefetch stream/events";
            return false;
        }
    }
    // An early return must drain active DMA before the caller refills borrowed slots; skip sync when idle or unused.
    struct KvDrain {
        cudaStream_t stream = nullptr;
        bool active = false;
        ~KvDrain() {
            if (active && stream && cudaStreamQuery(stream) == cudaErrorNotReady)
                (void) cudaStreamSynchronize(stream);
        }
    };
    KvDrain kv_drain{kv_prefetch ? m.kv_copy : nullptr, false};
    const bool ple_on = tokens != nullptr && ss.ple.ready() && LB <= 1 && 1 < LE;
    // T4-4: dynamically create async PLE upload stream/event only when PLE is active and enabled via std::getenv.
    const bool ple_copy_generic = ple_on && ple_copy_stream_generic_on();
    if (ple_on && (ple_copy_generic || (ple_copy_stream_on() && m.ple_raw_dev != nullptr)) &&
        (!m.ple_copy || !m.ple_raw_free)) {
        if ((!m.ple_copy && cudaStreamCreateWithFlags(&m.ple_copy, cudaStreamNonBlocking) != cudaSuccess) ||
            (!m.ple_raw_free && cudaEventCreateWithFlags(&m.ple_raw_free, cudaEventDisableTiming) != cudaSuccess)) {
            if (m.ple_copy) { (void) cudaStreamDestroy(m.ple_copy); m.ple_copy = nullptr; }
            if (m.ple_raw_free) { (void) cudaEventDestroy(m.ple_raw_free); m.ple_raw_free = nullptr; }
            (void) cudaGetLastError();
        }
    }
    KvDrain ple_drain{ple_on ? m.ple_copy : nullptr, false};
    int64_t kv_prefetches = 0;
    const uint64_t gdn_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
                                (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
    if (forced > m.T) {
        err = "prefill: a forced chunk of " + std::to_string((long long) forced) + " tokens is larger than the buffers' " +
              std::to_string((long long) m.T);
        return false;
    }
    const int64_t planned_C = forced > 0 || remote_producer ? 0 : plan_chunk(n);
    // On a producer the peer chose this chunk's shape. A narrower local
    // PLE warm prefix or a pipeline plan must not change that shape.
    const int64_t C = remote_producer ? n : forced > 0 ? forced : planned_C > 0 ? planned_C : m.T;
    if (planned_C > 0 && C < std::min(n, m.T)) log_plan(n, C, stage_count());
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    if (strata::core::sota_prefill_hook_active()) {
        auto u32 = [](int64_t v) noexcept { return (v > 0) ? static_cast<uint32_t>((std::min<int64_t>)(v, static_cast<int64_t>((std::numeric_limits<uint32_t>::max)()))) : 0u; };
        strata::core::SotaPrefillChunkInput sota_in{};
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        sota_in.target_arch = strata::core::SotaPrefillTargetArch::Rtx3060Sm86;
#endif
        sota_in.prompt_tokens = u32(n);
        if (C > 0) sota_in.requested_token_budget = u32(C);
        if (g.n_embd > 0) { sota_in.gemm_n = static_cast<uint64_t>(g.n_embd); sota_in.gemm_k = static_cast<uint64_t>(g.n_embd); }
        if (g.n_head > 0 && g.n_head_kv > 0 && g.head_dim > 0) { sota_in.num_q_heads = u32(g.n_head); sota_in.num_kv_heads = u32(g.n_head_kv); sota_in.head_dim = u32(g.head_dim); }
        const auto sota_plan = strata::core::sota_prefill_plan_chunk(sota_in);
        strata::core::sota_prefill_emit_telemetry_once("prefill", &sota_plan);
    }
#endif
    const bool single_chunk = hand_in_ == nullptr ? (forced > 0 ? forced_single : n <= C) : single_chunk_;
    const bool pipe_chunked = hand_in_ == nullptr ? (forced > 0 ? forced_planned : planned_C > 0 && C < std::min(n, m.T))
                                                  : pipe_chunked_;
    const bool helped = !remote_prefill() && single_chunk && bind_stage_helper(n);
    if (helped) std::swap(m.pp, m.help_pp);
    struct HelpScope {
        Impl& m;
        bool on;
        const PrefillCopyGuard& guard;
        ~HelpScope() {
            if (!on && guard.complete) return;
            if (m.pp != nullptr) {
                if (m.pp->x_stream) (void) pf_sync_stream_fast((hipStream_t) m.pp->x_stream);
                const core::OnDevice d(m.pp->dev);
                if (m.pp->s_cp != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.pp->s_cp);
                if (m.pp->s_out != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.pp->s_out);
                if (m.pp->s != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.pp->s);
            }
            if (on) std::swap(m.pp, m.help_pp);
        }
    } help_scope{m, helped, copy_guard};
    PfTimer pt;
    PeTimer pe;
    if (m.pp) pe.dev = m.pp->dev; else pe.on = false;
    const cudaStream_t cs = (cudaStream_t) m.cs;
    const int mmq_identity_mode = swift_mmq_identity_mode(g,
        !remote_prefill() && !next_ && !hand_in_ && !m.pp && !helper_ && LB == 0 && LE == g.n_layers);
    mmq::IdentityDemand mmq_identity;
    auto use_mmq_identity = [&] {
        mmq_identity.need(m.ids_identity != nullptr, [&] {
            mmq::iota(m.ids_identity, (int64_t) mmq_ids_rows((size_t) m.T), m.cs);
        });
    };
    if (mmq_identity_mode != 1) use_mmq_identity();
    const bool ple_batch_env = ple_on && ple_batch_enabled();
    const bool run_ple_compact = ple_on && ple_compact_on();
    const bool ple_recompute = ple_on && ple_batch_env && ple_prefill_recompute_enabled(m.device);
    const bool ple_batch = ple_on && ple_batch_env && strata::kernels::ple_native_postops_enabled() &&
                           (ss.ple.w.key_bf16 != nullptr || ss.ple.w.key_native_data != nullptr) &&
                           ple_batch_budget_ok(m.region_bytes, ple_recompute && bf16x2(m.f16_io), ple_recompute);
    const int32_t prev0[2] = {prev[0], prev[1]};
    const bool is_gfx1101 = pf_is_gfx1101(m.device);
    const bool ple_probe = ple_on && env_cfg::is_true_token(std::getenv("STRATA_PLE_TRANSFER_PROBE"));
#if defined(STRATA_USE_HIP)
    const bool ple_q8_transfer = ple_batch && N == 2048 && LB == 0 && LE == g.n_layers && !m.pp &&
                                 ple_copy_generic && m.ple_copy && m.ple_raw_free &&
                                 env_cfg::is_true_token(std::getenv("STRATA_PLE_Q8_TRANSFER"));
    const bool ple_q8_image = ple_q8_transfer && env_cfg::is_true_token(std::getenv("STRATA_PLE_Q8_IMAGE")) && is_gfx1101;
#else
    (void) is_gfx1101;
    constexpr bool ple_q8_transfer = false, ple_q8_image = false;
#endif
    const bool ple_group_transfer = ple_q8_image && env_cfg::is_true_token(std::getenv("STRATA_PLE_Q8_GROUPS"));
    const bool ple_direct_q8 = (ple_probe || ple_q8_transfer) && ss.ple.table->mode() == strata::kernels::PleIo::Direct &&
                               std::strcmp(ss.ple.table->format(), "Q8_0") == 0;
    const int64_t warm_c = ple_on && !remote_producer ? ple_warm_chunk() : 0;
    auto chunk_len_at = [C, n, warm_c](int64_t c0) -> int64_t {
        if (c0 == 0 && warm_c > 0 && warm_c < C && n > warm_c) return std::min(warm_c, n);
        return std::min(C, n - c0);
    };
    bool ple_packed[2] = {};  // Each slot is published by its own future, exactly like m.ple_compact.
    size_t ple_slot_groups[2] = {};  // Published by the same per-slot gather future as ple_packed.
    int64_t ple_keys_at[2] = {-1, -1};  // One gather owns both CPU-only key slots, not both upload slots.
    const bool ple_chunk_hints = ple_q8_transfer && ple_direct_q8 &&
        env_cfg::is_true_token(std::getenv("STRATA_PLE_COMPACT_PLAN")) &&
        env_cfg::is_true_token(std::getenv("STRATA_PLE_LOOKAHEAD")) &&
        !env_cfg::is_true_token(std::getenv("STRATA_PLE_STREAM_GATHER"));
    const char* key_opt = ple_on && N == 2048 && LB == 0 && LE == g.n_layers && !m.pp
        ? std::getenv("STRATA_PF_PLE_KEY_REUSE") : nullptr;
    const int ple_key_mode = pf_parse_flag01(key_opt);
    auto ple_keys = [&m, &ss, tokens, prev0, &ple_keys_at, ple_key_mode](int64_t c0, int64_t T, int buf) {
        if (ple_keys_at[buf] == c0) return;
        auto at = [&](int64_t i) { return i < 2 ? prev0[i] : (int32_t) tokens[i - 2]; };
        int32_t pv[2] = {at(c0), at(c0 + 1)};
        strata::kernels::PleKeyReuseHits hits;
        if (ple_key_mode == 1) {
            hits = strata::kernels::ple_contiguous_keys_reuse<true>(tokens + c0, (size_t) T, pv, ss.ple.consts,
                                                                    m.ple_rows[buf].data());
            if (hits.rows_built < (size_t) T) {
                pv[0] = at(c0 + (int64_t) hits.rows_built);
                pv[1] = at(c0 + (int64_t) hits.rows_built + 1);
            }
        }
        if (hits.rows_built < (size_t) T) {
            const size_t first = hits.rows_built;
            strata::kernels::ngram_contiguous_rows(tokens + c0 + first, (size_t) T - first, pv, ss.ple.consts,
                                                  m.ple_rows[buf].data() + first * strata::kernels::PLE_N_HEADS);
        }
        if (ple_key_mode >= 0)
            std::fprintf(stderr, "strata prefill: PLE key reuse mode=%d row0=%lld rows=%lld cache=%zu bigram=%zu trigram=%zu\n",
                         ple_key_mode, (long long) c0, (long long) T, hits.rows_built, hits.bigram, hits.trigram);
        ple_keys_at[buf] = c0;
    };
    auto ple_gather = [&m, &ss, &ple_keys, &ple_keys_at, &chunk_len_at, n, ple_chunk_hints, &ple_packed,
                       &ple_slot_groups, ple_group_transfer, run_ple_compact, pack = ple_q8_transfer && ple_direct_q8]
                      (int64_t c0, int64_t T, int buf, std::string& e) -> bool {
        const bool accept_hint = ple_chunk_hints && ple_keys_at[buf] == c0;
        ple_packed[buf] = false;
        ple_slot_groups[buf] = 0;
        ple_keys(c0, T, buf);
        if (run_ple_compact && m.ple_pageable[buf].empty() && m.ple_raw_dev != nullptr &&
            ss.ple.table->gather_raw_iq4nl(m.ple_rows[buf].data(), (size_t) T, (uint8_t*) m.ple_emb_host[buf])) {
            m.ple_compact[buf] = true;
            return true;
        }
        m.ple_compact[buf] = false;
        const bool request_q8 = pack && T >= 4096 && m.ple_pageable[buf].empty();
        const int64_t next_T = request_q8 && ple_chunk_hints && T >= 16384 && c0 + T < n
            ? chunk_len_at(c0 + T) : 0;
        const uint32_t* next_rows = nullptr;
        if (next_T >= 4096) {
            ple_keys(c0 + T, next_T, buf ^ 1);
            next_rows = m.ple_rows[buf ^ 1].data();
        }
        return ss.ple.table->gather_batch(m.ple_rows[buf].data(), (size_t) T, m.ple_emb_host[buf], e,
                                           request_q8 ? &ple_packed[buf] : nullptr, next_rows, (size_t)next_T,
                                           accept_hint, request_q8 && ple_group_transfer ? &ple_slot_groups[buf] : nullptr);
    };
    std::string& ple_next_err = m.run_scratch.ple_next_err;
    ple_next_err.clear();
    std::future<bool> ple_next;
    int ple_buf = 0;
    if (ple_on && ple_preissue_on() && n > 0) {
        const int64_t T0 = chunk_len_at(0);
        ple_next = std::async(std::launch::async, [&ple_gather, &ple_next_err, T0, b = ple_buf] {
            strata::aux_cpus::pin_current_thread();
            return ple_gather(0, T0, b, ple_next_err);
        });
    }

    if (hand_in_ == nullptr) stopped_at_ = -1;
#if defined(STRATA_HAVE_DFLASH2)
    auto& tap_slot = m.run_scratch.tap_slot;
    tap_slot.clear();
    tap_local_ = core::tap_plan::stage_layers(
        tap_layers_, tap_block_input_ ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output,
        stage_lb_, stage_le_, g.n_layers);
    if (!tap_local_.empty()) {
        if (tap_dev_ == nullptr &&
            cudaMalloc((void**) &tap_dev_, (size_t) tap_cap_ * tap_local_.size() * (size_t) g.n_embd * 4) != cudaSuccess) {
            (void) cudaGetLastError();
            tap_dev_ = nullptr;
            err = "prefill: the DFlash2 tap staging does not fit in VRAM";
            return false;
        }
        tap_slot.assign((size_t) g.n_layers, -1);
        for (size_t i = 0; i < tap_local_.size(); ++i) tap_slot[(size_t) tap_local_[i]] = (int) i;
    }
#endif
    // Uses shared kPfHcNames from prefill_helpers.inl (zero per-half/per-layer/per-chunk std::string heap allocations).
    // Persistent MoE host scratch vectors (reused across runs, chunks, and layers; zero steady-state heap churn).
    const size_t ne_res = (size_t) std::max<int64_t>(g.n_expert, 1);
    auto& on_cpu = m.run_scratch.on_cpu; on_cpu.clear(); on_cpu.reserve(ne_res);
    auto& cpu_blob = m.run_scratch.cpu_blob; cpu_blob.clear(); cpu_blob.reserve(ne_res);
    auto& cand = m.run_scratch.cand; cand.clear(); cand.reserve(ne_res);
    auto& on_peer = m.run_scratch.on_peer; on_peer.clear(); on_peer.reserve(ne_res);
    auto& order_peer_res = m.run_scratch.order_peer_res; order_peer_res.clear(); order_peer_res.reserve(ne_res);
    auto& fill = m.run_scratch.fill; fill.clear(); fill.reserve(ne_res);
    auto& order = m.run_scratch.order; order.clear(); order.reserve(ne_res);
    auto& order_peer = m.run_scratch.order_peer; order_peer.clear(); order_peer.reserve(ne_res);
    auto& layer_pin = m.run_scratch.layer_pin; layer_pin.clear(); layer_pin.reserve(ne_res);
    auto& stage_of = m.run_scratch.stage_of; stage_of.clear(); stage_of.reserve(ne_res);
    auto& job_of = m.run_scratch.job_of; job_of.clear(); job_of.reserve(ne_res);

    // Hoist per-run_impl dynamic env switches once (zero per-layer/per-half/per-GEMM getenv() overhead, zero stale static const caches).
    const env_cfg::ScopedRunEnv run_env_scope;
    const bool run_trace = env_cfg::trace();
    [[maybe_unused]] const bool run_cold_trace = env_cfg::active_run_env() ? env_cfg::active_run_env()->cold_trace : env_cfg::flag_default_off("STRATA_COLD_TRACE");
#if defined(STRATA_MIXED_SPLIT)
    const bool run_mixed_pf_ahead = remote_consumer && mixed_prefill_ahead_enabled(std::getenv("STRATA_MIXED_PF_AHEAD"));
#endif
    const bool step_sync = env_cfg::pf_step_sync();
    const bool stop_in_chunk = env_cfg::stop_layers();
    const bool kva_gdn_norm = env_cfg::kva_gdn_norm();
    const bool dbg_nan = env_cfg::dbg_nan();
    const bool run_gr_unfused = gr_unfused();
    const bool run_pf_hc_fuse = pf_hc_fuse();
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* inject4_env = std::getenv("STRATA_PF_INJECT4");
    const bool run_inject4 = env_cfg::is_true_token(inject4_env);
    uint64_t inject4_rows = 0, inject4_used = 0;
#endif
    const bool run_pf_hcdown = pf_hcdown();
    const bool run_hcd_exact = hcd_exact();
    const bool run_hc_pad = run_pf_hcdown || run_hcd_exact || run_pf_hc_fuse;
    const bool run_hc_upmix = hc_upmix();
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int upmix_q8_mode = pf_parse_flag01(std::getenv("STRATA_PF_HC_UPMIX_Q8"));
    const bool report_hc_upmix_q8 = upmix_q8_mode >= 0 &&
        m.wt->report().hc_compact_up_elements && LB == 0 && LE == g.n_layers && !m.pp;
    const bool run_hc_upmix_q8 = report_hc_upmix_q8 && upmix_q8_mode == 1;
#else
    constexpr bool report_hc_upmix_q8 = false, run_hc_upmix_q8 = false;
#endif
    uint64_t hc_compact_uses = 0, hc_restores = 0, hc_stock_upmix = 0, hc_direct_upmix = 0;
    uint64_t hc_compact_rows = 0;
    const int64_t run_pf_switch_min_t = pf_switch_min_t();
    const int64_t run_hc_upmix_min_t = std::max(run_pf_switch_min_t, hc_upmix_min_t());
    const int64_t run_pad_min_t = std::max<int64_t>(run_pf_switch_min_t, 64);
    const bool run_pf_pad = pf_pad();
    const bool run_cvec_fuse = cvec_fuse();
    const bool run_pf_dm16 = pf_dm16();
    const bool run_qsa_fuse_nr = qsa_fuse_nr();
    const bool run_qsa_fuse_gate = qsa_fuse_gate();
    const bool run_select_old = env_cfg::select_old();
    const bool run_prompt_attn_old = env_cfg::prompt_attn_old();
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* identity_env = std::getenv("STRATA_PF_QSA_IDENTITY_ROWS");
    const int attn_identity_mode = strata::kernels::cpu::expert_layout().native ? pf_parse_flag01(identity_env) : -1;
#else
    constexpr int attn_identity_mode = -1;
#endif
    const bool run_stream_ahead = stream_ahead_enabled();
    const double run_cpu_share_env = cpu_share_env();
    const bool run_pf_peer_cpu = pf_peer_cpu();
    const int run_cpu_share_nt = cpu_share_nt();
    const bool run_mmq_tier_sort = detail::mmq_tier_sort_requested();
    const bool run_mmq_resident_sort = detail::mmq_resident_sort_requested();
    const bool run_group_gather = env_cfg::prefill_group_gather();
    const bool run_i8_defer = env_cfg::i8_defer();
    const int run_pf_batch_ov = env_cfg::pf_batch_override();
    const bool run_pf_batch_rel = env_cfg::pf_fused_batch_rel();
    const bool run_fr_env = fewrows_switch(std::getenv("STRATA_PF_FEWROWS"), gp100_fp16_default(env_cfg::prefill_mmq_raw()));
    // The diagnostics belong to this invocation, not the process or the
    // first device that happened to run a probe.
    int upmix_checks_done = 0, cvec_checks_done = 0;
    int64_t nan_reported = -1;
    struct IndexProbe {
        cudaStream_t cs = nullptr;
        float *pooled = nullptr, *dead = nullptr;
        int32_t* ids = nullptr;
        size_t pooled_cap = 0, dead_cap = 0, ids_cap = 0;
        double shared = 0, cells = 0;
        long long queries = 0, same = 0, sel_queries = 0;
        ~IndexProbe() {
            if (pooled || dead || ids) {
                if (cs && cudaStreamQuery(cs) == cudaErrorNotReady)
                    (void) pf_sync_stream_fast((hipStream_t) cs);
                if (pooled) (void) cudaFree(pooled);
                if (dead) (void) cudaFree(dead);
                if (ids) (void) cudaFree(ids);
            }
        }
    } index_probe{m.cs};
    // Drain even a partially submitted batch before local vectors die.
    auto finish_probe = [&](bool submitted, const char* name) {
        const auto rc = (cudaError_t) pf_sync_stream_fast((hipStream_t) m.cs);
        return submitted && pf_copy_ok(rc, err, name);
    };
    const int run_hc_upmix_checks = pf_env::parse_int(std::getenv("STRATA_HC_UPMIX_CHECK"), 0);
    const int run_cvec_fuse_checks = pf_env::parse_int(std::getenv("STRATA_CVEC_FUSE_CHECK"), 0);
    const bool run_sel_overlap = std::getenv("STRATA_SEL_OVERLAP") != nullptr;
    const bool run_idx_fp16_check = std::getenv("STRATA_IDX_FP16_CHECK") != nullptr;
    const char* const run_qsa_dump = std::getenv("STRATA_QSA_DUMP");
    const bool run_dense_qsa_elide = DenseQsa::enabled(m.device, !m.pp && LB == 0 && LE == g.n_layers, run_select_old);
#if defined(STRATA_USE_HIP)
    const bool run_skip_attn_mix_store =
        env_cfg::is_true_token(std::getenv("STRATA_PF_SKIP_ATTN_MIX_STORE")) && is_gfx1101;
#else
    constexpr bool run_skip_attn_mix_store = false;
#endif
#if defined(STRATA_USE_HIP) && defined(__linux__)
    // DenseQsa excludes debug readers of sel_ids, two-pass diagnostics
    // and split stages. Never defer materialization for another consumer.
    const char* page_wave_env = run_dense_qsa_elide && (!m.kv_paged || m.kv_strict_pages) && !run_prompt_attn_old &&
        !kva_run && !kva.capture && attn_identity_mode < 0 && !std::getenv("STRATA_QSA_STAT") &&
        strata::kernels::cpu::expert_layout().native ? std::getenv("STRATA_PF_QSA_PAGE_WAVE") : nullptr;
    const int page_wave_mode = pf_parse_flag01(page_wave_env);
    // Isolate the shared-row trial from runs that can omit selected IDs
    // or change which queries are projected. An explicit 0 is the paired
    // normal-WMMA baseline; absent/invalid flags keep the ordinary path.
    const char* stage_opt = std::getenv("STRATA_PA_STAGE_ROWS");
    const char* suffix = std::getenv("STRATA_PF_QSA_QUERY_SUFFIX");
    [[maybe_unused]] const int run_qsa_suffix_mode = run_dense_qsa_elide ? pf_parse_flag01(suffix) : -1;
    const int stage_rows_mode = stage_opt && stage_opt[0] >= '0' && stage_opt[0] <= '2' && !stage_opt[1] &&
        !m.kv_paged && !m.pp && LB == 0 && LE == g.n_layers && !kva_run && !kva.capture &&
        page_wave_mode < 0 && attn_identity_mode < 0 && (!suffix || std::strcmp(suffix, "1")) &&
        strata::kernels::cpu::expert_layout().native ? stage_opt[0] - '0' : -1;
#else
    constexpr int page_wave_mode = -1;
    constexpr int stage_rows_mode = -1;
#endif
    DenseQsa dense_qsa;
    const char* const run_dbg_feat_path = env_cfg::dbg_feat_path();
    const char* const run_dbg_route_ovr_path = env_cfg::dbg_route_override_path();
    const bool run_force_slow_layer = [] { const char* e = std::getenv("STRATA_DBG_FORCE_SLOW_LAYER"); return e && e[0] == '1'; }();
    const bool run_dbg_cpu_gate = std::getenv("STRATA_DBG_CPU_GATE") != nullptr;
    const char* const run_dump_moe = std::getenv("STRATA_DUMP_MOE_INPUT");
    const bool run_dump_moe_all = run_dump_moe != nullptr && env_cfg::dump_moe_layer_all();
    const int run_dump_moe_idx = run_dump_moe != nullptr ? env_cfg::dump_moe_layer_index() : -1;

    // The native one-shot conditions on prompt[:-1]. Its final prompt ID is
    // evaluated separately, not from m.R. No layer follows the last QSA, so
    // only its K/V and indexer state survive unless a caller consumes rows.
    // Freeze the decision before any KV prefetch or expert job is planned.
    const QsaTerminalPlan terminal = [&]() -> QsaTerminalPlan {
        if (output != Output::ConditioningStateOnly) return {};
#if defined(STRATA_USE_HIP) && defined(__linux__)
        const char* opt = std::getenv("STRATA_PF_QSA_TERMINAL_STATE");
        if (!opt || N != 2048 || g.n_layers != 40 || g.qsa_interval != 4 || !g.has_indexer() ||
            !strata::kernels::cpu::expert_layout().native || pos0 != 0 || !tokens || embd_rows || !is_gfx1101)
            return {};
        return qsa_terminal_plan(opt, g.n_layers, g.qsa_interval, {
            .residual = on_chunk || on_stage_chunk || env_cfg::prefill_dump_r_path() || env_cfg::prefill_dump_r_all_path(),
            .taps = on_taps || !tap_layers_.empty(),
            .routes = on_routes || run_dbg_feat_path || run_dbg_route_ovr_path || run_dump_moe,
            .diagnostics = dbg_nan || run_dbg_cpu_gate || run_force_slow_layer || run_sel_overlap || run_idx_fp16_check ||
                run_qsa_dump || run_hc_upmix_checks > 0 || run_cvec_fuse_checks > 0 || env_cfg::f16_range() ||
                run_cold_trace || strata::kernels::qsa_two_pass_on(),
            .split = LB != 0 || LE != g.n_layers || next_ || hand_in_ || m.pp,
            .paged = m.kv_paged,
            .approximate = kva.on || kva.capture,
            .cpu_share = run_cpu_share_env != 0.0,
        });
#else
        return {};
#endif
    }();

    int swift_index_wave = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (const int wave = moe_metadata_mode(std::getenv("STRATA_SWIFT_QSA_INDEX_WAVE")); wave >= 0) {
        const char* tail = std::getenv("STRATA_PF_QSA_INDEX_TAIL");
        if ((!tail || !*tail) && !m.pp && LB == 0 && LE == g.n_layers &&
            strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g))
            swift_index_wave = wave;
    }
#endif

    int rope_share_mode = -1;
    auto free_angles = [cs = m.cs](QsaRopePair* p) {
        if (!p) return;
        if (cs && cudaStreamQuery(cs) == cudaErrorNotReady)
            (void) pf_sync_stream_fast((hipStream_t) cs);
        (void) cudaFree(p);
    };
    std::unique_ptr<QsaRopePair, decltype(free_angles)> rope_pairs(nullptr, free_angles);
    int64_t rope_rows_cap = 0;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int share_rope_req = pf_parse_flag01(std::getenv("STRATA_PF_QSA_ROPE_SHARE"));
    const char* pair_reload = std::getenv("STRATA_PF_QSA_PAIR_RELOAD");
    if (share_rope_req >= 0 && is_gfx1101 &&
        (!pair_reload || std::strcmp(pair_reload, "1") != 0) &&
        run_qsa_fuse_nr && !kva_run && n >= 256 && C >= 256 && !m.pp && LB == 0 && LE == g.n_layers &&
        N == 2048 && g.n_layers == 40 && g.n_head == 16 && g.n_head_kv == 2 && s.n_rot == 64 &&
        g.qsa_interval == 4 && g.idx_q_heads == 4 && g.has_indexer() && strata::kernels::cpu::expert_layout().native &&
        !strata::kernels::mrope_table() && !strata::kernels::rope_table_for(strata::kernels::rope_scaling()).cos) {
        {
            rope_share_mode = share_rope_req;
            if (rope_share_mode == 1) {
                const int64_t cap = std::min({C, n, kQsaRopeChunkMax});
                QsaRopePair* ptr = nullptr;
                const size_t bytes = size_t(cap) * kQsaRopePairs * sizeof(QsaRopePair);
                if (cudaMalloc(&ptr, bytes) == cudaSuccess) {
                    rope_pairs.reset(ptr);
                    rope_rows_cap = cap;
                } else {
                    (void) cudaGetLastError();
                    rope_share_mode = -1;  // resource pressure: retain ordinary native path
                    std::fprintf(stderr, "strata prefill: QSA RoPE share declined (%zu scratch bytes)\n", bytes);
                }
            }
        }
    }
#endif

    // Persistent streamed-expert plan scratch (reused across runs and chunks; zero steady-state heap reallocations).
    using StreamEntry = Impl::StreamEntry;
    auto& seq = m.run_scratch.seq;
    auto& seq_start = m.run_scratch.seq_start;
    auto& stager_jobs = m.run_scratch.stager_jobs;
    int64_t last_warm_T = -1;
    const int swift_embed = swift_embedding_run_mode(g,
        !remote_prefill() && !next_ && !hand_in_ && !m.pp && LB == 0 && LE == g.n_layers);
    const char* kv_compare = std::getenv("STRATA_PF_KV_AB_PROBE");
    const bool kv_compare_chunks = kv_compare && std::strcmp(kv_compare, "1") == 0;
    const GdnRunEnv run_gdn_env = GdnRunEnv::load(kv_compare, true);
#if defined(__HIP_PLATFORM_AMD__)
    // Track 4 (Session 11 Part 15, opt-in default 0): dual-N PFG GEMM flag for in_proj_qkv + in_proj_z fusion.
    const bool run_pf_fuse_qkvz = strata_pf_fuse_qkvz_enabled();
    (void) run_pf_fuse_qkvz;
#endif
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* run_moe_combine_reuse = std::getenv("STRATA_PF_MOE_COMBINE_REUSE");
    const int run_moe_direct_ids = moe_metadata_mode(std::getenv("STRATA_PF_MOE_DIRECT_IDS"));
    const int byte_request = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_ID8"));
    const int swift_mix_mode = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_MIXED_IMAGES"));
    const auto& swift_expert_layout = strata::kernels::cpu::expert_layout();
    const auto& run_mmq_plan = mmq_plan();
    const bool swift_gfx = (byte_request >= 0 || swift_mix_mode >= 0) && N == 2048 && K == 8 &&
        strata::kernels::cpu::is_swift_iq3_xxs(swift_expert_layout, g) && moe_metadata_gfx1101();
    const bool byte_gfx = byte_request >= 0 && swift_gfx;
    const bool swift_mix_eligible = swift_mix_mode >= 0 && swift_gfx && kFF == 512 &&
        !m.pp && LB == 0 && LE == g.n_layers && !kva_run && !kva.capture && !dbg_nan &&
        !run_dbg_feat_path && !run_dbg_route_ovr_path && !run_dump_moe && !run_hc_upmix_checks &&
        !strata::prefill::peer_keeps_mmq(core::peer_portable(), kPfOwnOnlyBuild);
    auto swift_fp16 = [&](int64_t layer, int64_t tokens, bool streamed, bool cpu_possible) {
        if (!swift_mix_eligible) return false;
        const auto& f = swift_expert_layout.fmt[(size_t) layer];
        const auto& plan = run_mmq_plan;
        const bool use_mmq = plan.any && plan.layer[(size_t) layer];
        const bool fused_only = plan.any && plan.fo[(size_t) layer];
        bool fp16_experts = !f.tail_off && fused::native_supported(f.gu_type, f.d_type);
        if (streamed) {
            fp16_experts = fp16_experts && (use_mmq || fused_only) &&
                !(run_pf_batch_ov > fused::kMaxBatch && fused::native_wide()) &&
                !fp8_mxf_tc::wanted(f.gu_type, f.d_type);
        } else {
            const bool wmma_layer = use_mmq && pf_wmma() && (f.d_type == 42 || f.d_type == 20) &&
                                    strata::kernels::iq_row_bytes(f.gu_type, N) > 0;
            fp16_experts = fp16_experts && !cpu_possible && !wmma_layer && !m.group_cap && ws::mode() == 0 &&
                strata::prefill::staged_entry_layer(use_mmq, fused_only, staged_fo_on()) &&
                !(m.cache && plan.direct[(size_t) layer]) && staged_group_gather() && staged_group_entry_on() &&
                MMQ_GROUP <= mmq::kGatherGroupMax && MMQ_GROUP <= fused::kMaxBatch;
#if STRATA_EXPERT_NIBBLE_BUILT
            fp16_experts = fp16_experts && !core::nibble::layer(layer).on;
#endif
        }
        return streamed_h11p_reads_fp16(tokens * K, kFF, m.H_bytes, fp16_experts,
                   fused::h11p_takes_pair(f.gu_type, f.d_type), false, f.had_gu || f.had_d, m.mixed_h != nullptr);
    };
    const bool byte_observer = run_dbg_feat_path || run_dbg_route_ovr_path || run_dump_moe || on_routes;
    const bool byte_peer = m.pp || LB != 0 || LE != g.n_layers;
    const bool run_moe_wave8 = byte_gfx && moe_metadata_mode(std::getenv("STRATA_PF_MOE_ROUTE_WAVE8")) == 1;
    const int run_moe_inverse = moe_metadata_mode(std::getenv("STRATA_PF_MOE_SLOT_INVERSE"));
    const char* const run_moe_copy_pair = std::getenv("STRATA_PF_MOE_GROUP_COPY_PAIR");
#endif
    auto& kv_chunk_shape = m.run_scratch.kv_chunk_shape;
    kv_chunk_shape.clear();
    int64_t stage_qsa_index0 = 0, stage_gdn_index0 = 0;
    for (int64_t l = 0; l < LB; ++l) (core::is_qsa_layer(g, l) ? stage_qsa_index0 : stage_gdn_index0) += 1;
    bool stage_has_qsa = false;
    for (int64_t l = LB; l < LE; ++l) {
        if (core::is_qsa_layer(g, l)) { stage_has_qsa = true; break; }
    }
    int64_t qsa_score_tiles = 0, qsa_score_peak_pitch = 0;
    PrefillDebugTail debug_tail;

    for (int64_t c0 = 0, T = 0; c0 < n; c0 += T) {
        #include "prefill_run_chunk_setup.inl"
        if (kv_compare_chunks) kv_chunk_shape.push_back(T);
        #include "prefill_run_issuer.inl"
        int64_t terminal_kv = 0, terminal_idx = 0, terminal_q = 0, terminal_moe = 0;
        QsaRopeChunk rope_chunk{};
        QsaRopeUse rope_use{};
        const bool rope_observe = rope_share_mode >= 0 && T >= 256 && qsa_rope_chunk_fits(p0, T);
        auto pf_step = [&](const char* what, int64_t layer) {
            if (!step_sync) return;
            core::progress_at(what, layer, p0);
            const auto ts = Clock::now();
            const cudaError_t a = (cudaError_t) pf_sync_stream_fast((hipStream_t) m.cs),
                              b = (cudaError_t) pf_sync_stream_fast((hipStream_t) m.copy);
            const double ms = ms_since(ts);
            if (ms > 250.0 || a != cudaSuccess || b != cudaSuccess)
                std::fprintf(stderr, "strata pf-step: chunk from token %lld, layer %lld: %s took %.0f ms (%s / %s)\n",
                             (long long) p0, (long long) layer, what, ms, cudaGetErrorString(a), cudaGetErrorString(b));
        };
        const int64_t ldx = run_hc_pad && T >= run_pad_min_t && !run_gr_unfused && !m.xn16_lo ? D + XN_PAD : D;
        const bool xf16 = m.xn_f16 && !m.xn16_lo && ldx == D;
        const int64_t ld_y = run_pf_pad && T >= run_pad_min_t ? ZV + ZV_PAD : 0;
        for (int64_t l = LB; l < LE; ++l) {
            if (l > LB && stop_in_chunk && should_stop && should_stop()) {
                a_stop.store(true, std::memory_order_release);
                if (issuer.joinable()) issuer.join();
                if (stream_all) m.stager->finish();
                if (m.pp != nullptr && m.pp->s != nullptr) {
                    const core::OnDevice od(m.pp->dev);
                    (void) pf_sync_stream_fast((hipStream_t) m.pp->s);
                    if (m.pp->s_out != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.pp->s_out);
                }
                (void) pf_sync_stream_fast((hipStream_t) m.cs);
                (void) pf_sync_stream_fast((hipStream_t) m.copy);
                if (m.cpu_x_stream != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.cpu_x_stream);
                if (m.kv_copy != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.kv_copy);
                if (m.ple_copy != nullptr) (void) pf_sync_stream_fast((hipStream_t) m.ple_copy);
                std::fprintf(stderr, "strata prefill: stopped in the chunk from token %lld before layer %lld (STOP)\n",
                             (long long) p0, (long long) l);
                err = "cancelled";
                return false;
            }
            core::progress_beat();
            if (l > LB) pf_step("reading the prompt (batched, step sync): the experts and the rest of layer", l - 1);
            core::progress_at("reading the prompt (batched): layer", l, p0);
            const core::LayerView v(*m.wt, l);
            const bool kva_layer = kva_approx && l >= kva_split &&
                                   (kva.only == KvaConfig::Only::All ||
                                    (kva.only == KvaConfig::Only::Gdn) == !core::is_qsa_layer(g, l));
            const bool kva_moe_only = kva_layer && kva.skip == KvaConfig::Skip::Moe;
            const bool kva_state_only = kva_layer && !kva_moe_only;
            const bool kva_subst = kva_layer && kva.mode == KvaConfig::Mode::Oracle;
            const bool kva_cap_layer = kva.capture && LB == 0 && (LE < 0 || LE == g.n_layers) && l >= kva_split;
            if (l == std::max<int64_t>(LB, 1)) {
                pt.mark(kPfPle, cs);
                if (!ple_land()) return false;
            }
            if (l == 1 && ple_on) {
                // If a later subbatch fails after an earlier one queued reads, the previous free event
                // cannot protect the next run. Drain cs only on error (including a failed release).
                struct PleReadGuard {
                    cudaStream_t stream;
                    bool active;
                    ~PleReadGuard() { if (active) (void) pf_sync_stream_fast((hipStream_t) stream); }
                } ple_read_guard{cs, ple_used_side_generic};
                PleImageStats images;
                if (!run_ple_block(m, ss.ple.hist, ss.ple.w, ss.ple.scratch, T, ple_batch, ple_recompute, cs, pt, stats_.ms_ple, err,
                                   ple_q8_chunk, ple_q8_image, ple_probe ? &images : nullptr, ple_chunk_groups))
                    return false;
                // T4-4: m.ple_emb is read only by run_ple_block at layer 1; release it immediately on m.cs so the
                // next chunk's async H2D upload on m.ple_copy overlaps with layers 1..LE-1 and next chunk's layer 0.
                // Record whenever m.ple_copy/m.ple_raw_free exist (even if this chunk used compact/cs) to close cross-mode races.
                if (m.ple_copy != nullptr && m.ple_raw_free != nullptr) {
                    if (cudaEventRecord(m.ple_raw_free, m.cs) != cudaSuccess) {
                        err = std::string("prefill: the PLE rows' release event failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    ple_used_side_generic = false;
                }
                ple_read_guard.active = false;
                if (ple_probe)
                    std::fprintf(stderr, "strata PLE transfer: offset=%lld tokens=%lld direct_q8=%d batch=%d side=%d "
                                         "packed=%d bytes=%zu early=%d host_wait_us=%lld\n",
                                 (long long) c0, (long long) T, int(ple_direct_q8), int(ple_batch), int(ple_used_side),
                                 int(ple_q8_chunk), ple_upload_bytes, int(ple_early), ple_host_wait_us);
                if (ple_probe && ple_q8_chunk)
                    std::fprintf(stderr, "strata PLE image: offset=%lld tokens=%lld native=%d f16=%d low=%d "
                                         "expanded=%lld fused=%lld\n",
                                 (long long) c0, (long long) images.tokens, int(!ss.ple.w.key_bf16), int(m.f16_io),
                                 int(images.low), (long long) images.expanded, (long long) images.fused);
                if (ple_probe && images.indexed)
                    std::fprintf(stderr, "strata PLE groups: offset=%lld tokens=%lld distinct=%zu indexed=%lld\n",
                                 (long long) c0, (long long) images.tokens, ple_chunk_groups, (long long) images.indexed);
            }
            if (kva_cap_layer && !kva_capture.write(l, m.R, T, p0, D, cs)) { err = kva_capture.err; return false; }
            if (kva_subst) {
                if (!kva_oracle.read(l, m.R, T, p0, D, cs)) { err = kva_oracle.err; return false; }
                normed = false;
            }
            bool swift_ffn_without_f32 = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
            const bool swift_mix_layer = !terminal.state_only(l) && swift_fp16(l, T, stream_all, pool_hold.held);
            swift_ffn_without_f32 = swift_mix_layer && swift_mix_mode == 1;
            if (swift_mix_layer && kv_compare_chunks)
                std::fprintf(stderr, "strata prefill: Swift mixed images mode=%d path=%s layer=%lld pos=%lld rows=%lld bytes=%llu\n",
                             swift_mix_mode, stream_all ? "stream" : "stage", (long long) l, (long long) p0, (long long) T,
                             (unsigned long long) T * N * sizeof(float));
#endif
            for (int half = 0; half < 2; ++half) {
                if (kva_moe_only && half == 1) {
                    normed = false;
                    release_skipped_layer(l);
                    break;
                }
                // ---- the hyper-connection read of this half (zero-alloc static weight names)
                const std::string& sn = kPfHcNames[half][0];
                const std::string& sd = kPfHcNames[half][1];
                const std::string& su = kPfHcNames[half][2];
                const std::string& si = kPfHcNames[half][3];
                const core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                                      *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
                if (!wn || !wd || !wu || !wi) return false;
                // The Q8 consumer may only replace an otherwise selected
                // S23 Upmix. Keep the same activation/mix mode and a normal
                // scoped BF16 fallback when that launch declines.
                const bool upmix_ok = wu->q8_scale == nullptr && (run_hc_upmix || run_pf_hc_fuse) &&
                    T >= run_hc_upmix_min_t && !run_gr_unfused &&
                    !m.lo16_lo && !m.mixed_bf_lo && wu->kind == core::WeightKind::Bf16InF32 &&
                    wu->ne0 == LR && wu->ne1 == D;
                const bool compact_up = !wu->data && wu->hc_up_exact_q8;
                const bool report_up = report_hc_upmix_q8 && compact_up;
                if (report_up) { ++hc_compact_uses; hc_compact_rows += uint64_t(T); }
                const bool defer_up = run_hc_upmix_q8 && compact_up && upmix_ok && run_hc_upmix_checks <= 0 &&
                    wd->data && !wd->hc_q8 && wu->elements == D * LR &&
                    uint64_t(wu->elements) == m.ss->hc_fp16_view_elements;
                core::WeightRef wd_q8, wu_q8;
                pt.mark(kPfHc, cs);
                const auto acquire_hc = [&] {
                    if (!hc_acquire_views(wd, wu, wd_q8, wu_q8,
                            m.hc_fp16_up, m.ss->hc_fp16_view_elements, m.cs, err)) return false;
                    if (report_up) ++hc_restores;
                    return true;
                };
                if (!defer_up && !acquire_hc()) return false;
                if (run_gr_unfused) gr_norm(m.R, (const float*) wn->data, EPS, m.xn, m.xn16, T, m.cs, m.xn16_lo, xf16);
                else if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                normed = false;
                pt.mark(kPfHcDown, cs);
                bool hcd = false;
                bool hcd_silu = false;
                bool hdown = false;
                if (run_pf_hc_fuse && !m.f16_io && (D % 64 == 0) && wd->q8_scale == nullptr && ldx != D && !m.lo16_lo && !xf16 &&
                    wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                    wi->kind == core::WeightKind::Bf16InF32 && wi->data && wi->ne0 == D && wi->ne1 == HC &&
                    strata_pf_hcdown_silu_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo16, m.inj, T, D, 1.0f / (float) HC, false, m.cs)) {
                    hcd = true;
                    hcd_silu = true;
                } else if (wd->q8_scale == nullptr && ldx != D && !run_pf_hcdown && run_hcd_exact) {
                    hdown = wd->kind == core::WeightKind::Bf16InF32 && wd->data && wd->ne0 == D && wd->ne1 == LR &&
                            m.gemm.bf16_hcd_exact(m.xn16, ldx, (const uint16_t*) wd->data, m.lo, T, LR, D);
                } else if (wd->q8_scale == nullptr && ldx != D && run_pf_hcdown) {
                    if (wd->kind != core::WeightKind::Bf16InF32 || !wd->data || wd->ne0 != D || wd->ne1 != LR ||
                        wi->kind != core::WeightKind::Bf16InF32 || !wi->data || wi->ne0 != D || wi->ne1 != HC ||
                        !strata_pf_hcdown_bf16(m.xn16, ldx, (const uint16_t*) wd->data, (const uint16_t*) wi->data, LR,
                                               HC, m.lo, m.inj, T, D, m.cs)) {
                        err = "prefill: STRATA_PF_HCDOWN could not run the hyper-connection projections";
                        return false;
                    }
                    hcd = true;
                }
                if (!hcd && !hdown && !bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err, 0, m.xn16_lo, ldx != D ? ldx : 0, m.cs, xf16)) return false;
                if (!hcd_silu) gr_silu(m.lo, m.lo16, T, m.cs, m.lo16_lo);
                pt.mark(kPfHcUp, cs);
                // Keep the FP16 and BF16 images (including the BF16 low plane)
                // and every observed FP32 image. Only the dead store is removed.
                const bool need_mixed = half == 1 ? !swift_ffn_without_f32 :
                    !run_skip_attn_mix_store || (tap_block_input_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0) ||
                    run_hc_upmix_checks > 0;
                float* const mixed_out = need_mixed ? m.mixed : nullptr;
                bool upmixed = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                if (defer_up) {
                    upmixed = gr_upmix_exact_q8(m.lo16, wu->hc_up_exact_q8, m.R, m.grs, (const float*) wn->data,
                                               mixed_out, m.mixed_bf, m.mixed_h, T, m.cs);
                    if (upmixed) ++hc_direct_upmix;
                    else if (!acquire_hc()) return false;
                }
#endif
                if (!upmixed && upmix_ok && wu->data) {
                    const int want_checks = run_hc_upmix_checks;
                    int& done_checks = upmix_checks_done;
                    if (want_checks > done_checks && T > 0) {
                        ++done_checks;
                        if (!bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err)) return false;
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, m.mixed, m.mixed_bf, T, m.cs, m.mixed_h);
                        std::vector<float> ref((size_t) T * N), got((size_t) T * N);
                        if (!pf_copy_ok(cudaMemcpyAsync(ref.data(), m.mixed, ref.size() * 4, cudaMemcpyDeviceToHost, m.cs),
                                        err, "HC upmix reference")) return false;
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           mixed_out, m.mixed_bf, m.mixed_h, T, m.cs);
                        if (!finish_probe(pf_copy_ok(cudaMemcpyAsync(got.data(), m.mixed, got.size() * 4, cudaMemcpyDeviceToHost, m.cs),
                                                     err, "HC upmix result"), "HC upmix check")) return false;
                        double e2 = 0, r2 = 0, emax = 0;
                        for (size_t i = 0; i < ref.size(); ++i) {
                            const double dd = (double) got[i] - ref[i];
                            e2 += dd * dd; r2 += (double) ref[i] * ref[i]; emax = std::max(emax, std::fabs(dd));
                        }
                        std::fprintf(stderr, "strata: STRATA_HC_UPMIX_CHECK layer %lld half %d T %lld: mixed rel RMS %.3e, "
                                     "max |diff| %.3e (%s)\n", (long long) l, half, (long long) T,
                                     std::sqrt(e2 / std::max(r2, 1e-30)), emax, upmixed ? "upmix" : "upmix refused");
                    } else {
                        upmixed = gr_upmix(m.lo16, (const uint16_t*) wu->data, m.R, m.grs, (const float*) wn->data,
                                           mixed_out, m.mixed_bf, m.mixed_h, T, m.cs);
                    }
                    if (report_up && upmixed) ++hc_stock_upmix;
                }
                if (!upmixed && !bf16_proj(m.gemm, wu, m.lo16, m.gated, T, su, err, 0, m.lo16_lo, 0, m.cs)) return false;
                pt.mark(kPfHcInj, cs);
                // A fused HC Down+inject still runs unmodified. Its separate
                // inject projection is dead when no gr_write will consume it.
                if (!hcd && !terminal.state_only(l)) {
                    bool injected = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (inject4_env) inject4_rows += T;
                    if (run_inject4 && HC == 4 && !m.f16_io && !xf16 && !m.xn16_lo &&
                        wi->kind == core::WeightKind::Bf16InF32 && !wi->hc_fp16 && !wi->q8_scale &&
                        wi->ne0 == D && wi->ne1 == HC) {
                        injected = strata_pf_inject4_bf16(m.xn16, ldx, (const uint16_t*) wi->data,
                                                          m.inj, T, D, m.cs);
                        if (injected) inject4_used += T;
                    }
#endif
                    if (!injected && !bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err, 0, m.xn16_lo,
                                               ldx != D ? ldx : 0, m.cs, xf16)) return false;
                }
                pt.mark(kPfHcMix, cs);
                if (!upmixed) {
                    if (run_gr_unfused) {
                        gr_mix(m.xn, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h, m.mixed_bf_lo);
                    } else {
                        gr_mix_r(m.R, m.grs, (const float*) wn->data, m.gated, mixed_out, m.mixed_bf, T, m.cs, m.mixed_h,
                                 m.mixed_bf_lo);
                    }
                }

                if (wd_q8.data && wd_q8.hc_q8) {
                    core::NativeDense::hc_bf16_release(m.cs, 0, 0);
                    core::NativeDense::hc_bf16_release(m.cs, 1, 0);
                }
#if defined(STRATA_HAVE_DFLASH2)
                if (half == 0 && tap_block_input_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)
                    strata::kernels::df2_tap_rows(m.mixed + (size_t) tap_t0 * N, tap_dev_ + (size_t) tap_slot[(size_t) l] * N,
                                                  (int64_t) tap_local_.size() * N, N, 1, (int) tap_rows, m.cs);
#endif
                if (half == 0 && !core::is_qsa_layer(g, l)) {
                    // ======================= GDN =======================
                    if (!run_gdn_mixer(m, g, v, ss.gdn_state, ss.gdn_ord0, gdn_index, gdn_floats, T, ld_y,
                                       kva_state_only, kva_gdn_norm, cs, pt, err, l, p0, &run_gdn_env)) return false;
                    ++gdn_index;
                    if (kva_state_only) {
                        release_skipped_layer(l);
                        break;
                    }
                } else if (half == 0) {
                    #include "prefill_run_qsa.inl"
                } else {
                    #include "prefill_run_moe_router.inl"
                    if (fused_l) {
                        #include "prefill_run_moe_fused.inl"
                    } else {
                        #include "prefill_run_moe_prep.inl"
                        #include "prefill_run_moe_i8_prep.inl"
                        #include "prefill_run_moe_peer.inl"
                        #include "prefill_run_moe_stage.inl"
                        #include "prefill_run_moe_exec.inl"
                    }
                    pt.mark(kPfCombine, cs);
                    if (cpu_fut.valid()) {
                        if (run_cpu_share_env < 0.0 && m.cpu_ev[1] != nullptr) (void) cudaEventRecord(m.cpu_ev[1], m.cs);
                        if (!cpu_fut.get()) { err = "prefill: CPU expert activation transfer failed"; return false; }
                        if (run_cpu_share_env < 0.0 && n_stream > n_cpu) {
                            m.cpu_pend = true;
                            m.pend_cpu_ms = cpu_ms;
                            m.pend_n_cpu = n_cpu;
                            m.pend_n_gpu = n_stream - n_cpu;
                        }
                        stats_.cpu_share = run_cpu_share_env >= 0.0 ? run_cpu_share_env : m.cpu_share_now;
                        const int64_t r0c = cpu_at;
                        if (rows_cpu > 0) {
                            if (!pf_copy_ok(cudaMemcpyAsync(m.Dm + (size_t) r0c * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                                                           cudaMemcpyHostToDevice, m.cs), err, "CPU expert output upload")) return false;
                            if (use_mmq && !fused_l && !fz_staged_l && lay.native && lay.fmt[(size_t) l].tail_off)
                                if (!pf_copy_ok(cudaMemcpyAsync(m.row_sd + r0c, m.cpu_ones, (size_t) rows_cpu * sizeof(float),
                                                               cudaMemcpyHostToDevice, m.cs), err, "CPU expert scales upload")) return false;
                        }
                        stats_.experts_cpu += n_cpu;
                    } else if (cpu_x_async) {
                        if (!pf_copy_ok(cudaStreamWaitEvent(m.cs, m.cpu_x_done, 0), err, "CPU expert activation wait")) return false;
                    }
                    if (cpu_set >= 0 && n_stream > 0 && (!cpu_arm || n_cpu > 0) && !cpu_cold) {
                        if (m.cpu_wall[2 * cpu_set + 1] != nullptr) (void) cudaEventRecord(m.cpu_wall[2 * cpu_set + 1], m.cs);
                        m.pend_wall = cpu_arm ? 2 : 1;
                        m.pend_set = cpu_set;
                        m.pend_l = (int) l;
                        m.pend_wall_n = n_stream;
                    }
                    if (peer_now) {
                        if (!pf_copy_ok(cudaStreamWaitEvent(m.cs, m.pp->ev_done, 0), err, "peer expert completion wait")) return false;
                        if (!m.pp->p2p && !m.pp->sums)
                            copy_f32_wide(m.Dm + (size_t) m.pp->back_at * N, m.pp->host_rows, m.pp->back_rows * N, m.cs);
                    }
                    const bool down16 = dm16_used && rows_cpu == 0;
                    const bool ordinary_combine = !(peer_now && m.pp->sums);
                    const float* down_scale = ordinary_combine && !down16 && use_mmq && !fused_l && !fz_staged_l &&
                                              lay.native && lay.fmt[(size_t) l].tail_off ? m.row_sd : nullptr;
                    int combine_reuse = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
                    if (ordinary_combine && !down_scale)
                        combine_reuse = moe_combine_reuse(run_moe_combine_reuse, m.Dm, m.slot_dev, m.w, m.shared,
                                                          m.sg, m.bo, T, m.cs, down16);
                    if (kv_compare_chunks && combine_reuse >= 0)
                        std::fprintf(stderr, "strata prefill: MoE combine reuse mode=%d layer=%lld pos=%lld rows=%lld dm16=%d\n",
                                     combine_reuse, (long long) l, (long long) p0, (long long) T, (int) down16);
#endif
                    if (peer_now && m.pp->sums && m.pp->f16)
                        moe_combine_peer16(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum16, m.pp->back_at, m.bo, T, m.cs);
                    else if (peer_now && m.pp->sums)
                        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.pp->host_sum, m.pp->back_at, m.bo, T, m.cs);
                    else if (combine_reuse != 1) {
                        if (down16)
                            moe_combine16(reinterpret_cast<const uint16_t*>(m.Dm), m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs);
                        else
                            moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, m.cs, down_scale);
                    }
                    if (l == terminal.layer) terminal_moe = T;
                    // debug: STRATA_DBG_NAN=1 reports the first layer of a chunk whose MoE produced non-finite values
                    if (dbg_nan) {
                        auto bad = [&](const float* d, int64_t n_el) {
                            if (n_el <= 0) return int64_t(0);
                            std::vector<float> h((size_t) n_el);
                            if (cudaMemcpyAsync(h.data(), d, (size_t) n_el * 4, cudaMemcpyDeviceToHost, m.cs) != cudaSuccess ||
                                pf_sync_stream_fast((hipStream_t) m.cs) != hipSuccess)
                                return int64_t(-1);
                            int64_t c = 0;
                            for (float val : h) c += !std::isfinite(val);
                            return c;
                        };
                        const int64_t gpu_rows = T * K - rows_cpu;
                        const int64_t bgu = fused_l || fz_staged_l || m.group_cap > 0 ? 0 : bad(m.GU, gpu_rows * kFF2), bdm = bad(m.Dm, T * K * N),
                                      bbo = bad(m.bo, T * N), bsh = bad(m.shared, T * N), bsg = bad(m.sg, T), bw = bad(m.w, T * K);
                        const int64_t bh = m.H && !fused_l && !fz_staged_l && m.group_cap == 0 ? bad(m.H, gpu_rows * kFF) : -1;
                        int64_t& reported = nan_reported;
                        if ((bgu || bdm || bbo || bsh || bsg || bw || bh > 0) && reported != stats_.chunks) {
                            reported = stats_.chunks;
                            std::fprintf(stderr, "strata dbg: layer %lld (mmq %d, types %d/%d, %zu experts): non-finite GU %lld "
                                         "H %lld Dm %lld bo %lld of T %lld\n", (long long) l, (int) use_mmq, mmq_gt, mmq_dt,
                                         n_order, (long long) bgu, (long long) bh, (long long) bdm, (long long) bbo,
                                         (long long) T);
                            std::fprintf(stderr, "strata dbg: layer %lld: non-finite shared %lld sg %lld w %lld\n", (long long) l, (long long) bsh, (long long) bsg, (long long) bw);
                        }
                    }
                }
                pt.mark(kPfHcWrite, cs);
                const int64_t nl = half == 0 ? l : l + 1;
                const bool steered = half == 1 && strata::kernels::cvec().covers(l);
                const float *cv_dir = nullptr, *cv_s = nullptr;
                const int* cv_on = nullptr;
                const bool cv_fused = steered && run_cvec_fuse && !run_gr_unfused && nl < LE && !(nl == 1 && ple_on) &&
                                      strata::kernels::cvec().n_embd == N && strata::kernels::cvec().hc == HC &&
                                      strata::kernels::cvec_tables(&cv_dir, &cv_s, &cv_on);
                const bool fuse = !run_gr_unfused && nl < LE && !(half == 1 && nl == 1 && ple_on) && (!steered || cv_fused);
                const core::WeightRef* wnn = nullptr;
                if (fuse) {
                    const core::LayerView vn(*m.wt, nl);
                    wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
                    if (!wnn) return false;
                }
                if (wnn && cv_fused) {
                    const int want_checks = run_cvec_fuse_checks;
                    int& done_checks = cvec_checks_done;
                    if (want_checks > done_checks && T > 0) {
                        ++done_checks;
                        float *Rc = nullptr, *rc = nullptr;
                        uint16_t* xc = nullptr;
                        const bool check_alloc_ok =
                            cudaMalloc(&Rc, (size_t) T * D * 4) == cudaSuccess &&
                            cudaMalloc(&rc, (size_t) T * HC * 4) == cudaSuccess &&
                            cudaMalloc(&xc, (size_t) T * D * 2) == cudaSuccess;
                        if (!check_alloc_ok) {
                            (void) cudaGetLastError();
                            if (Rc) (void) cudaFree(Rc);
                            if (rc) (void) cudaFree(rc);
                            if (xc) (void) cudaFree(xc);
                            gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                                  strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                                  m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                        } else {
                            if (!pf_copy_ok(cudaMemcpyAsync(Rc, m.R, (size_t) T * D * 4, cudaMemcpyDeviceToDevice, m.cs),
                                            err, "CVEC reference")) {
                                (void) pf_sync_stream_fast((hipStream_t) m.cs);
                                (void) cudaFree(Rc); (void) cudaFree(rc); (void) cudaFree(xc);
                                return false;
                            }
                            gr_write(Rc, m.bo, m.inj, HC, T, m.cs);
                            strata::kernels::cvec_apply(Rc, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
                            gr_norm_rs(Rc, (const float*) wnn->data, EPS, rc, xc, T, m.cs, nullptr, D, xf16);
                            gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                                  strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs,
                                                  m.xn16, T, m.cs, m.xn16_lo, ldx, xf16);
                            std::vector<float> a((size_t) T * D), b((size_t) T * D), ra((size_t) T * HC), rb((size_t) T * HC);
                            std::vector<uint16_t> xa((size_t) T * D), xb((size_t) T * D);
                            auto read = [&](auto& out, const auto* src) {
                                return pf_copy_ok(cudaMemcpyAsync(out.data(), src, out.size() * sizeof(out[0]),
                                                                  cudaMemcpyDeviceToHost, m.cs), err, "CVEC check");
                            };
                            // Candidate rows can be padded. Only the active D words are comparable.
                            const bool ok = finish_probe(read(a, m.R) && read(b, Rc) && read(ra, m.grs) && read(rb, rc) &&
                                pf_copy_ok(cudaMemcpy2DAsync(xa.data(), D * 2, m.xn16, ldx * 2, D * 2, T,
                                                            cudaMemcpyDeviceToHost, m.cs), err, "CVEC rows") &&
                                read(xb, xc), "CVEC check");
                            (void) cudaFree(Rc); (void) cudaFree(rc); (void) cudaFree(xc);
                            if (!ok) return false;
                            std::fprintf(stderr, "strata: STRATA_CVEC_FUSE_CHECK layer %lld T %lld: R %s, rs %s, xn16 %s\n",
                                         (long long) l, (long long) T,
                                         std::memcmp(a.data(), b.data(), a.size() * 4) ? "DIFFERS" : "identical",
                                         std::memcmp(ra.data(), rb.data(), ra.size() * 4) ? "DIFFERS" : "identical",
                                         std::memcmp(xa.data(), xb.data(), xa.size() * 2) ? "DIFFERS" : "identical");
                        }
                    } else
                    gr_write_cvec_norm_rs(m.R, m.bo, m.inj, HC, cv_dir + l * N, cv_s + l, cv_on,
                                          strata::kernels::cvec().mode, (const float*) wnn->data, EPS, m.grs, m.xn16,
                                          T, m.cs, m.xn16_lo, ldx, xf16);
                    normed = true;
                } else if (wnn) {
                    gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs,
                                     m.xn16_lo, ldx, xf16);
                    normed = true;
                } else {
                    gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
                }
                if (steered && !cv_fused)
                    strata::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
#if defined(STRATA_HAVE_DFLASH2)
                if (half == 1 && !tap_block_input_ && tap_rows > 0 && tap_slot[(size_t) l] >= 0)
                    strata::kernels::df2_tap_rows(m.R + (size_t) tap_t0 * D, tap_dev_ + (size_t) tap_slot[(size_t) l] * N, (int64_t) tap_local_.size() * N, N,
                                                  (int) HC, (int) tap_rows, m.cs);
#endif
            }
        }
        if (dbg_nan) debug_tail.complete(p0, T);
        #include "prefill_run_handoff.inl"
        if (rope_observe && rope_use.heads > 0)
            std::fprintf(stderr, "strata prefill: QSA RoPE share mode=%d pos=%lld rows=%lld heads=%lld reused=%lld pairs=%lld\n",
                rope_share_mode, (long long) p0, (long long) T, (long long) rope_use.heads, (long long) rope_use.reused,
                (long long) (rope_chunk.rows * kQsaRopePairs));
        if (terminal.mode >= 0)
            std::fprintf(stderr, "strata prefill: QSA terminal state mode=%d layer=%lld pos=%lld rows=%lld "
                                 "kv=%lld indexer=%lld query=%lld moe=%lld\n",
                         terminal.mode, (long long) terminal.layer, (long long) p0, (long long) T,
                         (long long) terminal_kv, (long long) terminal_idx, (long long) terminal_q, (long long) terminal_moe);
        if (on_chunk || on_stage_chunk) {
            const auto toc = Clock::now();
            const cudaError_t sq = cudaStreamQuery(m.cs);
            if (sq == cudaErrorNotReady) {
                if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                    err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            } else if (sq != cudaSuccess) {
                err = std::string("prefill: ") + cudaGetErrorString(sq);
                return false;
            }
            const auto toc2 = Clock::now();
            if (on_stage_chunk && !on_stage_chunk(p0 + T, err)) return false;
            if (on_chunk && !on_chunk(m.R, T, p0, err)) return false;
            host_sync_ms += std::chrono::duration<double, std::milli>(toc2 - toc).count();
            host_chunk_ms += ms_since(toc2);
        }
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (inject4_env)
        std::fprintf(stderr, "strata prefill: inject4 rows=%llu used=%llu\n",
                     (unsigned long long) inject4_rows, (unsigned long long) inject4_used);
#endif
    if (report_hc_upmix_q8)
        std::fprintf(stderr, "strata prefill: compact Upmix mode=%d matrices=%llu rows=%llu restored=%llu stock=%llu direct=%llu\n",
                     int(run_hc_upmix_q8), (unsigned long long) hc_compact_uses, (unsigned long long) hc_compact_rows,
                     (unsigned long long) hc_restores, (unsigned long long) hc_stock_upmix, (unsigned long long) hc_direct_upmix);
    dense_qsa.report();
    #include "prefill_run_post.inl"
    ss.ple_prev[0] = prev[0];
    ss.ple_prev[1] = prev[1];
    copy_guard.complete = true;
    return true;
}
