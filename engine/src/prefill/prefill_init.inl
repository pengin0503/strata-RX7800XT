// engine/src/prefill/prefill_init.inl - Prefill::init, carve, relayout, idle, and draft_kv.
// RX 7800 XT (gfx1101, 16 GiB VRAM, ROCm 10.2 / HIP) optimized:
// coalesced scratch arena init for owned buffers, async H2D/D2D transfers on stream, native HIP APIs.
bool Prefill::init(const core::WeightTable& wt, const core::ModelGeometry& g, core::SessionState& ss,
                   core::ExpertSource* src, const core::ExpertCache* cache, const int32_t* host_res, int64_t chunk,
                   void* stream, std::string& err, void* borrow, uint64_t borrow_bytes, bool borrow_spill) {
    Impl& m = *impl_;
    int64_t tr_last = pf_alloc_trace() ? pf_free_mib() : 0;
    pf_mark("init: start (chunk, then the sign tables)", tr_last);
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) src; (void) cache; (void) host_res; (void) stream; (void) borrow;
    (void) borrow_bytes;
    m.T = chunk > 0 ? chunk : 1;
    return strata::metal_engine::window_ensure(g, ss, ss.qsa_states[ss.qsa_primary()].max_cells, err);
#endif
    if (chunk <= 0) {
        err = "prefill: chunk must be positive"; return false;
    }
    if (wt.report().hc_up_view_elements() != ss.hc_fp16_view_elements) {
        err = "prefill: exact HC FP16 scratch does not match the loaded weights"; return false;
    }
    m.wt = &wt; m.g = &g; m.ss = &ss; m.src = src; m.cache = cache; m.host_res = host_res;
    m.T = chunk; m.cs = (hipStream_t) stream; m.stats = &stats_;
    if (g.n_embd != N || g.hc != HC || g.hc_lr != LR || g.n_expert < 1 || ss.k != K) {
        err = "prefill: geometry differs from the artifact's"; return false;
    }
    {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size(); ++l)
            if (lay.fmt[l].n_embd != N || lay.fmt[l].n_ff != kFF) {
                err = "prefill: layer " + std::to_string(l) + "'s experts are " + std::to_string(lay.fmt[l].n_embd) +
                      " x " + std::to_string(lay.fmt[l].n_ff) + ", not the artifact's 2560 x 640";
                return false;
            }
        m.had_sx.assign(lay.native ? lay.fmt.size() : 0, nullptr);
        m.had_sh.assign(m.had_sx.size(), nullptr);
        for (size_t l = 0; l < m.had_sx.size(); ++l) {
            if (lay.fmt[l].had_gu)
                m.had_sx[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].gu_signs, (int) lay.fmt[l].n_embd);
            if (lay.fmt[l].had_d)
                m.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
        }
    }
    (void) hipGetDevice(&m.device);
    if (stage_le_ < 0) stage_le_ = g.n_layers;
#if defined(STRATA_MIXED_SPLIT)
    remote_lb_ = remote_le_ = -1;
    if (remote_prefill()) {
        const auto role = mixed_prefill_stage(stage_lb_, stage_le_, g.n_layers,
                                              bool(remote_fill_), remote_out_ != nullptr, next_ != nullptr);
        if (role == MixedPrefillStage::invalid || chunk <= 0 ||
            !strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g) ||
            (remote_out_ && !mixed_prefill_span(0, 1, remote_cap_))) {
            err = "prefill: invalid Swift mixed-stage layout (one boundary after the PLE layer)";
            return false;
        }
        remote_lb_ = stage_lb_;
        remote_le_ = stage_le_;
    } else
#endif
    if (stage_lb_ < 0 || stage_lb_ >= stage_le_ || stage_le_ > g.n_layers || (stage_le_ < g.n_layers) != (next_ != nullptr)) {
        err = "prefill: the stage's layer range is wrong";
        return false;
    }
    arm_cpu_share(cpu_pool_ != nullptr);
    auto init_fail = [&](std::string msg) {
        err = std::move(msg);
        release();
        return false;
    };
    if (next_ != nullptr) {
        size_t hand_bytes = 0;
        if (pf_mul_overflow((size_t) chunk, (size_t) D, hand_bytes) ||
            pf_mul_overflow(hand_bytes, (size_t) 4, hand_bytes))
            return init_fail("prefill: the layer split's hand-off buffer size overflows");
        for (int b = 0; b < 2; ++b)
            if (!m.hand[b] && hipHostMalloc((void**) &m.hand[b], hand_bytes, hipHostMallocPortable) != hipSuccess)
                return init_fail("prefill: the layer split's hand-off buffers");
    }
    const int hp = next_ != nullptr ? handoff_pipe_pieces() : 0;
    if (hp > 0 && m.hand_pieces == 0) {
        bool ok = true;
        auto make = [](hipEvent_t& e) { return e != nullptr || hipEventCreateWithFlags(&e, hipEventDisableTiming) == hipSuccess; };
        for (int b = 0; b < 2; ++b) {
            ok = ok && make(m.hand_done[b]);
            for (int i = 0; ok && i < hp; ++i) ok = make(m.hand_ev[b][i]);
        }
        if (!ok) return init_fail("prefill: the layer split's hand-off events (STRATA_HANDOFF_PIPE)");
        m.hand_pieces = hp;
    }
    if (m.tok_dev == nullptr) {
        size_t tok_bytes = 0;
        if (pf_mul_overflow((size_t) chunk, sizeof(int32_t), tok_bytes))
            return init_fail("prefill: the token id buffer size overflows");
        if (const hipError_t e = hipMalloc((void**) &m.tok_dev, tok_bytes); e != hipSuccess)
            return init_fail(std::string("prefill: the token id buffer (") + hipGetErrorString(e) + ")");
        m.owned.push_back(m.tok_dev);
        m.tok_host.resize((size_t) chunk);
        m.tok_up.init((size_t) chunk);
    }
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
    {
        // PR #8471: opt-in STRATA_PF_STREAM_PAD=0..8 (default 0, Delta-KLD=0) avoids HIP copy-stream queue aliasing.
        const int pad = std::clamp(pf_env::parse_int(std::getenv("STRATA_PF_STREAM_PAD"), 0), 0, 8);
        static std::vector<hipStream_t> pads;
        while ((int) pads.size() < pad) {
            hipStream_t d = nullptr;
            if (hipStreamCreateWithFlags(&d, hipStreamNonBlocking) != hipSuccess) { (void) hipGetLastError(); break; }
            pads.push_back(d);
        }
        static bool said = false;
        if (pad > 0 && !said) {
            said = true;
            std::fprintf(stderr, "strata prefill: %zu stream(s) made before the copy stream (STRATA_PF_STREAM_PAD)\n", pads.size());
        }
    }
#endif
    if (m.copy == nullptr && hipStreamCreateWithFlags(&m.copy, hipStreamNonBlocking) != hipSuccess)
        return init_fail("prefill: copy stream");
    const size_t T = (size_t) chunk;
    m.T_max = chunk;
    m.borrowed = borrow != nullptr;
    m.borrow_spill = m.borrowed && borrow_spill;
    bool ok = true;
    if (src != nullptr) {
        const int rcap = ring_cap();
        for (int i = 0; i < rcap; ++i) {
            if (!m.copied[i] && hipEventCreateWithFlags(&m.copied[i], hipEventDisableTiming) != hipSuccess) ok = false;
            if (!m.used[i] && hipEventCreateWithFlags(&m.used[i], hipEventDisableTiming) != hipSuccess) ok = false;
        }
    }
    if (!m.stager) {
        m.stager = std::make_unique<Stager>();
        const int hw = (int) std::thread::hardware_concurrency();
        const char* stv = std::getenv("STRATA_STAGER_THREADS");
        bool files = false;
        bool has_unpinned = false;
        for (int64_t l = 0; src != nullptr && (!files || !has_unpinned) && l < g.n_layers; ++l)
            for (int64_t e = 0; (!files || !has_unpinned) && e < g.n_expert; ++e) {
                if (src->transient(l, e)) { files = true; has_unpinned = true; }
                else if (!src->pinned(l, e)) has_unpinned = true;
            }
        if (files && !stv) {
            const char* ev = std::getenv("STRATA_STAGER_SSD");
            if (ev != nullptr && ev[0] != '\0') files = ev[0] != '0';
            else if (const double warm = src->cached_share(256); warm >= 0.9) {
                files = false;
                std::fprintf(stderr, "prefill: the GGUF experts are %.0f%% in the page cache; the stager takes the RAM profile\n", warm * 100.0);
            }
        }
        const int threads = stv ? std::clamp(pf_env::parse_int(stv, 2), 1, 32) : files ? 32 : std::max(2, std::min(4, hw / 4));
        if (files && env_cfg::stager_ring_raw() == nullptr) m.stager->kRing = 4 * threads;
        {
            const char* bv = std::getenv("STRATA_STAGER_BATCH");
            const int want = bv ? pf_env::parse_int(bv, files ? 8 : 1) : (files ? 8 : 1);
            m.stager->batch = std::clamp(want, 1, Stager::kMaxBatch);
        }
        if (!m.stager->init((size_t) MAXBLOB(), threads, /*defer=*/!has_unpinned)) ok = false;
        m.stager->batch = std::min(m.stager->batch, m.stager->kRing);
    }
    pf_mark("init: stager ring (pinned host buffers)", tr_last,
            m.stager->initialized ? (uint64_t) m.stager->kRing * (uint64_t) MAXBLOB() : 0ull);
    if (!m.warmer && src != nullptr && src->warms()) {
        if (env_cfg::prefill_warm_requested()) {
            m.warmer = std::make_unique<PrefillWarmer>(src);
            m.warm_prev.assign((size_t) g.n_layers, {});
            std::fprintf(stderr, "prefill: STRATA_PREFILL_WARM=1: the per-layer walk warms this layer's and the next "
                                 "layer's file-tier experts\n");
        }
    }
    m.steps_host.resize(T * strata::kernels::kStepCount);
    m.steps_up.init(T * strata::kernels::kStepCount);
    m.cnt.resize(m.g->n_expert);
    m.off.resize(m.g->n_expert + 1);
    {
        const size_t need = 3 * T * K + bounds_ints(m.g->n_expert) +
                            (ws::mode() != 0 ? 2 * (size_t) m.g->n_expert + 4 * ws::max_chunks((int64_t) T * K, m.g->n_expert) + 3 : 0);
        if (!moe_mapped_room(m.grp_n, m.grp_tk, T * K, need - 3 * T * K) &&
            !env_cfg::flag_default_off("STRATA_GROUP_COPY")) {
            if (m.grp_host) (void) hipHostFree(m.grp_host);
            m.grp_host = m.grp_dev = nullptr;
            m.grp_n = m.grp_tk = 0;
            void *h = nullptr, *d = nullptr;
            size_t need_bytes = 0;
            if (!force_pageable() && need > 0 && !pf_mul_overflow(need, (size_t) 4, need_bytes) &&
                hipHostMalloc(&h, need_bytes, hipHostMallocMapped | (core::peer_portable() ? hipHostMallocPortable : 0)) == hipSuccess &&
                hipHostGetDevicePointer(&d, h, 0) == hipSuccess) {
                m.grp_host = (int32_t*) h;
                m.grp_dev = (int32_t*) d;
                m.grp_n = need;
                m.grp_tk = T * K;
            } else {
                if (h) (void) hipHostFree(h);
                (void) hipGetLastError();
            }
        }
    }
    // Only the pageable transfer fallback ever dereferences these vectors.
    if (!m.grp_host) {
        m.ids_host.resize(T * K);
        m.slot_host.resize(T * K);
        m.src_host.resize(T * K);
    }
    pf_mark("init: routing tables (pinned, mapped)", tr_last);
    if (ss.ple.ready() && stage_lb_ <= 1 && 1 < stage_le_) {
        const bool ple_pg = force_pageable();
        const bool ple_cmp = ple_compact_on();
        size_t ple_emb_bytes = 0;
        const bool ple_emb_ok = !pf_mul_overflow(T, (size_t) N, ple_emb_bytes) &&
                                !pf_mul_overflow(ple_emb_bytes, (size_t) 4, ple_emb_bytes);
        size_t ple_raw_bytes = 0;
        const bool ple_raw_ok = !pf_mul_overflow(T, (size_t) strata::kernels::PLE_N_HEADS, ple_raw_bytes) &&
                                !pf_mul_overflow(ple_raw_bytes, (size_t) strata::kernels::PLE_ROW_BYTES, ple_raw_bytes);
        for (int b = 0; b < 2; ++b) {
            if (!m.ple_emb_host[b] &&
                (ple_pg || !ple_emb_ok || hipHostMalloc((void**) &m.ple_emb_host[b], ple_emb_bytes, hipHostMallocDefault) != hipSuccess)) {
                (void) hipGetLastError();
                if (!ple_emb_ok) { ok = false; break; }
                m.ple_pageable[b].resize(T * N);
                m.ple_emb_host[b] = m.ple_pageable[b].data();
            }
            if (!m.ple_copied[b] && hipEventCreateWithFlags(&m.ple_copied[b], hipEventDisableTiming) != hipSuccess)
                ok = false;
            m.ple_rows[b].resize(T * strata::kernels::PLE_N_HEADS);
            if (ple_cmp && m.ple_raw_dev == nullptr &&
                (!ple_raw_ok || hipMalloc((void**) &m.ple_raw_dev, ple_raw_bytes) != hipSuccess)) {
                m.ple_raw_dev = nullptr;
                (void) hipGetLastError();
            }
        }
        if (((ple_copy_stream_on() && m.ple_raw_dev != nullptr) || ple_copy_stream_generic_on()) &&
            ((!m.ple_copy && hipStreamCreateWithFlags(&m.ple_copy, hipStreamNonBlocking) != hipSuccess) ||
             (!m.ple_raw_free && hipEventCreateWithFlags(&m.ple_raw_free, hipEventDisableTiming) != hipSuccess))) {
            if (m.ple_copy) { (void) hipStreamDestroy(m.ple_copy); m.ple_copy = nullptr; }
            (void) hipGetLastError();
            std::fprintf(stderr, "prefill: STRATA_PLE_COPY_STREAM=1: the upload stream could not be created, the PLE rows go up on the compute stream\n");
        }
    }
    m.kv_paged = paged_kv_on(g, ss, core::qsa_shapes(g));
    const char* strict_pages = std::getenv("STRATA_PF_KV_PAGE_CANDIDATES");
    m.kv_strict_pages = m.kv_paged && strict_pages && std::strcmp(strict_pages, "1") == 0;
    m.kv_strict_pages_reported = false;
    m.kv_causal_group_reported = false;
    if (!m.kv_paged && ss.qsa_states[ss.qsa_primary()].kv_mode == 1) {   // KV streaming: async identity page table upload on m.cs
        const int64_t pages = ss.qsa_states[ss.qsa_primary()].n_pages;
        if (pages > 0) {
            size_t bytes = 0;
            if (pf_mul_overflow((size_t) pages, sizeof(int32_t), bytes) ||
                hipMalloc((void**) &m.ident_table, bytes) != hipSuccess) {
                m.ident_table = nullptr;
                (void) hipGetLastError();
                ok = false;
            } else {
                void* stage = m.up_ring.acquire(bytes);
                hipError_t up_err = hipSuccess;
                if (stage != nullptr) {
                    auto* dst = static_cast<int32_t*>(stage);
                    for (int64_t i = 0; i < pages; ++i) dst[(size_t) i] = (int32_t) i;
                    up_err = m.up_ring.submit(m.ident_table, stage, bytes, m.cs);
                } else {
                    std::vector<int32_t> ident((size_t) pages);
                    for (int64_t i = 0; i < pages; ++i) ident[(size_t) i] = (int32_t) i;
                    up_err = m.up_ring.direct(m.ident_table, ident.data(), bytes, m.cs);
                }
                if (up_err != hipSuccess) {
                    if (m.cs && hipStreamQuery(m.cs) == hipErrorNotReady)
                        (void) hipStreamSynchronize(m.cs);
                    (void) hipFree(m.ident_table);
                    m.ident_table = nullptr;
                    (void) hipGetLastError();
                    ok = false;
                } else {
                    m.owned.push_back(m.ident_table);
                    m.ident_pages = pages;
                }
            }
        }
    }
    if (!ok) return init_fail("prefill: host buffers or events for a chunk of " + std::to_string(chunk) + " tokens");
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (strata::core::kfd_quiet::load_moves().first_prompt_buffers && T > 0) {
        size_t fr_xq_bytes = 0;
        const bool fr_xq_ok = !pf_mul_overflow(T, (size_t) (N / 32), fr_xq_bytes) &&
                              !pf_mul_overflow(fr_xq_bytes, (size_t) 36, fr_xq_bytes);
        if (m.fr_xq == nullptr && fr_xq_ok && hipMalloc(&m.fr_xq, fr_xq_bytes) == hipSuccess) m.fr_xq_rows = (int64_t) T;
        else if (m.fr_xq == nullptr) { m.fr_xq = nullptr; (void) hipGetLastError(); }
        if (m.i8_rec == nullptr && hipMalloc((void**) &m.i8_rec, strata::prefill::i8grp::kRecBytes) != hipSuccess) {
            m.i8_rec = nullptr;
            (void) hipGetLastError();
        }
        if (!m.kv_paged && env_cfg::kv_prefetch()) {
            if ((!m.kv_copy && hipStreamCreateWithFlags(&m.kv_copy, hipStreamNonBlocking) != hipSuccess) ||
                (!m.kv_released && hipEventCreateWithFlags(&m.kv_released, hipEventDisableTiming) != hipSuccess) ||
                (!m.kv_ready && hipEventCreateWithFlags(&m.kv_ready, hipEventDisableTiming) != hipSuccess)) {
                if (m.kv_ready) { (void) hipEventDestroy(m.kv_ready); m.kv_ready = nullptr; }
                if (m.kv_released) { (void) hipEventDestroy(m.kv_released); m.kv_released = nullptr; }
                if (m.kv_copy) { (void) hipStreamDestroy(m.kv_copy); m.kv_copy = nullptr; }
                (void) hipGetLastError();
            }
        }
    }
#endif
#if !defined(STRATA_GPU_METAL)
    // Pre-pin CPU prompt share buffers + async D2H stream at init time when CPU sharing is armed so Layer 0
    // never pays a host-pin stall mid-prompt.
    if (T > 0 && cpu_pool_ != nullptr && cpu_share_on()) {
        const size_t ts = std::min<size_t>(T, (size_t) std::max<int64_t>(cpu_share_max(), 1));
        const int64_t nt_cap = std::max<int64_t>(cpu_share_nt(), strata::kernels::cpu::MAXT);
        const int64_t ts_rows = (ts > (size_t) (kShareRowsMax / K)) ? kShareRowsMax : (int64_t) ts * K;
        const int64_t nt_rows = (g.n_expert > 0 && nt_cap > kShareRowsMax / g.n_expert) ? kShareRowsMax : nt_cap * g.n_expert;
        const size_t rows = (size_t) std::min<int64_t>(std::min<int64_t>(ts_rows, nt_rows), kShareRowsMax);
        auto pin = [](float*& p, size_t& n, size_t want) {
            if (want == 0 || (p != nullptr && n >= want)) return;
            if (want > std::numeric_limits<size_t>::max() / sizeof(float)) return;
            if (p != nullptr) { (void) hipHostFree(p); p = nullptr; n = 0; }
            if (hipHostMalloc((void**) &p, want * sizeof(float), hipHostMallocDefault) == hipSuccess) {
                n = want;
            } else {
                p = nullptr;
                n = 0;
                (void) hipGetLastError();
            }
        };
        pin(m.cpu_x, m.cpu_x_n, ts * N);
        pin(m.cpu_rows, m.cpu_rows_n, rows * N);
        const bool ones_new = m.cpu_ones == nullptr || m.cpu_ones_n < rows;
        pin(m.cpu_ones, m.cpu_ones_n, rows);
        if (ones_new && m.cpu_ones != nullptr) std::fill(m.cpu_ones, m.cpu_ones + rows, 1.0f);
        if (!m.cpu_x_stream) {
            if (hipStreamCreateWithFlags(&m.cpu_x_stream, hipStreamNonBlocking) != hipSuccess ||
                hipEventCreateWithFlags(&m.cpu_x_ready, hipEventDisableTiming) != hipSuccess ||
                hipEventCreateWithFlags(&m.cpu_x_done, hipEventDisableTiming) != hipSuccess) {
                if (m.cpu_x_stream) { (void) hipStreamDestroy(m.cpu_x_stream); m.cpu_x_stream = nullptr; }
                if (m.cpu_x_ready) { (void) hipEventDestroy(m.cpu_x_ready); m.cpu_x_ready = nullptr; }
                if (m.cpu_x_done) { (void) hipEventDestroy(m.cpu_x_done); m.cpu_x_done = nullptr; }
                (void) hipGetLastError();
            }
        }
    }
#endif
    pf_mark("init: host buffers, PLE rows, identity table", tr_last);

    Alloc o;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
    // Coalesced scratch arena for owned buffers (borrow == nullptr): allocate one contiguous device arena
    // via a single hipMalloc instead of ~30 separate hipMallocs, eliminating KFD 2 MiB page-rounding waste
    // and improving TLB locality on RX 7800 XT (16 GiB VRAM). Spills cleanly if any extra take overflows.
    if (borrow != nullptr) {
        o.base = (uint8_t*) borrow;
        o.cap = borrow_bytes;
        o.spill = m.borrow_spill;
    } else {
        const uint64_t need_bytes = Prefill::bytes_needed(g, ss, chunk, src != nullptr);
        const uint64_t arena_bytes = (need_bytes > (8u << 20) && need_bytes < (1ull << 48)) ? (need_bytes - (8u << 20)) : 0;
        void* arena = nullptr;
        if (arena_bytes > 0 && hipMalloc(&arena, (size_t) arena_bytes) == hipSuccess) {
            m.owned.push_back(arena);
            o.base = static_cast<uint8_t*>(arena);
            o.cap = arena_bytes;
            o.spill = true;
        } else {
            (void) hipGetLastError();
            o.base = nullptr;
            o.cap = 0;
            o.spill = true;
        }
    }
#else
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.spill = m.borrow_spill;
#endif
    o.owned = &m.owned;
    {
        uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
        void* ws = o.take<uint8_t>(GEMM_WS, ok);
        uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) GEMM_SCRATCH, ok) : nullptr;
        if (!ok) return init_fail("prefill: GEMM scratch does not fit");
        if (!m.gemm.init_external(stream, gs, GEMM_SCRATCH, ws, GEMM_WS, err)) { release(); return false; }
        { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: STRATA_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
        const core::OnDevice on_stage(m.device);
        m.f16_io = prompt_f16();
        m.gemm.set_f16_io(m.f16_io);
#if defined(STRATA_USE_HIP)
        if (N == 2048 && g.n_head == 16 && g.n_head_kv == 2 && g.n_ff_shexp == 512)
            m.gemm.warm_swift_hipblaslt(chunk);
#endif
        set_act_f16(m.f16_io);
        const bool f16_range = env_cfg::f16_range();
        if (f16_range) { set_f16_range(true); gemm_set_f16_range(true); }
        const bool xn_env = env_cfg::flag_default_on("STRATA_XN_F16");
        m.xn_f16 = xn_env && !m.f16_io && m.gemm.bf16_converts_x();
    }
    pf_mark("init: GEMM scratch + workspace (Alloc takes so far)", tr_last, o.tr_asked);
    if (!carve(T, &o)) {
        err = format_chunk_oom_err(chunk, o.used, o.failed_bytes);
        release();
        return false;
    }
    pf_mark("init: carve (all buffers of the chunk)", tr_last, o.tr_asked);
    if (pf_alloc_trace())
        std::fprintf(stderr, "prefill alloc trace: Alloc takes: %llu hipMallocs, asked %lld MiB, free fell %lld MiB over them (bytes_needed counts %lld MiB for this chunk's own buffers; o.used %lld MiB)\n",
                     (unsigned long long) o.tr_n, (long long) (o.tr_asked >> 20), (long long) o.tr_drop,
                     (long long) (Prefill::bytes_needed(g, ss, chunk, src != nullptr) >> 20), (long long) (o.used >> 20));
    { int wd = 0; if (hipGetDevice(&wd) == hipSuccess) warm_gemm_libraries(wd); else (void) hipGetLastError(); }
    pf_mark("init: warm_gemm_libraries (BLAS handles, workspaces)", tr_last);
    return true;
}

bool Prefill::carve(size_t T, void* alloc) {
    Impl& m = *impl_;
    Alloc& o = *static_cast<Alloc*>(alloc);
    const core::ModelGeometry& g = *m.g;
    core::SessionState& ss = *m.ss;
    bool ok = true;
    m.hc_fp16_up = ss.hc_fp16_view_elements ? o.take<uint16_t>(ss.hc_fp16_view_elements, ok) : nullptr;
    m.emb = o.take<float>(T * N, ok); m.R = o.take<float>(T * D, ok);
    m.xn = gr_unfused() ? o.take<float>(T * D, ok) : nullptr;
    m.grs = o.take<float>(T * HC, ok);
    const bool hcr = pf_hc_region();
    if (!hcr) {
        m.xn16 = o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = o.take<float>(T * LR, ok); m.lo16 = o.take<uint16_t>(T * LR, ok);
        m.gated = o.take<float>(T * D, ok);
    }
    m.inj = o.take<float>(T * HC, ok);
    m.mixed = o.take<float>(T * N, ok); m.mixed_bf = o.take<uint16_t>(T * N, ok);
    m.mixed_h = o.take<uint16_t>(T * N, ok);
    m.bo = m.emb;
    if (!hcr && bf16x2_hc(m.f16_io)) { m.xn16_lo = o.take<uint16_t>(T * D, ok); m.lo16_lo = o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(m.f16_io)) m.mixed_bf_lo = o.take<uint16_t>(T * N, ok);
    m.steps_dev = o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    m.cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    m.max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    m.sel_batch = qsa_selection_rows();
    m.score_slab = qsa_score_slab(m.max_blocks, m.sel_batch, compact_score_slab(m.max_blocks, s));
    if (!m.score_slab.cells) return false;
    {
        const bool fz = fused_layout(T, m.src != nullptr);
        m.fused_bufs = fz;
        const MoeBufs mb = moe_bufs(T, m.g->n_expert, fz, m.tail_req);
        const uint64_t region = std::max({gdn_set_bytes(T), qsa_set_bytes(T, m.cap, m.score_slab.cells,
                                                                           m.attn_batch, s), moe_set_bytes(T, m.g->n_expert, fz, m.tail_req),
                                           hcr ? hc_set_bytes(T, m.f16_io) : (uint64_t) 0});
        if (region == ~uint64_t(0)) return false;
        uint8_t* base = o.take<uint8_t>((size_t) region, ok);
        if (base == nullptr) return false;
        m.region = base;
        m.region_bytes = region;
        const bool pad_zv = pf_pad();
        Alloc a;
        a.base = base; a.cap = region; a.owned = &m.owned;
        m.qkv = a.take<float>(T * C, ok); m.z = a.take<float>(T * ZV, ok); m.ab = a.take<float>(T * 2 * HV, ok);
        m.gate = a.take<float>(T * HV, ok); m.beta = a.take<float>(T * HV, ok); m.hbuf = a.take<float>(T * C, ok);
        m.y = a.take<float>(T * ZV, ok); m.y_h = a.take<uint16_t>(T * (ZV + (pad_zv ? ZV_PAD : 0)), ok);
        Alloc b;
        b.base = base; b.cap = region; b.owned = &m.owned;
        m.Kc = b.take<float>(T * kKvW, ok); m.Vc = b.take<float>(T * kKvW, ok); m.Qf = b.take<float>(T * kQFull, ok);
        m.q = b.take<float>(T * kQW, ok); m.idx_raw = b.take<float>(T * kIdxK, ok); m.q_idx = b.take<float>(T * kIdxQW, ok);
        m.attn = b.take<float>(T * ZV, ok); m.attn_h = b.take<uint16_t>(T * (ZV + (pad_zv ? ZV_PAD : 0)), ok);
        m.sel_ids = b.take<int32_t>(T * (size_t) m.cap, ok);
        m.sel_scores = b.take<float>((size_t) m.score_slab.cells, ok);
        m.attn_scratch = b.take<float>((size_t) m.attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(m.cap, s), ok);
        Alloc c;
        c.base = base; c.cap = region; c.owned = &m.owned;
        m.logits = c.take<float>(T * m.g->n_expert, ok); m.w = c.take<float>(T * K, ok); m.ids = c.take<int32_t>(T * K, ok);
        m.slot_dev = c.take<int32_t>(T * K, ok); m.src_dev = c.take<int32_t>(T * K, ok);
        const MmqPlan& mp = mmq_plan();
        const bool use_fp16 = fp16_bufs(mp);
        const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fz, stream_all_min());
        m.Xs = use_fp16 ? c.take<uint16_t>(Tf * K * N, ok) : nullptr;
        m.GU = c.take<float>(mb.gu, ok);
        m.Hh = use_fp16 ? c.take<uint16_t>(Tf * K * kFF, ok) : nullptr;
        m.Dm = c.take<float>(T * K * N, ok);
        m.sgate = c.take<float>(T * kFF, ok); m.sup = c.take<float>(T * kFF, ok); m.sh_h = c.take<uint16_t>(T * kFF, ok);
        m.shared = c.take<float>(T * N, ok); m.sg = c.take<float>(T, ok);
        if (mp.any) {
            m.Xq = c.take<uint8_t>(mb.xq, ok);
            m.H = c.take<float>(mb.h, ok);
            m.H_bytes = mb.h * sizeof(float);
            m.Hq = c.take<uint8_t>(mb.hq, ok);
            m.Xscale = c.take<float>(T * K, ok); m.Hscale = c.take<float>(T * K, ok);
            m.grp_tail = c.take<float>(MMQ_GROUP * 4, ok);
            m.row_sd = c.take<float>(T * K, ok);
            m.Xr = strata::kernels::cpu::hadamard_spec().any() ? c.take<float>(T * N, ok) : nullptr;
        }
        if (hcr) {
            Alloc h;
            h.base = base; h.cap = region; h.owned = &m.owned;
            m.xn16 = h.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); m.lo = h.take<float>(T * LR, ok);
            m.lo16 = h.take<uint16_t>(T * LR, ok); m.gated = h.take<float>(T * D, ok);
            if (bf16x2_hc(m.f16_io)) { m.xn16_lo = h.take<uint16_t>(T * D, ok); m.lo16_lo = h.take<uint16_t>(T * LR, ok); }
        }
        if (base == nullptr) ok = false;
    }
    const MmqPlan& mp = mmq_plan();
    if (fp16_bufs(mp)) {
        for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = o.take<uint16_t>(kFF2 * kEmbd, ok); m.dq_d[i] = o.take<uint16_t>(kEmbd * kFF, ok); }
    } else {
        for (int i = 0; i < DQ; ++i) { m.dq_gu[i] = nullptr; m.dq_d[i] = nullptr; }
    }
    if (mp.any) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);
        m.bounds_dev = o.take<int32_t>(bounds_ints(m.g->n_expert), ok);
        m.grp_gu = o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        m.grp_d = o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {
            m.xoff_dev = o.take<int64_t>((size_t) m.g->n_expert, ok);
            m.ws_chunks = (ws::Chunk*) o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, m.g->n_expert), ok);
        }
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
    } else if (i8_wants_identity()) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        m.ids_identity = o.take<int32_t>(ids_rows, ok);
    }
    if (m.src == nullptr) {
        m.ring = 0;
        m.ring_rule = 0;
        m.ring_room = 0;
        m.ring_room_at = 0;
        for (int i = 0; i < RING_MAX; ++i) {
            m.stage_dev[i] = nullptr;
            m.stage_live[i] = false;
            m.used_of[i] = i;
        }
    } else {
        m.ring = ring_slots(T);
        const int nstage = stage_slots(T);
        m.ring_rule = m.ring;
        m.ring_room = 0;
        m.ring_room_at = nstage;
        const int64_t max_blob = MAXBLOB();
        if (max_blob <= 0) return false;
        const size_t blob_sz = (size_t) max_blob;
        if (ring_room_ > 0 && m.ring > STAGE && ring_room_base_ != nullptr) {
            const int64_t cap = std::min<int64_t>((int64_t) ring_cap() - m.ring_room_at,
                                                  (int64_t) (ring_room_bytes_ / (uint64_t) max_blob));
            const int64_t room = std::min<int64_t>((int64_t) ring_room_, cap);
            if (room > 0) {
                m.ring_room = (int) room;
                if (ring_room_active_) m.ring = m.ring_room_at + (int) room;
            }
        }
        if (o.base == nullptr && nstage > 0) {
            size_t ring_total = 0;
            if (pf_mul_overflow((size_t) nstage, blob_sz, ring_total)) return false;
            uint8_t* ring_base = o.take<uint8_t>(ring_total, ok);
            for (int i = 0; ok && i < nstage; ++i) {
                m.stage_dev[i] = ring_base + (size_t) i * blob_sz;
                m.stage_live[i] = false;
                m.used_of[i] = i;
            }
        } else {
            for (int i = 0; i < nstage; ++i) {
                m.stage_dev[i] = o.take<uint8_t>(blob_sz, ok);
                m.stage_live[i] = false;
                m.used_of[i] = i;
            }
        }
        if (m.ring_room > 0) {
            for (int i = m.ring_room_at; i < m.ring_room_at + m.ring_room; ++i) {
                m.stage_dev[i] = (uint8_t*) ring_room_base_ + (size_t) (i - m.ring_room_at) * blob_sz;
                m.stage_live[i] = false;
                m.used_of[i] = i;
            }
        }
    }
    if (ss.ple.ready() && stage_lb_ <= 1 && 1 < stage_le_) {
        m.ple_emb = o.take<float>(T * N, ok);
        m.ple_norm = o.take<float>((size_t) strata::kernels::NG_HC_DIM, ok);
    } else {
        m.ple_emb = nullptr;
        m.ple_norm = nullptr;
    }
    m.stage = {};
    take_stage(o, ss, s, m.stage, m.kv_paged, T, ok);
    m.T = (int64_t) T;
    m.group_cap = pf_group_scratch() && !m.fused_bufs ? group_cap_rows(T, m.g->n_expert) : 0;
    if (m.group_cap > 0 || hcr) {
        std::fprintf(stderr, "strata prefill: chunk %zu tokens:%s%s\n", T,
                     m.group_cap > 0 ? (" STRATA_PF_GROUP_SCRATCH on (GU/H/Hq hold " + std::to_string(m.group_cap) + " rows, not " +
                                        std::to_string((long long) (T * K)) + ");").c_str() : "",
                     hcr ? " STRATA_PF_HC_REGION on (the hyper-connection read's scratch is in the shared region);" : "");
    }
    return ok;
}

bool Prefill::relayout(int64_t chunk, void* borrow, uint64_t borrow_bytes, std::string& err, int64_t tail) {
    Impl& m = *impl_;
    m.tail_req = tail;
    if (m.borrow_spill) {
        err = "prefill: a hybrid borrowed/owned layout cannot be changed between requests";
        return false;
    }
    if (!m.borrowed || borrow == nullptr || chunk <= 0 || chunk > m.T_max) {
        err = "prefill: relayout needs borrowed buffers and a chunk of at most " + std::to_string(m.T_max);
        return false;
    }
    if (pf_sync_stream_fast(m.cs) != hipSuccess || pf_sync_stream_fast(m.copy) != hipSuccess ||
        (m.kv_copy && pf_sync_stream_fast(m.kv_copy) != hipSuccess) ||
        (m.ple_copy && pf_sync_stream_fast(m.ple_copy) != hipSuccess) ||
        (m.cpu_x_stream && pf_sync_stream_fast(m.cpu_x_stream) != hipSuccess)) {
        err = "prefill: relayout: the stream failed";
        return false;
    }
    bool ok = true;
    Alloc o;
    o.base = (uint8_t*) borrow;
    o.cap = borrow_bytes;
    o.owned = &m.owned;
    uint16_t* gs = o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    void* ws = o.take<uint8_t>(GEMM_WS, ok);
    uint16_t* gs2 = gemm_dequant_side() ? o.take<uint16_t>((size_t) GEMM_SCRATCH, ok) : nullptr;
    if (ok) m.gemm.rebind(gs, GEMM_SCRATCH, ws, GEMM_WS);
    if (ok) { std::string side_err; if (!m.gemm.set_dequant_side(gs2, side_err)) std::fprintf(stderr, "prefill: STRATA_DEQUANT_SIDE=1 not taken (%s): the dense weights are dequantized in front of their GEMMs\n", side_err.c_str()); }
    if (!ok || !carve((size_t) chunk, &o)) {
        err = format_chunk_oom_err(chunk, o.used, o.failed_bytes);
        return false;
    }
    return true;
}

int64_t Prefill::chunk() const { return impl_->T; }
int64_t Prefill::layout_tail() const { return impl_->tail_req; }
int64_t Prefill::tail_room() const {
    const Impl& m = *impl_;
    if (!m.fused_bufs) return std::numeric_limits<int64_t>::max();
    const int64_t d = std::max<int64_t>(stream_all_min() - 1, 0);
    return m.tail_req >= 0 ? std::min(m.tail_req, d) : d;
}
bool Prefill::tail_matters(int64_t chunk, bool src) { return chunk > 0 && fused_layout((size_t) chunk, src); }

void Prefill::set_ring_room_active(bool on) {
    ring_room_active_ = on;
    Impl& m = *impl_;
    if (m.ring_room > 0) m.ring = on ? m.ring_room_at + m.ring_room : m.ring_rule;
}

bool Prefill::idle(std::string& err) {
    Impl& m = *impl_;
    if ((m.cs && pf_sync_stream_fast(m.cs) != hipSuccess) ||
        (m.copy && pf_sync_stream_fast(m.copy) != hipSuccess) ||
        (m.kv_copy && pf_sync_stream_fast(m.kv_copy) != hipSuccess) ||
        (m.ple_copy && pf_sync_stream_fast(m.ple_copy) != hipSuccess) ||
        (m.cpu_x_stream && pf_sync_stream_fast(m.cpu_x_stream) != hipSuccess)) {
        (void) hipGetLastError();
        err = "prefill: the prompt path's streams failed";
        return false;
    }
    return true;
}

bool Prefill::draft_kv(core::MtpDrafter& mtp, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0,
                       std::string& err, const char** why) {
    Impl& m = *impl_;
#if defined(STRATA_GPU_METAL)
    (void) m; (void) mtp; (void) R_rows; (void) next_tokens; (void) n; (void) cell0; (void) err;
    if (why) *why = "the Metal window feeds the draft layer itself";
    return false;
#endif
    const core::OnDevice on_device(m.device);
    auto decline = [&](const char* reason) { if (why != nullptr) *why = reason; return false; };
    const bool batch_off = !env_cfg::flag_default_on("STRATA_MTP_BATCH");
    const bool ring_ok = env_cfg::flag_default_on("STRATA_MTP_BATCH_RING");
    core::QsaState& st = mtp.kv_state_rw();
    if (batch_off) return decline("STRATA_MTP_BATCH=0");
    if (n <= 0 || m.g == nullptr || m.region == nullptr) return decline("no prompt scratch region on this path");
    if (st.kv_mode != 0 && !(st.kv_mode == 2 && ring_ok))
        return decline(st.kv_mode == 2 ? "the drafter's K/V is a ring and STRATA_MTP_BATCH_RING=0" : "the drafter's K/V mode is not paged/ring");
    if (st.kv_hybrid) return decline("the drafter's K/V is hybrid (kv_hybrid)");
    if (mtp.device() != m.device) return decline("the drafter is on another device than this prefill path");
    const auto t0 = Clock::now();
    const core::ModelGeometry& g = *m.g;
    const int64_t Nn = g.n_embd, HCN = g.hc * g.n_embd, KV = g.n_head_kv * g.head_dim;
    constexpr int kQ8_0 = 8;   // GGML_TYPE_Q8_0
    const float* w_ne = mtp.tensor_f32("pre_fc_norm_embedding.weight");
    const void* w_fe = mtp.tensor_q8("fc_embedding.weight");
    const float* w_nh = mtp.tensor_f32("pre_fc_norm_hidden.weight");
    const void* w_fh = mtp.tensor_q8("fc_hidden.weight");
    const float* w_hn = mtp.tensor_f32("attn_hyper_connection.hc_norm.weight");
    const uint16_t* w_dn = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_down.weight");
    const uint16_t* w_up = mtp.tensor_bf16("attn_hyper_connection.input_mix_weight_up.weight");
    const void* w_k = mtp.tensor_q8("self_attn.k_proj.weight");
    const void* w_v = mtp.tensor_q8("self_attn.v_proj.weight");
    const float* w_kn = mtp.tensor_f32("self_attn.k_norm.weight");
    if (!w_ne || !w_fe || !w_nh || !w_fh || !w_hn || !w_dn || !w_up || !w_k || !w_v || !w_kn)
        return decline("a drafter tensor is missing (Q8_0 projections / norms)");
    const core::NativeEmbed* nemb = core::native_embed();
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (!nemb && (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
                  (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        return decline("the token embedding is not gatherable on this path");
    const int64_t r0 = std::max<int64_t>(0, mtp.first_needed() - cell0);
    if (r0 >= n) return true;
    const bool f16_only = env_cfg::flag_default_on("STRATA_MTP_BATCH_F16");
    const bool q8 = !f16_only && mmq::built() && mmq::fits(kQ8_0, Nn) && mmq::fits(kQ8_0, KV);
    const uint64_t per_row = 4 * (2 * Nn + 4 * HCN + LR + HC + Nn + 2 * KV + 1) + 2 * (Nn + 2 * HCN + LR + Nn) + 64 +
                             (q8 ? (uint64_t) mmq::q8_bytes(g.hc, Nn) + 8 * g.hc : 0);
    if (per_row == 0) return decline("invalid draft scratch row size");
    int64_t B = std::min<int64_t>(n - r0, (int64_t) (m.region_bytes / per_row) & ~(int64_t) 63);
    if (st.kv_mode == 2)
        B = std::min<int64_t>(B, ((st.n_slots - 1) * strata::kernels::qsa_real_shapes().page_size) & ~(int64_t) 63);
    if (B < 64) return decline("too little scratch for a 64-row batch");
    uint64_t off = 0;
    bool fit = true;
    auto carve = [&](size_t bytes) -> void* {
        if (!fit || bytes > std::numeric_limits<size_t>::max() - 255u) { fit = false; return nullptr; }
        const uint64_t aligned = ((uint64_t) bytes + 255ull) & ~255ull;
        if (aligned > m.region_bytes || off > m.region_bytes - aligned) { fit = false; return nullptr; }
        void* p = m.region + off;
        off += aligned;
        return p;
    };
    float* emb = (float*) carve((size_t) B * Nn * 4);
    float* e2 = (float*) carve((size_t) B * Nn * 4);
    uint16_t* en16 = (uint16_t*) carve((size_t) B * Nn * 2);
    float* hn = (float*) carve((size_t) B * HCN * 4);
    float* h2 = (float*) carve((size_t) B * HCN * 4);
    float* Rm = (float*) carve((size_t) B * HCN * 4);
    float* gated = (float*) carve((size_t) B * HCN * 4);
    uint16_t* hn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    uint16_t* xn16 = (uint16_t*) carve((size_t) B * HCN * 2);
    float* lo = (float*) carve((size_t) B * LR * 4);
    uint16_t* lo16 = (uint16_t*) carve((size_t) B * LR * 2);
    float* grs = (float*) carve((size_t) B * HC * 4);
    float* mixed = (float*) carve((size_t) B * Nn * 4);
    uint16_t* mixed_h = (uint16_t*) carve((size_t) B * Nn * 2);
    float* Kc = (float*) carve((size_t) B * KV * 4);
    float* Vc = (float*) carve((size_t) B * KV * 4);
    int32_t* tok = (int32_t*) carve((size_t) B * 4);
    void* xq = q8 ? carve(mmq::q8_bytes(B * g.hc, Nn)) : nullptr;
    const uint64_t ids_rows = q8 ? mmq::mmq_ids_table_rows((uint64_t) (B * g.hc), (uint64_t) (B * g.hc)) : 0;
    int32_t* ident = q8 ? (int32_t*) carve((size_t) ids_rows * 4) : nullptr;
    int32_t* bnd = q8 ? (int32_t*) carve(16) : nullptr;
    if (!fit || off > m.region_bytes) return decline("the batch buffers do not fit the scratch region");
    const bool timing = env_cfg::is_set("STRATA_DRAFT_TIMING");
    if (timing) (void) pf_sync_stream_fast(m.cs);
    const auto ti0 = Clock::now();
    if (!mtp.idle(err)) return false;
    const double ms_idle = ms_since(ti0);
    const auto tl0 = Clock::now();
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    if (q8) {
        if (!m.mmq_ctx) m.mmq_ctx = std::make_unique<mmq::Context>();
        mmq::iota(ident, (int64_t) ids_rows, m.cs);
    }
    auto proj = [&](const float* x, const uint16_t* x16, const void* w, float* y, int64_t rows, int64_t n_out,
                    int64_t k, int slot) {
        if (!q8) { m.gemm.native(x16, kQ8_0, w, y, rows, n_out, k); return; }
        mmq::quantize(x, nullptr, xq, kQ8_0, k, k, rows, m.cs);
        mmq::Product p;
        p.w = w; p.type = kQ8_0; p.w_rows = n_out; p.w_cols = k; p.expert_bytes = mmq::matrix_bytes(kQ8_0, n_out, k);
        p.n = 1; p.xq = xq; p.bounds = bnd + 2 * slot; p.ids = ident; p.total_rows = rows; p.max_rows = rows;
        p.dst = y; p.ld_dst = n_out;
        m.mmq_ctx->run(p, m.cs);
    };
    // E-9 is synchronized before the prompt scratch can be reused. Keep
    // r0/B, scratch offsets, GEMM shapes and the K/V append order unchanged.
    // Pooled FP16 alone does not consume the intermediate FP32 images.
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* rows_env = std::getenv("STRATA_PF_DRAFT_ROWS");
    const char* hc_env = std::getenv("STRATA_PF_DRAFT_HC_VIEW");
    const auto ab = [](const char* s) { return s && (s[0] == '0' || s[0] == '1') && !s[1]; };
    cudaDeviceProp props{};
    const bool eligible = (ab(rows_env) || ab(hc_env)) && nemb && !q8 && Nn == 2048 && g.hc == 4 &&
        cached_device_properties(m.device, props) && props.warpSize == 32 &&
        strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101");
    const bool report_rows = eligible && ab(rows_env) && !mtp.hnorm_per_stream();
    const bool paired_rows = report_rows && rows_env[0] == '1';
    const bool report_hc = eligible && ab(hc_env);
    const bool hc_view = report_hc && hc_env[0] == '1';
#else
    constexpr bool report_rows = false, paired_rows = false, report_hc = false, hc_view = false;
#endif
    for (int64_t b0 = r0; b0 < n; b0 += B) {
        const int64_t nb = std::min(B, n - b0), c0 = cell0 + b0;
        if (nb <= 0) break;
        const int32_t bh[4] = {0, (int32_t) nb, 0, (int32_t) (nb * g.hc)};
        if (q8 && m.up_ring.h2d(bnd, bh, sizeof bh, m.cs) != hipSuccess) {
            err = "prefill: the draft bounds' upload failed";
            return false;
        }
        if (m.up_ring.h2d(tok, next_tokens + b0, (size_t) nb * 4, m.cs) != hipSuccess) {
            err = "prefill: the draft tokens' upload failed";
            return false;
        }
        if (nemb) {
            nemb->gather_dev(tok, nb, emb, m.cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, tok, (int) nb, wemb->ne0, wemb->code_bits,
                                                  wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), emb, m.cs);
        }
        const float* residual = R_rows + (size_t) b0 * HCN;
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (paired_rows) {
            draft_rows_f16(emb, residual, w_ne, w_nh, en16, hn16, nb, EPS, m.cs);
        } else
#endif
        {
            rms_rows(emb, w_ne, nb, Nn, Nn, EPS, m.cs);
            if (!q8) to_f16(emb, en16, nb * Nn, m.cs);
        }
        proj(emb, en16, w_fe, e2, nb, Nn, Nn, 0);
        if (!paired_rows) {
            if (hipMemcpyAsync(hn, residual, (size_t) nb * HCN * 4, hipMemcpyDeviceToDevice, m.cs) != hipSuccess) {
                err = "prefill: the draft residual copy failed";
                return false;
            }
            if (mtp.hnorm_per_stream())
                strata::kernels::native_qsa_rms_norm_grouped(hn, w_nh, hn, (int) Nn, (int) g.hc, (int) (nb * g.hc), EPS, m.cs);
            else
                rms_rows(hn, w_nh, nb, HCN, HCN, EPS, m.cs);
            if (!q8) to_f16(hn, hn16, nb * HCN, m.cs);
        }
        proj(hn, hn16, w_fh, h2, nb * g.hc, Nn, Nn, 1);
        // Do not reuse e2/h2 until after both consumers. Keep the stock scratch
        // reservations (Rm, mixed) to preserve batch scheduling and alignment.
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (hc_view) {
            draft_hc_norm(h2, e2, w_hn, EPS, grs, xn16, nb, m.cs);
        } else
#endif
        {
            strata::kernels::add_streams_broadcast(h2, e2, Rm, Nn, (int) g.hc, (int) nb, m.cs);
            gr_norm_rs(Rm, w_hn, EPS, grs, xn16, nb, m.cs);
        }
        m.gemm.bf16(xn16, w_dn, lo, nb, LR, HCN);
        gr_silu(lo, lo16, nb, m.cs);
        m.gemm.bf16(lo16, w_up, gated, nb, HCN, LR);
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (hc_view)
            draft_hc_mix(h2, e2, grs, w_hn, gated, mixed_h, nb, m.cs);
        else
#endif
            gr_mix_r(Rm, grs, w_hn, gated, mixed, nullptr, nb, m.cs, mixed_h);
        proj(hc_view ? nullptr : mixed, mixed_h, w_k, Kc, nb, KV, Nn, 0);
        proj(hc_view ? nullptr : mixed, mixed_h, w_v, Vc, nb, KV, Nn, 0);
        rms_rows(Kc, w_kn, nb * g.n_head_kv, g.head_dim, g.head_dim, EPS, m.cs);
        rope(Kc, nb, g.n_head_kv, g.head_dim, KV, c0, strata::kernels::rope_scaling(), m.cs);
        if (st.kv_rot) {
            strata::kernels::fwht256_inplace_cuda(Kc, nb * g.n_head_kv, m.cs);
            strata::kernels::fwht256_inplace_cuda(Vc, nb * g.n_head_kv, m.cs);
        }
        if (st.kv_q4) {
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, c0, nb, Kc, Vc, s, m.cs, &st.host);
        } else {
            kv_append(Kc, Vc, nb, c0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, m.cs, &st.host);
        }
    }
    if (pf_sync_stream_fast(m.cs) != hipSuccess) {
        err = std::string("prefill: the draft layer's K/V: ") + hipGetErrorString(hipGetLastError());
        return false;
    }
    mtp.ms_prefill += ms_since(t0);
    // Matched A/B receipt only after successful completion of this chunk.
    if (report_rows)
        std::fprintf(stderr, "strata prefill: STRATA_PF_DRAFT_ROWS=%d rows=%lld batches=%lld\n",
                     (int) paired_rows, (long long) (n - r0), (long long) (1 + (n - r0 - 1) / B));
    if (report_hc)
        std::fprintf(stderr, "strata prefill: STRATA_PF_DRAFT_HC_VIEW=%d rows=%lld batches=%lld\n",
                     (int) hc_view, (long long) (n - r0), (long long) (1 + (n - r0 - 1) / B));
    if (timing)
        std::fprintf(stderr, "strata draft kv: %lld cells from %lld (first needed %lld), batch %lld: drafter idle %.1f ms, "
                     "the batches %.1f ms, all %.1f ms\n", (long long) n, (long long) cell0, (long long) (cell0 + r0),
                     (long long) B, ms_idle, ms_since(tl0), ms_since(t0));
    return true;
}
