// Extracted from mix_main.cpp (MixRuntime initialization & LoRA loaders).
// UniversalGraphBucketKey / UniversalGraphBucketCache are canonically defined in mix_main.cpp.
    // Query-before-Synchronize helpers for single-GPU RX 7800 XT (gfx1101):
    // skip blocking synchronize when work is already complete, and clear sticky HIP errors on failure.
    static void sync_stream_query_first(hipStream_t st, const char* what) {
        if (!st) return;
        const hipError_t q = hipStreamQuery(st);
        if (q == hipSuccess) return;
        if (q != hipErrorNotReady) {
            (void)hipGetLastError();
            check_hip(q, what);
        }
        const hipError_t se = hipStreamSynchronize(st);
        if (se != hipSuccess) {
            (void)hipGetLastError();
            check_hip(se, what);
        }
    }

    static void sync_event_query_first(hipEvent_t ev, const char* what) {
        if (!ev) return;
        const hipError_t q = hipEventQuery(ev);
        if (q == hipSuccess) return;
        if (q != hipErrorNotReady) {
            (void)hipGetLastError();
            check_hip(q, what);
        }
        const hipError_t se = hipEventSynchronize(ev);
        if (se != hipSuccess) {
            (void)hipGetLastError();
            check_hip(se, what);
        }
    }

    // Portable available host RAM query (Linux /proc/meminfo, Windows GlobalMemoryStatusEx).
    static bool query_available_host_bytes(uint64_t& out_bytes) noexcept {
#if defined(__linux__)
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        uint64_t kb = 0;
        while (f >> key >> kb >> unit) {
            if (key == "MemAvailable:") { out_bytes = kb * 1024ULL; return true; }
        }
        return false;
#elif defined(_WIN32)
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return false;
        out_bytes = static_cast<uint64_t>(ms.ullAvailPhys);
        return true;
#else
        (void)out_bytes;
        return false;
#endif
    }

    static bool should_auto_pagecache_mmap(uint64_t experts_ram, uint64_t ple_bytes,
                                           bool has_avail, uint64_t avail_bytes) noexcept {
        constexpr uint64_t kHeadroomBytes = 32ULL << 30;  // 32 GiB headroom above PLE table
        return experts_ram == 0 && ple_bytes > 0 && has_avail &&
               avail_bytes >= ple_bytes + kHeadroomBytes;
    }

    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib,
              bool enable_spec = false,
              const strata::kernels::PleIoOptions& ple_io = strata::kernels::PleIoOptions{},
              bool ple_io_auto = false) {
        spec_enabled = enable_spec;
        const int clamped_ctx = std::clamp(ctx_len, 4, std::numeric_limits<int>::max() - 3);
        max_ctx = ((clamped_ctx + 3) / 4) * 4;
        const int alloc_n = enable_spec ? kMaxN : 1;
        check_hip(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreate");
        check_hip(hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking), "hipStreamCreate2");
        if (hipblasCreate(&pf_blas) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            std::fprintf(stderr, "ERROR: hipblasCreate failed\n");
            std::exit(1);
        }
        if (hipblasSetStream(pf_blas, stream) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            std::fprintf(stderr, "ERROR: hipblasSetStream failed\n");
            std::exit(1);
        }
        check_hip(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "ev_fork");
        check_hip(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "ev_join");
        check_hip(hipEventCreateWithFlags(&ev_step_h2d, hipEventDisableTiming), "ev_step_h2d");

        // Reserve enough VRAM for GDN/QSA states + KV cache + prefill scratch (+ MTP if enabled).
        // Scales dynamically with both max_ctx and KV format (fp16=20, int8=11, k8v4=8 MiB/1K)
        // so 96K (int8) and 192K (k8v4) keep 100% of all 10,240 mix-s experts resident in VRAM.
        const bool use_kv_hybrid_res = kv_hybrid_enabled || env_flag_enabled("STRATA_MIX_KV_HYBRID");
        const int cur_kv_fmt = strata::q4lite::attn_kv_format();
        const uint64_t kv_mib_per_1k =
            use_kv_hybrid_res ? 2ULL :
            (cur_kv_fmt == strata::q4lite::kKvInt8) ? 11ULL :
            (cur_kv_fmt == strata::q4lite::kKvK8V4 || cur_kv_fmt == strata::q4lite::kKvQ4) ? 8ULL :
            (cur_kv_fmt == strata::q4lite::kKvK5V4) ? 6ULL :
            20ULL;
        const uint64_t kv_res_mib = static_cast<uint64_t>(enable_spec ? (use_kv_hybrid_res ? 950 : 1200) : (use_kv_hybrid_res ? 500 : 700)) +
                                    ((static_cast<uint64_t>(max_ctx) + 1023ULL) / 1024ULL) * kv_mib_per_1k;
        std::printf("KV FORMAT: %s (kv_mib_per_1k=%llu, kv_res_mib=%llu MiB, max_ctx=%d)\n",
                    strata::q4lite::attn_kv_format_name(cur_kv_fmt),
                    static_cast<unsigned long long>(kv_mib_per_1k),
                    static_cast<unsigned long long>(kv_res_mib),
                    max_ctx);
        model.load(mix_path, cap_mib, kv_res_mib);

        if (!ple_path.empty()) {
            std::string err;
            ple_table = std::make_unique<strata::kernels::PleTable>();
            strata::kernels::PleIoOptions eff_io = ple_io;
            bool used_auto_mmap = false;
            if (ple_io_auto) {
                std::error_code ec;
                const uint64_t ple_bytes = std::filesystem::file_size(ple_path, ec);
                uint64_t avail = 0;
                const bool has_avail = query_available_host_bytes(avail);
                const uint64_t experts_ram = 0;
                if (!ec && should_auto_pagecache_mmap(experts_ram, ple_bytes, has_avail, avail)) {
                    eff_io.mode = strata::kernels::PleIo::Mmap;
                    eff_io.lock = false;
                    eff_io.keepalive_ms = 0;
                    used_auto_mmap = true;
                }
            }
            if (!ple_table->open(ple_path, err, eff_io)) {
                if (used_auto_mmap) {
                    std::fprintf(stderr, "WARN: auto unlocked mmap failed (%s); falling back to direct reads\n",
                                 err.c_str());
                    err.clear();
                    eff_io = ple_io;
                    eff_io.mode = strata::kernels::PleIo::Direct;
                    eff_io.lock = false;
                }
                if (!used_auto_mmap || !ple_table->open(ple_path, err, eff_io)) {
                    std::fprintf(stderr, "ERROR: PleTable::open(%s): %s\n", ple_path.c_str(), err.c_str());
                    std::exit(1);
                }
            }
            if (model.ple_mult().size() == 3 && model.ple_offsets().size() == 16 && model.ple_vocabs().size() == 16) {
                ple_hash.ngram = 3;
                ple_hash.heads_per = 8;
                ple_hash.n_heads = 16;
                ple_hash.eos = 248044;
                ple_hash.mult = model.ple_mult();
                ple_hash.offset = model.ple_offsets();
                ple_hash.vocab = model.ple_vocabs();
                ple_hash.total_rows = 0;
                for (uint64_t v : ple_hash.vocab) ple_hash.total_rows += v;
            } else {
                ple_hash.init(3, 8, 10000000, kV, 1234, 0, 248044);
            }
            has_ple = true;
            std::printf("PLE LOADED: %s (format=%s, io=%s, cache_rows=%llu, total_rows=%llu)\n",
                        ple_path.c_str(), ple_table->format(),
                        (ple_io.mode == strata::kernels::PleIo::Direct) ? "direct" : (ple_io.lock ? "ram" : "mmap"),
                        static_cast<unsigned long long>(ple_io.cache_rows),
                        static_cast<unsigned long long>(ple_hash.total_rows));
        }

        // Init RoPE global table
        std::string err;
        if (!strata::q4lite::attn_global_init(attn_shape, max_ctx, err)) {
            std::fprintf(stderr, "ERROR: attn_global_init: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate GDN states (30 layers) and scratch
        const size_t g_sb = strata::q4lite::gdn_state_bytes(gdn_shape);
        const size_t g_hb = strata::q4lite::gdn_hist_bytes(gdn_shape);
        if (g_sb > std::numeric_limits<size_t>::max() - g_hb - 255u) {
            std::fprintf(stderr, "ERROR: GDN state stride overflow\n");
            std::exit(1);
        }
        const size_t g_stride = ((g_sb + g_hb + 255) / 256) * 256;
        if (g_stride > std::numeric_limits<size_t>::max() / 30u) {
            std::fprintf(stderr, "ERROR: GDN state buffer size overflow\n");
            std::exit(1);
        }
        check_hip(hipMalloc(&d_gdn_state_buf, g_stride * 30), "gdn_states");
        check_hip(hipMemsetAsync(d_gdn_state_buf, 0, g_stride * 30, stream), "gdn_states memset");
        int g_idx = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (!model.layers()[l].is_qsa) {
                if (g_idx >= 30) { std::fprintf(stderr, "ERROR: GDN layer count exceeds 30\n"); std::exit(1); }
                uint8_t* base = d_gdn_state_buf + static_cast<size_t>(g_idx++) * g_stride;
                gdn_states[l].S = reinterpret_cast<float*>(base);
                gdn_states[l].hist = reinterpret_cast<float*>(base + g_sb);
                // d_gdn_state_buf is already zero-filled by the single bulk hipMemsetAsync above.
            }
        }
        const size_t g_scb = strata::q4lite::gdn_scratch_bytes(gdn_shape, alloc_n);
        check_hip(hipMalloc(&d_gdn_scratch_buf, g_scb), "gdn_scratch");
        strata::q4lite::gdn_scratch_assign(gdn_shape, alloc_n, d_gdn_scratch_buf, gdn_scratch);

        // Allocate QSA attention states (10 layers) and scratch
        const bool use_kv_hybrid = use_kv_hybrid_res;
        const bool use_kv_cold_q4 = kv_cold_q4_enabled || env_flag_enabled("STRATA_MIX_KV_COLD_Q4");
        if (use_kv_hybrid) {
            const int hot_fmt = strata::q4lite::attn_kv_format();
            const int cold_fmt = (use_kv_cold_q4 && hot_fmt == strata::q4lite::kKvK8V4)
                                     ? strata::q4lite::kKvQ4
                                     : hot_fmt;
            const size_t ext_sb = ((strata::q4lite::attn_state_bytes_ext(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, ext_sb * 10), "attn_states_ext");
            strata::q4lite::KvPoolSpec hot_specs[4], cold_specs[4];
            const int n_hot_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, hot_specs);
            if (n_hot_pools < 0 || n_hot_pools > 4) {
                std::fprintf(stderr, "ERROR: invalid hot KV pool count %d\n", n_hot_pools);
                std::exit(1);
            }
            size_t hot_layer_bytes = 0, hot_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_hot_pools; ++p) {
                hot_offs[p] = hot_layer_bytes;
                hot_layer_bytes += ((static_cast<size_t>(hot_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(cold_fmt);
            const int n_cold_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, cold_specs);
            if (n_cold_pools < 0 || n_cold_pools > 4) {
                strata::q4lite::attn_set_kv_format(hot_fmt);
                std::fprintf(stderr, "ERROR: invalid cold KV pool count %d\n", n_cold_pools);
                std::exit(1);
            }
            size_t cold_layer_bytes = 0, cold_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_cold_pools; ++p) {
                cold_offs[p] = cold_layer_bytes;
                cold_layer_bytes += ((static_cast<size_t>(cold_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            int max_vram_layers = 0;
            if (kv_hybrid_vram_layers >= 0) {
                max_vram_layers = std::min(10, kv_hybrid_vram_layers);
            } else {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                    const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                    const size_t default_cap = (cap_mib >= 4096 && cap_mib < 15360) ? static_cast<size_t>(cap_mib) : 15360;
                    const size_t safe_cap_mib = env_safe_cap_mib(default_cap);
                    const size_t a_scb_est = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
                    const size_t reserve_b = a_scb_est + 640ULL * 1024ULL * 1024ULL;
                    const size_t cap_b = (safe_cap_mib >= (total_b >> 20)) ? total_b : (safe_cap_mib * 1024ULL * 1024ULL);
                    const size_t avail_b = (cap_b > used_b && (cap_b - used_b) > reserve_b) ? (cap_b - used_b - reserve_b) : 0;
                    if (hot_layer_bytes > 0) {
                        max_vram_layers = static_cast<int>(std::min<size_t>(10, avail_b / hot_layer_bytes));
                    }
                }
            }
            int total_qsa = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) ++total_qsa;
            }
            if (total_qsa > 10) { std::fprintf(stderr, "ERROR: QSA layer count exceeds 10\n"); std::exit(1); }
            const int n_vram_alloc = std::min(total_qsa, max_vram_layers);
            const int n_ram_alloc = total_qsa - n_vram_alloc;
            uint8_t* kv_vram_slab = nullptr;
            if (n_vram_alloc > 0 && hot_layer_bytes > 0) {
                if (hot_layer_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(n_vram_alloc)) {
                    std::fprintf(stderr, "ERROR: hybrid KV VRAM slab size overflow\n");
                    std::exit(1);
                }
                check_hip(hipMalloc(&kv_vram_slab, static_cast<size_t>(n_vram_alloc) * hot_layer_bytes), "hybrid kv vram");
                d_kv_vram_bufs.push_back(kv_vram_slab);
            }
            uint8_t* kv_ram_dev_slab = nullptr;
            if (n_ram_alloc > 0 && cold_layer_bytes > 0) {
                if (cold_layer_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(n_ram_alloc)) {
                    std::fprintf(stderr, "ERROR: hybrid KV pinned RAM slab size overflow\n");
                    std::exit(1);
                }
                uint8_t* h_ptr = nullptr;
                const size_t total_cold_bytes = static_cast<size_t>(n_ram_alloc) * cold_layer_bytes;
                check_hip(hipHostMalloc(&h_ptr, total_cold_bytes, hipHostMallocMapped), "hybrid kv pinned ram");
                std::memset(h_ptr, 0, total_cold_bytes);
                void* d_ptr = nullptr;
                check_hip(hipHostGetDevicePointer(&d_ptr, h_ptr, 0), "hybrid kv devptr");
                kv_ram_dev_slab = static_cast<uint8_t*>(d_ptr);
                h_kv_pinned_bufs.push_back(h_ptr);
            }
            int a_idx = 0, n_vram = 0, n_ram = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    uint8_t* ext_base = d_attn_state_buf + static_cast<size_t>(a_idx) * ext_sb;
                    const bool is_vram = (a_idx < n_vram_alloc);
                    const int layer_fmt = is_vram ? hot_fmt : cold_fmt;
                    const int n_pools = is_vram ? n_hot_pools : n_cold_pools;
                    const size_t* offs = is_vram ? hot_offs : cold_offs;
                    uint8_t* kv_base_dev = is_vram
                        ? (kv_vram_slab + static_cast<size_t>(n_vram++) * hot_layer_bytes)
                        : (kv_ram_dev_slab + static_cast<size_t>(n_ram++) * cold_layer_bytes);
                    uint8_t* pool_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int p = 0; p < n_pools; ++p) pool_ptrs[p] = kv_base_dev + offs[p];
                    strata::q4lite::attn_set_kv_format(layer_fmt);
                    if (!strata::q4lite::attn_state_assign_ext(attn_shape, max_ctx, ext_base, pool_ptrs, n_pools, attn_states[l])) {
                        std::fprintf(stderr, "ERROR: attn_state_assign_ext failed L%d\n", l);
                        std::exit(1);
                    }
                    strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
                    ++a_idx;
                }
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            std::fprintf(stderr,
                         "[mix] hybrid KV (%s): hot=%s cold=%s max_ctx=%d | %d/10 QSA layers VRAM (%.1f MiB), %d/10 pinned DDR5 RAM (%.1f MiB), ix_vram=%.1f MiB\n",
                         (cold_fmt != hot_fmt) ? "Step 2" : "Step 1",
                         strata::q4lite::attn_kv_format_name(hot_fmt),
                         strata::q4lite::attn_kv_format_name(cold_fmt),
                         max_ctx,
                         n_vram, static_cast<double>(n_vram) * static_cast<double>(hot_layer_bytes) / 1048576.0,
                         n_ram, static_cast<double>(n_ram) * static_cast<double>(cold_layer_bytes) / 1048576.0,
                         static_cast<double>(ext_sb * 10) / 1048576.0);
        } else {
            const size_t a_sb = ((strata::q4lite::attn_state_bytes(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, a_sb * 10), "attn_states");
            int a_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    if (a_idx >= 10) { std::fprintf(stderr, "ERROR: QSA layer count exceeds 10\n"); std::exit(1); }
                    uint8_t* base = d_attn_state_buf + static_cast<size_t>(a_idx++) * a_sb;
                    strata::q4lite::attn_state_assign(attn_shape, max_ctx, base, attn_states[l]);
                    strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
                }
            }
        }
        const size_t a_scb = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
        check_hip(hipMalloc(&d_attn_scratch_buf, a_scb), "attn_scratch");
        strata::q4lite::attn_scratch_assign(attn_shape, alloc_n, max_ctx, d_attn_scratch_buf, attn_scratch);
        check_hip(hipMalloc(&d_attn_dec_buf, strata::q4lite::attn_decode_dev_bytes()), "attn_dec_dev");
        strata::q4lite::attn_decode_dev_assign(d_attn_dec_buf, attn_dec_dev);

        if (enable_spec) {
            const size_t g_vbb = ((strata::q4lite::gdn_verify_bytes(gdn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_gdn_vb_buf, g_vbb * 30), "gdn_vb");
            int gv_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (!model.layers()[l].is_qsa) {
                    strata::q4lite::gdn_verify_assign(gdn_shape, d_gdn_vb_buf + static_cast<size_t>(gv_idx++) * g_vbb, gdn_vb[l]);
                }
            }
            const size_t a_vbb = ((strata::q4lite::attn_verify_bytes(attn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_vb_buf, a_vbb * 10), "attn_vb");
            int av_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    strata::q4lite::attn_verify_assign(attn_shape, d_attn_vb_buf + static_cast<size_t>(av_idx++) * a_vbb, attn_vb[l]);
                }
            }
            check_hip(hipMalloc(&d_attn_win_buf, strata::q4lite::attn_win_dev_bytes(attn_shape)), "attn_win_dev");
            strata::q4lite::attn_win_dev_assign(attn_shape, d_attn_win_buf, attn_win_dev);
            check_hip(hipMalloc(&d_win_ids, kMaxN * sizeof(int32_t)), "d_win_ids");
            // Wave 13a: coalesce d_argmax[0..kMaxN-1] + d_keep into one contiguous [kMaxN + 1] buffer
            // so verify_step() reads both in a single 24-byte pinned D2H DMA instead of two transfers.
            static_assert(sizeof(int) == sizeof(int32_t), "int must be 32-bit");
            check_hip(hipMalloc(&d_spec_out, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "d_spec_out");
            d_argmax = d_spec_out;
            d_keep = d_spec_out + kMaxN;
            check_hip(hipHostMalloc(&h_win_ids_pinned, kMaxN * sizeof(int32_t)), "h_win_ids_pinned");
            check_hip(hipHostMalloc(&h_spec_out_pinned, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "h_spec_out_pinned");
            h_argmax_pinned = h_spec_out_pinned;
            h_keep_pinned = h_spec_out_pinned + kMaxN;
        }

        // Allocate activation buffers (sized for alloc_n = 1 or kMaxN)
        const size_t N = static_cast<size_t>(alloc_n);
        auto alloc_f = [](float** p, size_t n, const char* w) {
            if (!p || n == 0 || n > std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::fprintf(stderr, "ERROR: invalid activation alloc %s (n=%zu)\n", w ? w : "?", n);
                std::exit(1);
            }
            check_hip(hipMalloc(p, n * sizeof(float)), w);
        };
        alloc_f(&d_embed, N * kD, "d_embed");
        alloc_f(&d_h, N * kHD, "d_h");
        alloc_f(&d_hn, N * kHD, "d_hn");
        alloc_f(&d_t, N * kHcRank, "d_t");
        alloc_f(&d_raw, N * kHc, "d_raw");
        alloc_f(&d_x, N * kD, "d_x");
        alloc_f(&d_xr, N * kD, "d_xr");
        alloc_f(&d_y, N * kD, "d_y");
        alloc_f(&d_qkv, N * 8192, "d_qkv");
        alloc_f(&d_z, N * 4096, "d_z");
        alloc_f(&d_a, N * 32, "d_a");
        alloc_f(&d_b, N * 32, "d_b");
        alloc_f(&d_mix_out, N * 4096, "d_mix_out");
        alloc_f(&d_mix_rot, N * 4096, "d_mix_rot");
        alloc_f(&d_k, N * 512, "d_k");
        alloc_f(&d_v, N * 512, "d_v");
        alloc_f(&d_ixqk, N * 640, "d_ixqk");
        alloc_f(&d_rlog, N * kNExp, "d_rlog");
        alloc_f(&d_rw, N * kTopK, "d_rw");
        alloc_f(&d_sg, N, "d_sg");
        check_hip(hipMalloc(&d_ridx, N * kTopK * sizeof(int)), "d_ridx");
        check_hip(hipMalloc(&d_rctr, N * sizeof(unsigned int)), "d_rctr");
        check_hip(hipMemsetAsync(d_rctr, 0, N * sizeof(unsigned int), stream), "d_rctr memset");
        alloc_f(&d_gu, N * kTopK * 2 * kIMoe, "d_gu");
        alloc_f(&d_hrot, N * kTopK * kIMoe, "d_hrot");
        alloc_f(&d_moe_out, N * kD, "d_moe_out");
        alloc_f(&d_down_tmp, N * kTopK * kD, "d_down_tmp");
        check_hip(hipMalloc(&d_dedup_plan, sizeof(strata::kernels::Mix1DedupPlan)), "d_dedup_plan");
        if (enable_spec) {
            use_dedup_moe = env_flag_default_on("STRATA_MIX_DEDUP_MOE");
        }
        // Wave 13a: parse fusion flags unconditionally so prefill_chunks() and N=1 decode
        // honor STRATA_MIX_PF_FUSE / STRATA_MIX_FUSE_DENSE_PROJ / STRATA_MIX_MICRO_FUSE
        // even when speculative decoding is disabled.
        use_fuse_dense_proj = env_flag_default_on("STRATA_MIX_FUSE_DENSE_PROJ");
        use_micro_fuse = env_flag_default_on("STRATA_MIX_MICRO_FUSE");
        use_pf_fuse = env_flag_default_on("STRATA_MIX_PF_FUSE");
        alloc_f(&d_sh_g, N * kIShared, "d_sh_g");
        alloc_f(&d_sh_u, N * kIShared, "d_sh_u");
        alloc_f(&d_sh_a, N * kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, N * kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, N * kD, "d_sh_y");
        alloc_f(&d_logits, N * kV, "d_logits");
        if (!d_argmax) check_hip(hipMalloc(&d_argmax, N * sizeof(int)), "d_argmax");

        if (has_ple) {
            alloc_f(&d_ple_emb, N * kPleDim, "d_ple_emb");
            alloc_f(&d_ple_key, N * kHD, "d_ple_key");
            alloc_f(&d_ple_kn, N * kHD, "d_ple_kn");
            alloc_f(&d_ple_qn, N * kHD, "d_ple_qn");
            alloc_f(&d_ple_val, N * kD, "d_ple_val");
            alloc_f(&d_ple_gv, N * kHD, "d_ple_gv");
            alloc_f(&d_ple_gvn, N * kHD, "d_ple_gvn");
            alloc_f(&d_ple_hist, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_hist");
            alloc_f(&d_ple_tmp, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_tmp");
            check_hip(hipMemsetAsync(d_ple_hist, 0, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram * sizeof(float), stream), "ple_hist");
        }

        check_hip(hipHostMalloc(&h_embed_pinned, N * kD * sizeof(float)), "h_embed_pinned");
        if (has_ple) {
            check_hip(hipHostMalloc(&h_ple_pinned, N * kPleDim * sizeof(float)), "h_ple_pinned");
        }
        if (!h_argmax_pinned) check_hip(hipHostMalloc(&h_argmax_pinned, N * sizeof(int)), "h_argmax_pinned");
        sync_stream_query_first(stream, "init sync");
        universal_graph_buckets.invalidate(stream);

        // Wave 18 (Muse #12 L2_PF): build per-layer dense-weight prefetch ranges if STRATA_MIX_L2_PF > 0.
        l2pf_cfg = strata::mix::MixL2PfConfig::from_env();
        if (l2pf_cfg.enabled()) {
            auto mat_bytes = [](const strata::core::Mix1Mad1Matrix& m) -> uint64_t {
                return (m.d_codes && m.N > 0 && m.K > 0 && m.bits > 0)
                           ? (static_cast<uint64_t>(m.N) * static_cast<uint64_t>(m.K) * static_cast<uint64_t>(m.bits)) / 8ull
                           : 0ull;
            };
            for (int il = 0; il < kLayers; ++il) {
                const auto& L = model.layers()[il];
                if (!L.is_qsa) {
                    const strata::mix::MixL2PfRange ranges[3] = {
                        {L.gdn.qkv.d_codes, mat_bytes(L.gdn.qkv)},
                        {L.gdn.z.d_codes, mat_bytes(L.gdn.z)},
                        {L.gdn.out.d_codes, mat_bytes(L.gdn.out)},
                    };
                    l2pf_sets[il] = strata::mix::build_mix_l2_prefetch_set(ranges, 3, l2pf_cfg.cap_bytes);
                } else {
                    const strata::mix::MixL2PfRange ranges[4] = {
                        {L.attn.q.d_codes, mat_bytes(L.attn.q)},
                        {L.attn.k.d_codes, mat_bytes(L.attn.k)},
                        {L.attn.v.d_codes, mat_bytes(L.attn.v)},
                        {L.attn.o.d_codes, mat_bytes(L.attn.o)},
                    };
                    l2pf_sets[il] = strata::mix::build_mix_l2_prefetch_set(ranges, 4, l2pf_cfg.cap_bytes);
                }
            }
        }
    }

    static bool has_active_lora(const std::vector<DenseLoraGpu>& list) {
        for (const auto& p : list) {
            if (p.scale == 0.0f || p.rank <= 0) continue;
            if (p.is_q8_0 ? (p.A_q8 && p.B_q8) : (p.A && p.B)) return true;
        }
        return false;
    }

    void apply_dense_lora_list(const std::vector<DenseLoraGpu>& list, const float* d_in,
                               float* d_z_buf, float* d_out, int T, int N_out, int K_in, hipStream_t st) const {
        if (list.empty() || !d_in || !d_out || T <= 0 || N_out <= 0 || K_in <= 0) return;
        strata::kernels::StrataMixLoraSlotArg f16_slots[strata::kernels::kMixLoraBatchMaxSlots];
        int n_f16 = 0;
        auto flush_f16 = [&]() {
            if (n_f16 >= 2) {
                strata::kernels::launch_mix_lora_batch_2d_f16(
                    f16_slots, n_f16, d_in, d_out, T, N_out, K_in, st);
            } else if (n_f16 == 1) {
                const auto& s0 = f16_slots[0];
                strata::kernels::mix_dense_lora_add_f16_f32(
                    s0.A_f16, s0.B_f16, d_in, d_z_buf, d_out, T, N_out, s0.rank, K_in, s0.eff_scale, st);
            }
            n_f16 = 0;
        };
        strata::kernels::StrataMixLoraQ8SlotArg q8_slots[strata::kernels::kMixLoraBatchMaxSlots];
        int n_q8 = 0;
        auto flush_q8 = [&]() {
            if (n_q8 >= 2) {
                strata::kernels::launch_mix_lora_batch_2d_q8_0(
                    q8_slots, n_q8, d_in, d_out, T, N_out, K_in, st);
            } else if (n_q8 == 1) {
                const auto& s0 = q8_slots[0];
                strata::kernels::mix_dense_lora_add_q8_0_f32(
                    static_cast<const uint8_t*>(s0.A_q8), static_cast<const uint8_t*>(s0.B_q8),
                    d_in, d_z_buf, d_out, T, N_out, s0.rank, K_in, s0.eff_scale, st);
            }
            n_q8 = 0;
        };
        for (const auto& p : list) {
            if (p.scale == 0.0f || p.rank <= 0) continue;
            if (p.is_q8_0) {
                if (!p.A_q8 || !p.B_q8) continue;
                if (n_q8 == strata::kernels::kMixLoraBatchMaxSlots) flush_q8();
                q8_slots[n_q8++] = strata::kernels::StrataMixLoraQ8SlotArg{p.A_q8, p.B_q8, p.rank, p.scale, 0};
            } else {
                if (!p.A || !p.B) continue;
                if (n_f16 == strata::kernels::kMixLoraBatchMaxSlots) flush_f16();
                f16_slots[n_f16++] = strata::kernels::StrataMixLoraSlotArg{p.A, p.B, p.rank, p.scale, 0};
            }
        }
        flush_q8();
        flush_f16();
    }

    void apply_gdn_qkv_z_lora(const LayerLoraGpu& layer, const float* d_in,
                              float* d_z_buf, float* d_out_qkv, float* d_out_z,
                              int T, int N_qkv, int N_z, int K_in, hipStream_t st) const {
        if (!d_in || !d_out_qkv || !d_out_z || T <= 0 || N_qkv <= 0 || N_z <= 0 || K_in <= 0) return;
        if (layer.shared_a_pair) {
            const size_t pair_n = std::min(layer.gdn_qkv.size(), layer.gdn_z.size());
            for (size_t i = 0; i < pair_n; ++i) {
                const auto& q = layer.gdn_qkv[i];
                const auto& z = layer.gdn_z[i];
                if ((q.scale == 0.0f && z.scale == 0.0f) || q.rank <= 0) continue;
                if (q.is_q8_0) {
                    if (!q.A_q8 || !q.B_q8 || !z.B_q8) continue;
                    if (q.scale != 0.0f && z.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_pair_shared_a_add_q8_0_f32(
                            q.A_q8, q.B_q8, z.B_q8, d_in, d_z_buf, d_out_qkv, d_out_z,
                            T, N_qkv, N_z, q.rank, K_in, q.scale, z.scale, st);
                    } else if (q.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_add_q8_0_f32(
                            q.A_q8, q.B_q8, d_in, d_z_buf, d_out_qkv, T, N_qkv, q.rank, K_in, q.scale, st);
                    } else {
                        strata::kernels::mix_dense_lora_add_q8_0_f32(
                            z.A_q8, z.B_q8, d_in, d_z_buf, d_out_z, T, N_z, z.rank, K_in, z.scale, st);
                    }
                } else {
                    if (!q.A || !q.B || !z.B) continue;
                    if (q.scale != 0.0f && z.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_pair_shared_a_add_f16_f32(
                            q.A, q.B, z.B, d_in, d_z_buf, d_out_qkv, d_out_z,
                            T, N_qkv, N_z, q.rank, K_in, q.scale, z.scale, st);
                    } else if (q.scale != 0.0f) {
                        strata::kernels::mix_dense_lora_add_f16_f32(
                            q.A, q.B, d_in, d_z_buf, d_out_qkv, T, N_qkv, q.rank, K_in, q.scale, st);
                    } else {
                        strata::kernels::mix_dense_lora_add_f16_f32(
                            z.A, z.B, d_in, d_z_buf, d_out_z, T, N_z, z.rank, K_in, z.scale, st);
                    }
                }
            }
            return;
        }
        apply_dense_lora_list(layer.gdn_qkv, d_in, d_z_buf, d_out_qkv, T, N_qkv, K_in, st);
        apply_dense_lora_list(layer.gdn_z, d_in, d_z_buf, d_out_z, T, N_z, K_in, st);
    }

    void apply_moe_gate_up_lora(const LayerLoraGpu& layer, const float* d_in_x,
                                const int32_t* d_ids, float* d_gu_buf,
                                int T, int top_k, hipStream_t st) const {
        if (!d_in_x || !d_ids || !d_gu_buf || T <= 0 || top_k <= 0) return;
        auto run_gu_list = [&](const std::vector<DenseLoraGpu>& list, bool is_up) {
            strata::kernels::StrataMixLoraQ8SlotArg q8_slots[strata::kernels::kMixLoraBatchMaxSlots];
            int n_q8 = 0;
            auto flush_q8 = [&]() {
                if (n_q8 >= 2) {
                    strata::kernels::launch_mix_lora_batch_3d_moe_q8_0(
                        q8_slots, n_q8, d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, st,
                        /*broadcast_x=*/true, /*y_stride=*/2 * kIMoe,
                        /*y_col_offset=*/is_up ? kIMoe : 0);
                } else if (n_q8 == 1) {
                    const auto& s0 = q8_slots[0];
                    strata::kernels::mix_moe_lora_gate_up_add_q8_0_f32(
                        static_cast<const uint8_t*>(s0.A_q8), static_cast<const uint8_t*>(s0.B_q8),
                        d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, s0.rank, s0.eff_scale, is_up, st);
                }
                n_q8 = 0;
            };
            for (const auto& mp : list) {
                if (mp.scale == 0.0f || mp.rank < 1 || mp.rank > 64) continue;
                if (mp.is_q8_0) {
                    if (!mp.A_q8 || !mp.B_q8) continue;
                    if (n_q8 == strata::kernels::kMixLoraBatchMaxSlots) flush_q8();
                    q8_slots[n_q8++] = strata::kernels::StrataMixLoraQ8SlotArg{
                        mp.A_q8, mp.B_q8, mp.rank, mp.scale, mp.n_exp};
                } else {
                    if (!mp.A || !mp.B) continue;
                    strata::kernels::mix_moe_lora_gate_up_add_f16_f32(
                        mp.A, mp.B, d_in_x, d_ids, d_gu_buf,
                        T, top_k, kIMoe, kD, mp.rank, mp.scale, is_up, st);
                }
            }
            flush_q8();
        };
        run_gu_list(layer.moe_gate, /*is_up=*/false);
        run_gu_list(layer.moe_up, /*is_up=*/true);
    }

    void apply_moe_down_lora(const LayerLoraGpu& layer, const float* d_gu_buf,
                             const int32_t* d_ids, float* d_dn_buf,
                             int T, int top_k, hipStream_t st) const {
        if (!d_gu_buf || !d_ids || !d_dn_buf || T <= 0 || top_k <= 0) return;
        for (const auto& mp : layer.moe_down) {
            if (mp.scale == 0.0f || mp.rank < 1 || mp.rank > 64) continue;
            if (mp.is_q8_0) {
                if (!mp.A_q8 || !mp.B_q8) continue;
                strata::kernels::mix_moe_lora_down_general_add_q8_0_f32(
                    static_cast<const uint8_t*>(mp.A_q8), static_cast<const uint8_t*>(mp.B_q8),
                    d_gu_buf, d_ids, d_dn_buf,
                    T, top_k, kIMoe, kD, mp.rank, mp.scale, st);
            } else {
                if (!mp.A || !mp.B) continue;
                strata::kernels::mix_moe_lora_down_general_add_f16_f32(
                    mp.A, mp.B, d_gu_buf, d_ids, d_dn_buf,
                    T, top_k, kIMoe, kD, mp.rank, mp.scale, st);
            }
        }
    }

    bool load_lora(const std::string& lhl_path, float user_scale, std::string& err) {
        if (!std::isfinite(user_scale)) {
            err = "non-finite LoRA user_scale";
            return false;
        }
        const int adapter_id = loaded_lora_count;
        size_t added_bytes = 0;
        auto upload_u16 = [&](const std::vector<uint16_t>& v, const char* tag) -> uint16_t* {
            if (v.empty()) return nullptr;
            uint16_t* dst = nullptr;
            const size_t nb = v.size() * sizeof(uint16_t);
            check_hip(hipMalloc(&dst, nb), tag);
            if (stream) {
                check_hip(hipMemcpyAsync(dst, v.data(), nb, hipMemcpyHostToDevice, stream), tag);
            } else {
                check_hip(hipMemcpy(dst, v.data(), nb, hipMemcpyHostToDevice), tag);
            }
            lora_gpu_allocs.push_back(dst);
            added_bytes += nb;
            return dst;
        };
        auto upload_u8 = [&](const std::vector<uint8_t>& v, const char* tag) -> uint8_t* {
            if (v.empty()) return nullptr;
            uint8_t* dst = nullptr;
            const size_t nb = v.size();
            check_hip(hipMalloc(&dst, nb), tag);
            if (stream) {
                check_hip(hipMemcpyAsync(dst, v.data(), nb, hipMemcpyHostToDevice, stream), tag);
            } else {
                check_hip(hipMemcpy(dst, v.data(), nb, hipMemcpyHostToDevice), tag);
            }
            lora_gpu_raw_allocs.push_back(dst);
            added_bytes += nb;
            return dst;
        };
        auto ensure_lm_head_z = [&](int rank) {
            if (rank <= 0 || rank <= lora_z_cap) return;
            if (d_lora_z) { (void)hipFree(d_lora_z); d_lora_z = nullptr; }
            const int cap = std::max(64, rank);
            const size_t elems = static_cast<size_t>(kMaxN) * static_cast<size_t>(cap);
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::fprintf(stderr, "ERROR: d_lora_z size overflow\n");
                std::exit(1);
            }
            const size_t z_bytes = elems * sizeof(float);
            check_hip(hipMalloc(&d_lora_z, z_bytes), "d_lora_z");
            lora_z_cap = cap;
            added_bytes += z_bytes;
        };
        auto ensure_layer_z = [&](int rank) {
            if (rank <= 0 || rank <= layer_lora_z_cap) return;
            if (d_layer_lora_z) { (void)hipFree(d_layer_lora_z); d_layer_lora_z = nullptr; }
            if (d_layer_lora_z2) { (void)hipFree(d_layer_lora_z2); d_layer_lora_z2 = nullptr; }
            const int cap = std::max(512, rank);
            const size_t elems = static_cast<size_t>(kMaxN) * static_cast<size_t>(cap);
            if (elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
                std::fprintf(stderr, "ERROR: d_layer_lora_z size overflow\n");
                std::exit(1);
            }
            const size_t lz_bytes = elems * sizeof(float);
            check_hip(hipMalloc(&d_layer_lora_z, lz_bytes), "d_layer_lora_z");
            check_hip(hipMalloc(&d_layer_lora_z2, lz_bytes), "d_layer_lora_z2");
            layer_lora_z_cap = cap;
            added_bytes += 2 * lz_bytes;
        };

        if (strata::mix::GgufLoraHost::is_gguf_file(lhl_path)) {
            strata::mix::GgufLoraHost g;
            if (!g.load_from_file(lhl_path, kLayers, err, user_scale, /*preserve_q8_0=*/true)) return false;
            if (const char* env_layer_scales = std::getenv("STRATA_MIX_LORA_LAYER_SCALES");
                env_layer_scales && env_layer_scales[0] != '\0') {
                g.apply_layer_scale_spec(env_layer_scales);
            }
            int adapter_max_rank = g.lm_head.valid() ? g.lm_head.rank : 0;
            for (const auto& gl : g.layers) {
                for (const auto* p : {&gl.attn_q, &gl.attn_k, &gl.attn_v, &gl.gdn_qkv, &gl.gdn_z, &gl.attn_out,
                                      &gl.sh_gate, &gl.sh_up, &gl.sh_down, &gl.moe_gate, &gl.moe_up, &gl.moe_down}) {
                    if (p->valid()) adapter_max_rank = std::max(adapter_max_rank, p->rank);
                }
            }
            const int adapter_tensors = g.loaded_pair_count * 2;
            if (layer_loras.empty()) layer_loras.resize(static_cast<size_t>(kLayers));
            std::vector<uint16_t> lm_a_f16, lm_b_f16;
            if (adapter_tensors > 0) {
                lora_gpu_allocs.reserve(lora_gpu_allocs.size() + static_cast<size_t>(adapter_tensors));
                lora_gpu_raw_allocs.reserve(lora_gpu_raw_allocs.size() + static_cast<size_t>(adapter_tensors));
            }
            int lm_r = 0;
            if (g.lm_head.valid()) {
                DenseLoraGpu entry;
                if (g.lm_head.is_q8_0 && (g.lm_head.a_f16.empty() || g.lm_head.b_f16.empty())) {
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(
                        g.lm_head.a_q8, static_cast<size_t>(g.lm_head.rank) * static_cast<size_t>(g.lm_head.k_in), lm_a_f16);
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(
                        g.lm_head.b_q8, static_cast<size_t>(g.lm_head.n_out) * static_cast<size_t>(g.lm_head.rank), lm_b_f16);
                    entry.A = upload_u16(lm_a_f16, "gguf lm_head A");
                    entry.B = upload_u16(lm_b_f16, "gguf lm_head B");
                } else {
                    entry.A = upload_u16(g.lm_head.a_f16, "gguf lm_head A");
                    entry.B = upload_u16(g.lm_head.b_f16, "gguf lm_head B");
                }
                entry.rank = g.lm_head.rank;
                entry.scale = g.lm_head.eff_scale;
                entry.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(g.lm_head.alpha, entry.rank, 1.0f);
                entry.adapter_id = adapter_id;
                ensure_lm_head_z(entry.rank);
                lm_head_loras.push_back(entry);
                if (!d_lora_A) {
                    d_lora_A = entry.A;
                    d_lora_B = entry.B;
                    lora_rank = entry.rank;
                    lora_eff_scale = entry.scale;
                }
                lm_r = entry.rank;
                max_lora_rank = std::max(max_lora_rank, entry.rank);
            }

            int n_q8_pairs = 0, n_f16_pairs = 0;
            auto append_pair = [&](int il, const strata::mix::GgufLoraPairHost& src,
                                   std::vector<DenseLoraGpu>& dst, const char* tag) -> bool {
                if (!src.valid()) return false;
                const float eff_scale = src.eff_scale * g.get_layer_scale(il);
                if (eff_scale == 0.0f) return false;
                DenseLoraGpu entry;
                entry.is_q8_0 = src.is_q8_0;
                entry.n_exp = src.n_exp;
                if (src.is_q8_0) {
                    entry.A_q8 = upload_u8(src.a_q8, tag);
                    entry.B_q8 = upload_u8(src.b_q8, tag);
                    ++n_q8_pairs;
                } else {
                    entry.A = upload_u16(src.a_f16, tag);
                    entry.B = upload_u16(src.b_f16, tag);
                    ++n_f16_pairs;
                }
                entry.rank = src.rank;
                entry.scale = eff_scale;
                entry.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(src.alpha, entry.rank, 1.0f);
                entry.adapter_id = adapter_id;
                dst.push_back(entry);
                max_lora_rank = std::max(max_lora_rank, entry.rank);
                return true;
            };

            int n_active_layers = 0;
            for (int il = 0; il < kLayers; ++il) {
                const float layer_scale = g.get_layer_scale(il);
                if (layer_scale == 0.0f) continue;
                const auto& src = g.layers[il];
                auto& dst = layer_loras[il];
                bool any = false;
                any |= append_pair(il, src.attn_q, dst.attn_q, "gguf attn_q");
                any |= append_pair(il, src.attn_k, dst.attn_k, "gguf attn_k");
                any |= append_pair(il, src.attn_v, dst.attn_v, "gguf attn_v");
                const float qkv_eff = src.gdn_qkv.eff_scale * layer_scale;
                const float z_eff = src.gdn_z.eff_scale * layer_scale;
                const bool both_valid = src.gdn_qkv.valid() && src.gdn_z.valid() && qkv_eff != 0.0f && z_eff != 0.0f &&
                                        (src.gdn_qkv.is_q8_0 == src.gdn_z.is_q8_0);
                if (both_valid && ((src.gdn_qkv.is_q8_0 && src.gdn_qkv.a_q8 == src.gdn_z.a_q8) ||
                                   (!src.gdn_qkv.is_q8_0 && src.gdn_qkv.a_f16 == src.gdn_z.a_f16))) {
                    DenseLoraGpu qkv_e, z_e;
                    qkv_e.is_q8_0 = z_e.is_q8_0 = src.gdn_qkv.is_q8_0;
                    if (src.gdn_qkv.is_q8_0) {
                        uint8_t* shared_A_q8 = upload_u8(src.gdn_qkv.a_q8, "gguf gdn_qkv_gate A_q8");
                        qkv_e.A_q8 = z_e.A_q8 = shared_A_q8;
                        qkv_e.B_q8 = upload_u8(src.gdn_qkv.b_q8, "gguf gdn_qkv B_q8");
                        z_e.B_q8 = upload_u8(src.gdn_z.b_q8, "gguf gdn_z B_q8");
                        n_q8_pairs += 2;
                    } else {
                        uint16_t* shared_A = upload_u16(src.gdn_qkv.a_f16, "gguf gdn_qkv_gate A");
                        qkv_e.A = z_e.A = shared_A;
                        qkv_e.B = upload_u16(src.gdn_qkv.b_f16, "gguf gdn_qkv B");
                        z_e.B = upload_u16(src.gdn_z.b_f16, "gguf gdn_z B");
                        n_f16_pairs += 2;
                    }
                    qkv_e.rank = src.gdn_qkv.rank;
                    qkv_e.scale = qkv_eff;
                    qkv_e.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_qkv.alpha, src.gdn_qkv.rank, 1.0f);
                    qkv_e.adapter_id = adapter_id;
                    z_e.rank = src.gdn_z.rank;
                    z_e.scale = z_eff;
                    z_e.base_ratio = strata::mix::GgufLoraHost::compute_effective_scale(src.gdn_z.alpha, src.gdn_z.rank, 1.0f);
                    z_e.adapter_id = adapter_id;
                    dst.gdn_qkv.push_back(qkv_e);
                    dst.gdn_z.push_back(z_e);
                    max_lora_rank = std::max(max_lora_rank, std::max(qkv_e.rank, z_e.rank));
                    any = true;
                } else {
                    any |= append_pair(il, src.gdn_qkv, dst.gdn_qkv, "gguf gdn_qkv");
                    any |= append_pair(il, src.gdn_z, dst.gdn_z, "gguf gdn_z");
                }
                dst.shared_a_pair = (!dst.gdn_qkv.empty() && dst.gdn_qkv.size() == dst.gdn_z.size());
                if (dst.shared_a_pair) {
                    for (size_t i = 0; i < dst.gdn_qkv.size(); ++i) {
                        const auto& q = dst.gdn_qkv[i];
                        const auto& z = dst.gdn_z[i];
                        const bool same_a = (q.is_q8_0 == z.is_q8_0) &&
                                            (q.is_q8_0 ? (q.A_q8 != nullptr && q.A_q8 == z.A_q8)
                                                       : (q.A != nullptr && q.A == z.A));
                        if (!same_a || q.rank != z.rank) { dst.shared_a_pair = false; break; }
                    }
                }
                any |= append_pair(il, src.attn_out, dst.attn_out, "gguf attn_out");
                any |= append_pair(il, src.sh_gate, dst.sh_gate, "gguf sh_gate");
                any |= append_pair(il, src.sh_up, dst.sh_up, "gguf sh_up");
                any |= append_pair(il, src.sh_down, dst.sh_down, "gguf sh_down");
                any |= append_pair(il, src.moe_gate, dst.moe_gate, "gguf moe_gate");
                any |= append_pair(il, src.moe_up, dst.moe_up, "gguf moe_up");
                any |= append_pair(il, src.moe_down, dst.moe_down, "gguf moe_down");
                if (any) ++n_active_layers;
            }
            if (n_active_layers > 0) {
                ensure_layer_z(max_lora_rank);
                has_layer_lora = true;
            }
            loaded_loras.push_back({lhl_path, user_scale, adapter_max_rank, adapter_tensors});
            ++loaded_lora_count;
            const double this_mib = static_cast<double>(added_bytes) / 1048576.0;
            lora_mib += this_mib;
            const char* dtype_label = (n_q8_pairs > 0 && n_f16_pairs == 0) ? "Q8_0"
                                      : (n_q8_pairs > 0 ? "Q8_0+FP16" : "FP16");
            std::fprintf(stderr,
                         "GGUF LORA LOADED [%d]: %s (pairs=%d, split_qkv_gate=%d, layers=%d, lm_head_r=%d, alpha=%.2f, scale=%.3f, +%.2f MiB %s VRAM)\n",
                         loaded_lora_count, lhl_path.c_str(), g.loaded_pair_count, g.split_fused_count,
                         n_active_layers, lm_r, g.alpha_default, user_scale, this_mib, dtype_label);
            if (!g.skipped_tensors.empty()) {
                std::fprintf(stderr, "  [warn] skipped %zu unsupported tensors (first: %s)\n",
                             g.skipped_tensors.size(), g.skipped_tensors.front().c_str());
            }
            invalidate_graphs();
            return true;
        }
        strata::kernels::lm_head_lora::LmHeadLora lora;
        if (!lora.load_from_file(lhl_path, &err)) return false;
        if (lora.n_embd != static_cast<uint32_t>(kD) || lora.n_vocab != static_cast<uint32_t>(kV)) {
            err = "lhl shape mismatch: expected (" + std::to_string(kD) + "," + std::to_string(kV) +
                  "), got (" + std::to_string(lora.n_embd) + "," + std::to_string(lora.n_vocab) + ")";
            return false;
        }
        if (lora.rank == 0 || lora.rank > 64) {
            err = "lhl rank out of supported GPU range (1..64): " + std::to_string(lora.rank);
            return false;
        }
        if (user_scale == 0.0f) {
            loaded_loras.push_back({lhl_path, user_scale, static_cast<int>(lora.rank), 2});
            ++loaded_lora_count;
            return true;
        }
        std::vector<uint16_t> a_f16, b_f16;
        if (lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16) {
            a_f16 = std::move(lora.a_f16);
            b_f16 = std::move(lora.b_f16);
        } else {
            a_f16.resize(lora.a_f32.size());
            b_f16.resize(lora.b_f32.size());
            for (size_t i = 0; i < lora.a_f32.size(); ++i) a_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.a_f32[i]);
            for (size_t i = 0; i < lora.b_f32.size(); ++i) b_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.b_f32[i]);
        }
        DenseLoraGpu entry;
        entry.A = upload_u16(a_f16, "lhl d_lora_A");
        entry.B = upload_u16(b_f16, "lhl d_lora_B");
        entry.rank = static_cast<int>(lora.rank);
        entry.base_ratio = lora.effective_scale(1.0f);
        entry.scale = entry.base_ratio * user_scale;
        entry.adapter_id = adapter_id;
        ensure_lm_head_z(entry.rank);
        lm_head_loras.push_back(entry);
        if (!d_lora_A) {
            d_lora_A = entry.A;
            d_lora_B = entry.B;
            lora_rank = entry.rank;
            lora_eff_scale = entry.scale;
        }
        max_lora_rank = std::max(max_lora_rank, entry.rank);
        loaded_loras.push_back({lhl_path, user_scale, entry.rank, 2});
        ++loaded_lora_count;
        lora_mib += static_cast<double>(added_bytes) / 1048576.0;
        invalidate_graphs();
        return true;
    }

    bool set_lora_scale(int adapter_id, float new_user_scale) {
        if (adapter_id < 0 || adapter_id >= loaded_lora_count || !std::isfinite(new_user_scale)) return false;
        bool finite_ok = true;
        auto check_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (const auto& e : v) {
                if (e.adapter_id == adapter_id && !std::isfinite(e.base_ratio * new_user_scale)) {
                    finite_ok = false;
                }
            }
        };
        check_vec(lm_head_loras);
        for (auto& L : layer_loras) L.for_each_vec(check_vec);
        if (!finite_ok) return false;
        if (static_cast<size_t>(adapter_id) < loaded_loras.size()) {
            loaded_loras[static_cast<size_t>(adapter_id)].scale = new_user_scale;
        }
        auto update_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (auto& e : v) {
                if (e.adapter_id == adapter_id) e.scale = e.base_ratio * new_user_scale;
            }
        };
        update_vec(lm_head_loras);
        for (const auto& lp : lm_head_loras) {
            if (lp.A == d_lora_A) { lora_eff_scale = lp.scale; break; }
        }
        for (auto& L : layer_loras) L.for_each_vec(update_vec);
        invalidate_graphs();
        return true;
    }

    bool set_lora_layer_mask(int adapter_id, int start_layer, int end_layer, float new_user_scale) {
        if (adapter_id < 0 || adapter_id >= loaded_lora_count || !std::isfinite(new_user_scale)) return false;
        if (start_layer < 0 || end_layer < start_layer || end_layer >= kLayers) return false;
        bool finite_ok = true;
        auto check_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (const auto& e : v) {
                if (e.adapter_id == adapter_id && !std::isfinite(e.base_ratio * new_user_scale)) {
                    finite_ok = false;
                }
            }
        };
        if (!layer_loras.empty()) {
            const int hi = std::min(end_layer, static_cast<int>(layer_loras.size()) - 1);
            for (int il = start_layer; il <= hi; ++il) {
                layer_loras[static_cast<size_t>(il)].for_each_vec(check_vec);
            }
        }
        if (!finite_ok) return false;
        auto update_vec = [&](std::vector<DenseLoraGpu>& v) {
            for (auto& e : v) {
                if (e.adapter_id == adapter_id) e.scale = e.base_ratio * new_user_scale;
            }
        };
        if (!layer_loras.empty()) {
            const int hi = std::min(end_layer, static_cast<int>(layer_loras.size()) - 1);
            for (int il = start_layer; il <= hi; ++il) {
                layer_loras[static_cast<size_t>(il)].for_each_vec(update_vec);
            }
        }
        invalidate_graphs();
        return true;
    }

    int active_lora_count() const {
        if (loaded_lora_count <= 0) return 0;
        static constexpr size_t kStackAdapters = 64;
        uint8_t active_stack[kStackAdapters] = {};
        std::vector<uint8_t> active_heap;
        uint8_t* active_ptr = active_stack;
        const size_t n_adapters = static_cast<size_t>(loaded_lora_count);
        if (n_adapters > kStackAdapters) {
            active_heap.assign(n_adapters, 0);
            active_ptr = active_heap.data();
        }
        auto scan_vec = [&](const std::vector<DenseLoraGpu>& v) {
            for (const auto& e : v) {
                if (e.scale == 0.0f || e.rank <= 0) continue;
                if (!(e.is_q8_0 ? (e.A_q8 && e.B_q8) : (e.A && e.B))) continue;
                if (e.adapter_id >= 0 && e.adapter_id < loaded_lora_count) {
                    active_ptr[static_cast<size_t>(e.adapter_id)] = 1;
                }
            }
        };
        scan_vec(lm_head_loras);
        for (const auto& L : layer_loras) L.for_each_vec(scan_vec);
        int n_active = 0;
        for (size_t i = 0; i < n_adapters; ++i) {
            if (active_ptr[i]) ++n_active;
        }
        return n_active;
    }
