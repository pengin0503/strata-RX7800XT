// Extracted from mix_main.cpp (MixRuntime initialization & LoRA loaders).
    // Quantization- & model-agnostic sequence-length bucketed HIP/CUDA graph cache
    // (opt-in via dynamic STRATA_UNIVERSAL_GRAPH_BUCKETS=1, default OFF).
    struct UniversalGraphBucketKey {
        uint8_t mode_tag = 0;        // 0=decode, 1=verify_commit, 2=verify_body, 3=commit_only
        uint8_t kv_format = 0;       // runtime KV format (fp16, int8, k8v4, q4; never fp8)
        uint16_t batch_n = 1;        // active token batch/window size
        uint32_t kv_bucket = 64;     // power-of-two / stepped KV-sequence-length bucket
        uint64_t topology_sig = 0;   // model/quant/LoRA/fusion topology hash

        bool operator==(const UniversalGraphBucketKey& rhs) const noexcept {
            return mode_tag == rhs.mode_tag &&
                   kv_format == rhs.kv_format &&
                   batch_n == rhs.batch_n &&
                   kv_bucket == rhs.kv_bucket &&
                   topology_sig == rhs.topology_sig;
        }
    };

    struct UniversalGraphBucketCache {
        static constexpr size_t kDefaultMaxBuckets = 16;
        static constexpr size_t kHardMaxBuckets = 64;

        struct Entry {
            UniversalGraphBucketKey key{};
            bool warmed = false;
            hipGraphExec_t exec = nullptr;
            uint64_t last_used_tick = 0;
            uint64_t replay_count = 0;
        };

        std::vector<Entry> entries;
        uint64_t tick = 0;
        uint64_t generation = 0;
        uint64_t captures = 0;
        uint64_t replays = 0;
        uint64_t evictions = 0;

        static bool env_truthy(const char* raw) noexcept {
            if (!raw || raw[0] == '\0') return false;
            if (raw[0] == '1' && raw[1] == '\0') return true;
            char buf[8]{};
            size_t n = 0;
            for (const char* p = raw; *p != '\0' && n < 7; ++p) {
                const unsigned char c = static_cast<unsigned char>(*p);
                buf[n++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
            }
            buf[n] = '\0';
            return std::strcmp(buf, "true") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "yes") == 0;
        }

        static bool env_zero_or_unset(const char* name) noexcept {
            const char* raw = std::getenv(name);
            if (!raw || raw[0] == '\0') return true;
            if (raw[0] == '0' && raw[1] == '\0') return true;
            char buf[8]{};
            size_t n = 0;
            for (const char* p = raw; *p != '\0' && n < 7; ++p) {
                const unsigned char c = static_cast<unsigned char>(*p);
                buf[n++] = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
            }
            buf[n] = '\0';
            return std::strcmp(buf, "false") == 0 || std::strcmp(buf, "off") == 0 || std::strcmp(buf, "no") == 0;
        }

        static bool enabled() noexcept {
            // Dynamic std::getenv evaluation (never static-const cached) + hard safety invariants.
            if (!env_truthy(std::getenv("STRATA_UNIVERSAL_GRAPH_BUCKETS"))) return false;
            if (!env_zero_or_unset("STRATA_HC_Q8")) return false;
            if (!env_zero_or_unset("STRATA_KV_FP8")) return false;
            return true;
        }

        static size_t max_buckets() noexcept {
            const char* raw = std::getenv("STRATA_UNIVERSAL_GRAPH_MAX_BUCKETS");
            if (!raw || raw[0] == '\0') return kDefaultMaxBuckets;
            const int v = std::atoi(raw);
            if (v <= 0) return kDefaultMaxBuckets;
            return static_cast<size_t>(std::min<int>(v, static_cast<int>(kHardMaxBuckets)));
        }

        static uint32_t quantize_kv_bucket(int kv_len, int max_ctx_limit) noexcept {
            static constexpr uint32_t kSteps[] = {
                64u, 128u, 256u, 512u, 1024u, 2048u,
                4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u
            };
            const uint32_t clamped = static_cast<uint32_t>(std::max(1, kv_len));
            uint32_t chosen = 0u;
            for (uint32_t s : kSteps) {
                if (clamped <= s) {
                    chosen = s;
                    break;
                }
            }
            if (chosen == 0u) {
                chosen = ((clamped + 65535u) / 65536u) * 65536u;
            }
            if (max_ctx_limit > 0 && clamped <= static_cast<uint32_t>(max_ctx_limit)) {
                chosen = std::min(chosen, static_cast<uint32_t>(max_ctx_limit));
            }
            return chosen;
        }

        static uint64_t hash_mix(uint64_t seed, uint64_t v) noexcept {
            seed ^= v + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u);
            return seed;
        }

        bool has_captured_graphs() const noexcept {
            for (const auto& e : entries) {
                if (e.exec != nullptr) return true;
            }
            return false;
        }

        void invalidate(hipStream_t st) {
            if (entries.empty()) {
                ++generation;
                return;
            }
            if (st && has_captured_graphs()) {
                (void)hipStreamSynchronize(st);
            }
            for (auto& e : entries) {
                if (e.exec) {
                    (void)hipGraphExecDestroy(e.exec);
                    e.exec = nullptr;
                }
            }
            entries.clear();
            ++generation;
        }

        template <typename Fn>
        void run_or_capture(const UniversalGraphBucketKey& key, hipStream_t st, Fn&& body_fn, const char* tag) {
            for (auto& e : entries) {
                if (e.key == key) {
                    e.last_used_tick = ++tick;
                    if (!e.warmed) {
                        body_fn();
                        e.warmed = true;
                        return;
                    }
                    if (!e.exec) {
                        check_hip(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal), tag);
                        body_fn();
                        hipGraph_t g = nullptr;
                        check_hip(hipStreamEndCapture(st, &g), tag);
                        check_hip(hipGraphInstantiate(&e.exec, g, nullptr, nullptr, 0), tag);
                        (void)hipGraphDestroy(g);
                        ++captures;
                    }
                    check_hip(hipGraphLaunch(e.exec, st), tag);
                    ++e.replay_count;
                    ++replays;
                    return;
                }
            }
            const size_t cap = max_buckets();
            bool synced_for_evict = false;
            while (entries.size() >= cap && !entries.empty()) {
                size_t lru_idx = 0;
                for (size_t i = 1; i < entries.size(); ++i) {
                    if (entries[i].last_used_tick < entries[lru_idx].last_used_tick) {
                        lru_idx = i;
                    }
                }
                if (entries[lru_idx].exec) {
                    if (st && !synced_for_evict) {
                        (void)hipStreamSynchronize(st);
                        synced_for_evict = true;
                    }
                    (void)hipGraphExecDestroy(entries[lru_idx].exec);
                    entries[lru_idx].exec = nullptr;
                }
                entries[lru_idx] = entries.back();
                entries.pop_back();
                ++evictions;
            }
            Entry ne{};
            ne.key = key;
            ne.warmed = true;
            ne.exec = nullptr;
            ne.last_used_tick = ++tick;
            entries.push_back(ne);
            body_fn();
        }

        ~UniversalGraphBucketCache() {
            for (auto& e : entries) {
                if (e.exec) {
                    (void)hipGraphExecDestroy(e.exec);
                    e.exec = nullptr;
                }
            }
            entries.clear();
        }
    };

    UniversalGraphBucketCache universal_graph_buckets;
    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib,
              bool enable_spec = false,
              const strata::kernels::PleIoOptions& ple_io = strata::kernels::PleIoOptions{}) {
        const int clamped_ctx = std::max(ctx_len, 4);
        max_ctx = ((clamped_ctx + 3) / 4) * 4;
        const int alloc_n = enable_spec ? kMaxN : 1;
        check_hip(hipStreamCreate(&stream), "hipStreamCreate");
        check_hip(hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking), "hipStreamCreate2");
        check_hip(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "ev_fork");
        check_hip(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "ev_join");
        check_hip(hipEventCreateWithFlags(&ev_step_h2d, hipEventDisableTiming), "ev_step_h2d");

        // Reserve enough VRAM for GDN/QSA states + KV cache + prefill scratch (+ MTP if enabled).
        // Scales dynamically with both max_ctx and KV format (fp16=20, int8=11, k8v4=8 MiB/1K)
        // so 96K (int8) and 192K (k8v4) keep 100% of all 10,240 mix-s experts resident in VRAM.
        const bool use_kv_hybrid_res = kv_hybrid_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_HYBRID");
            return v && std::atoi(v) != 0;
        }();
        const int cur_kv_fmt = strata::q4lite::attn_kv_format();
        const uint64_t kv_mib_per_1k =
            use_kv_hybrid_res ? 2ULL :
            (cur_kv_fmt == strata::q4lite::kKvInt8) ? 11ULL :
            (cur_kv_fmt == strata::q4lite::kKvK8V4 || cur_kv_fmt == strata::q4lite::kKvQ4) ? 8ULL :
            20ULL;
        const uint64_t kv_res_mib = static_cast<uint64_t>(enable_spec ? (use_kv_hybrid_res ? 950 : 1200) : (use_kv_hybrid_res ? 500 : 700)) +
                                    static_cast<uint64_t>((max_ctx + 1023) / 1024) * kv_mib_per_1k;
        std::printf("KV FORMAT: %s (kv_mib_per_1k=%llu, kv_res_mib=%llu MiB, max_ctx=%d)\n",
                    strata::q4lite::attn_kv_format_name(cur_kv_fmt),
                    static_cast<unsigned long long>(kv_mib_per_1k),
                    static_cast<unsigned long long>(kv_res_mib),
                    max_ctx);
        model.load(mix_path, cap_mib, kv_res_mib);

        if (!ple_path.empty()) {
            std::string err;
            ple_table = std::make_unique<strata::kernels::PleTable>();
            if (!ple_table->open(ple_path, err, ple_io)) {
                std::fprintf(stderr, "ERROR: PleTable::open(%s): %s\n", ple_path.c_str(), err.c_str());
                std::exit(1);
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
        const size_t g_stride = ((g_sb + g_hb + 255) / 256) * 256;
        check_hip(hipMalloc(&d_gdn_state_buf, g_stride * 30), "gdn_states");
        check_hip(hipMemsetAsync(d_gdn_state_buf, 0, g_stride * 30, stream), "gdn_states memset");
        int g_idx = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (!model.layers()[l].is_qsa) {
                if (g_idx >= 30) { std::fprintf(stderr, "ERROR: GDN layer count exceeds 30\n"); std::exit(1); }
                uint8_t* base = d_gdn_state_buf + static_cast<size_t>(g_idx++) * g_stride;
                gdn_states[l].S = reinterpret_cast<float*>(base);
                gdn_states[l].hist = reinterpret_cast<float*>(base + g_sb);
                strata::q4lite::gdn_state_reset(gdn_shape, gdn_states[l], stream);
            }
        }
        const size_t g_scb = strata::q4lite::gdn_scratch_bytes(gdn_shape, alloc_n);
        check_hip(hipMalloc(&d_gdn_scratch_buf, g_scb), "gdn_scratch");
        strata::q4lite::gdn_scratch_assign(gdn_shape, alloc_n, d_gdn_scratch_buf, gdn_scratch);

        // Allocate QSA attention states (10 layers) and scratch
        const bool use_kv_hybrid = use_kv_hybrid_res;
        const bool use_kv_cold_q4 = kv_cold_q4_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_COLD_Q4");
            return v && std::atoi(v) != 0;
        }();
        if (use_kv_hybrid) {
            const int hot_fmt = strata::q4lite::attn_kv_format();
            const int cold_fmt = (use_kv_cold_q4 && hot_fmt == strata::q4lite::kKvK8V4)
                                     ? strata::q4lite::kKvQ4
                                     : hot_fmt;
            const size_t ext_sb = ((strata::q4lite::attn_state_bytes_ext(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, ext_sb * 10), "attn_states_ext");
            strata::q4lite::KvPoolSpec hot_specs[4], cold_specs[4];
            const int n_hot_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, hot_specs);
            size_t hot_layer_bytes = 0, hot_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_hot_pools; ++p) {
                hot_offs[p] = hot_layer_bytes;
                hot_layer_bytes += ((static_cast<size_t>(hot_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(cold_fmt);
            const int n_cold_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, cold_specs);
            size_t cold_layer_bytes = 0, cold_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_cold_pools; ++p) {
                cold_offs[p] = cold_layer_bytes;
                cold_layer_bytes += ((static_cast<size_t>(cold_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            // Determine how many QSA layers' KV pools fit in VRAM below OS safe cap (leaving reserve for scratch + prefill)
            int max_vram_layers = 0;
            if (kv_hybrid_vram_layers >= 0) {
                max_vram_layers = std::min(10, kv_hybrid_vram_layers);
            } else {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                    const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                    size_t safe_cap_mib = (cap_mib >= 4096 && cap_mib < 15360) ? static_cast<size_t>(cap_mib) : 15360;
                    if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                        const long long v = std::atoll(cap_env);
                        if (v >= 4096) safe_cap_mib = static_cast<size_t>(v);
                    }
                    const size_t a_scb_est = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
                    // Reserve decode scratch + prefill workspace + 640 MiB safety margin
                    const size_t reserve_b = a_scb_est + 640ULL * 1024ULL * 1024ULL;
                    const size_t cap_b = (safe_cap_mib >= (total_b >> 20)) ? total_b : (safe_cap_mib * 1024ULL * 1024ULL);
                    const size_t avail_b = (cap_b > used_b && (cap_b - used_b) > reserve_b) ? (cap_b - used_b - reserve_b) : 0;
                    if (hot_layer_bytes > 0) {
                        max_vram_layers = static_cast<int>(std::min<size_t>(10, avail_b / hot_layer_bytes));
                    }
                }
            }
            int a_idx = 0;
            int n_vram = 0, n_ram = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    if (a_idx >= 10) { std::fprintf(stderr, "ERROR: QSA layer count exceeds 10\n"); std::exit(1); }
                    uint8_t* ext_base = d_attn_state_buf + static_cast<size_t>(a_idx) * ext_sb;
                    uint8_t* kv_base_dev = nullptr;
                    const bool is_vram = (a_idx < max_vram_layers);
                    const int layer_fmt = is_vram ? hot_fmt : cold_fmt;
                    const int n_pools = is_vram ? n_hot_pools : n_cold_pools;
                    const size_t* offs = is_vram ? hot_offs : cold_offs;
                    if (is_vram) {
                        check_hip(hipMalloc(&kv_base_dev, hot_layer_bytes), "hybrid kv vram");
                        d_kv_vram_bufs.push_back(kv_base_dev);
                        ++n_vram;
                    } else {
                        uint8_t* h_ptr = nullptr;
                        check_hip(hipHostMalloc(&h_ptr, cold_layer_bytes, hipHostMallocMapped), "hybrid kv pinned ram");
                        std::memset(h_ptr, 0, cold_layer_bytes);
                        void* d_ptr = nullptr;
                        check_hip(hipHostGetDevicePointer(&d_ptr, h_ptr, 0), "hybrid kv devptr");
                        kv_base_dev = static_cast<uint8_t*>(d_ptr);
                        h_kv_pinned_bufs.push_back(h_ptr);
                        ++n_ram;
                    }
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
        auto alloc_f = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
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
        if (enable_spec) {
            alloc_f(&d_down_tmp, N * kTopK * kD, "d_down_tmp");
            check_hip(hipMalloc(&d_dedup_plan, sizeof(strata::kernels::Mix1DedupPlan)), "d_dedup_plan");
            const char* env_dedup = std::getenv("STRATA_MIX_DEDUP_MOE");
            use_dedup_moe = !(env_dedup && std::atoi(env_dedup) == 0);
        }
        // Wave 13a: parse fusion flags unconditionally so prefill_chunks() and N=1 decode
        // honor STRATA_MIX_PF_FUSE / STRATA_MIX_FUSE_DENSE_PROJ / STRATA_MIX_MICRO_FUSE
        // even when speculative decoding is disabled.
        {
            const char* env_fuse_dense = std::getenv("STRATA_MIX_FUSE_DENSE_PROJ");
            use_fuse_dense_proj = !(env_fuse_dense && std::atoi(env_fuse_dense) == 0);
            const char* env_micro = std::getenv("STRATA_MIX_MICRO_FUSE");
            use_micro_fuse = !(env_micro && std::atoi(env_micro) == 0);
            const char* env_pf = std::getenv("STRATA_MIX_PF_FUSE");
            use_pf_fuse = !(env_pf && std::atoi(env_pf) == 0);
        }
        alloc_f(&d_sh_g, N * kIShared, "d_sh_g");
        alloc_f(&d_sh_u, N * kIShared, "d_sh_u");
        alloc_f(&d_sh_a, N * kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, N * kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, N * kD, "d_sh_y");
        alloc_f(&d_logits, N * kV, "d_logits");
        if (!d_argmax) check_hip(hipMalloc(&d_argmax, N * sizeof(int)), "d_argmax");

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

        check_hip(hipHostMalloc(&h_embed_pinned, N * kD * sizeof(float)), "h_embed_pinned");
        check_hip(hipHostMalloc(&h_ple_pinned, N * kPleDim * sizeof(float)), "h_ple_pinned");
        if (!h_argmax_pinned) check_hip(hipHostMalloc(&h_argmax_pinned, N * sizeof(int)), "h_argmax_pinned");
        check_hip(hipStreamSynchronize(stream), "init sync");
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

    bool load_lora(const std::string& lhl_path, float user_scale, std::string& err) {
        auto free_lora_state = [&]() {
            if (d_lora_A) { (void) hipFree(d_lora_A); d_lora_A = nullptr; }
            if (d_lora_B) { (void) hipFree(d_lora_B); d_lora_B = nullptr; }
            if (d_lora_z) { (void) hipFree(d_lora_z); d_lora_z = nullptr; }
            if (d_layer_lora_z) { (void) hipFree(d_layer_lora_z); d_layer_lora_z = nullptr; }
            if (d_layer_lora_z2) { (void) hipFree(d_layer_lora_z2); d_layer_lora_z2 = nullptr; }
            for (auto& ll : layer_loras) {
                if (ll.attn_A) { (void) hipFree(ll.attn_A); ll.attn_A = nullptr; }
                if (ll.attn_B) { (void) hipFree(ll.attn_B); ll.attn_B = nullptr; }
                if (ll.sh_A) { (void) hipFree(ll.sh_A); ll.sh_A = nullptr; }
                if (ll.sh_B) { (void) hipFree(ll.sh_B); ll.sh_B = nullptr; }
                if (ll.moe_A) { (void) hipFree(ll.moe_A); ll.moe_A = nullptr; }
                if (ll.moe_B) { (void) hipFree(ll.moe_B); ll.moe_B = nullptr; }
                ll.attn_r = ll.sh_r = ll.moe_r = 0;
            }
            layer_loras.clear();
            lora_rank = 0;
            lora_eff_scale = 0.0f;
            layer_lora_scale = 0.0f;
            has_layer_lora = false;
            lora_mib = 0.0;
        };
        if (strata::mix::GgufLoraHost::is_gguf_file(lhl_path)) {
            strata::mix::GgufLoraHost g;
            if (!g.load_from_file(lhl_path, kLayers, err)) return false;
            free_lora_state();
            size_t total_bytes = 0;
            auto upload_u16 = [&](const std::vector<uint16_t>& v, uint16_t*& dst, const char* tag) {
                if (v.empty()) return;
                const size_t nb = v.size() * sizeof(uint16_t);
                check_hip(hipMalloc(&dst, nb), tag);
                check_hip(hipMemcpyAsync(dst, v.data(), nb, hipMemcpyHostToDevice, stream), tag);
                total_bytes += nb;
            };
            auto validate_and_resolve_pair = [&](const strata::mix::GgufLoraPairHost& pair,
                                                 int exp_k_in, int exp_n_out, int exp_n_exp,
                                                 std::vector<uint16_t>& a_tmp, std::vector<uint16_t>& b_tmp,
                                                 const std::vector<uint16_t>*& a_ptr_out,
                                                 const std::vector<uint16_t>*& b_ptr_out,
                                                 const char* label) -> bool {
                a_ptr_out = nullptr;
                b_ptr_out = nullptr;
                if (!pair.valid()) return true;
                if (pair.k_in != exp_k_in || pair.n_out != exp_n_out || pair.n_exp != exp_n_exp) {
                    err = std::string("gguf lora shape mismatch for ") + label +
                          ": expected (k_in=" + std::to_string(exp_k_in) +
                          ", n_out=" + std::to_string(exp_n_out) +
                          ", n_exp=" + std::to_string(exp_n_exp) + "), got (" +
                          std::to_string(pair.k_in) + ", " + std::to_string(pair.n_out) +
                          ", " + std::to_string(pair.n_exp) + ")";
                    return false;
                }
                const size_t slices = static_cast<size_t>(exp_n_exp > 0 ? exp_n_exp : 1);
                const size_t a_elems = slices * static_cast<size_t>(pair.rank) * static_cast<size_t>(pair.k_in);
                const size_t b_elems = slices * static_cast<size_t>(pair.n_out) * static_cast<size_t>(pair.rank);
                if (!pair.a_f16.empty() && !pair.b_f16.empty()) {
                    if (pair.a_f16.size() != a_elems || pair.b_f16.size() != b_elems) {
                        err = std::string("gguf lora FP16 tensor size mismatch for ") + label;
                        return false;
                    }
                    a_ptr_out = &pair.a_f16;
                    b_ptr_out = &pair.b_f16;
                    return true;
                }
                if (pair.is_q8_0 && !pair.a_q8.empty() && !pair.b_q8.empty()) {
                    if ((a_elems % 32u) != 0u || (b_elems % 32u) != 0u ||
                        pair.a_q8.size() != (a_elems / 32u) * 34u ||
                        pair.b_q8.size() != (b_elems / 32u) * 34u) {
                        err = std::string("gguf lora Q8_0 tensor byte size mismatch for ") + label;
                        return false;
                    }
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(pair.a_q8, a_elems, a_tmp);
                    strata::mix::GgufLoraPairHost::dequant_q8_0_to_f16(pair.b_q8, b_elems, b_tmp);
                    a_ptr_out = &a_tmp;
                    b_ptr_out = &b_tmp;
                    return true;
                }
                err = std::string("gguf lora missing payload for ") + label;
                return false;
            };
            std::vector<uint16_t> tmp_a, tmp_b;
            const std::vector<uint16_t>* a_vec = nullptr;
            const std::vector<uint16_t>* b_vec = nullptr;
            if (!validate_and_resolve_pair(g.lm_head, kD, kV, 0, tmp_a, tmp_b, a_vec, b_vec, "lm_head")) {
                free_lora_state();
                return false;
            }
            if (a_vec != nullptr && b_vec != nullptr) {
                upload_u16(*a_vec, d_lora_A, "gguf lm_head A");
                upload_u16(*b_vec, d_lora_B, "gguf lm_head B");
                const size_t z_bytes = static_cast<size_t>(kMaxN) * g.lm_head.rank * sizeof(float);
                check_hip(hipMalloc(&d_lora_z, z_bytes), "gguf lm_head z");
                total_bytes += z_bytes;
                lora_rank = g.lm_head.rank;
                lora_eff_scale = (g.alpha_default > 0.0f) ? (user_scale * g.alpha_default / static_cast<float>(g.lm_head.rank)) : user_scale;
            }
            layer_loras.assign(static_cast<size_t>(kLayers), LayerLoraGpu{});
            int n_active_layers = 0;
            int max_layer_rank = 512;
            for (int il = 0; il < kLayers; ++il) {
                const auto& src = g.layers[il];
                auto& dst = layer_loras[il];
                bool any = false;
                if (!validate_and_resolve_pair(src.attn_out, 4096, kD, 0, tmp_a, tmp_b, a_vec, b_vec, "attn_out")) {
                    free_lora_state();
                    return false;
                }
                if (a_vec != nullptr && b_vec != nullptr) {
                    upload_u16(*a_vec, dst.attn_A, "gguf attn A");
                    upload_u16(*b_vec, dst.attn_B, "gguf attn B");
                    dst.attn_r = src.attn_out.rank;
                    max_layer_rank = std::max(max_layer_rank, dst.attn_r);
                    any = true;
                }
                if (!validate_and_resolve_pair(src.sh_down, kIShared, kD, 0, tmp_a, tmp_b, a_vec, b_vec, "sh_down")) {
                    free_lora_state();
                    return false;
                }
                if (a_vec != nullptr && b_vec != nullptr) {
                    upload_u16(*a_vec, dst.sh_A, "gguf sh A");
                    upload_u16(*b_vec, dst.sh_B, "gguf sh B");
                    dst.sh_r = src.sh_down.rank;
                    max_layer_rank = std::max(max_layer_rank, dst.sh_r);
                    any = true;
                }
                if (!validate_and_resolve_pair(src.moe_down, kIMoe, kD, kNExp, tmp_a, tmp_b, a_vec, b_vec, "moe_down")) {
                    free_lora_state();
                    return false;
                }
                if (a_vec != nullptr && b_vec != nullptr) {
                    upload_u16(*a_vec, dst.moe_A, "gguf moe A");
                    upload_u16(*b_vec, dst.moe_B, "gguf moe B");
                    dst.moe_r = src.moe_down.rank;
                    max_layer_rank = std::max(max_layer_rank, dst.moe_r);
                    any = true;
                }
                if (any) ++n_active_layers;
            }
            if (n_active_layers > 0) {
                const size_t lz_bytes = static_cast<size_t>(kMaxN) * static_cast<size_t>(max_layer_rank) * sizeof(float);
                check_hip(hipMalloc(&d_layer_lora_z, lz_bytes), "d_layer_lora_z");
                check_hip(hipMalloc(&d_layer_lora_z2, lz_bytes), "d_layer_lora_z2");
                total_bytes += 2 * lz_bytes;
                layer_lora_scale = user_scale;
                has_layer_lora = true;
            }
            check_hip(hipStreamSynchronize(stream), "gguf lora h2d sync");
            invalidate_graphs();
            universal_graph_buckets.invalidate(stream);
            lora_mib = static_cast<double>(total_bytes) / 1048576.0;
            std::fprintf(stderr, "GGUF LORA LOADED: %s (layers=%d, lm_head_r=%d, %.2f MiB FP16 VRAM, scale=%.3f)\n",
                         lhl_path.c_str(), n_active_layers, lora_rank, lora_mib, user_scale);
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
        std::vector<uint16_t> a_f16, b_f16;
        const uint16_t* a_ptr = nullptr;
        const uint16_t* b_ptr = nullptr;
        if (lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16) {
            a_ptr = lora.a_f16.data();
            b_ptr = lora.b_f16.data();
        } else {
            a_f16.resize(lora.a_f32.size());
            b_f16.resize(lora.b_f32.size());
            for (size_t i = 0; i < lora.a_f32.size(); ++i) a_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.a_f32[i]);
            for (size_t i = 0; i < lora.b_f32.size(); ++i) b_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.b_f32[i]);
            a_ptr = a_f16.data();
            b_ptr = b_f16.data();
        }
        free_lora_state();
        const size_t a_bytes = static_cast<size_t>(lora.rank) * kD * sizeof(uint16_t);
        const size_t b_bytes = static_cast<size_t>(kV) * lora.rank * sizeof(uint16_t);
        const size_t z_bytes = static_cast<size_t>(kMaxN) * lora.rank * sizeof(float);
        check_hip(hipMalloc(&d_lora_A, a_bytes), "d_lora_A");
        check_hip(hipMalloc(&d_lora_B, b_bytes), "d_lora_B");
        check_hip(hipMalloc(&d_lora_z, z_bytes), "d_lora_z");
        check_hip(hipMemcpyAsync(d_lora_A, a_ptr, a_bytes, hipMemcpyHostToDevice, stream), "lora A h2d");
        check_hip(hipMemcpyAsync(d_lora_B, b_ptr, b_bytes, hipMemcpyHostToDevice, stream), "lora B h2d");
        check_hip(hipStreamSynchronize(stream), "lora h2d sync");
        invalidate_graphs();
        universal_graph_buckets.invalidate(stream);
        lora_rank = static_cast<int>(lora.rank);
        lora_eff_scale = lora.effective_scale(user_scale);
        lora_mib = static_cast<double>(a_bytes + b_bytes + z_bytes) / 1048576.0;
        return true;
    }

