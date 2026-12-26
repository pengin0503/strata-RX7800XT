// engine/src/core/session_token_graph.inl - split-stage replay profiling and whole-token graph runner
// Included inside `namespace strata::core` by session.cpp.

namespace {

inline bool token_graph_ascii_iequals_n(const char* a, size_t n, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    for (size_t i = 0; i < n; ++i) {
        if (b[i] == '\0') return false;
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return b[n] == '\0';
}

inline int token_graph_parse_nonneg_int(const char* raw, int default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    if (*raw == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || errno == ERANGE || v < 0L) return default_val;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return default_val;
    if (v > 2147483647L) return 2147483647;
    return static_cast<int>(v);
}

inline int token_graph_flush_us_env() noexcept {
    static const int cached = token_graph_parse_nonneg_int(std::getenv("STRATA_TG_FLUSH_US"), 2000);
    return cached;
}

inline bool token_graph_strict_fence_env() noexcept {
    return ::strata::platform::env_bool("STRATA_VERIFY_STRICT_FENCE", false);
}

inline cudaError_t token_graph_sync_stream(cudaStream_t cs) noexcept {
    const cudaError_t q = cudaStreamQuery(cs);
    return (q == cudaErrorNotReady) ? cudaStreamSynchronize(cs) : q;
}

inline void token_graph_set_err_cuda(std::string& err, const char* prefix, cudaError_t e) {
    err.assign(prefix);
    err.append(cudaGetErrorString(e));
}

inline void token_graph_append_i64(std::string& out, int64_t v) {
    char buf[32];
    char* ptr = buf + sizeof(buf);
    uint64_t u = (v < 0) ? (0ULL - static_cast<uint64_t>(v)) : static_cast<uint64_t>(v);
    do {
        *--ptr = static_cast<char>('0' + (u % 10u));
        u /= 10u;
    } while (u != 0u);
    if (v < 0) *--ptr = '-';
    out.append(ptr, static_cast<size_t>((buf + sizeof(buf)) - ptr));
}

// Fast single-step 64-bit fold for dual-lane ILP in state fingerprinting,
// paired with a full SplitMix64 avalanche finalizer at the end.
inline uint64_t token_graph_fold64(uint64_t h, uint64_t v) noexcept {
    h ^= v + 0x9e3779b97f4a7c15ULL;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 31u);
    return h;
}

inline uint64_t token_graph_finalize64(uint64_t h) noexcept {
    h ^= (h >> 30u);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27u);
    h *= 0x94d049bb133111ebULL;
    h ^= (h >> 31u);
    return h;
}

// Fingerprint all device/host state pointers baked into a captured TokenGraph
// so KV-grow reallocations, state arena moves, or doorbell/residency changes
// trigger clean invalidation & non-graph fallback instead of stale replay.
inline uint64_t token_graph_state_signature(const SessionState& s, const float* y_miss_host) noexcept {
    uint64_t h0 = 0xcbf29ce484222325ULL;
    uint64_t h1 = 0x517cc1b727220a95ULL;
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(y_miss_host));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.gdn_state));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.qsa_states));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.qsa_state_arena));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.qsa_buf_arena));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.moe_arena));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.block_arena));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.block.R));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.block.mixed));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.moe.ids));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.ple_hist));
    h1 = token_graph_fold64(h1, static_cast<uint64_t>(s.ple.ready() ? 1u : 0u));
    h0 = token_graph_fold64(h0, static_cast<uint64_t>(s.max_cells));
    h1 = token_graph_fold64(h1, static_cast<uint64_t>(s.k));
    h0 = token_graph_fold64(h0, static_cast<uint64_t>(s.qsa_alloc));
    // Fingerprint per-QSA-layer KV pool pointers and capacities so elastic KV-grow reallocations
    // (which mutate QsaState fields in-place without moving s.qsa_states) always invalidate stale graphs.
    const QsaState* const qsa_states = s.qsa_states;
    const int64_t n_qsa = s.qsa_alloc;
    h0 = token_graph_fold64(h0, static_cast<uint64_t>(s.qsa_ord0));
    if (qsa_states != nullptr && n_qsa > 0 && s.qsa_ord0 >= 0) {
        for (int64_t i = 0; i < n_qsa; ++i) {
            const QsaState& q = qsa_states[static_cast<size_t>(s.qsa_ord0 + i)];
            h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(q.k_pool));
            h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(q.v_pool));
            h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(q.k_q));
            h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(q.v_q));
            h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(q.k_scale));
            h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(q.v_scale));
            h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(q.k_q4));
            h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(q.v_q4));
            h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(q.page_table));
            h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(q.idx_pooled));
            h0 = token_graph_fold64(h0, static_cast<uint64_t>(q.max_cells));
            h1 = token_graph_fold64(h1, static_cast<uint64_t>(q.n_pages));
            h0 = token_graph_fold64(h0, static_cast<uint64_t>(q.n_slots));
            const uint64_t kv_flags =
                (static_cast<uint64_t>(static_cast<uint32_t>(q.kv_mode)) << 8u) |
                (q.kv_int8 ? 1ULL : 0ULL) | (q.kv_q4 ? 2ULL : 0ULL) |
                (q.kv_hybrid ? 4ULL : 0ULL) | (q.kv_rot ? 8ULL : 0ULL);
            h1 = token_graph_fold64(h1, kv_flags);
        }
    }
    if (s.db != nullptr) {
        h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.db->d_flag));
        h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.db->d_seq));
        h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.db->d_x_f));
        h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(s.db->d_ids));
        h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(s.db->d_weights));
    }
    return token_graph_finalize64(h0 ^ token_graph_fold64(h1, 0x94d049bb133111ebULL));
}

inline uint64_t token_graph_hits_signature(const TokenHits* hits) noexcept {
    if (hits == nullptr) return 0u;
    uint64_t h0 = 0x9e3779b97f4a7c15ULL;
    uint64_t h1 = 0xbf58476d1ce4e5b9ULL;
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->d_res));
    h1 = token_graph_fold64(h1, static_cast<uint64_t>(hits->n_expert));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->cache_base));
    h1 = token_graph_fold64(h1, static_cast<uint64_t>(hits->blob));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->d_slot));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(hits->d_dst));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->d_count));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(hits->x_q8));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->x_scale));
    h1 = token_graph_fold64(h1, reinterpret_cast<uintptr_t>(hits->scratch));
    h0 = token_graph_fold64(h0, reinterpret_cast<uintptr_t>(hits->hit_out));
    return token_graph_finalize64(h0 ^ token_graph_fold64(h1, 0x94d049bb133111ebULL));
}

struct TokenGraphMetaEntry {
    const TokenGraph* tg = nullptr;
    cudaGraphExec_t exec = nullptr;
    uint64_t state_sig = 0u;
    const void* parts_dev = nullptr;
    uint64_t hits_sig = 0u;
    int flush_us = 2000;
    bool strict_fence = false;
};

struct TokenGraphStatsSnapshot {
    uint64_t captures = 0u;
    uint64_t recaptures = 0u;
    uint64_t reuses = 0u;
    uint64_t replays = 0u;
    uint64_t invalidations = 0u;
    uint64_t hip_blocked = 0u;
};

struct TokenGraphMetaStore {
    std::atomic_flag lock = ATOMIC_FLAG_INIT;
    std::vector<TokenGraphMetaEntry> entries;
    std::atomic<uint64_t> captures{0u};
    std::atomic<uint64_t> recaptures{0u};
    std::atomic<uint64_t> reuses{0u};
    std::atomic<uint64_t> replays{0u};
    std::atomic<uint64_t> invalidations{0u};
    std::atomic<uint64_t> hip_blocked{0u};

    void acquire() noexcept {
        while (lock.test_and_set(std::memory_order_acquire)) {
            STRATA_SPIN_PAUSE();
        }
    }
    void release() noexcept {
        lock.clear(std::memory_order_release);
    }

    struct Guard {
        TokenGraphMetaStore& s;
        explicit Guard(TokenGraphMetaStore& store) noexcept : s(store) { s.acquire(); }
        ~Guard() { s.release(); }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
    };

    void note_capture(bool is_recapture) noexcept {
        captures.fetch_add(1u, std::memory_order_relaxed);
        if (is_recapture) {
            recaptures.fetch_add(1u, std::memory_order_relaxed);
        }
    }
    void note_reuse() noexcept { reuses.fetch_add(1u, std::memory_order_relaxed); }
    void note_replay() noexcept { replays.fetch_add(1u, std::memory_order_relaxed); }
    void note_invalidation() noexcept { invalidations.fetch_add(1u, std::memory_order_relaxed); }
    void note_hip_blocked() noexcept { hip_blocked.fetch_add(1u, std::memory_order_relaxed); }

    TokenGraphStatsSnapshot snapshot() const noexcept {
        return TokenGraphStatsSnapshot{
            captures.load(std::memory_order_relaxed),
            recaptures.load(std::memory_order_relaxed),
            reuses.load(std::memory_order_relaxed),
            replays.load(std::memory_order_relaxed),
            invalidations.load(std::memory_order_relaxed),
            hip_blocked.load(std::memory_order_relaxed),
        };
    }

    void record(const TokenGraph* tg, uint64_t sig, const void* parts_dev, const TokenHits* hits) {
        const uint64_t hsig = token_graph_hits_signature(hits);
        const cudaGraphExec_t ex = tg ? tg->exec : nullptr;
        const int flush_us = token_graph_flush_us_env();
        const bool strict_fence = token_graph_strict_fence_env();
        Guard g(*this);
        for (auto& e : entries) {
            if (e.tg == tg) {
                e.exec = ex;
                e.state_sig = sig;
                e.parts_dev = parts_dev;
                e.hits_sig = hsig;
                e.flush_us = flush_us;
                e.strict_fence = strict_fence;
                return;
            }
        }
        entries.push_back(TokenGraphMetaEntry{tg, ex, sig, parts_dev, hsig, flush_us, strict_fence});
    }

    bool matches_capture(const TokenGraph* tg, uint64_t sig, const void* parts_dev, const TokenHits* hits) noexcept {
        const uint64_t hsig = token_graph_hits_signature(hits);
        const cudaGraphExec_t ex = tg ? tg->exec : nullptr;
        Guard g(*this);
        for (const auto& e : entries) {
            if (e.tg == tg) {
                return (e.exec == ex && e.state_sig == sig &&
                        e.parts_dev == parts_dev && e.hits_sig == hsig);
            }
        }
        return false;
    }

    struct RuntimeEnvCache {
        const TokenGraph* tg = nullptr;
        int flush_us = 2000;
        bool strict_fence = false;
    };

    static RuntimeEnvCache& tls_runtime_env() noexcept {
        thread_local RuntimeEnvCache cache{};
        return cache;
    }

    bool matches_runtime(const TokenGraph* tg, uint64_t sig) noexcept {
        const cudaGraphExec_t ex = tg ? tg->exec : nullptr;
        auto& cache = tls_runtime_env();
        {
            Guard g(*this);
            for (const auto& e : entries) {
                if (e.tg == tg) {
                    if (e.exec == ex && e.state_sig == sig) {
                        cache.tg = tg;
                        cache.flush_us = e.flush_us;
                        cache.strict_fence = e.strict_fence;
                        return true;
                    }
                    return false;
                }
            }
        }
        // Legacy caller that populated TokenGraph externally
        cache.tg = tg;
        cache.flush_us = token_graph_flush_us_env();
        cache.strict_fence = token_graph_strict_fence_env();
        return true;
    }

    void last_runtime_env(int& out_flush_us, bool& out_strict_fence) const noexcept {
        const auto& cache = tls_runtime_env();
        out_flush_us = cache.flush_us;
        out_strict_fence = cache.strict_fence;
    }

    void erase(const TokenGraph* tg) noexcept {
        Guard g(*this);
        for (size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].tg == tg) {
                entries[i] = entries.back();
                entries.pop_back();
                break;
            }
        }
    }
};

inline TokenGraphMetaStore& token_graph_meta_store() {
    static TokenGraphMetaStore store;
    return store;
}

// Dynamic std::getenv guard for STRATA_HIP_GRAPH (never static-const cached,
// never presence-only: 0/false/off/no disables cleanly with non-graph fallback).
inline bool token_graph_hip_blocked(std::string& err) {
#if (defined(_WIN32) && defined(STRATA_USE_HIP)) || (defined(_WIN32) && defined(__HIP_PLATFORM_AMD__))
    token_graph_meta_store().note_hip_blocked();
    err.assign("session_token_graph: HIP graphs disabled on Windows 11 ROCm 10 (STRATA_HIP_GRAPH=0)");
    return true;
#elif defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    const char* raw = std::getenv("STRATA_HIP_GRAPH");
    if (raw != nullptr) {
        while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
        size_t len = std::strlen(raw);
        while (len > 0u && (raw[len - 1u] == ' ' || raw[len - 1u] == '\t' ||
                            raw[len - 1u] == '\r' || raw[len - 1u] == '\n')) {
            --len;
        }
        if (len > 0u &&
            (token_graph_ascii_iequals_n(raw, len, "0") ||
             token_graph_ascii_iequals_n(raw, len, "false") ||
             token_graph_ascii_iequals_n(raw, len, "off") ||
             token_graph_ascii_iequals_n(raw, len, "no"))) {
            token_graph_meta_store().note_hip_blocked();
            err.assign("session_token_graph: HIP graphs disabled by STRATA_HIP_GRAPH; falling back to eager");
            return true;
        }
    }
    return false;
#else
    (void) err;
    return false;
#endif
}

}  // namespace

bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err) {
    if (token_graph_hip_blocked(err)) return false;
    if (!gr.split_captured || gr.preA == nullptr || gr.preB == nullptr || gr.posts == nullptr) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    if (g.n_layers <= 0) {
        err = "session_replay_stages: invalid layer count";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);

    // Four events PER LAYER rather than four reused ones: reusing them would need a synchronisation after
    // every layer to read them before the next launch overwrote them, and a per-layer sync would report the
    // serialised time rather than the graph's.
    const int64_t n = g.n_layers;
    if (n > (std::numeric_limits<int64_t>::max)() / 4) { err = "session_replay_stages: too many layers"; return false; }
    EventGuard events((size_t) (n * 4));
    if (!events.create_all()) { err = "session_replay_stages: event create"; return false; }
    auto& ev = events.ev;

    for (int64_t l = 0; l < n; ++l) {
        if (cudaEventRecord(ev[(size_t) (l * 4 + 0)], cs) != cudaSuccess) { err = "stages: event record"; return false; }
        if (cudaGraphLaunch(gr.preA[l], cs) != cudaSuccess) { err = "stages: preA"; return false; }
        if (cudaEventRecord(ev[(size_t) (l * 4 + 1)], cs) != cudaSuccess) { err = "stages: event record"; return false; }
        if (cudaGraphLaunch(gr.preB[l], cs) != cudaSuccess) { err = "stages: preB"; return false; }
        if (cudaEventRecord(ev[(size_t) (l * 4 + 2)], cs) != cudaSuccess) { err = "stages: event record"; return false; }
        if (cudaGraphLaunch(gr.posts[l], cs) != cudaSuccess) { err = "stages: post"; return false; }
        if (cudaEventRecord(ev[(size_t) (l * 4 + 3)], cs) != cudaSuccess) { err = "stages: event record"; return false; }
    }
    if (token_graph_sync_stream(cs) != cudaSuccess) { err = "stages: final sync"; return false; }

    mixer_per_layer.assign((size_t) n, 0.0);
    ms_ffn = 0; ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0;
        if (cudaEventElapsedTime(&a, ev[(size_t) (l * 4 + 0)], ev[(size_t) (l * 4 + 1)]) != cudaSuccess ||
            cudaEventElapsedTime(&b, ev[(size_t) (l * 4 + 1)], ev[(size_t) (l * 4 + 2)]) != cudaSuccess ||
            cudaEventElapsedTime(&c, ev[(size_t) (l * 4 + 2)], ev[(size_t) (l * 4 + 3)]) != cudaSuccess) {
            err = "session_replay_stages: event elapsed time failed";
            return false;
        }
        mixer_per_layer[(size_t) l] = (double) a;
        ms_ffn += b; ms_post += c;
    }
    return true;
}

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                           SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post,
                           std::string& err) {
    thread_local std::vector<double> per;
    per.clear();
    if (!session_replay_stages_per_layer(g, pos, pos_base, s, gr, stream, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, void* stream, int k, double& ms, std::string& err) {
    if (token_graph_hip_blocked(err)) return false;
    if (k < 1 || k > 5) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    if (!gr.split_captured || gr.preP[k - 1] == nullptr) {
        err = "session_replay_stage_sweep: not captured with the split";
        return false;
    }
    if (g.n_layers <= 0) { err = "session_replay_stage_sweep: invalid layer count"; return false; }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);

    EventGuard events(2);
    if (!events.create_all()) {
        err = "session_replay_stage_sweep: event create";
        return false;
    }
    if (cudaEventRecord(events.ev[0], cs) != cudaSuccess) { err = "session_replay_stage_sweep: event record"; return false; }
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const cudaError_t e = cudaGraphLaunch(gr.preP[k - 1][l], cs);
        if (e != cudaSuccess) {
            token_graph_set_err_cuda(err, "session_replay_stage_sweep: launch: ", e);
            return false;
        }
    }
    if (cudaEventRecord(events.ev[1], cs) != cudaSuccess) { err = "session_replay_stage_sweep: event record"; return false; }
    if (token_graph_sync_stream(cs) != cudaSuccess) {
        err = "session_replay_stage_sweep: sync";
        return false;
    }
    float v = 0;
    if (cudaEventElapsedTime(&v, events.ev[0], events.ev[1]) != cudaSuccess) {
        err = "session_replay_stage_sweep: event elapsed time failed";
        return false;
    }
    ms = (double) v;
    return true;
}

bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, void* stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err) {
    if (token_graph_hip_blocked(err)) return false;
    if (!gr.split_captured || gr.execs == nullptr ||
        gr.preP[0] == nullptr || gr.preP[1] == nullptr || gr.preP[2] == nullptr || gr.preP[3] == nullptr) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    if (g.n_layers <= 0 || g.hc <= 0 || g.n_embd <= 0 ||
        (size_t) g.hc > (static_cast<size_t>(-1) / sizeof(float)) / (size_t) g.n_embd) {
        err = "session_replay_stage_prefixes: invalid model geometry";
        return false;
    }
    cudaStream_t cs = (cudaStream_t) stream;
    stage_token(g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_floats = (size_t) g.hc * (size_t) g.n_embd;

    float* saved = nullptr;
    if (cudaMalloc((void**) &saved, r_floats * sizeof(float)) != cudaSuccess) {
        err = "session_replay_stage_prefixes: could not save the residual";
        return false;
    }
    struct DevFree {
        float* p;
        cudaStream_t s;
        bool synced = false;
        ~DevFree() {
            if (!synced) (void) token_graph_sync_stream(s);
            if (p != nullptr) (void) cudaFree(p);
        }
    } dev_free{saved, cs, false};
    if (n > (std::numeric_limits<int64_t>::max)() / 6) {
        err = "session_replay_stage_prefixes: too many layers";
        return false;
    }
    EventGuard events((size_t) (n * 6));
    if (!events.create_all()) {
        err = "session_replay_stage_prefixes: event create";
        return false;
    }
    auto& ev = events.ev;

    double t[5] = {0, 0, 0, 0, 0};
    mixer_per_layer.assign((size_t) n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        // The residual as this layer receives it, before any prefix has advanced it.
        if (cudaMemcpyAsync(saved, s.block.R, r_floats * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            err = "session_replay_stage_prefixes: save residual failed";
            return false;
        }
        for (int k = 1; k <= 5; ++k) {
            if (k > 1 && cudaMemcpyAsync(s.block.R, saved, r_floats * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "session_replay_stage_prefixes: restore residual failed";
                return false;
            }
            if (cudaEventRecord(ev[(size_t) (l * 6 + k - 1)], cs) != cudaSuccess) {
                err = "session_replay_stage_prefixes: event record failed";
                return false;
            }
            const cudaGraphExec_t ge = (k == 5) ? gr.execs[l] : gr.preP[k - 1][l];
            const cudaError_t e = cudaGraphLaunch(ge, cs);
            if (e != cudaSuccess) {
                err.assign("session_replay_stage_prefixes: launch prefix ");
                token_graph_append_i64(err, k);
                err.append(": ");
                err.append(cudaGetErrorString(e));
                return false;
            }
        }
        if (cudaEventRecord(ev[(size_t) (l * 6 + 5)], cs) != cudaSuccess) {
            err = "session_replay_stage_prefixes: event record failed";
            return false;
        }
    }
    if (token_graph_sync_stream(cs) != cudaSuccess) { err = "prefixes: final sync"; return false; }
    dev_free.synced = true;

    float t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0, d = 0, e = 0;
        if (cudaEventElapsedTime(&a, ev[(size_t) (l * 6 + 0)], ev[(size_t) (l * 6 + 1)]) != cudaSuccess ||
            cudaEventElapsedTime(&b, ev[(size_t) (l * 6 + 1)], ev[(size_t) (l * 6 + 2)]) != cudaSuccess ||
            cudaEventElapsedTime(&c, ev[(size_t) (l * 6 + 2)], ev[(size_t) (l * 6 + 3)]) != cudaSuccess ||
            cudaEventElapsedTime(&d, ev[(size_t) (l * 6 + 3)], ev[(size_t) (l * 6 + 4)]) != cudaSuccess ||
            cudaEventElapsedTime(&e, ev[(size_t) (l * 6 + 4)], ev[(size_t) (l * 6 + 5)]) != cudaSuccess) {
            err = "session_replay_stage_prefixes: event elapsed time failed";
            return false;
        }
        t1 += a; t2 += b; t3 += c; t4 += d; t5 += e;
        mixer_per_layer[(size_t) l] = (double) c;   // prefix 3 IS the mixer: stages 0..2
    }
    t[0] = t1;
    t[1] = t2 - t1;
    t[2] = t3 - t2;
    t[3] = t4 - t3;
    t[4] = t5 - t4;
    stage_ms.assign(t, t + 5);
    return true;
}


bool session_capture_token(const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err,
                           const TokenHits* hits) {
    if (token_graph_hip_blocked(err)) return false;
    if (hits != nullptr && !hits->on()) { err = "session_capture_token: incomplete hit configuration"; return false; }
    if (s.db == nullptr || s.db->d_flag == nullptr || s.db->d_seq == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    const uint64_t cur_sig = token_graph_state_signature(s, y_miss_host);
    bool was_recapture = false;
    if (tg.captured) {
        // Reuse existing captured graph only if all baked-in state/residency/parts pointers match;
        // otherwise safely invalidate and recapture so stale pointers are never replayed.
        if (tg.n_layers == g.n_layers && tg.y_src == y_miss_host && tg.parts_bytes == parts_bytes &&
            token_graph_meta_store().matches_capture(&tg, cur_sig, parts_dev, hits)) {
            token_graph_meta_store().note_reuse();
            return true;
        }
        was_recapture = true;
        token_graph_meta_store().note_invalidation();
        token_graph_free(tg);
    }
    // This graph records every layer, not a pipeline stage. session_init
    // allocates by global ordinal, but only the owned states are initialized.
    const int64_t nqsa = g.qsa_interval > 0 ? g.n_qsa_layers() : 0;
    if (g.n_layers <= 0 || nqsa <= 0 || !s.qsa_states || s.qsa_ord0 != 0 || s.qsa_alloc != nqsa ||
        s.layer_lo != 0 || s.layer_hi != g.n_layers) {
        err = "session_capture_token: invalid model or QSA state";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes < sizeof(float) || (parts_bytes % sizeof(float)) != 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    float* y_dev = nullptr;
    if (cudaHostGetDevicePointer((void**) &y_dev, const_cast<float*>(y_miss_host), 0) != cudaSuccess || !y_dev) {
        err = "session_capture_token: the parts staging is not mapped pinned memory";
        return false;
    }
    cudaStream_t cs = nullptr;
    if (cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking) != cudaSuccess) { err.assign("session_capture_token: stream create failed"); return false; }
    struct CaptureStreamGuard {
        cudaStream_t s = nullptr;
        ~CaptureStreamGuard() {
            if (s != nullptr) (void) cudaStreamDestroy(s);
        }
    } stream_guard{cs};
    if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        err.assign("session_capture_token: begin capture failed");
        return false;
    }
    int64_t qsa_index = 0;
    bool ok = true;
    for (int64_t l = 0; l < g.n_layers && ok; ++l) {
        gdn_point_at(g, l, s);
        const bool qsa = is_qsa_layer(g, l);
        if (qsa && (qsa_index < 0 || qsa_index >= nqsa)) {
            err = "session_capture_token: QSA layer index out of range";
            ok = false;
            break;
        }
        QsaState& qst = qsa ? s.qsa_states[(size_t) qsa_index] : s.qsa_states[0];
        err.clear();
        ok = block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k, s.block, (void*) cs, err, s.db,
                             s.ple.ready() ? &s.ple : nullptr);
        if (!ok) {
            std::string sub = std::move(err);
            err.assign("session_capture_token: pre layer ");
            token_graph_append_i64(err, l);
            err.append(": ");
            err.append(sub);
            break;
        }
        if (hits != nullptr) {
            // After the ring (and the shared expert): the GPU's experts run while the CPU computes the misses.
            strata::kernels::moe_hit_select(s.moe.ids, hits->d_res + l * hits->n_expert, (int) s.k,
                                            (int) hits->n_expert, hits->d_slot, hits->d_dst, hits->d_count, (void*) cs);
            strata::kernels::quantize_q8_0_scaled(s.block.mixed, hits->x_q8, hits->x_scale, g.n_embd, (void*) cs);
            strata::kernels::moe_hit_grouped_s2_dev(hits->cache_base, hits->d_slot, hits->d_dst, hits->d_count, s.k,
                                                    hits->blob, hits->x_q8, hits->scratch, hits->hit_out, (void*) cs,
                                                    hits->x_scale);
        }
        strata::kernels::doorbell_wait(s.db->d_flag, s.db->d_seq, (void*) cs);
        // A kernel, not a memcpy node: a copy-engine node splits the WDDM submission (measured 67 flushes/token).
        strata::kernels::copy_from_mapped(parts_dev, y_dev, (int64_t) (parts_bytes / sizeof(float)), (void*) cs);
        if (hits != nullptr)
            strata::kernels::moe_hit_add(parts_dev, hits->hit_out, hits->d_dst, hits->d_count, s.k, g.n_embd, (void*) cs);
        ok = block_layer_post(tables, g, l, s.k, s.moe, s.block, parts_dev, (void*) cs, err);
        if (!ok) {
            std::string sub = std::move(err);
            err.assign("session_capture_token: post layer ");
            token_graph_append_i64(err, l);
            err.append(": ");
            err.append(sub);
            break;
        }
        if (qsa) ++qsa_index;
    }
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) { if (graph) cudaGraphDestroy(graph); return false; }
    if (ce != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        token_graph_set_err_cuda(err, "session_capture_token: end capture: ", ce);
        return false;
    }
    const cudaError_t ie = cudaGraphInstantiate(&tg.exec, graph, 0);
    cudaGraphDestroy(graph);
    if (ie != cudaSuccess) {
        token_graph_set_err_cuda(err, "session_capture_token: instantiate: ", ie);
        return false;
    }
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || (defined(CUDART_VERSION) && CUDART_VERSION >= 11010)
    // Pre-upload the instantiated token graph (mapped to hipGraphUpload on ROCm) before releasing
    // the capture stream so the first replay avoids lazy device-side upload stalls.
    if (cudaGraphUpload(tg.exec, cs) != cudaSuccess || cudaStreamSynchronize(cs) != cudaSuccess) {
        (void) cudaGetLastError();
    }
#endif
    tg.captured = true;
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    auto& meta = token_graph_meta_store();
    meta.record(&tg, cur_sig, parts_dev, hits);
    meta.note_capture(was_recapture);
    return true;
}

bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       PoolFn pool, void* user, float* y_miss_host, void* stream, std::string& err) {
    if (token_graph_hip_blocked(err)) return false;
    if (!tg.captured || tg.exec == nullptr) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    if (s.db == nullptr || s.db->h_seq == nullptr || s.db->h_flag == nullptr) {
        err = "session_run_token: the doorbell is not initialized";
        return false;
    }
    const uint64_t cur_sig = token_graph_state_signature(s, y_miss_host);
    auto& meta = token_graph_meta_store();
    if (!meta.matches_runtime(&tg, cur_sig)) {
        meta.note_invalidation();
        token_graph_free(tg);
        err.assign("session_run_token: state/KV pointer signature changed; invalidated graph for recapture or eager fallback");
        return false;
    }
    int flush_us = 2000;
    bool strict_fence = false;
    meta.last_runtime_env(flush_us, strict_fence);
#if !defined(__x86_64__) && !defined(_M_X64)
    (void) strict_fence;
#endif
    cudaStream_t cs = (cudaStream_t) stream;
    ++tg.calls;
    stage_token(g, pos, pos_base, s);
    doorbell_reset(*s.db);
    const cudaError_t le = cudaGraphLaunch(tg.exec, cs);
    if (le != cudaSuccess) { token_graph_set_err_cuda(err, "session_run_token: launch: ", le); return false; }
    meta.note_replay();
#if !defined(__linux__) || (!defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP))
    (void) cudaStreamQuery(cs);                     // one flush, so WDDM submits the graph now
#endif
    // 24 Sep: 0 flushes run as fast as 5 us ones; this only notices faults.
    volatile uint32_t* const seq = s.db->h_seq;
    volatile uint32_t* const flag = s.db->h_flag;
    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        progress_at("token: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            STRATA_SPIN_PAUSE();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                // A slow ring: flush the submission queue once more, and notice a fault or a finished graph.
                last_flush = now;
                ++tg.flushes;
                const cudaError_t q = cudaStreamQuery(cs);
                if (q != cudaErrorNotReady && *seq < want) {
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    strata_store_fence();
                    *flag = static_cast<uint32_t>(g.n_layers);
                    strata_store_fence();
                    err.assign("session_run_token: layer ");
                    token_graph_append_i64(err, l);
                    err.append(" never rang (");
                    err.append(q == cudaSuccess ? "graph finished" : cudaGetErrorString(q));
                    err.push_back(')');
                    return false;
                }
            }
            if (now - t0 > std::chrono::seconds(20)) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                strata_store_fence();
                *flag = static_cast<uint32_t>(g.n_layers);
                strata_store_fence();
                (void) token_graph_sync_stream(cs);
                err.assign("session_run_token: timed out waiting for layer ");
                token_graph_append_i64(err, l);
                return false;
            }
        }
        strata_load_fence();   // as above, for the token loop's wait
        const auto t1 = Clock::now();
        progress_at("token: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, s.k, y_miss_host);
#if defined(__x86_64__) || defined(_M_X64)
        if (strict_fence) std::atomic_thread_fence(std::memory_order_seq_cst);
        else std::atomic_thread_fence(std::memory_order_release);
        strata_store_fence();
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
        strata_store_fence();
#endif
        *flag = want;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        strata_store_fence();
#endif
        const auto t2 = Clock::now();
        tg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tg.ms_pool += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    progress_at("token: waiting for the GPU to finish the token");
    const cudaError_t se = token_graph_sync_stream(cs);
    if (se != cudaSuccess) { token_graph_set_err_cuda(err, "session_run_token: ", se); return false; }
    progress_at("decode");
    progress_beat();
    return true;
}

void token_graph_free(TokenGraph& tg) {
    token_graph_meta_store().erase(&tg);
    if (tg.exec) cudaGraphExecDestroy(tg.exec);
    tg = TokenGraph{};
}
