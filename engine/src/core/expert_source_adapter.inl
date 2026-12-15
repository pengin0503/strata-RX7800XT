// ================================ THE ADAPTER ================================

namespace {
inline long adapter_parse_env_long(const char* v, long def_val) noexcept {
    if (v == nullptr) return def_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    return end == v ? 0L : parsed;
}
inline bool adapter_env_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && adapter_parse_env_long(v, 0L) != 0L;
}
inline bool adapter_env_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || adapter_parse_env_long(v, 1L) != 0L;
}
inline bool adapter_env_not_zero_char(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}

struct AdapterEnvCache {
    static constexpr uint32_t kPtrace            = 1u << 0;
    static constexpr uint32_t kDecBatch          = 1u << 1;
    static constexpr uint32_t kHostZeroHits      = 1u << 2;
    static constexpr uint32_t kPartialFastpath   = 1u << 3;
    static constexpr uint32_t kNextLayerMissPf   = 1u << 4;
    static constexpr uint32_t kAdaptAntithrash   = 1u << 5;
    static constexpr uint32_t kDevicePlanEnv     = 1u << 6;
    static constexpr uint32_t kActDump           = 1u << 7;
    static constexpr uint32_t kPcieMin1          = 1u << 8;
    static constexpr uint32_t kAdaptFetchLowMiss = 1u << 9;

    std::atomic<int> ready{0};
    std::atomic<uint32_t> flags{0};
    std::atomic<int> adapt_min_win{2};
    std::atomic<int> cold_env{-1};
    std::atomic<const char*> route_dump{nullptr};

    void ensure_loaded() noexcept {
        if (ready.load(std::memory_order_acquire) != 0) return;
        uint32_t f = 0;
        if (std::getenv("STRATA_POOL_TRACE") != nullptr) f |= kPtrace;
        if (adapter_env_default_on("STRATA_DEC_BATCH")) f |= kDecBatch;
        if (adapter_env_nonzero("STRATA_HOST_ZERO_HITS")) f |= kHostZeroHits;
        if (adapter_env_not_zero_char("STRATA_PARTIAL_RES_FASTPATH")) f |= kPartialFastpath;
        if (adapter_env_not_zero_char("STRATA_NEXT_LAYER_MISS_PF")) f |= kNextLayerMissPf;
        if (adapter_env_not_zero_char("STRATA_ADAPT_ANTITHRASH")) f |= kAdaptAntithrash;
        if (adapter_env_nonzero("STRATA_VERIFY_DEVICE_PLAN") || adapter_env_nonzero("STRATA_VERIFY_DEVICE_HITS"))
            f |= kDevicePlanEnv;
        {
            const char* dump_env = std::getenv("STRATA_ACT_DUMP");
            if (dump_env != nullptr && dump_env[0] != '\0') f |= kActDump;
        }
        if (adapter_env_nonzero("STRATA_PCIE_MIN1")) f |= kPcieMin1;
        if (adapter_env_nonzero("STRATA_ADAPT_FETCH_LOW_MISS")) f |= kAdaptFetchLowMiss;

        int min_win = 2;
        {
            const char* v = std::getenv("STRATA_ADAPT_MIN_WINDOWS");
            const long x = v ? adapter_parse_env_long(v, 2L) : 2L;
            min_win = x < 1L ? 1 : (x > 1000000L ? 1000000 : (int) x);
        }
        int cold = -1;
        {
            const char* v = std::getenv("STRATA_COLD_OVERLAP");
            if (v != nullptr && v[0] != '\0') {
                const long parsed = adapter_parse_env_long(v, 0L);
                cold = (int) std::clamp<long>(parsed, 0L, 4L);
            }
        }
        const char* rd = std::getenv("STRATA_ROUTE_DUMP");

        flags.store(f, std::memory_order_relaxed);
        adapt_min_win.store(min_win, std::memory_order_relaxed);
        cold_env.store(cold, std::memory_order_relaxed);
        route_dump.store(rd, std::memory_order_relaxed);
        ready.store(1, std::memory_order_release);
    }
};

inline AdapterEnvCache& adapter_env_cache() noexcept {
    static AdapterEnvCache cache;
    cache.ensure_loaded();
    return cache;
}
inline const FileExpertSource* as_file_expert_source(const ExpertSource* src) noexcept {
    static thread_local const ExpertSource* last_src = nullptr;
    static thread_local const FileExpertSource* last_fs = nullptr;
    if (src != last_src) {
        last_src = src;
        last_fs = dynamic_cast<const FileExpertSource*>(src);
    }
    return last_fs;
}
inline const ArenaExpertSource* as_arena_expert_source(const ExpertSource* src) noexcept {
    static thread_local const ExpertSource* last_src = nullptr;
    static thread_local const ArenaExpertSource* last_as = nullptr;
    if (src != last_src) {
        last_src = src;
        last_as = dynamic_cast<const ArenaExpertSource*>(src);
    }
    return last_as;
}
inline void fail_expert_oor(ExpertDispatch& d, int64_t entry, int64_t total, int64_t e) {
    d.failed = true;
    static thread_local char oor_buf[160];
    std::snprintf(oor_buf, sizeof oor_buf,
                  "a routed expert id is out of range (layer %lld, entry %lld/%lld, id %lld, n_expert %d)",
                  (long long) d.layers, (long long) entry, (long long) total, (long long) e, (int) d.n_expert);
    d.fail = oor_buf;
    d.fail_layer = d.layers;
    d.fail_expert = e;
}
inline bool finish_remote_experts(ExpertDispatch& d, float* out) {
    if (d.remote_count <= 0) return true;
    static thread_local std::string remote_error;
    for (int r = 0; r < d.remote_count; ++r) {
        if (!d.remote[r]->finish(out, remote_error)) {
            d.failed = true;
            d.fail = remote_error.c_str();
            d.fail_layer = d.layers;
            return false;
        }
    }
    return true;
}
}  // namespace

bool ExpertDispatch::fetch_can(int64_t layer) const {
    return fetch_admit > 0 && res_mut != nullptr && !usage.empty() && plan != nullptr && plan->pcie_mode == 2 &&
           plan->dst2 != nullptr && peer == nullptr && remote_count == 0 && fs == nullptr && pcie_num > 0 &&
           src != nullptr && src->pcie_layer(layer);
}

void expert_pool_dispatch(void* user, const float* x_f, const int32_t* ids, const float* weights, int64_t n_embd,
                          int64_t k, float* out) {
    (void) weights;   // clause 2: `moe_combine` applies it on the device.  Not an oversight.
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace strata::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    if (expert_layout().native) {
        // plan v0.3 P6: a native pack runs its experts in verify windows only (the driver guarantees it)
        d.failed = true;
        d.fail = "the single-token expert path does not take a native (IQ) pack";
        d.fail_layer = d.layers;
        return;
    }
    if (k > (int64_t) d.jobs.size()) d.jobs.resize((size_t) k);

    d.src->begin_layer(d.layers, ids, k);

    // Clause 1: rebuilt from `x_f` on EVERY call that runs CPU work.  `x_f` is mapped pinned memory whose address
    // never changes, so anything cached against it would be layer 0's activation reused 48 times.
    bool act_ready = false;

    // ---- R4.2c: THE POOL'S HALF OF THE SPLIT.  **IT DOES NOT DECIDE ANYTHING - `Launch` ALREADY DID.**
    //
    // The decision has to be made on THIS layer's ids, and `Launch` is the only callback that runs before the
    // pool while the ids are known (the doorbell publishes them when the ring fires).  So `expert_hit_run`
    // decides, and this consumes `d.is_hit`.  The first version decided here instead, which meant `Launch`
    // computed the PREVIOUS layer's experts into this layer's rows: C1 went from mean KL 9.69e-02 to 1.03e+00.
    //
    // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a hit.
    const bool graph_hits = d.host_res != nullptr;
    const bool use_hits = graph_hits || (d.hits_ready() && d.decided);
    int64_t njobs = 0;

    if (d.remote_count > 0) {
        int32_t kind[32];
        if (k > 32) {
            d.failed = true; d.fail = "remote experts: routing width exceeds 32"; return;
        }
        for (int64_t i = 0; i < k; ++i)
            kind[i] = use_hits && ids[i] >= 0 && ids[i] < d.n_expert && (graph_hits
                ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] >= 0
                : d.is_hit[(size_t) i] != 0) ? 0 : -1;
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r)
            if (!d.remote[r]->begin(d.layers, x_f, ids, 1, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
    }

    for (int64_t i = 0; i < k; ++i) {
        const int64_t e = ids[i];
        if (e < 0 || e >= d.n_expert) { fail_expert_oor(d, i, k, e); return; }
        // A hit's row was zeroed by `Launch` and belongs to the GPU; the pool must not touch it or fault its blob.
        if (use_hits && (graph_hits ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0
                                    : d.is_hit[(size_t) i] != 0)) {
            if (graph_hits) ++d.cache_hits;
            // The GPU owns this row and `hit_out` is zeroed, so the CPU's contribution is zero - but
            // `y_miss` is a REUSED pinned buffer, so the row must be written, not merely skipped.
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }
        if (graph_hits) ++d.cache_refused;   // token graph: a miss (nothing is admitted during a token)

        bool remote_owns = false;
        for (int r = 0; r < d.remote_count; ++r) remote_owns |= d.remote[r]->owns(i);
        if (remote_owns) {
            std::memset(out + (size_t) i * (size_t) n_embd, 0, (size_t) n_embd * sizeof(float));
            continue;
        }

        const uint8_t* b = d.src->blob(d.layers, e);
        if (b == nullptr) {
            // The one failure the loop cannot see.  Leaving `out` at its previous contents would feed the NEXT
            // layer a stale expert vector, which `moe_combine` would weight and add - the token would still be
            // finite and would still be wrong, 48 layers deep.
            d.failed = true;
            d.fail = "the expert source could not produce a blob";
            d.fail_layer = d.layers;
            d.fail_expert = e;
            ++d.missing;
            return;
        }
        if (!act_ready) {
            act_quant_q8_1(x_f, H, d.act);
            act_ready = true;
        }

        // `njobs` indexes the JOB ARRAY and `i` indexes the OUTPUT - they are the same only when nothing is a
        // hit, and using one for the other is how a hit's row would get two experts summed into it.
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(b, 0, 3);
        __builtin_prefetch(b + 64, 0, 3);
#endif
        ExpertJob& j = d.jobs[(size_t) njobs++];
        j.blob = b;
        j.act = &d.act;             // SHARED across the batch: one conversion serves all ten experts
        j.out = out + (size_t) i * (size_t) n_embd;
        j.weight = 1.0f;            // clause 2: a diagnostic field, NOT the router weight
        j.slot = (int) i;
    }

    // Plan v0.3 P4: rows of every expert across all threads (bitwise the same as `run`).
    if (njobs > 0) {
        if (d.split_rows) d.pool->run_split(d.jobs.data(), (int) njobs);
        else d.pool->run(d.jobs.data(), (int) njobs);
    }
    if (!finish_remote_experts(d, out)) return;
    ++d.layers;
    d.experts += k;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `distinct`, `first_of`)
// are fixed arrays of this many entries: a window's rows (kWindowMaxT) of the model's 10 routed experts must fit, and a
// larger k is refused at run time rather than written past them.  128 for the 8-row window (as it was), 256 for 16.
constexpr int64_t kMaxWindowEntries = strata::kernels::kWindowMaxT <= 8 ? 128 : 256;
static_assert(strata::kernels::kWindowMaxT * 10 <= kMaxWindowEntries, "a verify window's entries overflow the tables");
}  // namespace

namespace {
// STRATA_ROUTE_TAIL_SKIP: the rank from which a missed expert that every token of the window routes that low is skipped.  An
// environment value is read once.  Not set: off on every backend (strata/core/tail_skip_default.hpp; rank 7 on CUDA and gfx1200/gfx1201 until 0.1.62).
std::atomic<int> g_tail_skip_rank{-1};   // -1: not resolved yet
}  // namespace
int tail_skip_rank() {
    int r = g_tail_skip_rank.load(std::memory_order_relaxed);
    if (r >= 0) return r;
    r = tail_skip_rank_from_text(std::getenv("STRATA_ROUTE_TAIL_SKIP"));
    const int clamped = r > 0 && r < 10 ? r : 0;
    int expected = -1;
    (void) g_tail_skip_rank.compare_exchange_strong(expected, clamped, std::memory_order_relaxed);
    return g_tail_skip_rank.load(std::memory_order_relaxed);
}
void set_tail_skip_rank(int r) { g_tail_skip_rank.store(r > 0 && r < 10 ? r : 0, std::memory_order_relaxed); }

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out, strata::kernels::cpu::NativeArithmetic arithmetic) {
    using namespace strata::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > strata::kernels::kWindowMaxT) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the multi-token expert kernel takes";
        d.fail_layer = d.layers;
        return;
    }
    if (d.lookahead != nullptr) {
        if (d.lookahead->stats_on()) {
            if (d.layers == 0) d.lookahead->stats_window_start();
            d.lookahead->stats_score(d.layers, ids, n_tok * k, d.host_res, d.pcie_num);
        }
        d.lookahead->submit(d.layers, x_f, n_tok, d.host_res);   // CS-T: warm layer + 1
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) strata::kernels::kWindowMaxT);
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    if (native && d.nact_multi.size() < (size_t) strata::kernels::kWindowMaxT * kNativeActBytes + 64u)
        d.nact_multi.resize((size_t) strata::kernels::kWindowMaxT * kNativeActBytes + 64u);
    uint8_t* const nact_base = native
        ? reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(d.nact_multi.data()) + 63u) & ~uintptr_t(63u))
        : nullptr;
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (strata::kernels::kWindowMaxT * k));
    if (!d.env.initialized) {
        d.env.initialized = true;
        const AdapterEnvCache& ec = adapter_env_cache();
        const uint32_t f = ec.flags.load(std::memory_order_relaxed);
        d.env.ptrace = (f & AdapterEnvCache::kPtrace) != 0u;
        d.env.dec_batch = (f & AdapterEnvCache::kDecBatch) != 0u;
        d.env.host_zero_hits = (f & AdapterEnvCache::kHostZeroHits) != 0u;
        d.env.partial_fastpath = (f & AdapterEnvCache::kPartialFastpath) != 0u;
        d.env.next_layer_miss_pf = (f & AdapterEnvCache::kNextLayerMissPf) != 0u;
        d.env.adapt_antithrash = (f & AdapterEnvCache::kAdaptAntithrash) != 0u;
        d.env.adapt_min_win = ec.adapt_min_win.load(std::memory_order_relaxed);
        d.env.device_plan_env = (f & AdapterEnvCache::kDevicePlanEnv) != 0u;
        d.env.act_dump = (f & AdapterEnvCache::kActDump) != 0u;
        d.env.cold_env = ec.cold_env.load(std::memory_order_relaxed);
        d.env.tail_rank = tail_skip_rank();
        d.env.pcie_min1 = (f & AdapterEnvCache::kPcieMin1) != 0u;
        d.env.adapt_fetch_low_miss = (f & AdapterEnvCache::kAdaptFetchLowMiss) != 0u;
        const char* rd = ec.route_dump.load(std::memory_order_relaxed);
        if (rd != nullptr && rd[0] != '\0') d.env.route_dump_env = rd;
        else if (!d.env.route_dump_env.empty()) d.env.route_dump_env.clear();
    } else if (d.layers <= d.env.last_layer) {
        d.env.tail_rank = tail_skip_rank();
    }
    d.env.last_layer = d.layers;
    const bool ptrace = d.env.ptrace;
    auto pt = [&](const char* what, long long a = -1) {
        if (ptrace) { std::fprintf(stderr, "pool trace: layer %lld %s %lld\n", (long long) d.layers, what, a); std::fflush(stderr); }
    };
    const int64_t n = n_tok * k;
    const float* swift_weights = d.plan && d.plan->device_hits_only && k == 8 && d.n_expert == 256 &&
                                 n <= d.plan->cap && SwiftMidTopK::middle(d.layers) ? d.plan->swift_weights : nullptr;
    const bool dec_batch = d.env.dec_batch;
    const bool host_zero_hits = d.env.host_zero_hits;
    const bool partial_fastpath = d.env.partial_fastpath;
    auto prefetch_next_layer_misses = [&]() {
#if defined(__GNUC__) || defined(__clang__)
        // Overlap next-layer non-resident RAM-complement expert L2/L3 warmup with GPU combine + next-layer attention.
        // Lock-free, zero-syscall, 0-SSD: only touches experts already resident in the host RAM complement.
        if (!native || d.host_res == nullptr || d.src == nullptr || d.n_expert <= 0 ||
            d.layers + 1 >= (int64_t) lay.fmt.size() || !d.env.next_layer_miss_pf) return;
        const FileExpertSource* const pf_fs = as_file_expert_source(d.src);
        const ArenaExpertSource* const pf_as = pf_fs == nullptr ? as_arena_expert_source(d.src) : nullptr;
        if (pf_fs == nullptr && pf_as == nullptr) return;
        const int64_t nl = d.layers + 1;
        const int32_t* const nl_res = d.host_res + (size_t) nl * (size_t) d.n_expert;
        const size_t nl_off = (size_t) nl * (size_t) d.n_expert;
        const float* const nl_use = (!d.usage.empty() && nl_off + (size_t) d.n_expert <= d.usage.size())
            ? (d.usage.data() + nl_off) : nullptr;
        int64_t top_e[4] = {-1, -1, -1, -1};
        float top_u[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
        int found = 0;
        for (int64_t e = 0; e < d.n_expert; ++e) {
            if (nl_res[e] >= 0) continue;
            const float u = nl_use != nullptr ? nl_use[(size_t) e] : 0.0f;
            if (found < 4) {
                top_e[found] = e;
                top_u[found] = u;
                ++found;
                if (nl_use == nullptr && found == 4) break;
            } else if (nl_use != nullptr) {
                int min_i = 0;
                for (int j = 1; j < 4; ++j) if (top_u[j] < top_u[min_i]) min_i = j;
                if (u > top_u[min_i]) { top_e[min_i] = e; top_u[min_i] = u; }
            }
        }
        for (int j = 0; j < found; ++j) {
            const uint8_t* nb = pf_fs != nullptr ? pf_fs->resident_blob(nl, top_e[j])
                                                 : pf_as->blob_at(nl, top_e[j]);
            if (nb != nullptr) {
                __builtin_prefetch(nb, 0, 2);
                __builtin_prefetch(nb + 64, 0, 2);
                __builtin_prefetch(nb + 128, 0, 2);
                __builtin_prefetch(nb + 192, 0, 2);
            }
        }
#endif
    };
    // 94-96% partial-residency 0-miss fast path (dev_hits / copy_rows_from_mapped zeroes hit rows on GPU):
    // when every routed expert in this layer is VRAM-resident, skip dedup/clock/memset overhead completely.
    if (partial_fastpath && !ptrace && !host_zero_hits && dec_batch &&
        d.src != nullptr && d.plan != nullptr && d.plan->device_hits_only &&
        n <= kMaxWindowEntries && n <= d.plan->cap &&
        d.peer == nullptr && d.remote_count == 0 && d.host_res != nullptr &&
        d.dres_check == nullptr && d.env.tail_rank == 0 &&
        d.env.route_dump_env.empty()) {
        const int32_t* const lres = d.host_res + (size_t) d.layers * (size_t) d.n_expert;
        bool all_vram_hits = true;
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            if (e < 0 || e >= d.n_expert || lres[e] < 0 || SwiftMidTopK::skip(swift_weights, (int) i)) {
                all_vram_hits = false;
                break;
            }
        }
        if (all_vram_hits) {
            d.src->begin_layer(d.layers, ids, n);
            if (!d.usage.empty()) {
                float* const luse = d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
                for (int64_t i = 0; i < n; ++i) luse[(size_t) ids[i]] += 1.0f;
            }
            prefetch_next_layer_misses();
            d.plan->cpu_jobs = 0;
            d.cache_hits += n;
            ++d.layers;
            d.experts += n;
            return;
        }
    }
    const auto c0 = std::chrono::steady_clock::now();
    const FileExpertSource::DecodeScope decode_scope;   // 149 STRATA_IO_PF_GATE: this thread reads for the decode
    // 149-cold STRATA_COLD_OVERLAP: 0 off, 1 overlap, 2 measure only, 3 overlap + zero-copy, 4 zero-copy only.
    // 0.2.0: unset, 4 for the GGUF read in place on Linux (zero-copy needs the page cache's residency query), else 0
    const int cold_env = d.env.cold_env;
    d.cold_mode = cold_env >= 0 ? cold_env : (d.src != nullptr && d.src->linux_file_defaults() ? 4 : 0);
    pt("begin");
    d.src->begin_layer(d.layers, ids, n);
    pt("begun");
    if (!d.usage.empty())
        for (int64_t i = 0; i < n; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert && !SwiftMidTopK::skip(swift_weights, (int) i))
                d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += 1.0f;
    // ---- plan v0.3 P6: the GPU's share, decided and published FIRST so the GPU starts while the CPU works.
    // Distinct experts in routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    alignas(64) int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    if (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap) {
        alignas(64) int64_t distinct[kMaxWindowEntries], first_of[kMaxWindowEntries];
        int nd = 0, nmiss = 0;
        // a helper GPU (RemoteExperts) holding the expert computes it in its own VRAM once begin() claims the row: like
        // the peer tier's, such an expert is no miss of this plan and never part of the PCIe share, which would read it
        // over the primary's link instead (2x RX 6900 XT, IQ3_S, --remote-expert-opt with the probed share 0.39: ~4
        // helper experts per layer-window moved to PCIe, 59 ms per window against 34 ms)
        auto helper_holds = [&](int32_t e) {
            for (int r = 0; r < d.remote_count; ++r)
                if (d.remote[r]->holds(d.layers, e)) return true;
            return false;
        };
        constexpr size_t kInlineExperts = 512;
        alignas(64) static thread_local int16_t first_by_expert_inline[kInlineExperts];
        static thread_local bool first_by_expert_inited = false;
        static thread_local std::vector<int16_t> first_by_expert_overflow;
        int16_t* first_by_expert = first_by_expert_inline;
        if ((size_t) d.n_expert <= kInlineExperts) {
            if (!first_by_expert_inited) {
                std::fill_n(first_by_expert_inline, kInlineExperts, (int16_t) -1);
                first_by_expert_inited = true;
            }
        } else {
            if (first_by_expert_overflow.size() < (size_t) d.n_expert)
                first_by_expert_overflow.assign((size_t) d.n_expert, (int16_t) -1);
            first_by_expert = first_by_expert_overflow.data();
        }
        int16_t next_same[kMaxWindowEntries], tail_same[kMaxWindowEntries];
        int32_t touched_experts[kMaxWindowEntries];
        int n_touched = 0;
        for (int64_t i = 0; i < n; ++i) {
            next_same[i] = -1;
            const int32_t e = ids[i];
            if (e >= 0 && e < d.n_expert) {
                // Drop entries BEFORE grouping: this same expert can still be needed
                // at a higher rank by another token. kind -2 writes a fresh zero to
                // the pinned output below; multiplying stale NaNs by zero is unsafe.
                if (SwiftMidTopK::skip(swift_weights, (int) i)) { kind[i] = -2; continue; }
                const int16_t prev = first_by_expert[(size_t) e];
                if (prev < 0) {
                    first_by_expert[(size_t) e] = (int16_t) i;
                    touched_experts[n_touched++] = e;
                    first_of[i] = i;
                    tail_same[i] = (int16_t) i;
                    distinct[nd++] = i;
                    if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                        !(d.peer != nullptr && d.peer->has(d.layers, e)) && !helper_holds(e)) ++nmiss;
                } else {
                    first_of[i] = prev;
                    next_same[tail_same[prev]] = (int16_t) i;
                    tail_same[prev] = (int16_t) i;
                }
            } else {
                first_of[i] = i;
                for (int64_t j = 0; j < i; ++j)
                    if (ids[j] == e) { first_of[i] = first_of[j]; break; }
                if (first_of[i] == i) {
                    tail_same[i] = (int16_t) i;
                    distinct[nd++] = i;
                } else {
                    next_same[tail_same[first_of[i]]] = (int16_t) i;
                    tail_same[first_of[i]] = (int16_t) i;
                }
            }
        }
        for (int t = 0; t < n_touched; ++t) first_by_expert[(size_t) touched_experts[t]] = -1;
        // STRATA_ROUTE_TAIL_SKIP=R (default 7 on CUDA serve, =0 off; changes the output): a missed expert that EVERY token of the window routes
        // only at rank >= R (the smallest weights of the top-10) is neither copied nor computed; its contribution is
        // zero, without renormalisation (the others keep the weight the router gave them).  Less PCIe and CPU work.
        const int tail_rank = d.env.tail_rank;
        bool skip_d[kMaxWindowEntries];
        for (int q = 0; q < nd; ++q) skip_d[q] = false;
        // (not taken from #6023: the tail skip with a peer card - it changes the bits of a --peer-device run that sets
        // STRATA_ROUTE_TAIL_SKIP, and the owner's default for the skip is off; the peer-resident test below stays, it is right)
        if (tail_rank > 0 && d.peer == nullptr && d.remote_count == 0) {
            for (int q = 0; q < nd; ++q) {
                const int32_t e = ids[distinct[q]];
                if (e < 0 || e >= d.n_expert) continue;
                int minr = 99;
                for (int16_t i = (int16_t) distinct[q]; i >= 0; i = next_same[i])
                    minr = std::min(minr, (int) (i % k));
                if (minr < tail_rank) continue;
                if (d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) continue;   // resident
                skip_d[q] = true;
                --nmiss;
                ++d.tail_experts;
            }
        }
        // STRATA_ROUTE_DUMP=<file> (bench only, off by default): one text line per layer-window, "layer n_tok nd nmiss | e:rows:res ..." in routing
        // order (res 1 = resident in the GPU cache, 0 = a miss the CPU computes unless the PCIe share takes it, 2 = tail-skipped), for replaying placement
        // policies offline on the routing the engine really produced (round 0216 P3.1).
        if (!d.env.route_dump_env.empty()) {
            static std::string route_dump_path;
            static std::FILE* route_dump = nullptr;
            if (route_dump == nullptr || route_dump_path != d.env.route_dump_env) {
                if (route_dump != nullptr) { std::fclose(route_dump); route_dump = nullptr; }
                route_dump_path = d.env.route_dump_env;
                route_dump = std::fopen(route_dump_path.c_str(), "a");
            }
            if (route_dump != nullptr) {
                std::fprintf(route_dump, "%lld %lld %d %d |", (long long) d.layers, (long long) n_tok, nd, nmiss);
                for (int q = 0; q < nd; ++q) {
                    const int32_t e = ids[distinct[q]];
                    int rows = 0;
                    for (int16_t i = (int16_t) distinct[q]; i >= 0; i = next_same[i]) ++rows;
                    const int res = skip_d[q] ? 2 : (e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 1 : 0;
                    std::fprintf(route_dump, " %d:%d:%d", (int) e, rows, res);
                }
                std::fputc(10, route_dump);
            }
        }
        // STRATA_PCIE_BALANCE (opt-in, #1548): the count comes from the measured CPU and GPU costs instead of the share
        const bool pcie_ok = (d.pcie_num > 0 || d.pcie_model.on) && d.src->pcie_layer(d.layers);
        int m = pcie_ok ? d.pcie_model.pick(nmiss, (nmiss * d.pcie_num) >> 8) : 0;
        // STRATA_PCIE_MIN1 (opt-in): the share rounds to 0 for 1-2 misses per layer, so the PCIe lane idles on the typical
        // decode step; with >= 2 misses give it at least one (the last in routing order).  It only flies if its blob is
        // pinned (the fetch below checks), else it stays a CPU miss exactly as before.  Read once.
        if (pcie_ok && m < 1 && nmiss >= 2 && d.env.pcie_min1) m = 1;
        const bool adapt_fetch_low_miss = d.env.adapt_fetch_low_miss;
        if (adapt_fetch_low_miss && pcie_ok && m < 1 && nmiss >= 1 && d.fetch_can(d.layers)) m = 1;
        int miss_rank = 0, groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        const uint8_t* dma_src[64];
        int64_t pcie_i0[64];
        // STRATA_ADAPT_FETCH: the share is the layer's most-routed misses, and the ones the tier would swap in are copied
        // into a slot as they are fetched (ExpertDispatch::fetch_admit)
        const bool fetch_on = m > 0 && d.fetch_can(d.layers);
        const float* use = d.usage.empty() ? nullptr : d.usage.data() + (size_t) d.layers * (size_t) d.n_expert;
        bool pick[kMaxWindowEntries];
        if (fetch_on) {
            int mq[kMaxWindowEntries], nm = 0;
            for (int q = 0; q < nd; ++q) {
                pick[q] = false;
                const int32_t e = ids[distinct[q]];   // a tail-skipped miss is not fetched
                // (an unpinned blob cannot be fetched: under STRATA_PIN_BY_NEED a PCIe layer is pinned in part)
                if (!skip_d[q] && e >= 0 && e < d.n_expert && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] < 0 &&
                    d.src->pinned(d.layers, e))
                    mq[nm++] = q;
            }
            for (int si = 1; si < nm; ++si) {
                const int key = mq[si];
                const float key_u = use[ids[distinct[key]]];
                int sj = si - 1;
                while (sj >= 0 && key_u > use[ids[distinct[mq[sj]]]]) {
                    mq[sj + 1] = mq[sj];
                    --sj;
                }
                mq[sj + 1] = key;
            }
            for (int j = 0; j < m && j < nm; ++j) pick[mq[j]] = true;
        }
        for (int q = 0; q < nd; ++q) {
            const int64_t i0 = distinct[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (skip_d[q] || e < 0 || e >= d.n_expert) { // STRATA_ROUTE_TAIL_SKIP or STRATA_COLD_DYNAMIC_TOPK (-1): skipped
                for (int16_t i = (int16_t) i0; i >= 0; i = next_same[i]) kind[i] = -2;
                continue;
            }
            const int32_t slot = d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e];
            if (slot >= 0) {
                kd = 0;
                ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                             : (size_t) slot * (size_t) d.cache_blob));
            } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                kd = 2;                        // multi-GPU: the second GPU computes it
            } else if (helper_holds(e)) {
                // left to the helper: kind -1 until RemoteExperts::begin() claims the row (see above)
            } else if (d.fs != nullptr && d.fs->take(d.layers, e, ptr)) {
                kd = 0;                        // Foresight: a landed swap-space slot holds it - a GPU group like a hit
            } else {
                if (d.fs != nullptr) d.fs->note_miss(d.src, d.layers, e);
                if ((fetch_on ? pick[q] : miss_rank >= nmiss - m) && fetches < P.staging_cap && fetches < 64) {
                    const uint8_t* src = d.src->pinned(d.layers, e) ? d.src->blob(d.layers, e) : nullptr;
                    if (src != nullptr) {
                        kd = 1;
                        dma_src[fetches] = src;
                        pcie_i0[fetches] = i0;
                        ++fetches;
                    }
                }
                ++miss_rank;
            }
            for (int16_t i = (int16_t) i0; i >= 0; i = next_same[i]) kind[i] = kd;
            if (kd != 0 || P.device_hits_only) continue;   // the VRAM groups first; skipped when planned on-device
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            for (int16_t i = (int16_t) i0; i >= 0; i = next_same[i]) {
                P.dst[entries] = (int32_t) i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
            }
            ++groups;
        }
        P.start[groups] = entries;
        const uint64_t bb = lay.blob_bytes(d.layers);
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: staging slot q, entries after the VRAM ones
            const int64_t i0 = pcie_i0[q];
            P.ptr2[q] = P.pcie_mode != 0 ? (unsigned long long) d.src->device_alias(d.layers, ids[i0])
                                 : P.staging + (unsigned long long) q * (unsigned long long) bb;
            P.start2[q] = entries;
            for (int16_t i = (int16_t) i0; i >= 0; i = next_same[i]) {
                P.dst[entries] = (int32_t) i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
            }
            ++d.pcie_experts;
        }
        if (d.fetch_admit > 0 && P.dst2 != nullptr)
            for (int q = 0; q < fetches; ++q) P.dst2[q] = 0;   // staging
        if (fetch_on && fetches > 0 && (size_t) d.layers < d.fetch_avail.size()) d.fetch_avail[(size_t) d.layers] = 1;
        if (fetch_on && fetches > 0) {
            // the fetched experts routed enough, most-routed first, each against the next least-routed resident expert
            // of the layer that the window does not route (its slot is read by nothing until the next window)
            const size_t lb = (size_t) d.layers * (size_t) d.n_expert;
            // Anti-thrash 2-stage admission filter: require an expert to appear in >= min_win distinct windows
            // before evicting a resident VRAM slot, preventing one-hit-wonder draft bursts from thrashing 94-96% slots.
            const bool antithrash = d.env.adapt_antithrash;
            const int min_win = d.env.adapt_min_win;
            static thread_local std::vector<uint8_t> adapt_win_cnt;
            static thread_local std::vector<uint32_t> adapt_last_win;
            static thread_local uint32_t adapt_win_epoch = 0;
            static thread_local int64_t adapt_prev_layer = -1;
            static thread_local const ExpertSource* adapt_last_src = nullptr;
            static thread_local int64_t adapt_last_n_expert = 0;
            if (antithrash && min_win > 1) {
                if (d.src != adapt_last_src || d.n_expert != adapt_last_n_expert) {
                    adapt_win_cnt.clear();
                    adapt_last_win.clear();
                    adapt_win_epoch = 0;
                    adapt_prev_layer = -1;
                    adapt_last_src = d.src;
                    adapt_last_n_expert = d.n_expert;
                }
                // Strict '<' so multi-group windows (G > 1) on the same layer stay in one epoch.
                if (d.layers < adapt_prev_layer || adapt_win_epoch == 0) {
                    if (++adapt_win_epoch == 0) {
                        std::fill(adapt_last_win.begin(), adapt_last_win.end(), 0u);
                        adapt_win_epoch = 1;
                    }
                }
                adapt_prev_layer = d.layers;
                const size_t need_sz = lb + (size_t) d.n_expert;
                if (adapt_win_cnt.size() < need_sz) {
                    const size_t total_sz = std::max(need_sz, lay.fmt.size() * (size_t) d.n_expert);
                    adapt_win_cnt.resize(total_sz, 0);
                    adapt_last_win.resize(total_sz, 0);
                }
            }
            int cq[64], nc = 0;
            for (int q = 0; q < fetches; ++q) {
                const int32_t e = ids[pcie_i0[q]];
                bool win_ok = true;
                if (antithrash && min_win > 1) {
                    const size_t kidx = lb + (size_t) e;
                    if (adapt_last_win[kidx] != adapt_win_epoch) {
                        adapt_last_win[kidx] = adapt_win_epoch;
                        if (adapt_win_cnt[kidx] < 255u) ++adapt_win_cnt[kidx];
                    }
                    win_ok = (int) adapt_win_cnt[kidx] >= min_win;
                }
                if (win_ok && use[e] >= d.fetch_min && (d.in_flight.empty() || d.in_flight[lb + (size_t) e] == 0)) cq[nc++] = q;
            }
            if (nc > 0) {
                if (d.fetch_mark.size() != (size_t) d.n_expert) d.fetch_mark.assign((size_t) d.n_expert, 0);
                for (int64_t i = 0; i < n; ++i)
                    if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 1;
                for (int si = 1; si < nc; ++si) {
                    const int key = cq[si];
                    const float key_u = use[ids[pcie_i0[key]]];
                    int sj = si - 1;
                    while (sj >= 0 && key_u > use[ids[pcie_i0[cq[sj]]]]) {
                        cq[sj + 1] = cq[sj];
                        --sj;
                    }
                    cq[sj + 1] = key;
                }
                int32_t vic[64];
                int nv = 0;
                for (int32_t e = 0; e < (int32_t) d.n_expert; ++e) {
                    if (d.res_mut[lb + (size_t) e] < 0 || d.fetch_mark[(size_t) e] != 0 ||
                        (d.fetch_pin != nullptr && d.fetch_pin[lb + (size_t) e] != 0)) continue;
                    if (nv < nc) vic[nv++] = e;
                    else if (use[e] < use[vic[nv - 1]]) vic[nv - 1] = e;
                    else continue;
                    for (int j = nv - 1; j > 0 && use[vic[j]] < use[vic[j - 1]]; --j) std::swap(vic[j], vic[j - 1]);
                }
                const int max_admit = std::min(nc, nv);
                if (max_admit > 0) d.res_dirty_idx.reserve(d.res_dirty_idx.size() + (size_t) (2 * max_admit));
                for (int j = 0; j < max_admit; ++j) {
                    const int q = cq[j];
                    const int32_t e = ids[pcie_i0[q]], v = vic[j];
                    if (use[e] < use[v] + d.fetch_margin) break;
                    const int32_t slot = d.res_mut[lb + (size_t) v];
                    P.dst2[q] = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                       : (size_t) slot * (size_t) d.cache_blob));
                    d.res_mut[lb + (size_t) v] = -1;   // kNotResident
                    d.res_mut[lb + (size_t) e] = slot;
                    if (antithrash && min_win > 1 && lb + (size_t) v < adapt_win_cnt.size()) {
                        adapt_win_cnt[lb + (size_t) v] = 0;
                    }
                    ++d.fetch_admitted;
                    d.res_dirty = true;
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) v));
                    d.res_dirty_idx.push_back((int32_t) (lb + (size_t) e));
                    if (d.fetch_log_on) d.fetch_log.emplace_back((int64_t) (lb + (size_t) e), slot);
                }
                for (int64_t i = 0; i < n; ++i)
                    if (ids[i] >= 0 && ids[i] < d.n_expert) d.fetch_mark[(size_t) ids[i]] = 0;
            }
        }
        if (!P.device_hits_only) {
            P.start2[fetches] = entries;
            const bool peer_p2p_hit = d.peer != nullptr && d.peer->p2p() && P.hit_out_dev != nullptr && d.peer->direct_mode();
            if (peer_p2p_hit) {
                for (int64_t i = 0; i < n; ++i)
                    if (kind[i] == 2) P.dst[entries++] = (int32_t) i;
            }
            P.counts[0] = groups;
            P.counts[1] = entries;
            P.counts[2] = fetches;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            pt("publish", fetches);
            if (P.publish) P.publish(P.ctx);
            pt("fetch", fetches);
            if (P.fetch) P.fetch(P.ctx, dma_src, P.pcie_mode != 0 ? 0 : fetches, (size_t) bb);   // the copy engine, beside the CPU's work
        }
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    if (d.peer != nullptr) {                 // multi-GPU: start the second GPU's share before the CPU's own work
        static thread_local std::string perr;
        perr.clear();
        float* peer_out = (d.plan != nullptr && d.peer->p2p() && d.plan->hit_out_dev != nullptr && d.peer->direct_mode())
                              ? d.plan->hit_out_dev
                              : out;
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, peer_out)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    if (d.remote_count > 0) {
        static thread_local std::string remote_error;
        for (int r = 0; r < d.remote_count; ++r) {
            if (!d.remote[r]->begin(d.layers, x_f, ids, n_tok, k, kind, d.host_res, remote_error)) {
                d.failed = true; d.fail = remote_error.c_str(); d.fail_layer = d.layers; return;
            }
            for (int64_t i = 0; i < n; ++i) if (d.remote[r]->owns(i)) kind[i] = 2;
        }
    }
    // The GPU's copy_rows_from_mapped[_after] zeroes hit rows itself (both normal dec_batch and dev_hits).
    // Only STRATA_VERIFY_DEVICE_PLAN (!device_hits_only) uses copy_or_zero_from_mapped, where the host must zero hits.
    const bool device_plan_only = (d.plan == nullptr || !d.plan->device_hits_only) && d.env.device_plan_env;
    const bool gpu_zeroes_hits = (!host_zero_hits && d.plan != nullptr && n <= kMaxWindowEntries &&
                                  n <= d.plan->cap && dec_batch && !device_plan_only);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] == -1) { any_cpu = true; break; }   // -2: skipped (STRATA_ROUTE_TAIL_SKIP), no work
    if (d.dres_check != nullptr && any_cpu) {   // STRATA_ADAPT_CHECKRES
        bool published = false;
        for (int64_t i = 0; i < n && !published; ++i)
            published = ids[i] < 0 || ids[i] >= d.n_expert ||
                        d.dres_check[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] < 0;
        if (!published) ++d.stale_x;
    }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        const bool dump = d.env.act_dump;
        const bool ep = dump && d.remote_count > 0 && d.remote[0]->optimized_decode();
        for (int64_t t = 0; t < n_tok; ++t) {
            if (n_tok > 1 && !expert_activation_needed(kind + t * k, k, dump, ep)) continue;
            if (native && strata::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native) {
#if defined(__GNUC__) || defined(__clang__)
                const uint8_t* xf_b = reinterpret_cast<const uint8_t*>(x_f + (size_t) t * H);
                for (size_t pf = 0; pf < 256u; pf += 64u) __builtin_prefetch(xf_b + pf, 0, 1);
#endif
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, nact_base + (size_t) t * kNativeActBytes);
            }
            else
                act_quant_q8_1(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    // 149-cold STRATA_COLD_OVERLAP (d.cold_mode): which of the CPU's experts still have a blob to read.  Mode 1 reads
    // them in the background and computes the ready ones first, then each read one as it lands; every expert keeps
    // its own token rows (the pool splits rows, never a row's sum), and the weighted sum over a token's experts is
    // the GPU's, after the dispatch - so the result is the same bits in any batch order.  The stage buffers stay
    // claimed (busy, then young) until the dispatch has joined its reads and run every batch.
    int64_t miss[kMaxWindowEntries];
    uint8_t mstate[kMaxWindowEntries];   // per miss: 0 ready, 1 being read, 2 landed, 3 computed
    int64_t n_miss_list = 0;
    constexpr size_t kInlineMissIdx = 512;
    alignas(64) static thread_local int16_t miss_idx_inline[kInlineMissIdx];
    static thread_local bool miss_idx_inited = false;
    static thread_local std::vector<int16_t> miss_idx_overflow;
    int16_t* miss_idx = miss_idx_inline;
    if ((size_t) d.n_expert <= kInlineMissIdx) {
        if (!miss_idx_inited) {
            std::fill_n(miss_idx_inline, kInlineMissIdx, (int16_t) -1);
            miss_idx_inited = true;
        }
    } else {
        if (miss_idx_overflow.size() < (size_t) d.n_expert)
            miss_idx_overflow.assign((size_t) d.n_expert, (int16_t) -1);
        miss_idx = miss_idx_overflow.data();
    }
    struct MissIdxGuard {
        int16_t* idx;
        const int64_t* ms;
        const int64_t& count;
        ~MissIdxGuard() { for (int64_t m = 0; m < count; ++m) idx[(size_t) ms[m]] = -1; }
    } miss_guard{miss_idx, miss, n_miss_list};
    int64_t npend = 0;
    double cold_r_ms = 0;
    if (any_cpu) {   // CS-T: the experts the CPU computes, fetched together (the GGUF in place reads them on several threads)
        for (int64_t i = 0; i < n_tok * k; ++i) {
            const int32_t e = ids[i];
            if (kind[i] == -1 && e >= 0 && e < d.n_expert && miss_idx[(size_t) e] < 0) {
                miss_idx[(size_t) e] = (int16_t) n_miss_list;
                miss[n_miss_list++] = e;
            }
        }
        if (d.cold_mode == 0) {
            d.src->prefetch(d.layers, miss, n_miss_list);
        } else {
            if (n_miss_list > 0) std::memset(mstate, 0, (size_t) n_miss_list);
            const auto r0 = std::chrono::steady_clock::now();
            npend = d.src->prefetch_begin(d.layers, miss, n_miss_list, mstate);
            if (npend > 0 && d.cold_mode == 2) {   // measure: every read first, as mode 0 does
                d.src->prefetch_end();
                for (int64_t m = 0; m < n_miss_list; ++m) if (mstate[m] == 1) mstate[m] = 2;
                cold_r_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
                d.ms_cold_wait += cold_r_ms;
            }
        }
    }
    // the CPU's experts this batch takes: all (mode 0, or no read), else by their state (want 0: the ready ones,
    // want 2: those that landed since the last batch)
    auto take = [&](int64_t e, uint8_t want) {
        if (npend == 0) return true;
        const int16_t q = (e >= 0 && e < d.n_expert) ? miss_idx[(size_t) e] : (int16_t) -1;
        return q >= 0 ? mstate[(size_t) q] == want : (want == 0);
    };
    bool prefetch_active = (npend > 0 && d.cold_mode != 2);
    struct DispatchMultiGuard {
        ExpertDispatch& d;
        const int32_t* ids;
        int64_t n;
        bool& prefetch_active;
        ~DispatchMultiGuard() {
            if (prefetch_active && d.src != nullptr) {
                d.src->prefetch_end();
                prefetch_active = false;
            }
            for (int64_t i = 0; i < n; ++i) {
                const int64_t e = ids[i];
                if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
            }
        }
    } dispatch_guard{d, ids, n_tok * k, prefetch_active};
    int njobs = 0, njobs_all = 0;
    bool first_pass = true;
    uint8_t want = 0;
    double run_ms_extra = 0, cr_ms = 0;
    for (;;) {
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (!first_pass && (e < 0 || e >= d.n_expert || kind[i] != -1 || !take(e, want)))
                continue;   // a later batch: only the CPU entries of the experts that just landed
            if (first_pass && kind[i] == -1 && e >= 0 && e < d.n_expert && !take(e, 0)) continue;   // being read: a later batch
            if (e < 0 || e >= d.n_expert) { fail_expert_oor(d, i, n_tok * k, e); return; }
            if (kind[i] == -2) {            // STRATA_ROUTE_TAIL_SKIP: a skipped tail expert contributes zero
                std::memset(row, 0, (size_t) H * sizeof(float));
                ++d.tail_skipped;
                continue;
            }
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a remote/peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;                       // #588: PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU
                if (!((kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo < 0) {
                const uint8_t* zp[3] = {nullptr, nullptr, nullptr};
                const bool zc = d.cold_mode >= 3 && native && d.src->zc_roles(d.layers, e, zp);
                const uint8_t* b = zc ? zp[0] : d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
#if defined(__GNUC__) || defined(__clang__)
                __builtin_prefetch(b, 0, 3);
                __builtin_prefetch(b + 64, 0, 3);
                __builtin_prefetch(b + 128, 0, 3);
                __builtin_prefetch(b + 192, 0, 3);
#endif
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                nj.fmt = nullptr;
                if (zc) {   // 149-cold mode 3: the gate rows are the blob; up and down at their distance in the mapping
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(zp[1], 0, 3);
                    __builtin_prefetch(zp[1] + 64, 0, 3);
                    __builtin_prefetch(zp[2], 0, 3);
                    __builtin_prefetch(zp[2] + 64, 0, 3);
#endif
                    if (d.zc_fmt.size() < d.jobs_multi.size()) d.zc_fmt.resize(d.jobs_multi.size());
                    strata::kernels::cpu::NativeFmt& f = d.zc_fmt[(size_t) jo];
                    f = lay.fmt[(size_t) d.layers];
                    f.up_off = (size_t) ((uintptr_t) zp[1] - (uintptr_t) zp[0]);     // modular: the tensors' order
                    f.down_off = (size_t) ((uintptr_t) zp[2] - (uintptr_t) zp[0]);   // in the file does not matter
                    nj.fmt = &f;
                    ++d.cold_zc;
                }
            }
            if (d.jobs_multi[(size_t) jo].nt == MAXT) {
                // a window of 9..16 rows routes more than MAXT tokens to this expert: the kernels and the pool's scratch
                // take MAXT tokens a job, so the rest are a further job over the same blob (each token's rows are its own,
                // so the split changes no value; the blob is read once more)
                const int16_t prev = jo;
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = d.jobs_multi[(size_t) prev].blob;
                nj.fmt = d.jobs_multi[(size_t) prev].fmt;
                nj.nt = 0;
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? nact_base + (size_t) t * kNativeActBytes : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    if (npend == 0) break;
    // 149-cold: run this batch now (the ready experts, then each landed group), then wait for the next landing
    {
        const auto b0 = std::chrono::steady_clock::now();
        if (njobs > 0) {
            if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
            else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
            ++d.cold_batches;
        }
        const auto b1 = std::chrono::steady_clock::now();
        const double bm = std::chrono::duration<double, std::milli>(b1 - b0).count();
        run_ms_extra += bm;
        if (first_pass) { d.ms_cold_cr += bm; cr_ms = bm; }
        else d.ms_cold_cc += bm;
        if (first_pass) d.cold_ready += njobs;
        // the computed ones' job slots are free again (an expert is in one batch only)
        for (int jx = 0; jx < njobs; ++jx) d.jobs_multi[(size_t) jx].nt = 0;
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert) d.job_of[(size_t) ids[i]] = -1;
        if (!first_pass) for (int64_t m = 0; m < n_miss_list; ++m) if (mstate[m] == 2) mstate[m] = 3;
        njobs_all += njobs;
        njobs = 0;
        first_pass = false;
        want = 2;
        bool left = false;
        bool any_landed = false;
        for (int64_t m = 0; m < n_miss_list; ++m) {
            if (mstate[m] == 1) left = true;
            else if (mstate[m] == 2) { left = true; any_landed = true; }
        }
        if (!left) break;
        if (!any_landed) {
            const auto w0 = std::chrono::steady_clock::now();
            (void) d.src->wait_landed(d.layers, miss, n_miss_list, mstate);
            d.ms_cold_wait += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
        }
    }
    }
    if (npend > 0) {
        d.src->prefetch_end();
        prefetch_active = false;
        const FileExpertSource* fs = as_file_expert_source(d.src);
        const double r_ms = d.cold_mode == 2 ? cold_r_ms : (fs != nullptr ? fs->async_fill_us() / 1e3 : 0.0);
        ++d.cold_layers;
        d.cold_pending += npend;
        d.ms_cold_r += r_ms;
        d.ms_cold_hide += std::min(r_ms, cr_ms);   // what an overlap can hide of this layer's reads at most
        njobs = njobs_all;
        d.ms_run += run_ms_extra;    // the batches ran inside the job loop: the pool's time stays the pool's
        d.ms_jobs -= run_ms_extra;
    }
    const auto c3 = std::chrono::steady_clock::now();
    if (d.plan != nullptr) d.plan->cpu_jobs = njobs;
    pt("run", njobs);
    if (njobs > 0 && npend == 0) {
        if (native) d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], d.jobs_multi.data(), njobs, arithmetic);
        else d.pool->run_split_multi(d.jobs_multi.data(), njobs);
    }
    prefetch_next_layer_misses();
    if (!finish_remote_experts(d, out)) return;
    if (d.peer != nullptr) {                 // multi-GPU: the second GPU's rows, into the same mapped rows
        static thread_local std::string perr;
        perr.clear();
        if (!d.peer->finish(out, perr)) {
            std::fprintf(stderr, "strata: %s (layer %lld)\n", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    pt("ran");
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    // DispatchMultiGuard clears job_of once on every exit, including this one.
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);
        // STRATA_EXPERT_NIBBLE=1: this split computes a resident expert with the GGUF-block kernels and admits + fills
        // a missed one with its GGUF blob - neither may meet a layer whose slots hold 4-bit codes (a native pack's
        // experts run in the verify windows, so this is the backstop, never the path)
#if STRATA_EXPERT_NIBBLE_BUILT   // compiled out of every other build: nothing is added to the hit split there
        if (strata::core::nibble::layer(d.layers).on)
            strata::core::nibble::fatal(d.layers, "the expert source's hit split (expert_hit_run)",
                                        "it computes resident experts as GGUF blocks and fills slots with GGUF blobs");
#endif

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                static thread_local std::string ferr;
                ferr.clear();
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) strata::kernels::cpu::expert_layout().blob_bytes(d.layers))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                d.src->note_async_read(b, cs);   // #1237: a page-locked stage buffer is not recycled under the queued copy
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **R4.2h: THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, and `bench/micro/act_quant_parity.cu` measured **80 of 80 chunks differing by
        // up to 4.761e-04 relative**.  `quantize_q8_0_scaled` adopts the CPU's rule and scale, and the kernel
        // takes the fp32 array.  Falling back to the old path would silently reintroduce the divergence, so
        // the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales (R4.2h)";
            return;
        }
        strata::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale, strata::kernels::cpu::H,
                                              cs);
        if (d.hit_cpu_order)
            strata::kernels::moe_hit_grouped_s2_cpu_order(d.cache_base, d.d_slot, d.d_dst, d.n_hits,
                d.cache_blob, d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        else
            strata::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) cudaEventRecord((cudaEvent_t) d.hit_done, cs);
        // The A/B arm: ONE driver entry here, and nothing else changes.  If the work was waiting for the host
        // to enter the driver, this is what lets it start while the pool runs.
        if (d.hit_poke && d.hit_done != nullptr) (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    strata::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}
