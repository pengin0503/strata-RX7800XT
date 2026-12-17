// Split from verify.cpp: Verifier::record_window wrapper (setup, pre/GDN) and diagnostic reports.
// ================================ THE WINDOW, AS CAPTURED ================================
//
// Plan v0.3 P6 (split window): with `groups_ == 2` the window's tokens are cut into two groups A = [0, T/2 up) and
// B = the rest, and the stream is ordered
//
//     pre(0,A) pre(0,B) | post(0,A) pre(1,A) | post(0,B) pre(1,B) | post(1,A) pre(2,A) | ...
//
// so the CPU computes A's experts of layer l while the GPU runs B's mixer and router of layer l, and B's experts
// while the GPU combines A and runs A's layer l+1.  B's mixer only needs A's mixer of the same layer (K/V, GDN
// state), never A's experts, so nothing waits that did not wait before.  Every token's arithmetic is unchanged.
// Lock-free per-process atomic env caches and Zen 5 prefetch helper for Verifier::record_window.
namespace {
inline void vr_prefetch_r(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

inline long vr_parse_long(const char* s, long def) noexcept {
    if (s == nullptr || *s == '\0') return def;
    char* endp = nullptr;
    const long v = std::strtol(s, &endp, 10);
    return (endp != s) ? v : def;
}

inline int vr_env_dummy_nodes() noexcept {
    static std::atomic<int> cache{(std::numeric_limits<int>::min)()};
    int v = cache.load(std::memory_order_relaxed);
    if (v != (std::numeric_limits<int>::min)()) return v;
    const long parsed = vr_parse_long(std::getenv("STRATA_DUMMY_NODES"), 0L);
    v = (parsed < -1000000L) ? -1000000 : (parsed > 1000000L ? 1000000 : static_cast<int>(parsed));
    cache.store(v, std::memory_order_relaxed);
    return v;
}

inline bool vr_env_dec_batch() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv("STRATA_DEC_BATCH");
    v = (e == nullptr || vr_parse_long(e, 0L) != 0L) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

inline bool vr_env_batch_slot_runs() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv("STRATA_BATCH_SLOT_RUNS");
    v = (e != nullptr && vr_parse_long(e, 0L) != 0L) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

#if !defined(STRATA_GPU_METAL)
inline bool vr_env_route_tail_renorm() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    v = route_tail_renorm_env_on(std::getenv("STRATA_ROUTE_TAIL_RENORM")) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}
#endif

inline bool vr_env_df_pdl_present() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    v = (std::getenv("STRATA_DF_PDL") != nullptr) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

inline int vr_env_l2_pf() noexcept {
    static std::atomic<int> cache{(std::numeric_limits<int>::min)()};
    int v = cache.load(std::memory_order_relaxed);
    if (v != (std::numeric_limits<int>::min)()) return v;
    const long parsed = vr_parse_long(std::getenv("STRATA_L2_PF"), 0L);
    v = (parsed < -1000000L) ? -1000000 : (parsed > 1000000L ? 1000000 : static_cast<int>(parsed));
    cache.store(v, std::memory_order_relaxed);
    return v;
}

inline bool vr_env_swift_mall_cold_off() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* cold = std::getenv("STRATA_SWIFT_MALL_COLD");
    v = (!cold || !*cold || std::strcmp(cold, "0") == 0) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

inline long vr_env_l2_pf_mib() noexcept {
    static std::atomic<long> cache{(std::numeric_limits<long>::min)()};
    long v = cache.load(std::memory_order_relaxed);
    if (v != (std::numeric_limits<long>::min)()) return v;
    v = vr_parse_long(std::getenv("STRATA_L2_PF_MIB"), 0L);
    cache.store(v, std::memory_order_relaxed);
    return v;
}

// 0 => '0' (off), 1 => '1' (legacy batched), 2 => unset/other (default on for kv batch)
inline int vr_env_ple_batch_mode() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v;
    const char* e = std::getenv("STRATA_PLE_BATCH");
    if (e == nullptr) v = 2;
    else if (e[0] == '0') v = 0;
    else if (e[0] == '1') v = 1;
    else v = 2;
    cache.store(v, std::memory_order_relaxed);
    return v;
}

inline bool vr_env_df_ple() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv("STRATA_DF_PLE");
    v = (e != nullptr && vr_parse_long(e, 0L) != 0L) ? 1 : 0;
    cache.store(v, std::memory_order_relaxed);
    return v != 0;
}

#if !defined(STRATA_USE_HIP)
// -1 => unset or negative (use device_is_sm75()), 0 => off, 1 => on
inline int vr_env_qil() noexcept {
    static std::atomic<int> cache{-2};
    int v = cache.load(std::memory_order_relaxed);
    if (v != -2) return v;
    const char* e = std::getenv("STRATA_QIL");
    if (e == nullptr) {
        v = -1;
    } else {
        const long parsed = vr_parse_long(e, 0L);
        v = (parsed < 0L) ? -1 : (parsed != 0L ? 1 : 0);
    }
    cache.store(v, std::memory_order_relaxed);
    return v;
}
#endif
}  // namespace

bool Verifier::record_window(int T, cudaStream_t cs, bool& bitplane, std::string& err, bool* hc_folded, uint8_t* hc_input,
                             strata::kernels::q6_head_reduce::WideRoute* q6_wide, uint8_t* page_wave, uint8_t* wide_masks,
                             uint8_t* head_screen, VerifySelfCommitCapture* commit_capture) {
    if (head_screen) *head_screen = 0;
    QsaPageWaveCoverage page_coverage, masks_coverage;
    if (wide_masks) *wide_masks = 0;
    if (page_wave) *page_wave = 0;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* page_opt = std::getenv("STRATA_VERIFY_QSA_PAGE_WAVE");
    const bool page_asked = page_opt && (page_opt[0] == '0' || page_opt[0] == '1') && !page_opt[1];
#endif
    bitplane = false;
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const WeightTable& wt = *wt_;
    if (wt.report().hc_compact_up_elements) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        const bool compact_supported = hc_up_exact_q8::compact_rows(T) && !batch_rec_ && rdna_gr_up_exact_q8_supported(true);
#else
        const bool compact_supported = false;
#endif
        if (!compact_supported) {
            err = "verify: compact exact HC Up requires the admitted narrow RDNA reader";
            return false;
        }
    }
    SessionState& ss = *ss_;
    const int64_t N = g.n_embd, HC = g.hc, K = ss.k, C = g.ssm_conv_channels, ZV = g.ssm_value_dim;
    const int64_t HV = g.ssm_v_heads, HK = g.ssm_k_heads, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const int64_t IQ = g.idx_q_heads, ID = g.idx_key_dim, NE = g.n_expert, MT = max_t_;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const uint64_t gdn_state_floats = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const uint64_t gdn_floats = gdn_state_floats + (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    const int64_t HS = (int64_t) NG_HIST * NG_HC_DIM;
    const int64_t TS = (s.idx_block - 1) * ID;
    const bool ple_on = ss.ple.ready() && ple_stage();
    auto Rt = [&](int t) { return R_ + (size_t) t * HC * N; };
    // a batch window is one group; a window past kVerifyMaxT tokens is always two (--lookup-max-t: each group holds
    // at most kVerifyMaxT, what the per-group kernels and the CPU experts take)
    const int G = ((split_ && T >= 2) || T > kVerifyMaxT) && !batch_rec_ ? 2 : 1;
    // Sample dispatch switches per recorded window (never per process).
    // This keeps producer/consumer decisions paired and avoids rescanning
    // the environment for every projection, layer and split group.
    const bool qfuse = g_qfuse();
    const bool mmvq_il = g_mmvq_il();
    const bool qdedup_enabled = g_qdedup();
    const bool qb_q4 = env_opt_bool("STRATA_DF_QB_Q4") != 0;
    const bool split_attn = env_nonzero("STRATA_QSA_SPLIT_ATTN");
    const bool use_router_256 = native_router_256_on() && NE == 256 && K == 8;
    const float route_prior = g_route_prior();
    const bool sh_stream_enabled = sh_stream_on();
    const bool sh_fork = sh_stream_enabled && !prof_on_ && sh_cs_ != nullptr && ev_fork_ != nullptr && ev_join_ != nullptr;
    const bool sh_fork_late = sh_fork && env_default_on("STRATA_SH_FORK_LATE") && !ar_on();
    const bool sh_reuse_enabled = sh_fork && env_default_on("STRATA_SH_Q8_REUSE");
    const int dummy = vr_env_dummy_nodes();
    // Pipelined windows must wait for the host verdict/snapshot fence before mutating state.
    const bool swift_solo = swift_no_qsa_tail_ && lb_ == 0 && le_ == g.n_layers &&
                            next_ == nullptr && hand_in_ == nullptr && hand_out_ == nullptr;
    const auto commit_mode = verify_self_commit_capture(T, always_publish_, batch_rec_, qfuse,
                                                         T == 1 && one_token_self_commit(), swift_solo);
    if (commit_capture) *commit_capture = commit_mode;
    const bool self_commit = commit_mode.self;
    const bool dec_batch = vr_env_dec_batch();
    // A batch window's rows that belong to one slot (its token, then its proposals: --batch-mtp, the pipelined groups'
    // drafts) take the solo window's launches over that run: the K/V and indexer appends, the block scores, the top-k,
    // a streamed K/V's resolve and the attention once per run instead of once per row.  They are the same kernels with
    // n rows instead of 1, as the solo window runs them over its rows.  Opt-in (#5864, off until the two-card
    // measurement): STRATA_BATCH_SLOT_RUNS=1; unset, row by row, as before.
    const bool slot_runs_env = vr_env_batch_slot_runs();
    const bool slot_runs = batch_rec_ && dec_batch && slot_runs_env;
    // the end of the run of rows of row `first`'s slot in [first, end) (one row when the runs are off)
    auto run_end = [&](int first, int end, bool on) {
        int t = first + 1;
        while (on && t < end && brow_[t] == brow_[first]) ++t;
        return t;
    };
    // fork 34a35db: the GDN gates and the QSA indexer beside the projections (STRATA_SIDE_MIXER=1; 0 / unset = in line)
    const int side_mixer_mode = g_side_mixer();
    const bool side_mixer = side_mixer_mode >= 1 && side_ != nullptr && mfork_ != nullptr && mjoin_ != nullptr;
    const bool batch_side = batch_rec_ && batch_side_mixer_on();
    const bool side_proj = side_mixer_mode >= 2 && side2_ != nullptr && pfork_ != nullptr && pjoin_ != nullptr &&
                           (!batch_rec_ || batch_side);   // fork b063c13: the GDN gate projection, the QSA queries
    auto branch = [&](cudaEvent_t e, cudaStream_t from, cudaStream_t to, const char* what) {
        if (to == side_) note_prio_fork(from);   // STRATA_GRAPH_PRIO: where the high-priority branch leaves cs
        if (cudaEventRecord(e, from) == cudaSuccess && cudaStreamWaitEvent(to, e, 0) == cudaSuccess) return true;
        err = std::string("verify: the mixer branch could not ") + what;
        return false;
    };
    // a batch window's rows each read their own slot's indexer: in line unless STRATA_BATCH_SIDE_MIXER=1
    const bool sidem = side_mixer && (!batch_rec_ || batch_side);
    auto stamp = [&](int64_t l, int i, int grp) {
        if (prof_on_ && grp == 0) gpu_stamp(prof_, (int) (l * kProfPer + i), cs);
        if (trace_m_ != nullptr) gpu_stamp(trace_m_, (int) ((l * kProfPer + i) * 2 + grp), cs);   // #649
    };
    const int tb_[2] = {0, (T + 1) / 2}, te_[2] = {G == 2 ? (T + 1) / 2 : T, T};
    // S26 STRATA_LFUSE=1: where the shared expert's gate / scale fusions apply (the paths they replace are the ones taken)
    const bool lfuse = g_lfuse() && ar_on() && native_moe_combine_enabled() && dec_batch &&
                       shared_expert_native_bf16_enabled();
    const bool lfuse_gate = lfuse && g_lfuse_gate();
    const bool lfuse_pair = lfuse && g_lfuse_pair();
    bool sg_gated_[2] = {false, false};   // per group: the combine applies the shared gate
    if (!batch_rec_) groups_[T] = G;
    // Programmatic dependent launch (pdl.hpp; sm_90+, opt-in: STRATA_DF_PDL=1): the window's quantizations and dense
    // projections may start while the kernel before them finishes, loading their weights before they wait for its
    // output.  Only a launch whose predecessors in the graph are all kernels gets programmatic edges; every value is
    // the same as without them.
    const bool dev_hits = !batch_rec_ && device_hits_active();
#if defined(STRATA_GPU_METAL)
    constexpr bool tail_renorm_env = false;
#else
    const bool tail_renorm_env = vr_env_route_tail_renorm();
    const strata::core::ColdDynamicTopKConfig cold_topk_cfg = strata::core::ColdDynamicTopKConfig::from_env();
#endif
    const bool pdl_on = G == 1 && pdl_supported() && (vr_env_df_pdl_present() || ((ar_on() || dev_hits) && !batch_rec_));
    struct PdlScope {
        bool prev;
        explicit PdlScope(bool on) : prev(pdl_scope()) { pdl_scope() = on; }
        ~PdlScope() { pdl_scope() = prev; }
    } pdl_window(pdl_on);
    // BW-MEASURE (dispatch counters, include/strata/core/dispatch_stats.hpp): the window's counts go to the bin of this T and graph kind
    // (0 = zero-doorbell all-resident, 1 = doorbell graph with CPU / PCIe experts, 2 = batch)
    strata::dispatch::Scope dsp_scope(T, batch_rec_ ? 2 : (ar_on() ? 0 : 1));
    strata::dispatch::notef("win groups=%ld all_resident=%ld device_plan=%ld", (long) G, (long) ar_on(), (long) (dev_hits ? 2 : device_plan_));
    strata::dispatch::notef("win pdl=%ld side_mixer=%ld side_proj=%ld", (long) pdl_on, (long) side_mixer_mode, (long) side_proj);
    strata::dispatch::notef("win df_branch=%ld sh_stream=%ld prof=%ld", (long) (df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer), (long) sh_stream_enabled, (long) prof_on_);
    // STRATA_DF_BRANCH: mixer work that reads only the layer's input runs on a side stream inside the graph.  fork(i)
    // makes side i depend on everything captured on `cs` so far, join(i) makes `cs` depend on everything captured on
    // side i: a branch never races with what came before its fork or after its join.  Not in a split or batch window,
    // nor under the stage profiler (whose stamps are on `cs`).
    // BW-5 (STRATA_L2_PF=1, default off; CUDA and HIP): while the graph waits for the CPU experts' rows, a low-priority side
    // stream pulls the NEXT layer's dense weights (the GGUF-form projections, the hyper-connection and router weights,
    // the shared expert's) into the L2 / Infinity Cache with prefetch hints.  The hints read and write nothing: the window's values
    // are the same bits.  STRATA_L2_PF_MIB=n keeps only the first n MiB of a layer's weights (in the order the layer
    // reads them), STRATA_L2_PF_BLOCKS the grid size.  One-token and all-resident windows are left alone.
    const int l2pf_env = vr_env_l2_pf();
    std::vector<strata::kernels::L2PrefetchSet> l2pf;
    const bool l2pf_supported = swift_mall_
        ? swift_mall::window(T, G, batch_rec_, prof_on_, ar_on(), dev_hits, swift_topk_.enabled())
        : vr_env_swift_mall_cold_off();
    if (l2pf_supported && l2pf_env != 0 && G == 1 && !batch_rec_ && !prof_on_ && !ar_on()) {
        const long l2pf_mib_raw = vr_env_l2_pf_mib();
#if defined(STRATA_USE_HIP)
        // Enforce <= 52 MiB safe MALL cap on gfx1101 (64 MiB Infinity Cache).
        const long l2pf_mib = (l2pf_mib_raw > 0 && l2pf_mib_raw <= 52L) ? l2pf_mib_raw : 52L;
#else
        const long l2pf_mib = l2pf_mib_raw;
#endif
        struct L2PfEntry {
            int32_t layer;
            int32_t rank;
            const void* ptr;
            uint64_t bytes;
        };
        const auto& all_wt = wt.all();
        std::vector<L2PfEntry> entries;
        entries.reserve(all_wt.size());
        for (const auto& kv : all_wt) {
            const std::string& nm = kv.first;
            if (nm.size() <= 4 || nm.compare(0, 4, "blk.") != 0) continue;
            char* endp = nullptr;
            const long li = std::strtol(nm.c_str() + 4, &endp, 10);
            if (endp == nm.c_str() + 4 || li < 0 || li >= (long) g.n_layers) continue;
            const WeightRef& w = kv.second;
            const void* p = nullptr;
            uint64_t b = 0;
            if (w.hc_q8 != nullptr) { p = w.hc_q8; b = (uint64_t) w.elements / 32 * 34; }
            else if (w.native_data != nullptr) { p = w.native_data; b = w.native_bytes; }
            else if (w.data != nullptr && w.resident) { p = w.data; b = w.bytes; }
            if (p == nullptr || b == 0) continue;
            // the order the layer reads them: the attention-side hyper-connection, the mixer / projections, the FFN side
            const int32_t rank = nm.find("hc_attn_") != std::string::npos ? 0
                                 : (nm.find("attn_") != std::string::npos || nm.find("ssm_") != std::string::npos || nm.find("indexer") != std::string::npos) ? 1
                                 : nm.find("hc_ffn_") != std::string::npos ? 2
                                 : nm.find("gate_inp") != std::string::npos ? 3 : 4;
            entries.push_back({static_cast<int32_t>(li), rank, p, b});
        }
        std::stable_sort(entries.begin(), entries.end(), [](const L2PfEntry& a, const L2PfEntry& b) {
            return a.layer != b.layer ? a.layer < b.layer : a.rank < b.rank;
        });
        l2pf.resize((size_t) g.n_layers);
        const uint64_t cap_bytes = l2pf_mib > 0 ? ((uint64_t) l2pf_mib << 20) : 0ULL;
        uint64_t max_layer = 0;
        for (size_t idx = 0; idx < entries.size();) {
            const int32_t li = entries[idx].layer;
            auto& dst = l2pf[(size_t) li];
            uint64_t kept = 0;
            while (idx < entries.size() && entries[idx].layer == li) {
                if (cap_bytes == 0ULL || kept < cap_bytes) {
                    uint64_t b = entries[idx].bytes;
                    if (cap_bytes > 0ULL && kept + b > cap_bytes) b = cap_bytes - kept;
                    dst.add(entries[idx].ptr, b);
                    kept += b;
                }
                ++idx;
            }
            max_layer = std::max<uint64_t>(max_layer, (uint64_t) dst.total_bytes);
        }
        static std::atomic<bool> l2pf_said{false};
        if (!swift_mall_ && !l2pf_said.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "strata: STRATA_L2_PF=%d: next-layer dense-weight L2 prefetch while the window waits for CPU experts (largest layer %.1f MiB%s)\n",
                         l2pf_env, (double) max_layer / 1048576.0, l2pf_mib > 0 ? ", capped" : "");
        }
    }
    const bool br = df_branch_ && G == 1 && !batch_rec_ && !prof_on_ && !side_mixer;   // STRATA_SIDE_MIXER wins
    auto fork = [&](int i) { return branch(df_fork_, cs, df_side_[i], "fork"); };
    auto join = [&](int i) { return branch(df_join_[i], df_side_[i], cs, "join"); };
    // Both the shared expert and the next-layer L2 prefetch may use this
    // stream. A missing event would allow reads before their inputs are ready.
    auto fork_shared = [&] {
        note_prio_fork(cs);
        if (cudaEventRecord(ev_fork_, cs) == cudaSuccess &&
            cudaStreamWaitEvent(sh_cs_, ev_fork_, 0) == cudaSuccess) return true;
        err = "verify: shared stream fork failed";
        return false;
    };
    auto finish_shared = [&] {
        note_prio_tail(sh_cs_, -1);
        if (cudaEventRecord(ev_join_, sh_cs_) == cudaSuccess) return true;
        err = "verify: shared stream join record failed";
        return false;
    };
    const int64_t nQall = g.n_qsa_layers();
    // a batch window: row t is slot t, whose state lives in its own session
    auto slot_ss = [&](int t) -> SessionState& { return batch_rec_ ? *slots_[(size_t) brow_[t]] : ss; };
    const int hrow0 = batch_rec_ ? row_base_ : 0;   // a slot group's own hand-off rows
    // STRATA_BATCH_SELF_COMMIT: the window keeps its rows (no commit graph, nothing to snapshot for one)
    const bool keep_rows = batch_rec_ && batch_self_commits(brow_, T);
    const bool ple_log = ple_history_log_ && !batch_rec_;

    // ---- the window's inputs, from mapped staging.  With branches the steps and positions (first read by the first
    // layer's mixer) cross PCIe on side 1 beside the embedding and the first hyper-connection read.
    const bool multi_inputs = verify_multi_copy("STRATA_VERIFY_INPUT_MULTI");
    if (br || (!swift_compact_positions_ && !multi_inputs)) copy_i32_from_mapped(tok_, m_tok_, T, cs);
    bool inputs_pending = false;
    cudaStream_t in_s = cs;
    if (br) {
        if (!fork(1)) return false;
        in_s = df_side_[1];
        inputs_pending = true;
    }
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (swift_compact_positions_) {
        copy_swift_verify_packet(T, MT, br ? nullptr : tok_, m_tok_, step_, m_step_, pos_, in_s);
    } else
#endif
    if (multi_inputs) {
        copy_window_inputs(T, MT, NH, NKV, IQ, kStepCount, br ? nullptr : tok_, m_tok_,
                           step_, m_step_, pos_, m_pos_, in_s);
    } else {
        copy_i32_from_mapped(step_, m_step_, (int64_t) T * kStepCount, in_s);
        copy_i32_from_mapped(pos_, m_pos_, (int64_t) MT * (NH + NKV + IQ), in_s);
    }
    // Variant 2: all QSA layers see the same chronological IDs, in a
    // dedicated T x cap allocation (not shared with router IDs). Rebuild
    // once per replay from this window's uploaded steps. The existing
    // input join precedes the first mixer, including side-stream forks.
    if (sel_dense_) qsa_block_topk_ref(nullptr, step_, T, max_blocks_, cap_, s, sel_, in_s);
    // per-ROW positions of the K rows [t][NKV] and the indexer query rows [t][IQ] (for batched RoPE)
    const int32_t* pos_k = pos_ + MT * NH;
    const int32_t* pos_i = pos_ + MT * (NH + NKV);

    // ---- the embeddings, broadcast to the hc streams - or, in a later stage of a layer split, the previous stage's
    // residual, pending write and inject (see set_stage)
    const int64_t HB = Verifier::handoff_floats(g);
#if defined(__linux__) && defined(STRATA_USE_HIP)
    const bool multi_handoff = !prof_on_ && trace_m_ == nullptr && verify_multi_copy("STRATA_VERIFY_HANDOFF_MULTI");
#else
    const bool multi_handoff = false;
#endif
    if (lb_ > 0) {
        const float* hin = hand_in_ + (size_t) hrow0 * HB;   // the group's rows: [R][bo][inj] contiguous
        // the overlapped split: this graph was launched before the previous stage finished - wait for its hand-off
        if (hflag_in_d_ != nullptr && !batch_rec_) wait_handoff(hflag_in_d_, 1u, herr_d_, g_split_wait_ns, cs);
        const MappedCopy ranges[3] = {
            {R_, hin, (int64_t) T * HC * N},
            {bo_, hin + (size_t) T * HC * N, (int64_t) T * N},
            {inj2_, hin + (size_t) T * (HC + 1) * N, (int64_t) T * HC}};
        copy_split_handoff(ranges, cs, multi_handoff);
    } else if (const NativeEmbed* ne = native_embed()) {       // plan v0.3 P6: the GGUF-form table
        ne->gather_dev(tok_, T, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    } else {
        const WeightRef* w = wt.find("token_embd.weight");
        if (w == nullptr || w->codebook_iq4nl || (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8)) {
            err = "verify: token_embd.weight is missing or not an S2/S4/S8 tensor";
            return false;
        }
        const auto* codes = (const uint8_t*) w->data;
        const auto* scales = (const float*) (codes + w->codes_bytes);
        const auto* offsets = w->has_offset ? (const float*) (codes + w->codes_bytes + w->scales_bytes) : nullptr;
        const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
        const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
        embedding_gather_dev(codes, scales, offsets, tok_, T, w->ne0, w->code_bits, w->code_bias, w->group_elems,
                             row_codes, row_groups, emb_, cs);
        broadcast_streams(emb_, R_, N, (int) HC, T, cs);
    }

    // per-layer state indices (GDN and QSA layers are numbered separately; stack-backed for <=256 layers)
    int64_t gdn_idx_stack[256], qsa_idx_stack[256];
    std::vector<int64_t> gdn_idx_heap, qsa_idx_heap;
    int64_t* gdn_idx = gdn_idx_stack;
    int64_t* qsa_idx = qsa_idx_stack;
    if (g.n_layers > 256) {
        gdn_idx_heap.assign((size_t) g.n_layers, -1);
        qsa_idx_heap.assign((size_t) g.n_layers, -1);
        gdn_idx = gdn_idx_heap.data();
        qsa_idx = qsa_idx_heap.data();
    } else {
        std::fill_n(gdn_idx_stack, (size_t) g.n_layers, -1);
        std::fill_n(qsa_idx_stack, (size_t) g.n_layers, -1);
    }
    {
        int64_t qi = 0, gi = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (is_qsa_layer(g, l)) qsa_idx[(size_t) l] = qi++;
            else gdn_idx[(size_t) l] = gi++;
        }
    }

    // Window-invariant flags, strides, and device/env queries hoisted out of per-layer recording loops.
    const bool native_experts_active = strata::kernels::cpu::expert_layout().native;
    const size_t q8_row_bytes = (size_t) (N / 32) * 36;
    const int ple_batch_mode = vr_env_ple_batch_mode();
    const bool ple_batch_env = (ple_batch_mode != 0);
    const bool ple_batch = (ple_batch_mode == 1);
    const bool ple_post_env = vr_env_df_ple();
#if !defined(STRATA_USE_HIP)
    const int qil_env = vr_env_qil();
    const bool qil_enabled = mmvq_il && (qil_env >= 0 ? qil_env != 0 : device_is_sm75());
#endif
    const bool mk_window_ok = gdn_commit_log_ == nullptr && g_megakernel() && mk_counters_ != nullptr && lb_ == 0 && le_ == g.n_layers &&
                              next_ == nullptr && !br && !sidem && !side_proj && !batch_rec_ && !self_commit;
    const bool fuse_ab_window = fuse_convab_on() && !br && !batch_rec_ && !prof_on_ && !sidem;
    const bool batch_qsa_stream_opt = batch_rec_ && batch_qsa_stream_opt_on();
    const bool nat_qsa = native_qsa_enabled();
    const bool nat_rope = native_rope_enabled();
    const auto& rscale = rope_scaling();
    const bool fuse_nr_hd = nat_qsa && nat_rope && native_norm_rope_usable((int) HD, (int) s.n_rot);
    const bool fuse_nr_id = nat_qsa && nat_rope && native_norm_rope_usable((int) ID, (int) s.n_rot);

    // ---------------------------------------------------------------- pre(l, group): up to the ring
    hc_fold_once::Receipt fold_receipt, input_receipt, down_pair_receipt, local_q8_receipt, exact_down_receipt;
    const bool request_fold = hc_folded && hc_fold_once::requested(
        std::getenv("STRATA_RDNA_GR_FOLD_ONCE"), std::getenv("STRATA_RDNA_GR_FOLD_MULTI"),
        T, batch_rec_, lb_, le_, g.n_layers);
    // qfull_ is a separate arena slice, T * NH * 2 * HD. The Q|gate
    // producer forks only after the first HC read on cs, and every QSA
    // branch joins and finishes the gate before the second HC read.
    // Split groups borrow disjoint rows, never another group's tile.
    const bool request_input = request_fold && hc_input && qfull_ &&
        hc_fold_once::input_requested(std::getenv("STRATA_RDNA_GR_INPUT_ONCE"), request_fold, NH * 2 * HD);
    const uint8_t input_mods = request_input ? hc_fold_once::input_mods(
        std::getenv("STRATA_RDNA_GR_INPUT_DOWN_PAIR"), std::getenv("STRATA_RDNA_GR_INPUT_UP_Q8"), T) : 0;
    const bool request_exact_down = request_input && T == 1 && env_opt_bool("STRATA_RDNA_GR_INPUT_DOWN_Q8") == 1;
    auto pre = [&](int64_t l, int grp, int64_t step_idx, bool clear_pending = false) -> bool {
        const int tb = tb_[grp], te = te_[grp], n = te - tb;
        stamp(l, 0, grp);
        const LayerView v(wt, l);
        static constexpr const char* kHcNames[2][4] = {
            {"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
            {"hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"},
        };
        const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
        for (int h = 0; h < 2; ++h) {
            wn[h] = need(v, kHcNames[h][0], err);
            wd[h] = need(v, kHcNames[h][1], err);
            wu[h] = need(v, kHcNames[h][2], err);
            wi[h] = need(v, kHcNames[h][3], err);
            if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
        }
        // the previous layer's FFN write, folded into this layer's first read (a control vector after it has
        // already applied it)
        bool pending = !clear_pending && l > 0 && !cvec().covers(l - 1);
        if (l == 1 && ple_on) {
            if (grp == 0) {
                const bool needs_wait = verify_ple_wait_needed(ar_on(), device_plan_);
                if (packed_ple_window(T)) {
                    // The host publishes raw bytes before the same flag
                    // that protected FP32; decode replaces, not follows,
                    // the mapped copy node.
                    if (needs_wait) wait_flag_ge(m_flag_, 1, cs);
                    if (!enqueue_dequant_q8_0(reinterpret_cast<const uint8_t*>(m_ple_), ple_, int64_t(T) * N, cs)) {
                        err = "verify: packed Q8_0 PLE expansion launch failed";
                        return false;
                    }
                } else {
#if defined(__linux__) && defined(STRATA_USE_HIP)
                    const bool fuse_ple = !prof_on_ && !batch_rec_ && trace_m_ == nullptr &&
                                          env_opt_bool("STRATA_PLE_FUSED_WAIT_COPY") == 1;
                    copy_ple_window_input(needs_wait, fuse_ple, T, N,
                        [&] { wait_flag_ge(m_flag_, 1, cs); },
                        [&] { copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs); },
                        [&] { copy_unmasked_rows_from_mapped_after(m_flag_, 1, ple_, m_ple_, T, N, cs); });
#else
                    if (needs_wait) wait_flag_ge(m_flag_, 1, cs);
                    copy_from_mapped(ple_, m_ple_, (int64_t) T * N, cs);
#endif
                }
            }
            float* normalized = (float*) ((uint8_t*) ss.ple.scratch + ple_block_scratch_bytes());
            // ple_batch_env and ple_batch are hoisted to window scope via vr_env_ple_batch_mode().
            const bool ple_batch_kv = ple_batch_env && dec_batch && n > 1 && ss.ple.w.key_bf16 != nullptr &&
                                      ss.ple.w.value_bf16 != nullptr && ple_native_bf16_enabled() &&
                                      ple_native_postops_enabled();
            // S25 (STRATA_PLE_BATCH=1): the key and value projections depend only on each row's n-gram embedding, so
            // the group's rows run through the multi-row forms of the same kernels (the weights read once); every
            // row's arithmetic is the single-row call's. The history-dependent rest stays row by row.
            PleWeights pw = ss.ple.w;
            const bool nkey = pw.key_native_data != nullptr && pw.key_bf16 == nullptr;
            const bool batched = !ple_batch_kv && ple_batch && n > 1 && (pw.key_bf16 != nullptr || nkey) && ple_native_bf16_enabled();
            if (ple_batch_kv) {
                try {
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.key_bf16,
                                              xn_ + (size_t) tb * HC * N, HC * N, N, HC * N, n, cs);
                    bf16_gemv_fp32_mmvf_multi(ple_ + (size_t) tb * N, N, ss.ple.w.value_bf16,
                                              z_ + (size_t) tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE multi: ") + e.what();
                    return false;
                }
            } else if (batched) {
                try {
                    if (pw.key_bf16 != nullptr)
                        bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.key_bf16, ple_key_ + (size_t) tb * NG_HC_DIM,
                                                  NG_HC_DIM, N, NG_HC_DIM, n, cs);
                    else {
                        native_quantize_q8_1(ple_ + tb * N, xq_, (int) N, n, cs);
                        native_mmvq(pw.key_native_type, pw.key_native_data, xq_, ple_key_ + (size_t) tb * NG_HC_DIM,
                                    (int) N, NG_HC_DIM, n, cs);
                    }
                    bf16_gemv_fp32_mmvf_multi(ple_ + tb * N, N, pw.value_bf16, ple_val_ + tb * N, N, N, N, n, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE batch: ") + e.what();
                    return false;
                }
            }
            // STRATA_DF_PLE (opt-in: STRATA_DF_PLE=1): the window's post-projection steps in one pass, bitwise the per-token loop
            // below (the norms divide at run time as its norms do; the history advances token by token), which also
            // writes the commit's compact eviction log.  Scratch: layer 0's expert rows, combined by now, and the
            // hyper-connection read's `lo_`, which the read below rewrites.
            // ple_post_env is hoisted to window scope via vr_env_df_ple().
            const bool ple_post = ple_batch_kv && ple_post_env && !batch_rec_;
            // #783 PR-g (stuchapin909): the window's residual writes in one launch (STRATA_NO_MULTI_GR=1: per token)
            const bool multi_write = !ple_post && dec_batch && !g_no_multi_gr && n > 1;
            if (multi_write) gr_write_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, gs, Rt(tb), n, cs);
            if (ple_post) {
                float* qn = parts_ + (size_t) tb * K * N;           // n x 10240 (K * N = 25600 per row)
                float* gated = hit_out_ + (size_t) tb * K * N;      // n x 10240
                float* pgate = lo_ + (size_t) tb * g.hc_lr;         // n x 4
                try {
                    if (gr_native_mmvf_enabled())   // gr_write's native write for the n rows in one launch
                        native_gr_post_multi(Rt(tb), bo_ + tb * N, inj2_ + tb * HC, Rt(tb), (int) N, (int) HC, n, HC * N,
                                             N, HC, cs);
                    else
                        for (int t = tb; t < te; ++t) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                    if (ple_log)
                        native_ple_postops_batch_evict(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                       ss.ple.w, qn, gated, pgate, n, hist_snap_, tb, cs);
                    else
                        native_ple_postops_batch_snap(xn_ + (size_t) tb * HC * N, Rt(tb), z_ + (size_t) tb * N, ss.ple.hist,
                                                      ss.ple.w, qn, gated, pgate, n, hist_snap_ + (size_t) tb * HS, cs);
                } catch (const std::exception& e) {
                    err = std::string("verify PLE (window): ") + e.what();
                    return false;
                }
            } else
            for (int t = tb; t < te; ++t) {
                if (batched) { pw.pre_key = ple_key_ + (size_t) t * NG_HC_DIM; pw.pre_value = ple_val_ + t * N; }
                if (!multi_write) gr_write(Rt(t), bo_ + t * N, inj2_ + t * HC, gs, Rt(t), cs);
                PleOut po;
                po.normalized = normalized;
                po.result = Rt(t);
                float* hist = batch_rec_ ? slot_ss(t).ple_hist : ss.ple.hist;   // the row's own history
                try {
                    if (ple_batch_kv) {
                        ple_block_projected(xn_ + (size_t) t * HC * N, z_ + (size_t) t * N, Rt(t), hist,
                                            ss.ple.w, po, ss.ple.scratch, cs);
                    } else {
                        ple_block(ple_ + t * N, Rt(t), hist, pw, po, ss.ple.scratch, cs);
                    }
                    if (ple_log) {
                        ple_history_advance_evict(hist, normalized,
                                                  t > 0 ? hist_snap_ + (size_t) (t - 1) * NG_HC_DIM : nullptr, cs);
                    } else {
                        ple_history_advance(hist, normalized, cs);
                    }
                } catch (const std::exception& e) {
                    err = std::string("verify PLE: ") + e.what();
                    return false;
                }
                if (!keep_rows && !ple_log)
                    copy_from_mapped(hist_snap_ + (size_t) t * HS, hist, HS, cs);
            }
            pending = false;
        }
        auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
            strata::dispatch::notef("hc read: weights Q8_0 copies=%ld (0 = bf16 rows), half=%ld, qfuse=%ld", (long) (wd[half]->hc_q8 != nullptr), (long) half, (long) (qcnt_ != nullptr));
            FusedGrArgs fa[kFusedGrWideT];
            const auto* w_norm_p = (const float*) wn[half]->data;
            const auto* w_down_p = (const uint16_t*) wd[half]->data;
            const auto* w_up_p = (const uint16_t*) wu[half]->data;
            const auto* w_inj_p = (const uint16_t*) wi[half]->data;
            const auto* q8_down_p = (const uint8_t*) wd[half]->hc_q8;
            const auto* q8_up_p = (const uint8_t*) wu[half]->hc_q8;
            const auto* q8_inj_p = (const uint8_t*) wi[half]->hc_q8;
            const float* s_down_v = wd[half]->q8_scale;
            const float* s_up_v = wu[half]->q8_scale;
            const bool write_q8 = qcnt_ != nullptr;
            const bool write_q8_nat = write_q8 && half != 0 && native_experts_active;
            for (int t = tb; t < te; ++t) {
                FusedGrArgs& a = fa[t - tb];
                float* r_ptr = Rt(t);
                a.R = r_ptr; a.R_out = r_ptr; a.apply = apply;
                a.bo_prev = bo_ + t * N; a.inj_prev = inj_prev + t * HC;
                a.w_norm = w_norm_p; a.w_down = w_down_p;
                a.w_up = w_up_p; a.w_inject = w_inj_p;
                a.up_fp16 = wu[half]->hc_fp16;
                a.q8_down = q8_down_p; a.q8_up = q8_up_p;
                static const bool eq8_fused_ok = env_opt_bool("STRATA_GR_BF16_FUSED") == 1 &&
                                                 env_opt_bool("STRATA_HC_EXACT_Q8_FUSED") == 1;
                if (eq8_fused_ok && n <= 4 && !q8_down_p && !q8_up_p &&
                    wu[half]->hc_up_exact_q8 && wd[half]->hc_down_exact_q8) {
                    a.q8_up = wu[half]->hc_up_exact_q8;
                    a.up_exact_q8 = true;
                    a.q8_down = wd[half]->hc_down_exact_q8;
                    a.down_exact_q8 = true;
                } else if ((n == 1 || !w_up_p) && wu[half]->hc_up_exact_q8) {
                    a.q8_up = wu[half]->hc_up_exact_q8;
                    a.up_exact_q8 = true;
                }
                a.q8_inject = q8_inj_p;
                a.s_down = s_down_v; a.s_up = s_up_v;
                a.eps = EPS; a.lo = lo_ + t * g.hc_lr; a.rs = rs_ + t * HC;
                a.inject_out = inj_out + t * HC; a.mixed = mixed_ + t * N;
                if (write_q8) {   // S26 STRATA_QFUSE: the consumer's q8_1 image written by the read itself
                    a.q8_cnt = qcnt_;
                    if (half == 0) a.q8_mixed = xq_ + (size_t) (t - tb) * q8_row_bytes;
                    else if (write_q8_nat) a.q8_mixed = nat_xq_ + (size_t) t * q8_row_bytes;
                }
            }
            if (strata::kernels::fused_gr_read_persist(fa, n, cs)) return false;   // STRATA_HC_PERSIST=1; q8_mixed is never set there
            bool folded = false;
            auto* const work = xn_ + (size_t) tb * HC * N;
            auto* const stamps = (prof_on_ && grp == 0) ? prof_ : nullptr;
            const int stamp_i = (int) (l * kProfPer + (half == 0 ? 27 : 30));
            HcInputStage stage{request_input ? qfull_ + (size_t) tb * NH * 2 * HD : nullptr,
                               (size_t) n * NH * 2 * HD, false, input_mods};
            if (request_exact_down) stage.exact_down = wd[half]->hc_down_exact_q8;
            const bool packed = request_input
                ? fused_gr_read_multi_staged(fa, n, work, cs, stamps, stamp_i, &folded, stage)
                : fused_gr_read_multi(fa, n, work, cs, stamps, stamp_i, request_fold ? &folded : nullptr);
            if (stage.issued) input_receipt.record(l, half, grp);
            if (stage.applied & HcInputStage::kDownPair) down_pair_receipt.record(l, half, grp);
            if (stage.applied & HcInputStage::kLocalQ8) local_q8_receipt.record(l, half, grp);
            if (stage.applied & HcInputStage::kExactDown) exact_down_receipt.record(l, half, grp);
            if (folded) fold_receipt.record(l, half, grp);
            return packed;
        };
        const bool q8_attn = gr_read_group(0, pending, inj2_, inj_);   // true: xq_ holds mixed's q8_1 (STRATA_QFUSE)
        {   // measurement only: STRATA_DUMMY_NODES=k adds k empty kernel nodes per layer (what one node costs in a window)
            for (int d = 0; d < dummy; ++d) gpu_noop(cs);
        }
        if (inputs_pending) {   // the window's steps and positions, before the first mixer reads them
            if (!join(1)) return false;
            inputs_pending = false;
        }
        stamp(l, 1, grp);
        float* xm = mixed_ + tb * N;
#if defined(STRATA_HAVE_DFLASH2)
        if (tap_on_ && tap_block_input_ && (!batch_rec_ || tap_batch_) && l < (int64_t) tap_slot_.size() && tap_slot_[(size_t) l] >= 0) {
            const int64_t nt = (int64_t) tap_layers_.size();
            strata::kernels::df2_tap_rows(xm, tap_dev_ + ((size_t) tb * nt + (size_t) tap_slot_[(size_t) l]) * N, nt * N, N, 1, n, cs);
        }
#endif
        // Group-local scratch starts at row zero. Only persistent inputs/outputs use tb.
        auto* const group_q8 = xq_;
        bool il_ready = false;   // xil_ holds group_q8's interleaved copy (reset whenever group_q8 is rewritten)
        auto quant_in = [&](const float* x, int n_in) {
#if !defined(STRATA_USE_HIP)
            if (qil_enabled && n >= 2 && n <= 4) {
                strata::kernels::native_quantize_q8_1_il(x, group_q8, xil_, n_in, n, cs);
                il_ready = true;
                return;
            }
#endif
            native_quantize_q8_1(x, group_q8, n_in, n, cs);
            il_ready = false;
        };
        auto mm = [&](const WeightRef* w, float* out, int n_in, int n_out) {
            if (mmvq_il && strata::kernels::native_mmvq_il_supported(w->native_type, n, n_out)) {
                if (!il_ready && n >= 2) {   // one column reads the plain q8_1 blocks
                    strata::kernels::native_q8_1_interleave(group_q8, xil_, n_in, n, cs);
                    il_ready = true;
                }
                strata::kernels::native_mmvq_il(w->native_type, w->native_data, group_q8, xil_, out, n_in, n_out, n, cs);
            } else {
                native_mmvq(w->native_type, w->native_data, group_q8, out, n_in, n_out, n, cs);
            }
        };
        try {
            if (!is_qsa_layer(g, l)) {
                // ======================= GDN =======================
                const WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                                *wout = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                                *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                                *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                                *wsa = need(v, "ssm_a", err);
                if (!wqkv || !wg || !wout || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
                if (!native_of(wqkv, v.name("attn_qkv.weight"), err) || !native_of(wg, v.name("attn_gate.weight"), err) ||
                    !native_of(wout, v.name("ssm_out.weight"), err))
                    return false;
                const int64_t gi = gdn_idx[(size_t) l];
                float* state = ss.gdn_state + (size_t) (gi - ss.gdn_ord0) * gdn_floats;
                float* conv = state + gdn_state_floats;
                float* qkv = qkv_L_ + (size_t) gi * MT * C;
                float* hb = h_L_ + (size_t) gi * MT * C;
                float* gate = gate_L_ + (size_t) gi * MT * HV;
                float* beta = beta_L_ + (size_t) gi * MT * HV;
                const bool use_mk = mk_window_ok && tb == 0 && n >= 1 && n <= 8 &&
                                    wqkv->native_type == 8 && wg->native_type == 8 && wout->native_type == 8 &&
                                    !strata::kernels::native_q8_0_is_inplace(wqkv->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wg->native_data) &&
                                    !strata::kernels::native_q8_0_is_inplace(wout->native_data);
                if (use_mk) {
                    mk_in_graph_ = true;
                    strata::kernels::MkGdnArgs mka;
                    mka.x = xm; mka.xq = xq_; mka.w_qkv = wqkv->native_data; mka.w_z = wg->native_data; mka.w_out = wout->native_data;
                    mka.qkv = qkv; mka.z = z_; mka.hist = conv; mka.w_conv = (const float*) wc->data; mka.h = hb;
                    mka.w_alpha = (const uint16_t*) wa->data; mka.w_beta = (const uint16_t*) wb->data;
                    mka.dt = (const float*) wdt->data; mka.ssm_a = (const float*) wsa->data; mka.gate = gate; mka.beta = beta;
                    mka.state = state; mka.gamma = (const float*) wnm->data; mka.y = y_; mka.yq = xq_; mka.bo = bo_;
                    mka.n_embd = (int) N; mka.conv_channels = (int) C; mka.value_dim = (int) ZV; mka.h_k = (int) HK; mka.h_v = (int) HV;
                    mka.eps = EPS; mka.counters = mk_counters_; mka.stall = m_mk_stall_;
                    if (q8_attn) mka.diag |= 32;
                    strata::kernels::mk_gdn_dense(mka, n, cs);
                    stamp(l, 2, grp); stamp(l, 3, grp); stamp(l, 4, grp); stamp(l, 5, grp); stamp(l, 6, grp);
                    il_ready = false;
                } else {
                if (sidem) {   // the gates (a few blocks, latency-bound) beside the projections, joined below
                    if (!branch(mfork_, cs, side_, "fork")) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, side_);
                    note_prio_tail(side_, 1);
                    if (cudaEventRecord(mjoin_, side_) != cudaSuccess) { err = "verify: the GDN gates' branch could not join"; return false; }
                }
                if (!q8_attn) quant_in(xm, (int) N);
                if (side_proj) {   // the gate projection (compute-bound for i-quants) beside qkv and the conv
                    // the branch reads F4's interleaved copy too (written on cs before the fork; bitwise native_mmvq's
                    // output), and qkv is recorded before the branch's launch, so its grid is dispatched first and the
                    // conv / recurrence that wait for it start sooner (z is read only after the recurrence)
                    const bool g_il = mmvq_il && strata::kernels::native_mmvq_il_supported(wg->native_type, n, (int) ZV);
                    if (g_il && !il_ready && n >= 2) {
                        strata::kernels::native_q8_1_interleave(xq_, xil_, (int) N, n, cs);
                        il_ready = true;
                    }
                    if (!branch(pfork_, cs, side2_, "fork")) return false;
                    mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                    if (g_il) strata::kernels::native_mmvq_il(wg->native_type, wg->native_data, xq_, xil_, z_ + (size_t) tb * ZV,
                                                              (int) N, (int) ZV, n, side2_);
                    else native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n, side2_);
                    if (cudaEventRecord(pjoin_, side2_) != cudaSuccess) { err = "verify: the gate projection's branch could not join"; return false; }
                }
                if (br) {   // STRATA_DF_BRANCH: a/b and z beside q/k/v and the conv; all of them read only this layer's input
                    if (!fork(0)) return false;
                    gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                 (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                 (int) HV, n, df_side_[0]);
                    if (!fork(1)) return false;
                    native_mmvq(wg->native_type, wg->native_data, xq_, z_ + (size_t) tb * ZV, (int) N, (int) ZV, n,
                                df_side_[1]);
                }
                const bool fuse_ab = fuse_ab_window;   // the side mixer computes the gates on its branch
                strata::dispatch::notef("gdn layer: side_gates=%ld side_proj=%ld df_branch=%ld", (long) sidem, (long) side_proj, (long) br);
                strata::dispatch::notef("gdn layer: conv+ab fused=%ld batch_rows=%ld", (long) fuse_ab, (long) batch_rec_);
                // The serial path owns both outputs until the recurrence. Neither conv nor
                // the alpha/beta projection touches z. Never move a side-stream producer.
                bool qkv_z_fused = false;
                if (!side_proj && !br && wqkv->native_type == wg->native_type) {
                    const strata::kernels::NativeMmvqProjection p[] = {
                        {wqkv->native_type, (int) C, wqkv->native_data, qkv + (size_t) tb * C},
                        {wg->native_type, (int) ZV, wg->native_data, z_ + (size_t) tb * ZV}};
                    qkv_z_fused = strata::kernels::native_mmvq_fused(p, 2, xq_, (int) N, n, cs) == 3;
                }
                if (!side_proj && !qkv_z_fused) mm(wqkv, qkv + (size_t) tb * C, (int) N, (int) C);
                stamp(l, 2, grp);
                if (batch_rec_) {   // contiguous rows may be proposals for the same slot
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        if (t < te) vr_prefetch_r(slots_[(size_t) brow_[t]]);
                        const float* cx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats + gdn_state_floats;
                        gdn_conv_l2_multi(cx, qkv + (size_t) first * C, (const float*) wc->data,
                                          hb + (size_t) first * C, (int) C, (int) (2 * HK), EPS, t - first, cs, 0,
                                          keep_rows);
                    }
                } else
                // a one-token window keeps its token: it advances the conv history and the state itself (commit)
                if (fuse_ab)   // 143-amdk: the conv and the a/b projections in one launch
                    gdn_conv_ab_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, tb, self_commit,
                                      xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                                      (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N,
                                      (int) HV, cs);
                else
                gdn_conv_l2_multi(conv, qkv, (const float*) wc->data, hb, (int) C, (int) (2 * HK), EPS, n, cs, tb,
                                  self_commit);
                stamp(l, 3, grp);
                if (br) {   // gate, beta and z, before the recurrence reads them
                    if (!join(0)) return false;
                    if (!join(1)) return false;
                } else {
                if (!fuse_ab && !sidem)   // the gates: the HIP fused conv kernel (143-amdk) or the side mixer's branch, else here
                gdn_ab_multi(xm, (const uint16_t*) wa->data, (const uint16_t*) wb->data, (const float*) wdt->data,
                             (const float*) wsa->data, gate + (size_t) tb * HV, beta + (size_t) tb * HV, (int) N, (int) HV,
                             n, cs);
                stamp(l, 4, grp);
                if (!side_proj && !qkv_z_fused) mm(wg, z_ + (size_t) tb * ZV, (int) N, (int) ZV);
                stamp(l, 5, grp);
                if (side_proj && cudaStreamWaitEvent(cs, pjoin_, 0) != cudaSuccess) {
                    err = "verify: the gate projection's branch could not join";
                    return false;
                }
                if (sidem && cudaStreamWaitEvent(cs, mjoin_, 0) != cudaSuccess) {
                    err = "verify: the GDN gates' branch could not join";
                    return false;
                }
                }
                // the recurrence from the untouched state over tokens [0, te); outputs only for this group's
                if (batch_rec_ && g_batch_gdn_groups && te - tb <= 8) {
                    strata::kernels::GdnGroups gg;
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        gg.state[gg.n] = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gg.first[gg.n] = first;
                        gg.ntok[gg.n] = t - first;
                        gg.keep[gg.n] = keep_rows ? one_ : nullptr;   // STRATA_BATCH_SELF_COMMIT: the window keeps its one-row groups itself
                        ++gg.n;
                    }
                    strata::kernels::gdn_step_norm_groups(gg, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                          y_, (int) HK, (int) HV, keep_rows, cs);
                } else
                if (batch_rec_) {   // each slot's recurrence over its own proposed-token group
                    for (int t = tb; t < te;) {
                        const int first = t;
                        while (t < te && brow_[t] == brow_[first]) ++t;
                        SessionState& sx = slot_ss(first);
                        float* stx = sx.gdn_state + (size_t) (gi - sx.gdn_ord0) * gdn_floats;
                        gdn_step_norm_multi(stx, hb + (size_t) first * C, (int) C, gate + (size_t) first * HV,
                                            beta + (size_t) first * HV, z_ + (size_t) first * ZV,
                                            (const float*) wnm->data, EPS, y_ + (size_t) first * ZV,
                                            (int) HK, (int) HV, t - first, keep_rows ? one_ : nullptr, cs, 0);
                    }
                } else {
                    float* const log = gdn_commit_log_ && !self_commit
                        ? gdn_commit_log_ + (size_t) gi * MT * (ZV + HV) : nullptr;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
                    // pre(l,A) has already recorded [0,tb) on cs for this same layer.
                    // No K/V or persistent GDN state is committed between A and B.
                    if (grp == 1 && log && tb == gdn_commit_log::prefix_rows(gdn_replay_prefix_, G, T))
                        gdn_commit_log::step_tail(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS,
                                                  y_, (int) HK, (int) HV, te, cs, tb, qfuse ? (void*) xq_ : nullptr, log);
                    else
#endif
                        gdn_step_norm_multi(state, hb, (int) C, gate, beta, z_, (const float*) wnm->data, EPS, y_, (int) HK,
                                            (int) HV, te, self_commit ? one_ : nullptr, cs, tb, qfuse ? (void*) xq_ : nullptr, log);
                }
                stamp(l, 6, grp);
                // STRATA_QFUSE: done above by gdn_step_norm_multi - but a batch's per-slot recurrence passes it no q8_1
                // destination (#1139: the out-projection read stale bytes), so that case quantizes here as without it
                if (!qfuse || batch_rec_) quant_in(y_ + (size_t) tb * ZV, (int) ZV);
                else il_ready = false;
                mm(wout, bo_ + tb * N, (int) ZV, (int) N);
                }
            } else {
#include "verify_record_qsa.inl"
            }
        } catch (const std::exception& e) {
            err = "verify layer " + std::to_string(l) + ": " + e.what();
            return false;
        }
#include "verify_record_ffn.inl"
    };

#include "verify_record_post.inl"
}

std::string Verifier::profile_by_t_report() {
    if (!prof_on_) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "qkv gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "router+plan", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "hc0 norm", "hc0 down", "hc0 up", "hc1 norm", "hc1 down", "hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[96];
    for (int T = 1; T <= 16; ++T) {
        if (prof_t_win_[T] == 0) continue;
        double total = 0;
        std::snprintf(b, sizeof b, "T%d (n=%lld):", T, (long long) prof_t_win_[T]);
        out += b;
        for (int k = 0; k < 2; ++k) {
            out += k == 0 ? " GDN[" : " | QSA[";
            for (int i = 0; i < kProfPer; ++i) {
                if (prof_t_sum_[T][k][i] <= 0) continue;
                total += prof_t_sum_[T][k][i];
                std::snprintf(b, sizeof b, " %s %.3f", names[i], prof_t_sum_[T][k][i] / 1e6 / (double) prof_t_win_[T]);
                out += b;
            }
            out += " ]";
        }
        std::snprintf(b, sizeof b, " | total %.2f ms\n", total / 1e6 / (double) prof_t_win_[T]);
        out += b;
    }
    std::memset(prof_t_sum_, 0, sizeof prof_t_sum_);
    std::memset(prof_t_win_, 0, sizeof prof_t_win_);
    return out;
}

std::string Verifier::route_stats_report() {
    if (!rs_on_ || rs_dev_ == nullptr || g_ == nullptr) return std::string();
    const int64_t L = g_->n_layers;
    std::vector<unsigned long long> h((size_t) 17 * (size_t) L * 16);
    const bool copied = cudaMemcpyAsync(h.data(), rs_dev_, h.size() * sizeof(h[0]), cudaMemcpyDeviceToHost, cs_) == cudaSuccess;
    const bool cleared = cudaMemsetAsync(rs_dev_, 0, h.size() * sizeof(h[0]), cs_) == cudaSuccess;
    // Drain any queued copy even if the clear failed. Never print plausible
    // all-zero route counts when an operation on the stats buffer failed.
    if (cudaStreamSynchronize(cs_) != cudaSuccess || !copied || !cleared) {
        std::memset(rs_win_, 0, sizeof rs_win_);
        return "route stats unavailable: counter readback failed\n";
    }
    const char* mode = std::getenv("STRATA_ROUTE_STATS");
    const bool layers = mode && std::strcmp(mode, "1:layers") == 0;
    std::string out;
    char b[160];
    for (int T = 1; T <= 16; ++T) {
        if (rs_win_[T] == 0) continue;
        double row[16] = {};
        for (int64_t l = 0; l < L; ++l)
            for (int r = 0; r < 16; ++r) row[r] += (double) h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r];
        const double denom = (double) rs_win_[T] * (double) L;
        double sum = 0;
        for (int r = 0; r < T; ++r) sum += row[r] / denom;
        std::snprintf(b, sizeof b, "T%d (n=%lld): distinct experts per layer %.2f; new per row:", T, (long long) rs_win_[T], sum);
        out += b;
        for (int r = 0; r < T; ++r) {
            std::snprintf(b, sizeof b, " %.2f", row[r] / denom);
            out += b;
        }
        out += "\n";
        if (layers) {
            // Use raw per-layer expert payloads, not a padded cache stride.
            // Each entry is a sum of first occurrences over windows of T.
            const auto& layout = strata::kernels::cpu::expert_layout();
            if (!layout.native || layout.bytes.size() != (size_t) L)
                continue;
            for (int64_t l = 0; l < L; ++l) {
                std::snprintf(b, sizeof b, "route layer: T=%d windows=%lld layer=%lld blob=%llu fresh=",
                              T, (long long) rs_win_[T], (long long) l, (unsigned long long) layout.blob_bytes(l));
                out += b;
                for (int r = 0; r < T; ++r) {
                    if (r) out += ',';
                    out += std::to_string(h[((size_t) T * (size_t) L + (size_t) l) * 16 + (size_t) r]);
                }
                out += '\n';
            }
        }
    }
    std::memset(rs_win_, 0, sizeof rs_win_);
    return out;
}

std::string Verifier::profile_report() {
    if (!prof_on_ || prof_windows_ == 0) return std::string();
    static const char* names[kProfPer] = {"-", "hc-read0", "q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "q8+kv-idx",
                                          "k/v+norm-rope", "kv+idx append", "q+q-idx", "scores+topk", "kv-resolve",
                                          "attention", "gate", "", "out-proj", "plan+bell", "shared+quant",
                                          "waitA", "VRAM hits", "waitB", "PCIe grp", "waitCPU", "copy+combine",
                                          "(gap)", "head", "  hc0 norm", "  hc0 down", "  hc0 up", "  hc1 norm", "  hc1 down", "  hc1 up",
                                          "router (proj+topk)"};
    std::string out;
    char b[80];
    double total = 0;
    for (int k = 0; k < 2; ++k) {
        out += k == 0 ? " GDN layers:" : " | QSA layers:";
        for (int i = 0; i < kProfPer; ++i) {
            if (prof_sum_[k][i] <= 0) continue;
            total += prof_sum_[k][i];
            std::snprintf(b, sizeof b, " %s %.2f", names[i], prof_sum_[k][i] / 1e6 / (double) prof_windows_);
            out += b;
        }
    }
    std::snprintf(b, sizeof b, " | total %.2f ms/window over %lld windows", total / 1e6 / (double) prof_windows_, (long long) prof_windows_);
    out += b;
    for (auto& r : prof_sum_) for (double& d : r) d = 0;
    prof_windows_ = 0;
    return out;
}

// #871: is the zero-doorbell graph right for the next window?  Only while every expert of [lb_, le_) is in VRAM now
// (the host table is the one the device copy was uploaded from; a loan, a VRAM shrink or a swap in flight has
// marked some -1).  Not: the doorbell graph, which asks the pool for what the device does not hold.
