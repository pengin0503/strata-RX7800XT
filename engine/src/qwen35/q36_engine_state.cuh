// Included by q36_engine.cu inside struct Engine.
// RX 7800 XT (gfx1101, 16 GiB VRAM, 60 CUs, Wave32, ROCm 10.2 / HIP) exclusive.
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    int ctx = 32768, tmax = 512;
    int kv_mode = KV_FP32;   // --kv: the K / V caches' width (fp32 default; fp16 / int8 / fp4 buy context)
    std::string dump_profile;   // --dump-expert-profile PATH: the routing counts as an STRP profile
    // --peer-device N: the second card's expert tier.  q36 keeps its own blob layout, so this is a direct loader - one
    // arena on the peer device and a slot table per layer - never strata::core::PeerExperts, whose ExpertSource
    // refuses every geometry against a layout q36 never registers.
    struct PeerTier {
        int device = -1;
        int slots = 0;                     // slots per layer
        int64_t resident = 0;              // (layer, expert) pairs on the second card
        uint8_t* arena = nullptr;          // slots * stride per layer, kMmqTail zero bytes after each
        size_t bytes = 0;
        std::vector<size_t> off, stride;  // per layer: its blobs' byte offset in the arena, and their stride
        std::vector<std::vector<int>> slot_of, exp_in_slot;   // per layer: expert -> slot (-1: not there), slot -> expert
        bool has(int li, int64_t e) const {
            return li >= 0 && (size_t) li < slot_of.size() && e >= 0 && (size_t) e < slot_of[(size_t) li].size() &&
                   slot_of[(size_t) li][(size_t) e] >= 0;
        }
        const uint8_t* slot_ptr(int li, int64_t e) const {   // that expert's blob on the peer device (null: not there)
            if (!arena || !has(li, e) || (size_t) li >= off.size() || (size_t) li >= stride.size()) return nullptr;
            const size_t s = (size_t) slot_of[(size_t) li][(size_t) e];
            return arena + off[(size_t) li] + s * stride[(size_t) li];
        }
        // ---- the compute side (S3): a batch's entries whose expert is here are computed on this card, with card 0's
        // kernels and card 0's own q8_1 activation image, and their rows go straight into the pinned rows the CPU
        // pool fills: the rest of the graph reads them as CPU rows and cannot tell the difference.  Allocated once at
        // open, only when the tier holds an expert; a failed allocation leaves `comp` null and the pool keeps every
        // entry, which is the flag-off behaviour.
        cudaStream_t comp = nullptr;                     // the peer's stream: its tables, its activations, its launches
        cudaEvent_t ev_xq = nullptr, ev_done = nullptr;   // card 0's image is ready / the rows are in the pinned rows
        void* xq = nullptr;                             // the batch's q8_1 image, the bytes card 0's kernels read
        size_t xq_bytes = 0;                            // per token
        void* xq_stage = nullptr;                      // pinned: the image's way across when the cards cannot peer-copy
        void* escr = nullptr;                           // native_expert_scratch_bytes(cap_ent, n_ff)
        size_t escr_bytes = 0;
        void* tab = nullptr;                            // per layer: n_groups | grp_start | ent_dst | ent_tok | grp_ptr
        void* tab_h = nullptr;                          // the same tables, pinned (built on the host each layer)
        size_t off_ng = 0, off_gs = 0, off_ed = 0, off_et = 0, off_gp = 0, tab_bytes = 0;
        int64_t cap_ent = 0, cap_groups = 0;            // a batch of entries, and the groups it can make
        int64_t entries = 0, launches = 0;              // routed entries computed here, layer launches that carried any
        bool xq_peer_copy = true;                       // the image goes device to device (else through the host)
        // S6: the tier's own slot motion (a swap takes an expert neither card holds into the least-used of this
        // layer's slots, by the counts card 0 keeps), and the expert blobs it copied to get there
        long long swaps = 0, swap_bytes = 0;
    };
    PeerTier peer;
    int peer_device = -1, peer_slots = 0, peer_reserve_mib = 600;
    std::string expert_profile, native_path;
    int64_t pos = 0;   // cells holding a processed token
    // activations [tmax][...]
    float *x, *h, *y, *qkv, *hc, *z, *alpha, *beta, *gdn_y, *qg, *kx, *vx, *q, *gate, *att, *logits_r, *eparts, *moe_out,
        *sg, *su, *shh, *sy, *sgate, *ewts, *logits;
    float* mixer_buf = nullptr;   // shared 256B-aligned arena for mutually exclusive GDN / Attn / Shared-expert scratch
    void* moe_scr = nullptr;      // shared 256B-aligned arena for escr and (mq_gu, mq_h) when MMQ is enabled
    float* verify_gdn_buf = nullptr;  // single slab for MTP verify GDN buffers
    float* hmain = nullptr;   // [tmax][N] the main model's final normed hidden of each row (the MTP seeds)
    float* hlast = nullptr;   // [N] that of the last processed position (zeros before the first): the current session's
    void *q8, *xq, *escr;
    int32_t *ids, *grp_start, *n_groups, *ent_dst, *ent_tok, *tok, *pos0, *pick;
    int32_t* hpin = nullptr;   // pinned staging: [0] decode token, [1] position, [2..9] picks, [10] max rows, [16..] tokens
    unsigned long long* grp_ptr;
    float *pacc, *pm, *pl, *amv;
    int32_t* ami;
    int n_chunk = 0, att_rows = 0;   // attention partials: att_rows query rows x n_chunk chunks
    std::vector<float*> conv, S, kc, vc;   // per layer; the MTP block's K / V at index n_layers: the CURRENT session's (select)
    std::vector<float*> ksc, vsc;          // --kv int8 / fp4 only: K / V scales per layer (else null)
    // verify windows (T <= kVerify): the GDN inputs of every row per layer, kept for the commit
    static constexpr int kVerify = 8;
    std::vector<float*> v_qkv, v_hc, v_alpha, v_beta;
    // the MTP block (when loaded)
    float *mtp_cat = nullptr, *hmtp = nullptr, *logits_m = nullptr;
    int32_t *tok_m = nullptr, *pos0_m = nullptr, *pick_m = nullptr;
    // graphs: [0] the decode step, [T] a verify window of T rows, mtp1 the MTP draft step
    // (the graphs hold the current session's state pointers as kernel arguments: one set per session)
    struct GSet {
        cudaGraphExec_t g1 = nullptr, gv[kVerify + 1] = {}, gm1 = nullptr;
    };
    std::vector<GSet> gsets;
    GSet& gs() { return gsets[(size_t) cur]; }
    strata::prefill::Gemm gemm;
    cublasHandle_t blas = nullptr;
    float* att_s = nullptr;            // the prompt attention's scores / probabilities, kAttScoreFloats floats
    static constexpr int kSplitK = 16;
    float* sk_part = nullptr;          // the split-K partials of the F32 projections: [kSplitK][tmax][<= 257]
    __half* att_p16 = nullptr;         // the probabilities in FP16 (kAttScoreFloats halves)
    __half *k16 = nullptr, *v16 = nullptr, *q16 = nullptr;   // the prompt attention's FP16 operands
    size_t kAttScoreFloats = (size_t) 64 << 20;   // 256 MB (16 M floats when the experts' fit is close)
    // the prompt's experts on Strata's fused int8 kernels (moe_fused_iq_q36.cu, CUDA): per layer (fused_on), the rest on MMQ
    // where it has a tile, else the native grouped kernels.  use_pf: every layer's prompt chunks have one of the two, so the
    // hybrid mode streams each layer's experts for a chunk (the strategy MMQ had alone before)
    std::vector<char> fused_on;   // by state index (the MTP block last)
    // our int8 expert kernels (native_expert_i8) for the layers neither the fused kernels nor MMQ take (q36_layer_route, include/strata/kernels/q36_prompt_route.hpp): the layer's
    // rows are quantized once, the groups come from group_entries, the output is the grouped kernels' (eparts by entry); a chunk with few rows per expert takes the grouped kernels
    std::vector<char> i8_on;      // by state index
    size_t n_i8 = 0;
    int i8_few = 0;               // native_expert_i8_few_rows_limit()
    void* i8x = nullptr;          // the activation image native_expert_i8 reads (native_expert_i8_quantize)
    bool use_pf = false;
    void* f_scr = nullptr;        // the grouping tables (fused::group_bytes)
    void *f_xq = nullptr, *f_ha = nullptr;   // the layer's input and H in the kernels' int8 form (fused::act_bytes)
    int32_t *f_slot = nullptr, *f_src = nullptr;
    // the prompt's MMQ experts
    bool use_mmq = false;
    std::unique_ptr<MMQ::Context> mctx;
    int32_t *rcnt = nullptr, *rcur = nullptr, *rbounds = nullptr, *rmax = nullptr, *ident = nullptr, *rinv = nullptr;
    void *mq_x = nullptr, *mq_hq = nullptr;
    float *mq_gu = nullptr, *mq_h = nullptr;
    __half* x16 = nullptr;
    bool use_graph = true;
    int mtp_d = 0;   // MTP drafts per speculative step (0: none; greedy requests only)

    // ---- sessions: the conversation states.  One for a single-request engine; --batch N keeps N, each with its own
    // recurrent state and KV cache, so N requests run at once: their rows share one decode window (forward_rows).  The
    // members conv / S / kc / vc / pos / hlast above are the CURRENT session's (select() swaps them).
    // ---- GDN checkpoints (STRATA_Q36_CKPT_N / STRATA_Q36_CKPT_EVERY).  The GDN / SSM layers hold only the recurrent
    // state at the END of the held run (Sess::conv, Sess::S), so a session could only be continued where its run ended
    // (the all-or-nothing match_len).  A ring of pinned host copies of every GDN layer's conv and S at the positions the
    // run crossed lets a request whose prompt diverges inside the held run resume at the newest checkpoint at or below
    // the divergence (Serve::resume_len), so a rewritten tail costs the tail instead of the whole conversation.
    // STRATA_Q36_CKPT_N=0 disables the feature: nothing is allocated or copied and the old all-or-nothing path stands.
    /// A pinned host buffer (cudaHostAlloc).  A copy owns its bytes: Sess is copied by value (resize, copy_session).
    struct Pin {
        float* p = nullptr;
        size_t n = 0;   // floats
        Pin() = default;
        Pin(const Pin& o) {
            if (o.p && o.n > 0) {
                alloc(o.n);
                std::memcpy(p, o.p, n * sizeof(float));
            }
        }
        Pin& operator=(const Pin& o) {
            if (this == &o) return *this;
            if (!o.p || o.n == 0) { drop(); return *this; }
            if (n != o.n) { drop(); alloc(o.n); }
            std::memcpy(p, o.p, n * sizeof(float));
            return *this;
        }
        Pin(Pin&& o) noexcept : p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }
        Pin& operator=(Pin&& o) noexcept {
            if (this == &o) return *this;
            drop();
            p = o.p; n = o.n;
            o.p = nullptr; o.n = 0;
            return *this;
        }
        ~Pin() { drop(); }
        void ensure(size_t floats) {
            if (p != nullptr && n == floats) return;
            drop();
            alloc(floats);
        }
        void alloc(size_t floats) {
            if (floats == 0) return;
            if (floats > SIZE_MAX / 4) { std::fprintf(stderr, "strata-q36: pinned buffer size overflow\n"); std::exit(1); }
            void* ptr = nullptr;
            CK(cudaHostAlloc(&ptr, floats * 4, cudaHostAllocDefault));
            p = (float*) ptr;
            n = floats;
        }
        void drop() {
            if (p) cudaFreeHost(p);
            p = nullptr;
            n = 0;
        }
    };
    /// One checkpoint: the tokens its state covers, the session's rotary offset there, and every GDN layer's conv bytes
    /// followed by its S bytes (then hlast, so the MTP block's seed row of the first fresh token is the prefix's own).
    struct Ckpt {
        int64_t pos = -1;      // -1: this ring slot holds no checkpoint
        int32_t rdelta = 0;
        Pin buf;
    };
    int ckpt_n = 0;                    // STRATA_Q36_CKPT_N (ring depth; 0: the feature is off)
    int64_t ckpt_every = 4096;         // STRATA_Q36_CKPT_EVERY (tokens between checkpoints)
    int ckpt_layers = 0;               // GDN layers checkpointed (the MTP block has none)
    size_t ckpt_conv_bytes = 0;        // per GDN layer: C * (dconv - 1) floats
    size_t ckpt_S_bytes = 0;           // per GDN layer: v_heads * state_size^2 floats
    size_t ckpt_h_bytes = 0;           // hlast, once per checkpoint
    size_t ckpt_bytes = 0;             // one checkpoint (0: nothing to save: the feature stays off)
    struct Sess {
        std::vector<float*> conv, S, kc, vc;
        std::vector<float*> ksc, vsc;       // --kv int8 / fp4: the K / V scales, per layer (null otherwise)
        float* hlast = nullptr;
        int64_t pos = 0;
        int32_t rdelta = 0;                 // rotary offset of the text after the last picture (see k_attn_prep)
        std::vector<int32_t> live;          // the tokens whose state it holds (cell i = live[i])
        std::vector<ImgKey> imgs;           // the pictures among them
        bool active = false;                // a batch slot is decoding in it
        uint64_t used = 0;                  // when it was last used (the LRU pick)
        std::vector<Ckpt> ckpts;            // the GDN checkpoint ring (empty until the feature is on and a save happens)
        int ckpt_next = 0;                  // the ring's next slot
        int64_t ckpt_last_k = -1;           // the last interval multiple a checkpoint was taken at
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0;
    uint64_t use_clock = 0;
    // device tables for batch rows: per state index (layer, then the MTP block) the session pointers
    float **d_conv_tab = nullptr, **d_S_tab = nullptr, **d_kc_tab = nullptr, **d_vc_tab = nullptr;
    float **d_ksc_tab = nullptr, **d_vsc_tab = nullptr;   // --kv int8 / fp4: the scale tables the batch rows read with the caches
    int32_t *d_rcell = nullptr, *d_rslot = nullptr, *d_rdelta = nullptr;   // [kVerify] the rows' cell / session / rotary offset
    // the GDN layers run a slot's rows in sequence: per group (a slot) its session, its first row and its row count
    int32_t *d_gslot = nullptr, *d_grow0 = nullptr, *d_gcnt = nullptr;
    int rows_G = 0;                                                        // groups of the rows being run
    int32_t* hrow = nullptr;                                                // pinned staging for the rows
    bool rows_mode = false;                                                 // layer(): the rows are sessions' (not consecutive cells)
    bool bmtp = false;                                                      // --batch-mtp: batch windows verify MTP proposals
    int64_t rows_pmax = 0;                                                  // (eager) the highest cell of the rows
    // pictures (--vision): the request's rows replace the embeddings of its <|image_pad|> cells; M-RoPE
    bool vision = false;
    int32_t* d_mtab = nullptr;          // [ctx][3] t, h, w of the current request's prompt cells (vision)
    const int32_t* mtab_now = nullptr;  // set for a forward over prompt cells that need it, else null
    int32_t* d_delta = nullptr;         // device scalar: the current session's rotary offset (decode graphs read it)
    int32_t last_delta = 0;             // cached device value to skip redundant H2D + stream sync
    bool delta_synced = false;
    float* d_img = nullptr;             // the request's picture rows [n][N]
    size_t img_cap = 0;                 // floats
    int32_t* d_map = nullptr;           // [tmax] a chunk's row -> picture row (or -1)
    int32_t* h_map = nullptr;           // pinned
    bool map_on = false;                // this forward's embeddings take picture rows
    std::vector<int32_t> img_map;       // the request's cell -> picture row (-1: text)
    int64_t img_prompt_cells = 0;       // the request's prompt length: cells below it use the table

    // ---- the hybrid mode (Model::hybrid): per state index (the layers, then the MTP block) the slot tables; a
    // batch of up to hybrid_t rows runs its VRAM-resident experts on the GPU and the others on the CPU pool, side by
    // side; a bigger prompt chunk streams each layer's experts into a staging buffer for MMQ (two, double-buffered)
    struct Hy {
        std::vector<int> slot_of, exp_in_slot;
        std::vector<double> score;   // routing counts, halved at each rebalance
        int32_t* slot_of_d = nullptr;
#if defined(STRATA_Q36_CPU_POOL)
        strata::kernels::cpu::NativeFmt fmt;
#endif
    };
    std::vector<Hy> hy;
    int hybrid_t = 32;
    bool main_hybrid = false;   // some main layer is hybrid (else only the MTP block is: the decode graph stays)
    // #5012: the expert placement, for the INFO line (the Monitor's "expert cache: slots / experts"; strata/qwen35/expert_info.hpp)
    strata::qwen35::ExpertInfo expert_info;
    bool mtp_graph = true;      // the MTP draft step may be a graph (not when its layer is hybrid)
    /// state index li's layer runs hybrid (its experts not all in VRAM)
    bool lhy(size_t li) const {
        if (!m->hybrid) return false;
        const Layer& L = li < m->layers.size() ? m->layers[li] : m->mtp;
        return L.n_slots < (int) m->g.n_expert;
    }
#if defined(STRATA_Q36_CPU_POOL)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
    std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
    std::vector<char> hy_quantized;      // reusable per-layer token quantization flags (zero per-layer alloc)
    std::vector<int> hy_open_slot;       // expert -> open job index (-1 = none), replaces per-layer std::map
    std::vector<int> hy_open_touched;    // touched expert ids for O(n_ent) reset of hy_open_slot
#endif
    bool no_ext_step = false;            // hoisted per-forward STRATA_Q36_NO_EXT (dynamic, zero static const)
    bool peer_vs_c0_step = false;        // hoisted per-forward STRATA_Q36_PEER_VS_C0 (dynamic, zero static const)
    uint64_t graph_sig = 0;              // dynamic flag signature for captured gsets/row_graphs
    bool graph_sig_set = false;
    std::vector<int> stream_seq_buf;     // reusable scratch for forward() -> stream_begin()
    float *h_h = nullptr, *cpu_out = nullptr, *ecpu = nullptr;
    int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr, *h_cnt = nullptr;
    long long prompt_chunks = 0;      // prompt chunks run on card 0 alone (the tier serves decode only)
    bool prompt_tier_logged = false;  // the one line saying so, per run
    long long peer_prompt_refusals = 0;   // rows past hybrid_t offered to the tier (must stay 0: a prompt chunk is card 0's)
    uint8_t* acts = nullptr;   // per token: its quantized activation (kNativeActBytes)
    std::vector<int8_t> h_kind;   // per batch entry: 0 card 0's slot, 1 the CPU pool, 2 the second card (peer_share)
    std::vector<int> peer_ent;    // the peer's entries of the layer being launched, grouped per expert
    float* cpu_chk = nullptr;    // STRATA_Q36_PEER_VERIFY: the CPU's own rows for the peer's entries, bit-compared
    long long chk_rows = 0, chk_bad = 0;
    double chk_max = 0;
    cudaEvent_t ev_route = nullptr, ev_route_ready = nullptr, ev_cpu_up = nullptr;
    uint8_t* stage[2] = {};
    cudaStream_t cst = nullptr;
    cudaEvent_t ev_copy[2] = {}, ev_used[2] = {};
    std::vector<int> stream_seq;   // the state indices a streamed forward visits, in order
    int stream_pos = 0;
    long long hy_cpu = 0, hy_gpu = 0, hy_swaps = 0;   // entries computed on the CPU / GPU, slot replacements
    double hy_cpu_ms = 0;
    // ---- S7: the tier, measured.  Flag off, every counter stays zero and nothing is printed.  A "hit" is a batch
    // entry whose expert card 1 held (its row is computed there); a "miss" is an entry card 1 held no expert for, so
    // the CPU pool took it.  Entries card 0's own slot holds never reach the tier and are in neither count.
    long long tier_hits = 0, tier_misses = 0;
    unsigned long long tier_blob = 0;               // expert-blob bytes card 1 read out of its own VRAM for those rows
    unsigned long long tier_in = 0, tier_out = 0;   // PCIe: the activation image and tables up / the rows back
    double tier_wait_ms = 0, tier_launch_ms = 0;     // host time blocked on card 1's event / spent issuing its work
    struct TierSnap {
        long long hits, misses;
        unsigned long long blob, in, out;
        double wait, launch;
    };
    TierSnap tier_snap() const {
        return TierSnap{tier_hits, tier_misses, tier_blob, tier_in, tier_out, tier_wait_ms, tier_launch_ms};
    }
    /// One line for the counters between two snapshots: hit rate, the rows card 1 served, the PCIe volume in and out,
    /// the blob bytes it read (hits x blob bytes is what the rows cost there), and the wait on the peer.
    void tier_line(const TierSnap& a, const char* where) const {
        const TierSnap b = tier_snap();
        const long long th = b.hits - a.hits, tm = b.misses - a.misses, n = th + tm;
        std::fprintf(stderr, "strata-q36: tier%s: %lld rows on card %d, %lld misses to the CPU pool (%.1f%% hit of "
                     "%lld entries), PCIe %.2f MiB up + %.2f MiB back, %.2f MiB of blobs read there, waited %.1f ms "
                     "on card %d, %.1f ms issuing its work\n", where, th, peer.device, tm,
                     n ? 100.0 * (double) th / (double) n : 0.0, n, (double) (b.in - a.in) / (double) (1 << 20),
                     (double) (b.out - a.out) / (double) (1 << 20), (double) (b.blob - a.blob) / (double) (1 << 20),
                     b.wait - a.wait, peer.device, b.launch - a.launch);
    }
    // decode / verify rows: their routing is counted once the rows are kept (commit), so a verify window's rejected
    // drafts never move the slots; the slots follow the counts at every kRebalanceEvery-th position exactly (a
    // window never steps over one), so plain and speculative decoding see the same slot tables at every position
    static constexpr int kRebalanceEvery = 32;
    bool rows_deferred = false;          // set while a decode step or a verify window runs
    std::vector<std::vector<int32_t>> row_ids;   // [main layer][row * top_k + k] of the last such call
    void count_rows(int n) {
        if (n <= 0) return;
        const int Kp = (int) m->top_k;
        const size_t total = (size_t) n * (size_t) std::max(0, Kp);
        for (size_t li = 0; li < row_ids.size() && li < hy.size(); ++li) {
            if (row_ids[li].empty()) continue;
            const size_t lim = std::min<size_t>(total, row_ids[li].size());
            for (size_t e = 0; e < lim; ++e) {
                const int32_t eid = row_ids[li][e];
                if (eid >= 0 && (size_t) eid < hy[li].score.size()) hy[li].score[(size_t) eid] += 1.0;
            }
        }
    }
    void after_rows(int n) {   // a decode step / verify window kept n rows: count them, rebalance at the boundary
        if (!m->hybrid) return;
        count_rows(n);
        if ((pos & (kRebalanceEvery - 1)) == 0) {
            CK(cudaStreamSynchronize(st));
            rebalance(8);
            peer_rebalance(8);   // S6: the tier follows the same counts, on its own stream
        }
    }

    /// A K / V cache of `n` cells-worth of elements at the chosen width (--kv).  fp32 goes through dalloc, so the
    /// default path allocates exactly what it always did.
    float* kv_alloc(size_t elems, size_t head_dim) const {
        if (kv_mode == KV_FP32) return dalloc(elems);
        if (head_dim == 0) return nullptr;
        const size_t rows = elems / head_dim;
        const size_t row_b = kv_row_bytes(head_dim, kv_mode);
        if (rows == 0 || row_b == 0) return nullptr;
        if (rows > SIZE_MAX / row_b) { std::fprintf(stderr, "strata-q36: KV cache size overflow\n"); std::exit(1); }
        const size_t b = rows * row_b;   // elems = n_head_kv * ctx * head_dim
        void* p = nullptr;
        CK(cudaMalloc(&p, b));
        CK(cudaMemsetAsync(p, 0, b, st));
        return (float*) p;
    }
    /// --kv's scales: one float per (KV head, cell) for int8, one fp16 per 32 values for q4 (null otherwise).
    float* kv_alloc_scale(size_t n_head_kv, size_t head_dim) const {
        const size_t b = kv_scale_bytes(head_dim, kv_mode);
        if (b == 0 || n_head_kv == 0 || ctx <= 0) return nullptr;
        const size_t c = (size_t) ctx;
        if (n_head_kv > SIZE_MAX / c || n_head_kv * c > SIZE_MAX / b) {
            std::fprintf(stderr, "strata-q36: KV scale buffer size overflow\n");
            std::exit(1);
        }
        return (float*) dalloc_t<char>(n_head_kv * c * b);
    }

    void alloc_session(Sess& ss) const {
        const auto& g = m->g;
        const size_t C = (size_t) g.ssm_conv_channels;
        const size_t kvn = (size_t) g.n_head_kv * ctx * g.head_dim;
        auto push_attn = [&]() {
            ss.conv.push_back(nullptr);
            ss.S.push_back(nullptr);
            ss.kc.push_back(kv_alloc(kvn, (size_t) g.head_dim));
            ss.vc.push_back(kv_alloc(kvn, (size_t) g.head_dim));
            ss.ksc.push_back(kv_alloc_scale((size_t) g.n_head_kv, (size_t) g.head_dim));
            ss.vsc.push_back(kv_alloc_scale((size_t) g.n_head_kv, (size_t) g.head_dim));
        };
        for (const Layer& L : m->layers) {
            if (L.attn) {
                push_attn();
            } else {
                ss.conv.push_back(dalloc(C * (size_t) std::max<int64_t>(0, g.ssm_d_conv - 1)));
                ss.S.push_back(dalloc((size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size));
                ss.kc.push_back(nullptr);
                ss.vc.push_back(nullptr);
                ss.ksc.push_back(nullptr);
                ss.vsc.push_back(nullptr);
            }
        }
        if (m->has_mtp) push_attn();   // the MTP block's own K / V (an attention layer at index n_layers)
        ss.hlast = dalloc((size_t) g.n_embd);
    }

    /// The current session: `i`'s state, cache and position become the engine's (conv / S / kc / vc / pos / hlast).
    void select(int i) {
        if (i == cur || i < 0 || (size_t) i >= sess.size()) return;
        sess[(size_t) cur].pos = pos;
        cur = i;
        load_cur();
    }
    void load_cur() {
        Sess& ss = sess[(size_t) cur];
        conv = ss.conv; S = ss.S; kc = ss.kc; vc = ss.vc;
        ksc = ss.ksc; vsc = ss.vsc;
        hlast = ss.hlast;
        pos = ss.pos;
        ss.used = ++use_clock;
        set_delta(ss.rdelta);
    }
    /// The rotary offset the decode graphs read (a device scalar), for the current session.
    void set_delta(int32_t d) {
        sess[(size_t) cur].rdelta = d;
        if (!d_delta) return;
        if (delta_synced && last_delta == d) return;
        hpin[60] = d;
        CK(cudaMemcpyAsync(d_delta, hpin + 60, 4, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));   // (the pinned word is reused)
        last_delta = d;
        delta_synced = true;
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions = 1, bool vision_ = false) {
        m = &model;
        ctx = std::max(1, ctx_);
        n_sess = std::max(1, std::min(n_sessions, kVerify));
        vision = vision_;
        tmax = std::max(tmax_, kVerify);
        const auto& g = m->g;
        const size_t T = (size_t) tmax, N = (size_t) g.n_embd, Kp = (size_t) m->top_k, FF = (size_t) g.n_ff;
        const size_t C = (size_t) g.ssm_conv_channels;
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        auto align_f32 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };   // 256-byte alignment
        auto align_b = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        x = dalloc(T * N); h = dalloc(T * N); y = dalloc(T * N); hmain = dalloc(T * N);
        // GDN mixer, Attention mixer, and Shared-expert scratch have strictly disjoint lifetimes in layer().
        const size_t gdn_off_qkv = 0;
        const size_t gdn_off_hc = gdn_off_qkv + align_f32(T * C);
        const size_t gdn_off_z = gdn_off_hc + align_f32(T * C);
        const size_t gdn_off_alpha = gdn_off_z + align_f32(T * (size_t) g.ssm_value_dim);
        const size_t gdn_off_beta = gdn_off_alpha + align_f32(T * (size_t) g.ssm_v_heads);
        const size_t gdn_off_y = gdn_off_beta + align_f32(T * (size_t) g.ssm_v_heads);
        const size_t gdn_floats = gdn_off_y + align_f32(T * (size_t) g.ssm_value_dim);
        const size_t attn_off_qg = 0;
        const size_t attn_off_kx = attn_off_qg + align_f32(T * 2 * (size_t) g.n_head * (size_t) g.head_dim);
        const size_t attn_off_vx = attn_off_kx + align_f32(T * (size_t) g.n_head_kv * (size_t) g.head_dim);
        const size_t attn_off_q = attn_off_vx + align_f32(T * (size_t) g.n_head_kv * (size_t) g.head_dim);
        const size_t attn_off_gate = attn_off_q + align_f32(T * (size_t) g.n_head * (size_t) g.head_dim);
        const size_t attn_off_att = attn_off_gate + align_f32(T * (size_t) g.n_head * (size_t) g.head_dim);
        const size_t attn_floats = attn_off_att + align_f32(T * (size_t) g.n_head * (size_t) g.head_dim);
        const size_t sh_off_sg = 0;
        const size_t sh_off_su = sh_off_sg + align_f32(T * (size_t) g.n_ff_shexp);
        const size_t sh_off_shh = sh_off_su + align_f32(T * (size_t) g.n_ff_shexp);
        const size_t sh_off_sy = sh_off_shh + align_f32(T * (size_t) g.n_ff_shexp);
        const size_t sh_floats = sh_off_sy + align_f32(T * N);
        mixer_buf = dalloc(std::max({gdn_floats, attn_floats, sh_floats}));
        qkv = mixer_buf + gdn_off_qkv; hc = mixer_buf + gdn_off_hc; z = mixer_buf + gdn_off_z;
        alpha = mixer_buf + gdn_off_alpha; beta = mixer_buf + gdn_off_beta; gdn_y = mixer_buf + gdn_off_y;
        qg = mixer_buf + attn_off_qg; kx = mixer_buf + attn_off_kx; vx = mixer_buf + attn_off_vx;
        q = mixer_buf + attn_off_q; gate = mixer_buf + attn_off_gate; att = mixer_buf + attn_off_att;
        sg = mixer_buf + sh_off_sg; su = mixer_buf + sh_off_su; shh = mixer_buf + sh_off_shh; sy = mixer_buf + sh_off_sy;
        logits_r = dalloc(T * (g.n_expert + 1));
        eparts = dalloc(T * Kp * N); moe_out = dalloc(T * N);
        sgate = dalloc(T); ewts = dalloc(T * Kp); logits = dalloc((size_t) kVerify * g.n_vocab);
        const int max_in = (int) std::max<int64_t>({2 * g.n_embd, g.ssm_value_dim, g.n_head * g.head_dim, g.n_ff_shexp});
        CK(cudaMalloc(&q8, K::native_q8_1_bytes(max_in, 1) * T));
        CK(cudaMalloc(&xq, K::native_q8_1_bytes((int) N, 1) * T));
        x16 = dalloc_t<__half>(T * (size_t) max_in);
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, st) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cuBLAS handle failed\n");
            std::exit(1);
        }
        att_s = dalloc(kAttScoreFloats);
        sk_part = dalloc((size_t) kSplitK * T * (g.n_expert + 1));
        att_p16 = dalloc_t<__half>(kAttScoreFloats);
        k16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        v16 = dalloc_t<__half>((size_t) g.n_head_kv * ctx * g.head_dim);
        q16 = dalloc_t<__half>(T * g.n_head * g.head_dim);
        static std::atomic<int8_t> s_no_mmq{-1};
        int8_t no_mmq_v = s_no_mmq.load(std::memory_order_relaxed);
        if (no_mmq_v < 0) {
            no_mmq_v = std::getenv("STRATA_Q36_NO_MMQ") != nullptr ? 1 : 0;
            s_no_mmq.store(no_mmq_v, std::memory_order_relaxed);
        }
        const bool no_mmq_env = no_mmq_v != 0;
        const bool mmq_avail = MMQ::built() && !no_mmq_env;
        auto mmq_ok = [&](const Layer& L) {
            return MMQ::supported(L.L.gu_type) && MMQ::supported(L.L.d_type) && MMQ::fits(L.L.gu_type, 2 * g.n_ff) &&
                   MMQ::fits(L.L.d_type, g.n_embd);
        };
        const size_t n_state = m->layers.size() + (m->has_mtp ? 1 : 0);
        fused_on.assign(n_state, 0);
        // (HIP: gfx12 only, STRATA_PF_FUSED=1, which this engine sets itself in a build without MMQ: fused_tile::q36_takes_gfx12)
        // Strata's fused kernels where they cover the layer's pair on this card: the default on the cards the Flash-Next engine's rule takes (sm_86-class and sm_120 cards
        // with 80+ SMs, the staged launches on 40-79 SMs: fused_tile::q36_takes, the rule of takes_by_default), STRATA_PF_FUSED=1 on every card that covers the pair,
        // STRATA_PF_FUSED=0 keeps every layer on MMQ; HIP builds, cards under 40 SMs and compute capability below 8 are as before (MMQ)
        if (g.n_embd == FQ::kQ36Embd && g.n_ff == FQ::kQ36FF)
            for (size_t i = 0; i < n_state; ++i) {
                const Layer& L = layer_at((int) i);
                fused_on[i] = FQ::native_layer_ext(L.L.gu_type, L.L.d_type) ? 1 : 0;
            }
        // the route of each layer (q36_layer_route): fused > our int8 kernels (STRATA_EXPERT_I8=1) > MMQ > our int8 kernels > the grouped kernels.  A build without MMQ reads an unset
        // STRATA_EXPERT_I8 as 1 (the standalone engine does not link prefill.cpp's start-up list, so it tells the kernel library itself).
        const bool mmq_free = !MMQ::built();
        if (mmq_free) K::native_expert_i8_set_mmq_free();
        static std::atomic<int> s_i8_raw{INT32_MIN};
        int i8_raw = s_i8_raw.load(std::memory_order_relaxed);
        if (i8_raw == INT32_MIN) {
            i8_raw = K::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
            s_i8_raw.store(i8_raw, std::memory_order_relaxed);
        }
        i8_on.assign(n_state, 0);
        i8_few = K::native_expert_i8_few_rows_limit();
        use_pf = true;
        bool any_mmq = false;
        size_t n_fused = 0, n_grouped = 0;
        for (size_t i = 0; i < n_state; ++i) {
            const Layer& Li = layer_at((int) i);
            const bool mmq_takes = !fused_on[i] && mmq_avail && mmq_ok(Li);
            const K::Q36Route r = K::q36_layer_route(fused_on[i] != 0, i8_raw, mmq_free, mmq_takes, !fused_on[i] && K::native_expert_i8_supported(Li.L));
            const bool mq = r == K::Q36Route::Mmq;
            i8_on[i] = r == K::Q36Route::Int8 ? 1 : 0;
            if (r == K::Q36Route::Grouped) ++n_grouped;
            any_mmq = any_mmq || mq;
            n_fused += fused_on[i] ? 1 : 0;
            n_i8 += i8_on[i];
        }
        use_pf = K::q36_prompt_path_ok((int) n_state, (int) n_grouped);
        if (!use_pf) {   // a layer has no route faster than the grouped kernels: every prompt chunk on the native grouped kernels, as before
            std::fill(fused_on.begin(), fused_on.end(), 0);
            std::fill(i8_on.begin(), i8_on.end(), 0);
            n_fused = 0;
            n_i8 = 0;
            any_mmq = false;
        }
        use_mmq = use_pf && any_mmq;
        if (n_i8 > 0) i8x = xq;   // same byte size as xq; strictly disjoint lifetimes in layer()
        if (use_pf) {
            const int64_t ne = (int64_t) T * Kp;
            rcnt = dalloc_t<int32_t>((size_t) g.n_expert);
            rcur = dalloc_t<int32_t>((size_t) g.n_expert);
            rbounds = dalloc_t<int32_t>((size_t) g.n_expert + 1);
            rmax = dalloc_t<int32_t>(1);
            rinv = dalloc_t<int32_t>((size_t) ne);
            if (n_fused > 0) {
                CK(cudaMalloc(&f_scr, PF::group_bytes(ne, (int) g.n_expert)));
                CK(cudaMalloc(&f_xq, PF::act_bytes((int64_t) T, g.n_embd)));
                CK(cudaMalloc(&f_ha, PF::act_bytes(ne, g.n_ff)));
                f_slot = dalloc_t<int32_t>((size_t) ne);
                f_src = dalloc_t<int32_t>((size_t) ne);
            }
        }
        if (use_mmq) {
            const int64_t ne = (int64_t) T * Kp;
            mctx = std::make_unique<MMQ::Context>();
            // The row table (ids) is read past its end by llama.cpp's MMQ: mul_mat_q copies ids_dst[col_low + jt*J + j] for a whole J-column tile before it
            // compares the tile with the expert's rows, and its stream-k fixup does the same for every tile up to roundup(max_rows, J) from an expert's first row,
            // which can be the table's last (mmq.cuh; J goes to 128).  mmq_ids_table_rows adds roundup(max_rows, 128) + 128 entries, max_rows <= T (an expert takes at
            // most one row per token): the margin the Flash-Next prompt path already uses (prefill.cpp mmq_ids_rows, PR #5108).  An exact table of ne ints (64 KB at the
            // default chunk) was read past its end: compute-sanitizer on the same size in the Qwen3.6 one-layer test (z440-20261111-2224-d478), 311 invalid reads of size 4
            // in mul_mat_q<Q8_0, 96>, 29 to 57+ bytes after a 65,536-byte allocation.  The identity is written over the whole table, as there.
            const int64_t ids_rows = (int64_t) MMQ::mmq_ids_table_rows((uint64_t) ne, (uint64_t) T);
            if (ids_rows <= 0) { std::fprintf(stderr, "strata-q36: the MMQ row table does not fit\n"); std::exit(1); }
            ident = dalloc_t<int32_t>((size_t) ids_rows);
            CK(cudaDeviceSynchronize());   // ident's cudaMemset (legacy stream) before the iota on the non-blocking stream
            MMQ::iota(ident, ids_rows, st);
            CK(cudaMalloc(&mq_x, MMQ::q8_bytes(ne, g.n_embd)));
            CK(cudaMalloc(&mq_hq, MMQ::q8_bytes(ne, g.n_ff)));
            // mq_gu and mq_h are aliased with escr in moe_scr below (mutually exclusive MoE paths).
        }
        if (n_i8 > 0)
            std::fprintf(stderr, "strata-q36: prompt experts: %zu of %zu layers on the fused int8 kernels, %zu on our int8 kernels, %zu on MMQ (int8)\n", n_fused, n_state, n_i8,
                         n_state - n_fused - n_i8);
        else if (n_fused == n_state)
            std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels\n");
        else if (n_fused > 0)
            std::fprintf(stderr, "strata-q36: prompt experts on the fused int8 kernels (%zu of %zu layers), the rest on MMQ (int8)\n",
                         n_fused, n_state);
        else
            std::fprintf(stderr, "strata-q36: prompt experts on %s\n", use_mmq ? "MMQ (int8)" : "the native grouped kernels");
        {
            std::string gerr;
            int64_t big = 0;
            auto take = [&](const Layer& L) {
                for (const Mat* w : {&L.qkv, &L.zg, &L.ssm_out, &L.wq, &L.wk, &L.wv, &L.wo, &L.sh_gate, &L.sh_up, &L.sh_down})
                    big = std::max<int64_t>(big, (int64_t) w->n_in * w->n_out);
            };
            for (const Layer& L : m->layers) take(L);
            if (m->has_mtp) {
                take(m->mtp);
                big = std::max<int64_t>(big, (int64_t) m->eh_proj.n_in * m->eh_proj.n_out);
            }
            if (!gemm.init(st, big, gerr)) {
                std::fprintf(stderr, "strata-q36: prompt GEMM: %s\n", gerr.c_str());
                std::exit(1);
            }
        }
        {
            const size_t escr_b = K::native_expert_scratch_bytes((int64_t) (T * Kp), (int64_t) FF);
            if (use_mmq) {
                const size_t ne_mmq = T * Kp;
                const size_t gu_b = align_b(ne_mmq * 2 * FF * sizeof(float));
                const size_t h_b = align_b(ne_mmq * FF * sizeof(float));
                const size_t scr_b = std::max(escr_b, gu_b + h_b);
                CK(cudaMalloc(&moe_scr, scr_b));
                CK(cudaMemsetAsync(moe_scr, 0, scr_b, st));
                escr = moe_scr;
                mq_gu = (float*) moe_scr;
                mq_h = (float*) ((uint8_t*) moe_scr + gu_b);
            } else {
                CK(cudaMalloc(&escr, escr_b));
            }
        }
        ids = dalloc_t<int32_t>(T * Kp);
        grp_ptr = dalloc_t<unsigned long long>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        grp_start = dalloc_t<int32_t>(std::min<size_t>(T * Kp, (size_t) g.n_expert) + 1);
        n_groups = dalloc_t<int32_t>(1);
        ent_dst = dalloc_t<int32_t>(T * Kp);
        ent_tok = dalloc_t<int32_t>(T * Kp);
        tok = dalloc_t<int32_t>(T);
        pos0 = dalloc_t<int32_t>(1);
        pick = dalloc_t<int32_t>(kVerify);
        amv = dalloc((size_t) kArgBlocks * kVerify);
        ami = dalloc_t<int32_t>((size_t) kArgBlocks * kVerify);
        CK(cudaHostAlloc((void**) &hpin, 64 * sizeof(int32_t), cudaHostAllocDefault));
        n_chunk = (ctx + kChunkCells - 1) >> 8;
        att_rows = (int) (g.n_head * std::min<int64_t>((int64_t) T, 64));   // 64 query tokens per attention batch
        pacc = dalloc((size_t) att_rows * n_chunk * g.head_dim);
        pm = dalloc((size_t) att_rows * n_chunk);
        pl = dalloc((size_t) att_rows * n_chunk);
        {   // the verify windows' GDN inputs: only needed when MTP speculative verification can run
            const size_t nl = m->layers.size();
            v_qkv.assign(nl, nullptr); v_hc.assign(nl, nullptr);
            v_alpha.assign(nl, nullptr); v_beta.assign(nl, nullptr);
            if (m->has_mtp) {
                const size_t c_stride = align_f32((size_t) kVerify * C);
                const size_t hv_stride = align_f32((size_t) kVerify * (size_t) g.ssm_v_heads);
                const size_t per_layer = 2 * c_stride + 2 * hv_stride;
                size_t n_gdn_v = 0;
                for (const Layer& L : m->layers) if (!L.attn) ++n_gdn_v;
                if (n_gdn_v > 0) {
                    verify_gdn_buf = dalloc(n_gdn_v * per_layer);
                    size_t off = 0;
                    for (size_t li = 0; li < nl; ++li) {
                        if (m->layers[li].attn) continue;
                        v_qkv[li] = verify_gdn_buf + off; off += c_stride;
                        v_hc[li] = verify_gdn_buf + off; off += c_stride;
                        v_alpha[li] = verify_gdn_buf + off; off += hv_stride;
                        v_beta[li] = verify_gdn_buf + off; off += hv_stride;
                    }
                }
            }
        }
        if (m->has_mtp) {
            mtp_cat = dalloc(T * 2 * N);
            hmtp = dalloc(T * N);
            logits_m = dalloc((size_t) g.n_vocab);
            tok_m = dalloc_t<int32_t>(T);
            pos0_m = dalloc_t<int32_t>(1);
            pick_m = dalloc_t<int32_t>(1);
        }
        sess.resize((size_t) n_sess);
        gsets.resize((size_t) n_sess);
        {   // the sessions' caches: said before they fail (a slot's K / V at the context, at the --kv width, for the attention
            // layers and the MTP block, and its recurrent state)
            size_t n_attn = m->has_mtp ? 1 : 0, n_gdn = 0;
            for (const Layer& L : m->layers) (L.attn ? n_attn : n_gdn) += 1;
            const size_t kv_tok_1 = kv_tok_bytes((size_t) g.n_head_kv, (size_t) g.head_dim, n_attn, kv_mode);
            const size_t per = kv_tok_1 * (size_t) ctx +
                               (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4 * n_gdn;
            size_t fr0 = 0, tot0 = 0;
            CK(cudaMemGetInfo(&fr0, &tot0));
            if (n_sess > 1)
                std::fprintf(stderr, "strata-q36: %d sessions (--batch): %.2f GiB of VRAM each at a context of %d (%.2f GiB in "
                             "all), %.2f GiB free before them\n", n_sess, (double) per / (1 << 30), ctx,
                             (double) per * n_sess / (1 << 30), (double) fr0 / (1 << 30));
            const size_t batch_reserve = (tot0 > 0 && tot0 <= ((size_t) 16 << 30) + ((size_t) 512 << 20))
                                             ? ((size_t) 512 << 20) : ((size_t) 1 << 30);
            if (n_sess > 1 && (fr0 < batch_reserve || per > (fr0 - batch_reserve) / (size_t) n_sess)) {
                std::fprintf(stderr, "strata-q36: not enough VRAM for %d slots at a context of %d (%.2f GiB each, %.2f GiB "
                             "free): use fewer slots (\"parallel\" / --batch) or a shorter --max-context\n", n_sess, ctx,
                             (double) per / (1 << 30), (double) fr0 / (1 << 30));
                std::exit(1);
            }
            if (n_sess == 1) {   // #5715: one session whose context cannot fit, said in words before the allocation fails
                const size_t shared_tok = (size_t) g.n_head_kv * g.head_dim * 2 * 2;   // the fp16 K / V copy (k16 / v16 above)
                const size_t kv_tok = kv_tok_1;
                const size_t ne = (size_t) g.n_expert;
                size_t total_main = 0, max_layer = 0, packed = 0;
                for (const Layer& L : m->layers) {
                    total_main += L.stride * ne + kMmqTail;
                    max_layer = std::max(max_layer, L.stride * ne);
                }
                if (m->has_mtp) max_layer = std::max(max_layer, m->mtp.stride * ne);
                for (const auto& pk : m->packed) packed += std::get<2>(pk);
                const size_t peer_headroom = strata::qwen35::one_session_headroom_bytes(
                    peer_device >= 1, m->layers.size() + (m->has_mtp ? 1 : 0), ne);
                const strata::qwen35::OneSessionFit f = strata::qwen35::one_session_fit(
                    {(size_t) ctx, kv_tok, shared_tok, per - kv_tok * (size_t) ctx, fr0, total_main, packed,
                     kAttScoreFloats > ((size_t) 16 << 20) ? (kAttScoreFloats - ((size_t) 16 << 20)) * 6 : 0,
                     strata::qwen35::one_session_staging_counted(use_mmq, n_i8 > 0, use_pf, MMQ::built())
                         ? 2 * (max_layer + kMmqTail) : 0, T * Kp * N * 4 + T * Kp * 4, peer_headroom});
                if (f.refuse) {   // the old ending: the bare cudaMalloc line in alloc_session, or the hybrid buffers' text in place_experts
                    std::fprintf(stderr, "strata-q36: %s\n", strata::qwen35::one_session_fit_line(ctx, f).c_str());
                    std::exit(1);
                }
            }
        }
        for (Sess& ss : sess) alloc_session(ss);
        if (n_sess > 1) {   // the batch rows' tables: per state index the session pointers, on the device
            const size_t ns = sess[0].conv.size();
            std::vector<float*> hc(ns * (size_t) n_sess), hs(hc), hk(hc), hv(hc), hks(hc), hvs(hc);
            for (size_t li = 0; li < ns; ++li)
                for (int s_ = 0; s_ < n_sess; ++s_) {
                    hc[li * n_sess + s_] = sess[(size_t) s_].conv[li];
                    hs[li * n_sess + s_] = sess[(size_t) s_].S[li];
                    hk[li * n_sess + s_] = sess[(size_t) s_].kc[li];
                    hv[li * n_sess + s_] = sess[(size_t) s_].vc[li];
                    hks[li * n_sess + s_] = sess[(size_t) s_].ksc[li];
                    hvs[li * n_sess + s_] = sess[(size_t) s_].vsc[li];
                }
            const std::pair<float***, std::vector<float*>*> tabs[6] = {{&d_conv_tab, &hc}, {&d_S_tab, &hs},
                                                                       {&d_kc_tab, &hk}, {&d_vc_tab, &hv},
                                                                       {&d_ksc_tab, &hks}, {&d_vsc_tab, &hvs}};
            for (const auto& tb : tabs) {
                CK(cudaMalloc((void**) tb.first, tb.second->size() * sizeof(float*)));
                CK(cudaMemcpyAsync((void*) *tb.first, tb.second->data(), tb.second->size() * sizeof(float*),
                                   cudaMemcpyHostToDevice, st));
            }
            CK(cudaStreamSynchronize(st));
            d_rcell = dalloc_t<int32_t>(kVerify);
            d_rslot = dalloc_t<int32_t>(kVerify);
            d_rdelta = dalloc_t<int32_t>(kVerify);
            d_gslot = dalloc_t<int32_t>(kVerify);
            d_grow0 = dalloc_t<int32_t>(kVerify);
            d_gcnt = dalloc_t<int32_t>(kVerify);
            CK(cudaHostAlloc((void**) &hrow, 128 * sizeof(int32_t), cudaHostAllocDefault));
        }
        if (vision) {
            d_mtab = dalloc_t<int32_t>((size_t) ctx * 3);
            d_map = dalloc_t<int32_t>(T);
            CK(cudaHostAlloc((void**) &h_map, T * sizeof(int32_t), cudaHostAllocDefault));
        }
        d_delta = dalloc_t<int32_t>(1);
        cur = 0;
        load_cur();
        CK(cudaDeviceSynchronize());   // every legacy-stream cudaMemset of the buffers above is done
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        {   // GDN checkpoints: the two knobs and the geometry each one costs (nothing hardcoded: the runtime's own sizes)
            auto envn_cached = [](std::atomic<int64_t>& cache, const char* name, int64_t dflt) -> int64_t {
                int64_t x = cache.load(std::memory_order_relaxed);
                if (x == INT64_MIN) {
                    const char* v = std::getenv(name);
                    if (v == nullptr || *v == '\0') {
                        x = dflt;
                    } else {
                        char* e = nullptr;
                        const long long parsed = std::strtoll(v, &e, 10);
                        x = (e == v) ? dflt : (int64_t) parsed;
                    }
                    cache.store(x, std::memory_order_relaxed);
                }
                return x;
            };
            static std::atomic<int64_t> s_ckpt_n{INT64_MIN};
            static std::atomic<int64_t> s_ckpt_every{INT64_MIN};
            ckpt_n = (int) std::min<long long>(1000000, std::max<long long>(0, envn_cached(s_ckpt_n, "STRATA_Q36_CKPT_N", 4)));
            ckpt_every = std::max<long long>(1, envn_cached(s_ckpt_every, "STRATA_Q36_CKPT_EVERY", 4096));
            if (ckpt_n > 0) {
                ckpt_conv_bytes = (size_t) g.ssm_conv_channels * (size_t) std::max<int64_t>(0, g.ssm_d_conv - 1) * 4;
                ckpt_S_bytes = (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size * (size_t) g.ssm_state_size * 4;
                ckpt_h_bytes = (size_t) g.n_embd * 4;
                ckpt_layers = 0;
                for (const Layer& L : m->layers)
                    if (!L.attn) ++ckpt_layers;
                ckpt_bytes = ckpt_layers > 0 ? (size_t) ckpt_layers * (ckpt_conv_bytes + ckpt_S_bytes) + ckpt_h_bytes : 0;
                if (ckpt_bytes > 0)
                    std::fprintf(stderr, "strata-q36: GDN checkpoints: %d per session x %.2f MiB pinned host (%.2f MiB in all "
                                 "for %d) every %lld tokens; %d GDN layers, conv %zu B + S %zu B + hlast %zu B each\n",
                                 ckpt_n, (double) ckpt_bytes / (1 << 20), (double) ckpt_bytes * ckpt_n * n_sess / (1 << 20), n_sess,
                                 (long long) ckpt_every, ckpt_layers, ckpt_conv_bytes, ckpt_S_bytes, ckpt_h_bytes);
            }
        }
        if (kv_mode == KV_Q4 && m->g.head_dim != 256) {   // the Hadamard rotation is 256 points
            std::fprintf(stderr, "strata-q36: --kv fp4 rotates 256-value rows, this model's head_dim is %d\n",
                         (int) m->g.head_dim);
            std::exit(2);
        }
        std::fprintf(stderr, "strata-q36: context %d cells, prompt chunk %d%s, K / V cache --kv %s (%.2f KiB per token, per "
                             "attention layer), %.2f GiB of VRAM free\n", ctx, tmax, m->has_mtp ? ", MTP block loaded" : "",
                     kv_name(kv_mode),
                     (double) (m->g.n_head_kv * (kv_row_bytes((size_t) m->g.head_dim, kv_mode) +
                                                 kv_scale_bytes((size_t) m->g.head_dim, kv_mode)) * 2) / 1024.0,
                     (double) fr / (1 << 30));
    }
