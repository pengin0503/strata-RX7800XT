// Included by q36_engine.cu inside anonymous namespace.
// RX 7800 XT (gfx1101, 16 GiB VRAM, 60 CUs, Wave32, ROCm 10.2 / HIP) exclusive.
// ------------------------------------------------------------------------------------------------ expert placement
/// The routed experts after the engine's buffers: all in VRAM when they fit in `vram_gib` (< 0: the free VRAM less a
/// reserve), else the hybrid mode - every expert in host memory, the same number of VRAM slots per layer, a decode
/// batch's other experts on the CPU pool and a prompt chunk's streamed through two staging buffers.
/// --peer-device: fill the second card from the model's own expert blobs, before the host expert arena registers its
/// pages.  The ranked pairs come from --expert-profile (STRP v1, what --dump-expert-profile writes); without one they
/// are taken in layer order.  q36 keeps its own blob layout (every geometry is refused against the layout the CPU
/// pool registers), so this is a direct loader: one arena on the peer device, expert_blob() bytes by cudaMemcpy, and
/// a slot table per layer for the tier.  Card 0 is untouched, and with the flag off nothing here runs at all.
inline bool q36_placement_env_flag(std::atomic<int8_t>& cache, const char* name) {
    int8_t v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        v = std::getenv(name) != nullptr ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

inline bool q36_layer_blob_dense(const Layer& L) {
    return L.L.up_off == L.src_gsz && L.L.down_off == L.L.up_off + L.src_gsz &&
           L.L.bytes == L.L.down_off + L.src_dsz && L.stride == L.L.bytes;
}

inline size_t q36_host_avail_ram_bytes() {
#if defined(__linux__)
    if (std::FILE* f = std::fopen("/proc/meminfo", "rb")) {
        char line[256];
        size_t kb = 0;
        while (std::fgets(line, sizeof line, f)) {
            if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                char* e = nullptr;
                const unsigned long long v = std::strtoull(line + 13, &e, 10);
                if (e != line + 13) kb = (size_t) v;
                break;
            }
        }
        std::fclose(f);
        if (kb > 0) return kb << 10;
    }
#endif
    return 0;
}

static bool open_peer_tier(Model& m, Engine& E, int64_t keep0, std::string& err) {
    if (E.peer_device < 1) return true;   // off: no second-device allocation, the logs unchanged
    const int64_t ne = (int64_t) m.g.n_expert, nl = (int64_t) m.layers.size();
    if (ne <= 0 || nl <= 0) { err = "--peer-device: this model has no routed experts to place"; return false; }
    // The split rule: slots on card 0 first (the lower-latency ones), then this card, then host memory.  `keep0` is
    // what card 0 keeps per layer - its hybrid slots hold experts 0..keep0-1 by index - so the ranked order here
    // starts after them: no expert is held on both cards, and the host pool gets what is left.
    const int64_t first = std::max<int64_t>(0, std::min<int64_t>(keep0, ne));
    if (first >= ne) {
        std::fprintf(stderr, "strata-q36: CUDA%d: card 0 holds every expert, nothing to place on the second card\n",
                     E.peer_device);
        return true;
    }
    strata::core::set_peer_portable(true);   // the tier's rows come back through the engine's pinned buffers
    // the pairs per layer: the profile's order first, then whatever it never counted, in index order
    std::vector<std::vector<int32_t>> want((size_t) nl);
    if (!E.expert_profile.empty()) {
        FILE* f = std::fopen(E.expert_profile.c_str(), "rb");
        if (!f) { err = "--expert-profile " + E.expert_profile + ": cannot open"; return false; }
        char magic[4] = {};
        uint32_t hdr[5] = {};
        const bool ok = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, sizeof(uint32_t), 5, f) == 5 &&
                        std::memcmp(magic, "STRP", 4) == 0 && hdr[0] == 1;
        if (!ok) { std::fclose(f); err = "--expert-profile " + E.expert_profile + ": not an STRP v1 profile"; return false; }
        size_t kept = 0;
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            uint16_t e[2] = {};
            if (std::fread(e, sizeof(uint16_t), 2, f) != 2) break;
            if ((int64_t) e[0] < nl && (int64_t) e[1] < ne) { want[(size_t) e[0]].push_back((int32_t) e[1]); ++kept; }
        }
        std::fclose(f);
        std::fprintf(stderr, "strata-q36: --expert-profile %s: %zu of %u ranked pairs kept (%lld layers x %lld experts)\n",
                     E.expert_profile.c_str(), kept, hdr[4], (long long) nl, (long long) ne);
    }
    // one arena: slots * stride per layer, the same stride and the same kMmqTail the card-0 blobs carry, so a tier
    // slot has the layout the decode kernels expect
    size_t per_slot = 0, tails = 0;
    for (const Layer& L : m.layers) {
        per_slot += L.stride;
        tails += kMmqTail;
    }
    if (per_slot == 0) { err = "--peer-device: the layers' expert strides are zero"; return false; }
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) { (void) cudaGetLastError(); prev = 0; }
    if (cudaSetDevice(E.peer_device) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "--peer-device " + std::to_string(E.peer_device) + ": no such CUDA device";
        return false;
    }
    size_t fr = 0, tot = 0;
    const bool info_ok = cudaMemGetInfo(&fr, &tot) == cudaSuccess;
    if (!info_ok) (void) cudaGetLastError();
    const size_t reserve = (size_t) std::max(0, E.peer_reserve_mib) << 20;
    const size_t budget = fr > reserve ? fr - reserve : 0;
    int64_t S = budget > tails ? (int64_t) ((budget - tails) / per_slot) : 0;   // as many slots per layer as fit
    if (E.peer_slots > 0) S = std::min<int64_t>(S, E.peer_slots);
    S = std::min<int64_t>(S, ne - first);   // card 0's slots come first: never the same expert twice
    if (!info_ok) {
        (void) cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": cudaMemGetInfo failed";
        return false;
    }
    if (S <= 0) {
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": no room for an expert slot (" +
              std::to_string(fr >> 20) + " MiB free, " + std::to_string(E.peer_reserve_mib) + " MiB kept)";
        return false;
    }
    size_t total = tails;
    for (const Layer& L : m.layers) total += L.stride * (size_t) S;
    uint8_t* arena = nullptr;
    if (cudaMalloc(&arena, total) != cudaSuccess) {
        const cudaError_t e2 = cudaGetLastError();
        CK(cudaSetDevice(prev));
        err = "--peer-device " + std::to_string(E.peer_device) + ": cudaMalloc of " + std::to_string(total >> 20) +
              " MiB failed: " + cudaGetErrorString(e2);
        return false;
    }
    CK(cudaMemset(arena, 0, total));
    E.peer.device = E.peer_device;
    E.peer.slots = (int) S;
    E.peer.arena = arena;
    E.peer.bytes = total;
    E.peer.off.assign((size_t) nl, 0);
    E.peer.stride.assign((size_t) nl, 0);
    E.peer.slot_of.assign((size_t) nl, {});
    E.peer.exp_in_slot.assign((size_t) nl, {});
    std::vector<uint8_t> blob;
    std::vector<char> seen;
    size_t off = 0;
    int64_t resident = 0;
    for (int64_t li = 0; li < nl; ++li) {
        const Layer& L = m.layers[(size_t) li];
        E.peer.off[(size_t) li] = off;
        E.peer.stride[(size_t) li] = L.stride;
        uint8_t* dst = arena + off;
        off += L.stride * (size_t) S + kMmqTail;
        std::vector<int>& so = E.peer.slot_of[(size_t) li];
        std::vector<int>& es = E.peer.exp_in_slot[(size_t) li];
        so.assign((size_t) ne, -1);
        es.assign((size_t) S, 0);
        std::vector<int32_t> order;   // this layer's experts, most counted first; card 0's own slots left out
        order.reserve((size_t) (ne - first));
        seen.assign((size_t) ne, 0);
        for (int64_t e = 0; e < first; ++e) seen[(size_t) e] = 1;   // experts 0..first-1 live on card 0
        for (int32_t e : want[(size_t) li])
            if (e >= 0 && e < ne && !seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back(e);
            }
        for (int64_t e = first; e < ne; ++e)
            if (!seen[(size_t) e]) {
                seen[(size_t) e] = 1;
                order.push_back((int32_t) e);
            }
        blob.assign(L.L.bytes, 0);
        for (int64_t s = 0; s < S && (size_t) s < order.size(); ++s) {
            const int32_t e = order[(size_t) s];
            expert_blob(L, e, blob.data());
            CK(cudaMemcpy(dst + (size_t) s * L.stride, blob.data(), L.L.bytes, cudaMemcpyHostToDevice));
            so[(size_t) e] = (int) s;
            es[(size_t) s] = e;
            ++resident;
        }
    }
    // ---- the compute side (S3): what one layer's peer share needs - the batch's q8_1 image in card 0's own bytes,
    // native_expert_grouped's scratch, the per-layer tables (host and device) and the stream the rows come back on.
    // Still on the peer device here.  A failure disables the share: the CPU pool then keeps every entry, exactly as
    // with the flag off.
    {
        const int64_t Kp = (int64_t) m.top_k, Nh = (int64_t) m.g.n_embd, FFh = (int64_t) m.g.n_ff;
        E.peer.cap_ent = std::max<int64_t>(1, (int64_t) E.hybrid_t * Kp);   // a batch is at most hybrid_t rows
        E.peer.cap_groups = std::min<int64_t>(E.peer.cap_ent, ne);
        E.peer.xq_bytes = K::native_q8_1_bytes((int) Nh, 1);
        const size_t ent = (size_t) E.peer.cap_ent, grp = (size_t) E.peer.cap_groups;
        E.peer.off_ng = 0;                                          // int32 n_groups
        E.peer.off_gs = 16;                                         // int32 grp_start[cap_groups + 1]
        E.peer.off_ed = E.peer.off_gs + 4 * (grp + 1);              // int32 ent_dst[cap_ent]
        E.peer.off_et = E.peer.off_ed + 4 * ent;                    // int32 ent_tok[cap_ent]
        E.peer.off_gp = ((E.peer.off_et + 4 * ent + 15) / 8) * 8;   // uint64 grp_ptr[cap_groups]
        E.peer.tab_bytes = E.peer.off_gp + 8 * grp;
        E.peer.escr_bytes = K::native_expert_scratch_bytes(E.peer.cap_ent, FFh);
        const size_t peer_toks = (size_t) std::max(1, E.hybrid_t);
        bool ok = cudaMalloc(&E.peer.xq, E.peer.xq_bytes * peer_toks) == cudaSuccess;
        ok = ok && cudaMalloc(&E.peer.escr, E.peer.escr_bytes) == cudaSuccess;
        ok = ok && cudaMalloc(&E.peer.tab, E.peer.tab_bytes) == cudaSuccess;
        ok = ok && cudaHostAlloc(&E.peer.tab_h, E.peer.tab_bytes, cudaHostAllocDefault) == cudaSuccess;
        ok = ok && cudaHostAlloc(&E.peer.xq_stage, E.peer.xq_bytes * peer_toks,
                                 cudaHostAllocPortable) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&E.peer.comp, cudaStreamNonBlocking) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&E.peer.ev_done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) ok = cudaMemset(E.peer.tab, 0, E.peer.tab_bytes) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            if (E.peer.ev_done) { (void) cudaEventDestroy(E.peer.ev_done); E.peer.ev_done = nullptr; }
            if (E.peer.comp) { (void) cudaStreamDestroy(E.peer.comp); E.peer.comp = nullptr; }
            if (E.peer.xq_stage) { (void) cudaFreeHost(E.peer.xq_stage); E.peer.xq_stage = nullptr; }
            if (E.peer.tab_h) { (void) cudaFreeHost(E.peer.tab_h); E.peer.tab_h = nullptr; }
            if (E.peer.tab) { (void) cudaFree(E.peer.tab); E.peer.tab = nullptr; }
            if (E.peer.escr) { (void) cudaFree(E.peer.escr); E.peer.escr = nullptr; }
            if (E.peer.xq) { (void) cudaFree(E.peer.xq); E.peer.xq = nullptr; }
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata-q36: CUDA%d: no room for the peer's expert buffers (%.2f MiB): the CPU pool "
                         "keeps every entry of a batch\n", E.peer_device,
                         (double) (E.peer.tab_bytes + E.peer.escr_bytes) / (1 << 20));
        }
    }
    CK(cudaDeviceSynchronize());
    CK(cudaSetDevice(prev));
    E.peer.resident = resident;
    std::fprintf(stderr, "strata-q36: CUDA%d: %lld experts, %.2f GiB on the second card (%lld of %lld per layer, "
                 "%d MiB kept free there, after card 0's first %lld)\n",
                 E.peer_device, (long long) resident, (double) total / (double) (1ull << 30), (long long) S,
                 (long long) ne, E.peer_reserve_mib, (long long) first);
    return true;
}

bool place_experts(Model& m, Engine& E, double vram_gib, int threads, int hybrid_t, int slots, std::string& err) {
    // --peer-device: the second card's tier opens further down, once card 0's slots are known (the split rule puts
    // card 0 first), and before the host arena registers its pages.
    const auto t0 = Clock::now();
    const auto& g = m.g;
    const int64_t ne = g.n_expert;
    if (ne <= 0) { err = "model has no routed experts to place"; return false; }
    std::vector<Layer*> all;
    for (Layer& L : m.layers) all.push_back(&L);
    if (m.has_mtp) all.push_back(&m.mtp);
    size_t total = 0, per_slot = 0, max_layer = 0;
    for (Layer* L : all) {
        total += L->stride * (size_t) ne + kMmqTail;
        per_slot += L->stride;
        max_layer = std::max(max_layer, L->stride * (size_t) ne);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t reserve = (tot > 0 && tot <= ((size_t) 16 << 30) + ((size_t) 512 << 20))
                               ? ((size_t) 512 << 20) : ((size_t) 768 << 20);
    const bool has_vram_budget = std::isfinite(vram_gib) && vram_gib >= 0.0;
    const double budget_bytes_d = has_vram_budget ? (vram_gib * (double) (1ull << 30)) : 0.0;
    const size_t budget = has_vram_budget
                              ? (budget_bytes_d >= (double) SIZE_MAX ? SIZE_MAX : (size_t) budget_bytes_d)
                              : (fr > reserve ? fr - reserve : 0);
    // every expert fits once the packed Q8_0 decode copies are given back (a file a few GiB larger than the card's
    // room, UD-Q6_K_XL on 32 GB): drop them - the decode reads the GGUF layout then, bitwise the same outputs, a little
    // slower - rather than run the hybrid mode with its CPU share and streamed prompt layers.  STRATA_Q36_KEEP_PACKED=1
    // keeps them (and the hybrid mode).
    size_t packed_bytes = 0;
    for (const auto& pk : m.packed) packed_bytes += std::get<2>(pk);
    size_t main_need = 0;   // the main layers' experts (the MTP block's can go to the CPU, see below)
    for (Layer& L : m.layers) main_need += L.stride * (size_t) ne + kMmqTail;
    const size_t att_extra = E.kAttScoreFloats > ((size_t) 16 << 20) ? (E.kAttScoreFloats - ((size_t) 16 << 20)) * 6 : 0;
    const size_t slack = (reserve > ((size_t) 256 << 20) ? reserve - ((size_t) 256 << 20) : 0) + att_extra;   // reserve + scores
    static std::atomic<int8_t> s_no_mtp_cpu{-1};
    static std::atomic<int8_t> s_keep_packed{-1};
    const bool no_mtp_cpu = q36_placement_env_flag(s_no_mtp_cpu, "STRATA_Q36_NO_MTP_CPU");
    const bool mtp_cpu_ok = m.has_mtp && !no_mtp_cpu;
    if (slots <= 0 && !has_vram_budget && total > budget && packed_bytes > 0 &&
        (total <= budget + packed_bytes || (mtp_cpu_ok && main_need <= budget + packed_bytes + slack)) &&
        !q36_placement_env_flag(s_keep_packed, "STRATA_Q36_KEEP_PACKED")) {
        CK(cudaDeviceSynchronize());
        for (const auto& pk : m.packed) {
            K::native_q8_0_packed_unregister(std::get<0>(pk));
            CK(cudaFree(std::get<1>(pk)));
        }
        m.packed.clear();
        E.reset_graphs();
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-q36: the packed Q8_0 decode copies (%.2f GiB) given back so that every routed "
                     "expert fits in VRAM (STRATA_Q36_KEEP_PACKED=1 keeps them and runs the hybrid mode)\n",
                     (double) packed_bytes / (1 << 30));
    }
    size_t budget2 = has_vram_budget ? budget : (fr > reserve ? fr - reserve : 0);
    // the MAIN layers' experts fit, the MTP block's not all (UD-Q6_K_XL on 32 GB): the main layers all in VRAM - the
    // text is the all-in-VRAM text, the decode graph stays - and the MTP block's experts on slots + the CPU pool (its
    // drafts only).  When that needs it: the attention scores buffer at 64 MB instead of 256 MB (more, smaller
    // slices in a long prompt) and the reserve at 256 MiB instead of 768 (said in the log; --expert-vram sets the
    // budget instead).  STRATA_Q36_NO_MTP_CPU=1: the plain hybrid mode for every layer.
    const size_t total_main = main_need;
    bool mtp_only = false;
    if (slots <= 0 && !has_vram_budget && mtp_cpu_ok && total > budget2) {
        const size_t att_save = att_extra;   // att_s (4 B) + att_p16 (2 B)
        const size_t small_reserve = (size_t) 256 << 20;
        const size_t room = fr + att_save > small_reserve ? fr + att_save - small_reserve : 0;
        if (total_main + ((size_t) 64 << 20) <= budget2) {
            mtp_only = true;
        } else if (total_main + ((size_t) 64 << 20) <= room) {
            E.shrink_att((size_t) 16 << 20);
            CK(cudaMemGetInfo(&fr, &tot));
            budget2 = fr > small_reserve ? fr - small_reserve : 0;
            mtp_only = total_main + ((size_t) 64 << 20) <= budget2;
            std::fprintf(stderr, "strata-q36: the experts nearly fit: the attention scores buffer at 64 MB and the VRAM "
                         "reserve at 256 MiB (instead of 768) so that every main layer's experts fit; a driver or "
                         "another program needing more VRAM later can make it fail - --expert-vram GiB sets the experts' "
                         "budget instead\n");
        }
    }
    if (slots <= 0 && total <= budget2 && total + ((size_t) 256 << 20) <= fr) {
        std::vector<uint8_t> blob;
        for (Layer* L : all) {
            const size_t layer_bytes = L->stride * (size_t) ne;
            CK(cudaMalloc(&L->blobs, layer_bytes + kMmqTail));
            if (q36_layer_blob_dense(*L)) {
                CK(cudaMemset(L->blobs + layer_bytes, 0, kMmqTail));
                blob.resize(L->L.bytes);
            } else {
                CK(cudaMemset(L->blobs, 0, layer_bytes + kMmqTail));
                blob.assign(L->L.bytes, 0);
            }
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(*L, e, blob.data());
                CK(cudaMemcpy(L->blobs + (size_t) e * L->stride, blob.data(), L->L.bytes, cudaMemcpyHostToDevice));
            }
            L->n_slots = (int) ne;
        }
        std::fprintf(stderr, "strata-q36: every routed expert in VRAM (%.2f GiB) in %.1f s\n", (double) total / (1 << 30),
                     ms_since(t0) / 1000.0);
        if (E.peer_device >= 1)   // card 0 first: every expert is here, so nothing is left for the second card
            std::fprintf(stderr, "strata-q36: CUDA%d: card 0 holds every expert, nothing to place on the second card\n",
                         E.peer_device);
        return true;
    }
#if !defined(STRATA_Q36_CPU_POOL)
    (void) threads;
    (void) hybrid_t;
    err = "the routed experts (" + std::to_string(total >> 20) + " MiB) do not fit in VRAM, and this build has no CPU "
          "expert pool (STRATA_NATIVE_EXPERTS=OFF)";
    return false;
#else
    namespace C = strata::kernels::cpu;
    m.hybrid = true;
    E.main_hybrid = !mtp_only;
    if (E.main_hybrid) E.use_graph = false;   // the host takes part in every layer
    E.mtp_graph = false;                      // the MTP block's layer is hybrid either way
    E.hybrid_t = std::max(1, std::min(hybrid_t, E.tmax));
    if (!E.use_pf) E.hybrid_t = E.tmax;   // no streamed prompt path: every batch on slots + the pool
    // the slot count and the VRAM need (hybrid_fit.hpp); when the staging pair of the streamed prompt path does not fit the card, the plan without it (#5533)
    strata::qwen35::HybridIn hin;
    hin.fr = fr;
    hin.budget2 = budget2;
    hin.per_slot = per_slot;
    hin.n_layers = all.size();
    hin.tail = kMmqTail;
    hin.outputs = (size_t) E.tmax * (size_t) m.top_k * (size_t) g.n_embd * 4 + (size_t) E.tmax * (size_t) m.top_k * 4;
    hin.outputs_streamed = (size_t) E.hybrid_t * (size_t) m.top_k * (size_t) g.n_embd * 4 +
                           (size_t) E.hybrid_t * (size_t) m.top_k * 4;
    hin.staging_full = 2 * (max_layer + kMmqTail);
    hin.streamed = E.use_pf && E.main_hybrid;
    static std::atomic<int8_t> s_keep_staging{-1};
    const bool keep_staging = q36_placement_env_flag(s_keep_staging, "STRATA_Q36_KEEP_STAGING");
    hin.allow_drop = !keep_staging;   // =1: the old plan, no fallback
    hin.ne = ne;
    hin.slots_forced = slots;
    hin.mtp_only = mtp_only;
    hin.total_main = total_main;
    hin.mtp_stride = m.has_mtp ? m.mtp.stride : 0;
    // Account for H.slot_of_d tables, streams/events, allocator granularity, and pinned-host page-table overhead on
    // card 0 (which increases when --peer-device enables portable pinned mappings, #6425).
    hin.headroom = strata::qwen35::one_session_headroom_bytes(E.peer_device >= 1, all.size(), (size_t) ne);
    strata::qwen35::HybridPlan plan = strata::qwen35::hybrid_plan(hin);
    if (plan.dropped_staging) {
        E.use_pf = false;                 // no streamed prompt path: every batch on slots + the pool, as for a layer set with no fast prompt route
        E.hybrid_t = E.tmax;
        std::fprintf(stderr, "strata-q36: the streamed prompt path's two staging buffers (%.2f GiB) do not fit the free VRAM (%.2f GiB): "
                     "prompts are read on the experts in VRAM and the CPU pool instead (slower prompts; a smaller --prefill chunk may keep staging)\n",
                     (double) hin.staging_full / (1 << 30), (double) fr / (1 << 30));
    }
    size_t staging = plan.staging;
    const int S = plan.S;
    if (!plan.fits) {
        err = "not enough VRAM left for the hybrid experts' buffers and slots (" + std::to_string((plan.need >> 20)) +
              " MiB needed, " + std::to_string(fr >> 20) + " MiB free after the weights, the context and the sessions): use "
              "a smaller --prefill chunk, fewer slots (\"parallel\" / --batch), a shorter --max-context" +
              (slots > 0 ? ", or fewer --expert-slots" : "");
        return false;
    }
    // --peer-device: card 0's slots are known now, so the second card takes the ranked experts card 0 does not hold.
    // The tier is a device-1 allocation; card 0's headroom above reserves room for portable pinned mappings.
    // STRATA_Q36_PEER_VS_C0 (a check): the tier is given card 0's OWN experts instead, so both cards compute the same
    // (layer, expert) and the rows can be compared bit for bit (see peer_share and moe_hybrid_cpu).
    const bool c0_check = q36_env_peer_vs_c0();
    if (!open_peer_tier(m, E, mtp_only || c0_check ? 0 : (int64_t) S, err)) return false;
    // the peer's rows start when card 0 has this layer's activation image: that event lives in card 0's context
    // (an event belongs to the device that created it, and these two cards may have no peer access to wait across)
    if (E.peer.comp != nullptr)
        CK(cudaEventCreateWithFlags(&E.peer.ev_xq, cudaEventDisableTiming));
    // host memory: every expert, pinned where the driver allows it (the prompt's stream and the slot copies)
    size_t host = 0;
    for (Layer* L : all)
        if (!mtp_only || L == &m.mtp) host += L->stride * (size_t) ne + kMmqTail;
    uint8_t* arena = nullptr;
    const size_t avail_ram = q36_host_avail_ram_bytes();
    const bool pin_safe = (avail_ram == 0) || (host + ((size_t) 4 << 30) <= avail_ram);
    bool pinned = host > 0 && pin_safe && cudaHostAlloc((void**) &arena, host, cudaHostAllocDefault) == cudaSuccess;
    if (host > 0 && !pinned) {
        if (pin_safe) (void) cudaGetLastError();
#if defined(_WIN32)
        arena = (uint8_t*) std::malloc(host);
#else
        void* aligned_arena = nullptr;
        if (posix_memalign(&aligned_arena, 64, host) == 0) arena = (uint8_t*) aligned_arena;
#endif
        if (!arena) {
            err = "no host memory for the experts (" + std::to_string(host >> 20) + " MiB)";
            return false;
        }
    }
    size_t off = 0;
    const size_t T = (size_t) E.tmax, N = (size_t) g.n_embd, Kp = (size_t) m.top_k;
    auto report_vram_oom = [&](const char* what, size_t bytes, cudaError_t e) {
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        std::fprintf(stderr, "strata-q36: %s allocation failed: need %.1f MiB, free %.1f MiB "
                     "(ctx %d, chunk %zu, top_k %lld, n_embd %lld): %s; try a smaller --prefill chunk, "
                     "a smaller --max-context, --mtp 0, fewer --parallel slots or more free VRAM\n",
                     what, (double) bytes / 1048576.0, (double) free_b / 1048576.0, E.ctx, T,
                     (long long) m.top_k, (long long) g.n_embd, cudaGetErrorString(e));
        err = std::string("out of memory: ") + what + " needs " + std::to_string(bytes >> 20) +
              " MiB, " + std::to_string(free_b >> 20) + " MiB free";
    };
    auto alloc_vram = [&](void** p, size_t bytes, const char* what) -> bool {
        const cudaError_t e = cudaMalloc(p, bytes);
        if (e == cudaSuccess) return true;
        report_vram_oom(what, bytes, e);
        return false;
    };
    E.hy.resize(all.size());
    std::vector<uint8_t> mtp_blob;
    for (size_t li = 0; li < all.size(); ++li) {
        Layer& L = *all[li];
        if (mtp_only && &L != &m.mtp) {   // a main layer: every expert in VRAM, as in the all-in-VRAM placement
            if (!alloc_vram((void**) &L.blobs, L.stride * (size_t) ne + kMmqTail,
                            "expert slots, all in VRAM (L.blobs)")) return false;
            CK(cudaMemsetAsync(L.blobs, 0, L.stride * (size_t) ne + kMmqTail, E.st));
            mtp_blob.assign(L.L.bytes, 0);
            for (int64_t e = 0; e < ne; ++e) {
                expert_blob(L, e, mtp_blob.data());
                CK(cudaMemcpyAsync(L.blobs + (size_t) e * L.stride, mtp_blob.data(), L.L.bytes, cudaMemcpyHostToDevice, E.st));
                CK(cudaStreamSynchronize(E.st));
            }
            L.n_slots = (int) ne;
            continue;
        }
        L.hblobs = arena + off;
        const size_t hlayer_bytes = L.stride * (size_t) ne;
        off += hlayer_bytes + kMmqTail;
        if (q36_layer_blob_dense(L)) std::memset(L.hblobs + hlayer_bytes, 0, kMmqTail);
        else std::memset(L.hblobs, 0, hlayer_bytes + kMmqTail);
        for (int64_t e = 0; e < ne; ++e) expert_blob(L, e, L.hblobs + (size_t) e * L.stride);
        L.n_slots = S;
        if (S > 0) {
            const std::string what = "expert slots (L.blobs), layer " + std::to_string(li) + ", slots " +
                                     std::to_string(S);
            if (!alloc_vram((void**) &L.blobs, L.stride * (size_t) S + kMmqTail, what.c_str())) return false;
            CK(cudaMemset(L.blobs, 0, L.stride * (size_t) S + kMmqTail));
            CK(cudaMemcpy(L.blobs, L.hblobs, L.stride * (size_t) S, cudaMemcpyHostToDevice));
        }
        Engine::Hy& H = E.hy[li];
        H.slot_of.assign((size_t) ne, -1);
        H.exp_in_slot.assign((size_t) S, 0);
        for (int s = 0; s < S && (int64_t) s < ne; ++s) {
            H.slot_of[(size_t) s] = s;
            H.exp_in_slot[(size_t) s] = s;
        }
        H.score.assign((size_t) ne, 0.0);
        if (!alloc_vram((void**) &H.slot_of_d, (size_t) ne * 4, "expert slot table (H.slot_of_d)")) return false;
        CK(cudaMemcpy(H.slot_of_d, H.slot_of.data(), (size_t) ne * 4, cudaMemcpyHostToDevice));
        if (!C::native_fmt(L.L.gu_type, L.L.d_type, g.n_embd, g.n_ff, H.fmt, err)) return false;
        if (H.fmt.up_off != L.L.up_off || H.fmt.down_off != L.L.down_off || H.fmt.bytes != L.L.bytes) {
            err = "the CPU and GPU expert layouts differ";
            return false;
        }
    }
    CK(cudaEventCreateWithFlags(&E.ev_route, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_route_ready, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&E.ev_cpu_up, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&E.cst, cudaStreamNonBlocking));
    if (staging) {
        bool stage_ok = true;
        for (int b = 0; b < 2; ++b) {
            const cudaError_t se = cudaMalloc((void**) &E.stage[b], max_layer + kMmqTail);
            if (se != cudaSuccess) {
                if (hin.allow_drop) {
                    (void) cudaGetLastError();
                    size_t free_b = 0, total_b = 0;
                    cudaMemGetInfo(&free_b, &total_b);
                    for (int j = 0; j < b; ++j) {
                        if (E.stage[j]) { cudaFree(E.stage[j]); E.stage[j] = nullptr; }
                    }
                    std::fprintf(stderr, "strata-q36: prompt staging (E.stage[%d]) did not fit remaining VRAM "
                                 "(need %.1f MiB, free %.1f MiB): falling back to non-streamed hybrid prompt path "
                                 "(try a smaller --prefill chunk to keep streamed prompts)\n",
                                 b, (double) (max_layer + kMmqTail) / 1048576.0, (double) free_b / 1048576.0);
                    E.use_pf = false;
                    E.hybrid_t = E.tmax;
                    staging = 0;
                    stage_ok = false;
                    break;
                }
                report_vram_oom(b == 0 ? "prompt staging (E.stage[0])" : "prompt staging (E.stage[1])",
                                max_layer + kMmqTail, se);
                return false;
            }
        }
        if (stage_ok) {
            for (int b = 0; b < 2; ++b) {
                CK(cudaMemsetAsync(E.stage[b], 0, max_layer + kMmqTail, E.cst));
                CK(cudaEventCreateWithFlags(&E.ev_copy[b], cudaEventDisableTiming));
                CK(cudaEventCreateWithFlags(&E.ev_used[b], cudaEventDisableTiming));
                CK(cudaEventRecord(E.ev_used[b], E.st));
            }
            CK(cudaStreamSynchronize(E.cst));
        }
    }
    // When streamed prompt staging is active for main hybrid layers, moe_hybrid_cpu only ever runs for T <= hybrid_t.
    const size_t T_hy = (E.main_hybrid && E.use_pf && staging > 0) ? (size_t) E.hybrid_t : T;
    CK(cudaHostAlloc((void**) &E.h_h, T_hy * N * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.cpu_out, T_hy * Kp * N * 4,
                     E.peer.comp != nullptr ? cudaHostAllocPortable : cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_ids, T_hy * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_miss, T_hy * Kp * 4, cudaHostAllocDefault));
    CK(cudaHostAlloc((void**) &E.h_cnt, all.size() * (size_t) ne * 4, cudaHostAllocDefault));
    if (q36_env_peer_verify() || q36_env_peer_vs_c0())
        CK(cudaHostAlloc((void**) &E.cpu_chk, T_hy * Kp * N * 4, cudaHostAllocDefault));   // rows to compare bit for bit
    if (!alloc_vram((void**) &E.ecpu, T_hy * Kp * N * 4, "expert scratch (E.ecpu)")) return false;
    if (!alloc_vram((void**) &E.d_miss, T_hy * Kp * 4, "expert misses (E.d_miss)")) return false;
#if defined(_WIN32)
    E.acts = (uint8_t*) std::malloc(T_hy * C::kNativeActBytes + 64);
#else
    void* aligned_acts = nullptr;
    if (posix_memalign(&aligned_acts, 64, (size_t) T_hy * C::kNativeActBytes + 64) == 0) {
        E.acts = (uint8_t*) aligned_acts;
    } else {
        E.acts = nullptr;
    }
#endif
    if (!E.acts) {
        err = "no host memory for native expert activations";
        return false;
    }
    E.pool = std::make_unique<C::ExpertPool>(threads);
    CK(cudaDeviceSynchronize());
    if (mtp_only)
        std::fprintf(stderr, "strata-q36: every main layer's routed experts in VRAM (%.2f GiB); the MTP block's: %d of "
                     "%lld in VRAM, the rest on the CPU pool (its drafts only)\n", (double) total_main / (1 << 30), S,
                     (long long) ne);
    else
    std::fprintf(stderr, "strata-q36: hybrid experts: %d of %lld per layer in VRAM (%.2f GiB), all %.2f GiB in %s host "
                 "memory, the rest of a batch of <= %d rows on %d CPU threads, bigger prompt chunks streamed (%.2f GiB "
                 "staging); %.1f s\n", S, (long long) ne, (double) S * per_slot / (1 << 30), (double) host / (1 << 30),
                 pinned ? "pinned" : "pageable", E.hybrid_t, E.pool->workers() + (E.pool->host_works() ? 1 : 0),
                 (double) staging / (1 << 30), ms_since(t0) / 1000.0);
    if (E.peer_device >= 1 && E.peer.device >= 0) {   // the split the flags chose: card 0, then the second card, then host
        const int64_t c0 = mtp_only ? ne : (int64_t) S;
        std::fprintf(stderr, "strata-q36: expert split: %lld of %lld slots per layer on card 0%s, %d on card %d "
                     "(%lld pairs, %.2f GiB, %d MiB kept free there), %lld on the CPU pool\n",
                     (long long) c0, (long long) ne, mtp_only ? " (the main layers whole)" : "", E.peer.slots,
                     E.peer.device, (long long) E.peer.resident, (double) E.peer.bytes / (double) (1ull << 30),
                     E.peer_reserve_mib, (long long) std::max<int64_t>(0, ne - c0 - (int64_t) E.peer.slots));
        // S7: the split in GiB per card, and whether the two cards can reach each other.  Without P2P the activation
        // image and the rows cross PCIe through the host, which is what the counters measure.
        {
            int p2p_01 = 0, p2p_10 = 0;
            (void) cudaDeviceCanAccessPeer(&p2p_01, 0, E.peer.device);
            (void) cudaDeviceCanAccessPeer(&p2p_10, E.peer.device, 0);
            (void) cudaGetLastError();
            std::fprintf(stderr, "strata-q36: tier: card 0 %lld experts per layer resident (%.2f GiB), card %d %d per "
                         "layer (%.2f GiB, %lld pairs); P2P %s (0->%d %d, %d->0 %d)%s\n",
                         (long long) c0, (double) c0 * per_slot / (double) (1ull << 30), E.peer.device, E.peer.slots,
                         (double) E.peer.bytes / (double) (1ull << 30), (long long) E.peer.resident,
                         (p2p_01 && p2p_10) ? "yes" : "no", E.peer.device, p2p_01, E.peer.device, p2p_10,
                         (p2p_01 && p2p_10) ? "" : ", the image and the rows go through the host");
        }
        if (E.peer.comp != nullptr)
            std::fprintf(stderr, "strata-q36: CUDA%d: the batch's peer share is live (%lld entries per layer at most, "
                         "%.2f MiB of tables, scratch and activations)\n", E.peer.device, (long long) E.peer.cap_ent,
                         (double) (E.peer.tab_bytes + E.peer.escr_bytes + E.peer.xq_bytes * (size_t) std::max(1, E.hybrid_t)) /
                             (1 << 20));
    }
    return true;
#endif
}

// ------------------------------------------------------------------------------------------------ sampling
using strata::qwen35::Sampling;

// Zero-allocation top-K sampler (stack buffers for K <= 64) with NaN/Inf guards.
int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    const int V = (int) lg.size();
    if (V <= 0) return 0;
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f || !std::isfinite(s.temperature)) {
        int best = 0;
        float best_v = lg[0];
        bool have_finite = std::isfinite(best_v);
        for (int i = 1; i < V; ++i) {
            const float x = lg[i];
            if (!std::isfinite(x)) continue;
            if (!have_finite || x > best_v) { best_v = x; best = i; have_finite = true; }
        }
        return best;
    }
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, V));
    constexpr int kStackMax = 64;
    int stack_idx[kStackMax];
    float stack_val[kStackMax];
    double stack_p[kStackMax];
    std::vector<int> heap_idx;
    std::vector<float> heap_val;
    std::vector<double> heap_p;
    int* idx = stack_idx;
    float* val = stack_val;
    double* p = stack_p;
    if (kk > kStackMax) {
        heap_idx.resize((size_t) kk);
        heap_val.resize((size_t) kk);
        heap_p.resize((size_t) kk);
        idx = heap_idx.data();
        val = heap_val.data();
        p = heap_p.data();
    }
    int n = 0;
    float thresh = -INFINITY;
    for (int i = 0; i < V; ++i) {
        const float x = lg[i];
        if (!std::isfinite(x)) continue;
        if (n < kk) {
            int pos = n++;
            while (pos > 0 && val[pos - 1] < x) { val[pos] = val[pos - 1]; idx[pos] = idx[pos - 1]; --pos; }
            val[pos] = x;
            idx[pos] = i;
            if (n == kk) thresh = val[kk - 1];
        } else if (x > thresh) {
            int pos = kk - 1;
            while (pos > 0 && val[pos - 1] < x) { val[pos] = val[pos - 1]; idx[pos] = idx[pos - 1]; --pos; }
            val[pos] = x;
            idx[pos] = i;
            thresh = val[kk - 1];
        }
    }
    if (n <= 0) return 0;
    const double mx = val[0];
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = std::exp((static_cast<double>(val[i]) - mx) / s.temperature);
        p[i] = std::isfinite(d) ? d : 0.0;
        sum += p[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return idx[0];
    int keep = n;
    double cum = 0.0;
    for (int i = 0; i < n; ++i) {
        if (p[i] < static_cast<double>(s.min_p) * p[0]) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= static_cast<double>(s.top_p)) { keep = i + 1; break; }
    }
    keep = std::max(1, keep);
    double tot = 0.0;
    for (int i = 0; i < keep; ++i) tot += p[i];
    if (!(tot > 0.0) || !std::isfinite(tot)) return idx[0];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (int i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0.0) return idx[i];
    }
    return idx[keep - 1];
}

void parse_ids_into(const char* s, std::vector<int32_t>& v) {
    v.clear();
    if (!s) return;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    parse_ids_into(s, v);
    return v;
}

bool is_eos(int t) { return t == 248044 || t == 248046; }

// ------------------------------------------------------------------------------------------------ pictures
constexpr int32_t kImagePad = 248056;   // <|image_pad|>

uint64_t fnv1a(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

/// A request's pictures: the encoder's rows in prompt order, each picture's cell run, and the positions.
struct ImgReq {
    std::vector<float> rows;
    std::vector<ImgKey> imgs;
    std::vector<int32_t> cell_row;   // per prompt cell: its row in `rows`, or -1 (text)
    std::vector<int32_t> mrope;      // [cell][3] t, h, w of every prompt cell (llama.cpp's mtmd positions)
    int32_t delta = 0;               // the text after the prompt: rotary position = cell + delta
};

/// Reads a strata-vision file (one or more records: int32 'SVE1', n, nx, ny, n_embd, then n x n_embd floats, in prompt
/// order) and lays the pictures over the prompt's <|image_pad|> runs.  Positions as mtmd's: text counts up by one; a
/// picture's cells take (t, h, w) = (p, p + row, p + column) and the text after it continues at p + max(nx, ny).  "" or
/// the error.  `keys`: the server's key for each picture (img_keys=), else the embeddings' hash.
std::string build_images(const std::string& path, const std::vector<int32_t>& ids, int64_t n_embd,
                         const std::vector<uint64_t>& keys, ImgReq& r) {
    r.rows.clear(); r.imgs.clear(); r.cell_row.clear(); r.mrope.clear(); r.delta = 0;
    if (n_embd <= 0) return "invalid n_embd";
    struct Img { int64_t n, nx, ny; size_t off; };
    std::vector<Img> imgs;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return "cannot open " + path;
    std::string ve;
    while (ve.empty()) {
        int32_t hdr[5];
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f);
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 || (int64_t) hdr[2] * hdr[3] != hdr[1] ||
            hdr[4] != (int32_t) n_embd) {
            ve = "bad embeddings file (expected strata-vision records of width " + std::to_string((long long) n_embd) + ")";
            break;
        }
        const size_t off = r.rows.size();
        if ((size_t) hdr[1] > (SIZE_MAX - off) / (size_t) hdr[4]) { ve = "embeddings file size overflow"; break; }
        const size_t cnt = (size_t) hdr[1] * (size_t) hdr[4];
        r.rows.resize(off + cnt);
        if (std::fread(r.rows.data() + off, sizeof(float), cnt, f) != cnt) { ve = "short embeddings file"; break; }
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    std::fclose(f);
    if (!ve.empty()) return ve;
    const int64_t n = (int64_t) ids.size();
    r.cell_row.assign((size_t) n, -1);
    r.mrope.assign((size_t) n * 3, 0);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        r.mrope[(size_t) c * 3] = (int32_t) t;
        r.mrope[(size_t) c * 3 + 1] = (int32_t) h;
        r.mrope[(size_t) c * 3 + 2] = (int32_t) w;
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (i < n) {
        if (ids[(size_t) i] != kImagePad) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) return "the prompt has more images than the embeddings file";
        const Img& im = imgs[k++];
        uint64_t h;
        {   // what the conversation cache compares: a picture is its grid and its key (or its embeddings)
            const int64_t grid[3] = {im.n, im.nx, im.ny};
            h = fnv1a(grid, sizeof grid);
            if (keys.size() == imgs.size()) h = fnv1a(&keys[k - 1], sizeof(uint64_t), h);
            else h = fnv1a(r.rows.data() + im.off, (size_t) im.n * (size_t) n_embd * sizeof(float), h);
        }
        r.imgs.push_back({i, im.n, h});
        for (int64_t j = 0; j < im.n; ++j)
            if (i + j >= n || ids[(size_t) (i + j)] != kImagePad)
                return "image " + std::to_string(k) + " has " + std::to_string((long long) im.n) +
                       " rows but fewer <|image_pad|> tokens";
        for (int64_t j = 0; j < im.n; ++j) {
            const int64_t y = j / im.nx, x = j - y * im.nx;
            put(i + j, p, p + y, p + x);
            r.cell_row[(size_t) (i + j)] = (int32_t) ((im.off / (size_t) n_embd) + (size_t) j);
        }
        i += im.n;
        p += std::max(im.nx, im.ny);
    }
    if (k != imgs.size()) return "the embeddings file has more images than the prompt";
    if (n > 0 && ids[(size_t) (n - 1)] == kImagePad) return "the prompt cannot end in an image";
    r.delta = (int32_t) (p - n);
    return "";
}

