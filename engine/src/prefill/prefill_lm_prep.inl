// engine/src/prefill/prefill_lm_prep.inl - Layer-major env helpers, lm_release, lm_prepare, chain helpers, run_layer_major, and run_multi.
// ============================================================================================================
// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1).
//
// The default prompt path reads a chunk (here 512 tokens) through all 48 layers, so every chunk streams every routed
// expert of every layer to the GPU again - ~25-34 GB of expert blobs per chunk on Q2_0, which is what bounds a prompt
// on a small card (PCIe / NVMe).  This path reads a SUPER-CHUNK of S tokens layer by layer instead: for layer l it
// runs each sub-chunk's attention half, the FFN half's hyper-connection read, the router and the shared expert
// (in order, so the GDN / QSA / PLE state advance exactly as in the default path), parks what the experts need
// (the FFN input rows, the routing, the shared expert's part of the output) and then runs the layer's experts ONCE
// for all S tokens: each routed expert is staged once, its rows of every sub-chunk computed in one MMQ group, and
// the results added per token into the super-chunk's accumulator.  The FFN half's hyper-connection write of layer l
// runs at the start of the sub-chunk's layer l + 1 (or in the final pass).  Expert traffic drops by ~S / 512.
//
// The residual rows of the super-chunk live in VRAM when they fit (STRATA_PREFILL_LM_R=vram) or in pinned host
// memory, copied in and out per sub-chunk and layer (host).  Only the experts' sum differs from the default path:
// it is added per expert group in id order, not in the router's k order (FP32 rounding), and the MMQ products run on
// other row groupings.  on_chunk reports every sub-chunk in order from the final pass; while it reports one before
// the super-chunk's end, layer_major_mid() is true (the session state is the super-chunk's end: no checkpoint).
namespace {
const char* lm_env_text() {   // STRATA_PREFILL_LAYER_MAJOR as set (nullptr: unset); the rule for unset is strata::prefill_layer_major_default
    static const char* const v = std::getenv("STRATA_PREFILL_LAYER_MAJOR");
    return v;
}
bool lm_env_explicit() { const char* e = lm_env_text(); return e != nullptr && e[0] != '\0'; }

bool lm_force_env() {   // STRATA_PREFILL_LM_FORCE=1 (research): the layer-major walk even for a prompt under two chunks (the identity reference of a multi-prompt read)
    static const bool v = []() {
        const char* e = std::getenv("STRATA_PREFILL_LM_FORCE");
        return e != nullptr && e[0] == '1';
    }();
    return v;
}

bool lm_even_env() {   // even super-chunks (STRATA_PREFILL_LM_EVEN=0: the largest that fits, then the rest)
    static const bool v = []() {
        const char* e = std::getenv("STRATA_PREFILL_LM_EVEN");
        return !(e && e[0] == '0');
    }();
    return v;
}

int64_t lm_tokens_env() {   // the super-chunk's target size (0: the default)
    static const int64_t cached = []() -> int64_t {
        const char* e = std::getenv("STRATA_PREFILL_LM_TOKENS");
        if (e == nullptr || e[0] == '\0') return 0;
        errno = 0;
        char* end = nullptr;
        const long long v = std::strtoll(e, &end, 10);
        if (end == e || *end != '\0' || errno == ERANGE) return 0;
        return (int64_t) v;
    }();
    return cached;
}
int lm_r_env() {            // 0 auto, 1 vram, 2 host
    static const int cached = []() -> int {
        const char* e = std::getenv("STRATA_PREFILL_LM_R");
        if (!e) return 0;
        if (std::strcmp(e, "vram") == 0) return 1;
        if (std::strcmp(e, "host") == 0) return 2;
        return 0;
    }();
    return cached;
}
// VRAM left free while a prompt runs (the verify windows, the driver): 96 MiB when STRATA_PREFILL_LAYER_MAJOR=1 asked for the walk, 512 MiB when
// it is on by default (a user who set nothing gets the wider margin)
int64_t lm_margin_bytes(bool by_default) {
    static const int64_t override_bytes = []() -> int64_t {
        const char* e = std::getenv("STRATA_PREFILL_LM_MARGIN_MIB");
        if (e != nullptr && e[0] != '\0') {
            errno = 0;
            char* end = nullptr;
            const long long parsed = std::strtoll(e, &end, 10);
            if (end != e && *end == '\0' && errno != ERANGE && parsed >= 0) {
                const int64_t mib = (int64_t) parsed;
                constexpr int64_t kMaxMib = (INT64_MAX >> 20);
                const int64_t clamped = mib > kMaxMib ? kMaxMib : mib;
                return clamped << 20;
            }
        }
        return -1;
    }();
    if (override_bytes >= 0) return override_bytes;
#if defined(__HIP_PLATFORM_AMD__)
    // Enforce >= 256 MiB floor on HIP even when STRATA_PREFILL_LAYER_MAJOR=1 (by_default == false)
    // so hipBLASLt 1.5.0 / GDN probes do not hit hipErrorOutOfMemory under tight 16 GiB budgets.
    return (int64_t) (by_default ? 512 : 256) << 20;
#else
    return (int64_t) (by_default ? 512 : 96) << 20;
#endif
}
constexpr int64_t kLmDefaultTokens = 8192;
// the super-chunk target when the walk is on by default and STRATA_PREFILL_LM_TOKENS is not set: the size measured (2x RTX A4000, 32K prompts)
constexpr int64_t kLmDefaultOnTokens = 32768;
// the device tables of one layer, in int32s: row_tok (rows) | bounds (2 E) | u_tok (rows) | u_off (rows + E) |
// u_rows (rows) | u_w (rows), E = the most entries a layer can split into
int64_t lm_entries_max(int64_t rows, int64_t G) { return NE + rows / std::max<int64_t>(G, 1) + 2; }
int64_t lm_table_ints(int64_t rows, int64_t G) { return 5 * rows + 3 * lm_entries_max(rows, G); }
// The walk's groups of layer l on the fused int8 kernels (P4-SMALL): one launch pair per gathered group (fused::group_bounds from the group's
// bounds, experts_native on the experts where they are, the rows' tokens from row_tok) in place of MMQ's quantize, gate/up, SwiGLU,
// quantize and down.  A native layer MMQ takes in the walk, whose formats the kernels cover on this device (native_supported: the card
// rule and the formats), not a Hadamard-folded or NVFP4 one (lm_prepare declines those anyway).  The walk's MMQ buffers hold what it
// needs: the tables in GU, the int8 H in H, the down rows in Dm; the per-token int8 rows are the super-chunk's own (LmBufs::xa).  CUDA
// (the HIP walk is opt-in and not measured with it); not with STRATA_PF_GROUP_SCRATCH's one-group GU / H.
bool lm_fused_layer(int64_t l, bool group_scratch) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) l; (void) group_scratch;
    return false;
#else
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    const MmqPlan& mp = mmq_plan();
    // (a build without MMQ has no layer on MMQ: the layers the fused kernels cover are the plan's `fo` ones, which this walk takes the same way; a build with MMQ keeps
    // its `fo` layers on the FP16 path in the walk as before)
    if (group_scratch || !lay.native || l < 0 || l >= (int64_t) mp.layer.size() || l >= (int64_t) lay.fmt.size()) return false;
    if (!mp.layer[(size_t) l] && !(!mmq::built() && mp.any && mp.fo[(size_t) l])) return false;
    const auto& f = lay.fmt[(size_t) l];
    if (f.had_gu || f.had_d || f.tail_off) return false;
    return fused::native_supported(f.gu_type, f.d_type);
#endif
}
}  // namespace

void Prefill::lm_release() {
    Impl& m = *impl_;
    const core::OnDevice on_device(m.device);
    if (m.lm.dev) {
        cudaStreamSynchronize(m.cs);
        cudaFree(m.lm.dev);
    }
    m.lm.dev = nullptr;
    m.lm.mixed = m.lm.acc = m.lm.inj = m.lm.R = m.lm.w = m.lm.R2 = nullptr;
    m.lm.mixed_h = nullptr;
    m.lm.xa = nullptr;
    m.lm.ids = m.lm.tab = nullptr;
    m.lm.S = 0;
    m.lm.residual_slots_mode = -1;
    m.lm.no_residual_host = false;
    m.lm.qsa_steps = nullptr;
    m.lm.qsa_steps_probe = false;
    m.lm.qsa_rope_angles = nullptr;
    m.lm.qsa_rope_mode = -1;
    m.lm.hc_ffn_up = nullptr;
    m.lm.hc_up_views_mode = -1;
}

int64_t Prefill::lm_prepare(int64_t n, std::string& why, int64_t cap) {
    Impl& m = *impl_;
    if (m.g == nullptr) { why = "not initialized"; return 0; }
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    // only NVIDIA CUDA has run this path by default; on an AMD build the prompt stays on the chunk-major path unless
    // STRATA_LM_HIP=1 (opt-in, PAR-A 2026-10-30: gfx1201 is being qualified)
    {
        static const bool lm_hip = []() {
            const char* v = std::getenv("STRATA_LM_HIP");
            return v != nullptr && v[0] == '1';
        }();
        if (!lm_hip) {
            why = "layer-major prefill has only been run on NVIDIA CUDA";
            return 0;
        }
    }
#endif
    const core::ModelGeometry& g = *m.g;
    const core::OnDevice on_device(m.device);   // a layer split's later stage is sized on its own GPU
    // layer split (2026-10-24): each stage runs its own layers layer-major over the same super-chunk and hands the
    // super-chunk's rows to the next one (lm_prepare_chain); the peer GPU's expert share and the stage helper have
    // no layer-major form
    const bool split = stage_lb_ != 0 || stage_le_ != g.n_layers || next_ != nullptr;
    if (hand_in_ != nullptr || remote_prefill()) { why = "a layer split's chunk hand-off is in use"; return 0; }
    if (m.pp || helper_ != nullptr || core::peer_portable()) { why = "a peer GPU"; return 0; }
    // the PLE block (layer 1) reads the token history: on a split it runs in a first stage that holds layers 0 and 1
    // (a later stage never reaches it)
    if (split && m.ss->ple.ready() && stage_lb_ <= 1 && !(stage_lb_ == 0 && stage_le_ >= 2)) {
        why = "a layer split whose PLE layer is not in the first stage";
        return 0;
    }
    if (embd_rows != nullptr) { why = "an image prompt"; return 0; }
    // features of run_impl this walk does not carry: KVA's approximate late layers (a prompt that wants them takes the chunk-major path, which has it).
    // The DFlash2 drafter's prompt taps it carries for one stage and one prompt (DF-08: lm_run taps a layer's completed output when the next layer starts)
    if (!tap_layers_.empty() && (split || !on_taps || tap_cap_ <= 0)) { why = "the DFlash2 drafter's prompt taps on a layer split"; return 0; }
    if (kva_config().on) { why = "STRATA_KVA is on"; return 0; }
    if (kva_config().capture) { why = "STRATA_KVA_CAPTURE requires the chunk walk"; return 0; }
    if (const char* probe = env_cfg::lm_chunk_probe()) {
        why = std::string(probe) + " requires the chunk walk";
        return 0;
    }
    if (stop_at_chunk) { why = "a batch read that yields at chunk boundaries"; return 0; }
    if (force_chunk_ > 0) { why = "a --prefill-pipe plan sets the chunks of this read"; return 0; }   // (left set for run_impl)
#if STRATA_EXPERT_NIBBLE_BUILT   // the 4-bit expert slots (STRATA_EXPERT_NIBBLE) are gathered for MMQ only by run_impl
    for (int64_t l = 0; l < g.n_layers; ++l)
        if (core::nibble::layer(l).on) { why = "STRATA_EXPERT_NIBBLE (the experts are 4-bit slots)"; return 0; }
#endif
    // run_impl's debug hooks on the routing and the rows have no layer-major form
    if (env_cfg::dbg_feat_path() || env_cfg::dbg_route_override_path() || env_cfg::prefill_dump_r_all_path()) {
        why = "a routing or row debug dump";
        return 0;
    }
    const MmqPlan& mp = mmq_plan();
    if ((int64_t) mp.layer.size() < g.n_layers) { why = "the expert plan has fewer layers than the model"; return 0; }
    // each layer's experts on MMQ, or (port, 2026-10-24) on run_impl's FP16 path; the buffers each one needs
    int64_t n_mmq = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) n_mmq += mp.layer[(size_t) l] ? 1 : 0;
    if (n_mmq > 0 && (!m.grp_gu || !m.grp_d || !m.Xq || !m.H || !m.Hq)) { why = "the MMQ buffers are missing"; return 0; }
    if (n_mmq < g.n_layers) {
        bool dq_ok = true;
        for (int i = 0; i < DQ; ++i) dq_ok = dq_ok && m.dq_gu[i] && m.dq_d[i];
        if (!m.Xs || !m.Hh || !dq_ok) { why = "the FP16 expert path's buffers are missing"; return 0; }
    }
    // 0.2.2's expert formats this path's MMQ pass does not carry (port, 2026-10-24): APR's Hadamard-folded layers,
    // NVFP4's tails and w4a4 activations, and IQ1_M layers that only the WMMA tiles run
    {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (int64_t l = 0; l < g.n_layers; ++l) {
            if (l < (int64_t) mp.wmma_only.size() && mp.wmma_only[(size_t) l]) { why = "a layer needs the WMMA tiles"; return 0; }
            if (!lay.native || l >= (int64_t) lay.fmt.size()) continue;
            const auto& f = lay.fmt[(size_t) l];
            if (f.had_gu || f.had_d) { why = "an APR (Hadamard-folded) layer"; return 0; }
            if (f.tail_off || mmq::fp4_activations(f.gu_type)) { why = "an NVFP4 layer"; return 0; }
        }
    }
    if (m.fused_bufs) { why = "the fused expert layout"; return 0; }
    if (!m.GU || !m.Dm || (n_mmq > 0 && !m.ids_identity)) { why = "the MoE buffers are missing"; return 0; }
    if (m.T <= 0) { why = "invalid prefill chunk size"; return 0; }
    // (an explicit STRATA_PREFILL_LM_TOKENS may be one chunk: the A/B against the default path, experts aside)
    const int64_t min_s = (lm_force_ || lm_force_env()) ? 1 : (lm_tokens_env() > 0 ? m.T : 2 * m.T);   // (lm_force_: run_multi - several prompts, however short)
    if (n < min_s) { why = "a short prompt"; return 0; }
    const int64_t want = lm_tokens_env() > 0 ? lm_tokens_env() : (lm_by_default_ ? kLmDefaultOnTokens : kLmDefaultTokens);
    int64_t S = std::max<int64_t>(min_s, want / m.T * m.T);
    S = std::min<int64_t>(S, (n + m.T - 1) / m.T * m.T);
    if (cap > 0) {
        if ((!lm_force_ && cap % m.T != 0) || cap < min_s) { why = "the layer split's stages read different chunks"; return 0; }
        S = std::min(S, cap);
    }
    // the MoE scratch caps a group's rows (STRATA_PF_GROUP_SCRATCH: GU/H/Hq hold group_cap rows, not T*K)
    const int64_t G = m.group_cap > 0 ? std::min(m.T * K, m.group_cap) : m.T * K;
    bool fz = false;   // a layer's groups run on the fused kernels: the super-chunk's int8 rows (LmBufs::xa)
    for (int64_t l = 0; l < g.n_layers && !fz; ++l) fz = lm_fused_layer(l, m.group_cap > 0);
    bool qsa_steps_probe = false, qsa_steps_reuse = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const char* const qsa_steps_env = std::getenv("STRATA_PF_LM_QSA_STEPS");
    if (qsa_steps_env &&
        (qsa_steps_env[0] == '0' || qsa_steps_env[0] == '1') && qsa_steps_env[1] == '\0' && !split && g.n_qsa_layers() > 1) {
        cudaDeviceProp prop{};
        qsa_steps_probe = cached_device_properties(m.device, prop) && prop.warpSize == 32 &&
            strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101");
        qsa_steps_reuse = qsa_steps_probe && qsa_steps_env[0] == '1';
    }
#endif
    int swift_mix_mode = -1, residual_slots_mode = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const int request_mix = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_MIXED_IMAGES"));
    static const int request_slots = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_RESIDUAL_SLOTS"));
    if ((request_mix >= 0 || request_slots >= 0) && !split && N == 2048 && K == 8 && kFF == 512 &&
        moe_metadata_gfx1101() &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        if (swift_lm_mix_elide(true, false, tap_block_input_ && !tap_layers_.empty(), n_mmq > 0, fz))
            swift_mix_mode = request_mix;
        if (!lm_force_) residual_slots_mode = request_slots;
    }
#endif
    const bool keep_fp32_mix = swift_mix_mode != 1;
    constexpr uint64_t step_bytes = strata::kernels::kStepCount * sizeof(int32_t);
    const auto sat_add_u64 = [](uint64_t a, uint64_t b) -> uint64_t {
        return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
    };
    const auto sat_mul_u64 = [](uint64_t a, uint64_t b) -> uint64_t {
        return (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) ? std::numeric_limits<uint64_t>::max() : a * b;
    };
    const auto dev_bytes = [&](int64_t s, bool r_dev) -> uint64_t {
        if (s <= 0) return 0u;
        const uint64_t per = (uint64_t) ((keep_fp32_mix ? 2 : 1) * N + HC + 2 * K) * 4u +
                             (uint64_t) N * 2u + (r_dev ? (uint64_t) D * 4u : 0u);
        uint64_t total_u = sat_mul_u64((uint64_t) s, per);
        const int64_t sk = (s > std::numeric_limits<int64_t>::max() / K) ? std::numeric_limits<int64_t>::max() : s * K;
        total_u = sat_add_u64(total_u, sat_mul_u64((uint64_t) lm_table_ints(sk, G), 4u));
        total_u = sat_add_u64(total_u, 4096u);
        if (!r_dev) total_u = sat_add_u64(total_u, sat_add_u64(sat_mul_u64((uint64_t) m.T, (uint64_t) D * 4u), 256u));
        if (fz) total_u = sat_add_u64(total_u, sat_add_u64((uint64_t) fused::act_bytes(s, N), 256u));
        if (qsa_steps_reuse) total_u = sat_add_u64(total_u, sat_add_u64(sat_mul_u64((uint64_t) s, step_bytes), 256u));
        return total_u;
    };
    size_t free_b = 0, total_b = 0;
    query_vram_free(free_b, total_b);
    const int64_t room = (int64_t) free_b - lm_margin_bytes(lm_by_default_);
    m.lm.free_mib = (int64_t) (free_b >> 20);
    auto fit = [&](bool r_dev) {   // the largest super-chunk (a multiple of the chunk) that fits `room`
        if (room <= 0) return (int64_t) 0;
        const uint64_t room_u = (uint64_t) room;
        int64_t s = S;
        while (s >= min_s && dev_bytes(s, r_dev) > room_u) s -= m.T;
        return s >= min_s ? s : (int64_t) 0;
    };
    // a stage after the first: its rows arrive in R_host (the previous stage writes them there), so they stay there
    const int mode = stage_lb_ > 0 ? 2 : lm_r_env();
    bool r_dev = false;
    int64_t s_use = 0;
    if (mode == 1) { s_use = fit(true); r_dev = true; }
    else if (mode == 2) { s_use = fit(false); }
    else {   // auto: VRAM when the whole target fits there, else pinned host (the bigger super-chunk wins)
        const int64_t sv = fit(true);
        if (sv == S) { s_use = sv; r_dev = true; } else s_use = fit(false);
    }
    if (s_use <= 0) {
        // the need side too, so a user can see how far off it is and free that much (--vram-reserve-mib,
        // --vram-reserve-later-mib, a smaller --max-context): the smallest super-chunk fit() tried, in the cheaper of
        // the row placements this mode allows, plus the margin kept free
        const int64_t s_min = S - (S - min_s) / m.T * m.T;
        const int64_t margin = lm_margin_bytes(lm_by_default_);
        const uint64_t need_b = dev_bytes(s_min, mode == 1) + (uint64_t) margin;
        const uint64_t need_mib = (need_b >> 20) + ((need_b & ((1ULL << 20) - 1)) != 0 ? 1ULL : 0ULL);
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); dev = -1; }
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        const char* dev_prefix = "HIP";
#else
        const char* dev_prefix = "CUDA";
#endif
        why = std::string("no VRAM for a super-chunk on ") + dev_prefix + std::to_string(dev) + " (" + std::to_string(free_b >> 20) +
              " MiB free; the smallest, " + std::to_string(s_min) + " tokens, needs " + std::to_string(need_mib) +
              " MiB with the " + std::to_string(margin >> 20) + " MiB margin)";
        return 0;
    }
    Impl::LmBufs& lb = m.lm;
    // pinned host: the routing's copy, the tables, and (host mode) the residual rows
    const size_t idsw = (size_t) (2 * s_use * K), tab = (size_t) lm_table_ints(s_use * K, G);
    bool routed_host_ready = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const int router_map_mode = swift_lm_router_mode(std::getenv("STRATA_PF_SWIFT_LM_ROUTER_MAP"));
    if (!split && router_map_mode > 0 &&
        N == 2048 && K == 8 && !m.pp && moe_metadata_gfx1101() &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g)) {
        // Same host capacity as the existing readback. If a mapped
        // allocation or alias is unavailable, retain the DMA route.
        routed_host_ready = grow_host_pinned_cap(lb.idsw_host, lb.idsw_host_n, idsw, idsw, true,
                                                  cudaHostAllocMapped | cudaHostAllocPortable);
    }
#endif
    if ((!routed_host_ready && !grow_host_pinned(lb.idsw_host, lb.idsw_host_n, idsw)) ||
        !grow_host_pinned(lb.tab_host, lb.tab_host_n, tab)) {
        why = "no pinned RAM for the routing tables"; return 0;
    }
    // Each of the original slots already has m.T residual rows. If the
    // maximum super-chunk fits in two slots, no host residual slab is needed.
    const bool no_residual_host = residual_slots_mode == 1 && strata::prefill::swift_lm_keep_residual_slots(
        1 + (s_use - 1) / m.T, r_dev, split, !lm_force_);
    if (!r_dev && !no_residual_host && !grow_host_pinned(lb.R_host, lb.R_host_n, (size_t) s_use * D)) {
        why = "no pinned RAM for the residual rows"; return 0;
    }
    if (lb.dev != nullptr) lm_release();
    const uint64_t bytes = dev_bytes(s_use, r_dev);
    constexpr uint64_t hc_view_elements = uint64_t(D) * LR;
    int hc_views_mode = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const int requested_hc_views = strata::prefill::lm_hc_up_view_mode(std::getenv("STRATA_PF_LM_HC_UP_VIEWS"));
    if (requested_hc_views >= 0 && !split && m.hc_fp16_up && m.wt->report().hc_compact_up_elements &&
        m.ss->hc_fp16_view_elements == hc_view_elements) {
        cudaDeviceProp prop{};
        if (cached_device_properties(m.device, prop) && prop.warpSize == 32 &&
            strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) hc_views_mode = requested_hc_views;
    }
#endif
    constexpr uint64_t hc_view_bytes = (hc_view_elements * sizeof(uint16_t) + 255) & ~uint64_t(255);
    uint64_t hc_extra = strata::prefill::lm_hc_up_view_bytes(hc_views_mode, hc_views_mode >= 0, s_use, m.T,
        hc_view_bytes, bytes, uint64_t(room));
    int rope_mode = -1;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    static const int asked_rope = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_LM_QSA_ROPE"));
    static const char* const pair_reload = std::getenv("STRATA_PF_QSA_PAIR_RELOAD");
    if (asked_rope >= 0 && !split && !lm_force_ && !m.pp && !m.kv_paged && qsa_fuse_nr() &&
        (!pair_reload || std::strcmp(pair_reload, "1")) && !strata::kernels::mrope_table() &&
        !strata::kernels::rope_table_for(strata::kernels::rope_scaling()).cos &&
        moe_metadata_gfx1101() && strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g))
        rope_mode = asked_rope;
#endif
    uint64_t rope_extra = swift_lm_rope_room(rope_mode, s_use, bytes, hc_extra, uint64_t(room));
    void* d = nullptr;
    auto allocate = [&](uint64_t n) {
        if (cudaMalloc(&d, n) == cudaSuccess) return true;
        (void) cudaGetLastError();
        return false;
    };
    bool slab_ok = allocate(bytes + hc_extra + rope_extra);
    // Preserve the base geometry, and give the pre-existing HC option
    // priority. The new scratch is the first thing to give up.
    if (!slab_ok && rope_extra) {
        rope_extra = 0;
        slab_ok = allocate(bytes + hc_extra);
    }
    if (!slab_ok && hc_extra) {
        hc_extra = 0;
        slab_ok = allocate(bytes);
    }
    if (!slab_ok) {
        why = "the super-chunk's buffers (" + std::to_string(bytes >> 20) + " MiB) do not fit";
        return 0;
    }
    lb.dev = d;
    uint8_t* q = (uint8_t*) d;
    auto carve_b = [&](size_t b) { uint8_t* p = q; q += (b + 255) & ~(size_t) 255; return p; };
    lb.mixed = keep_fp32_mix ? (float*) carve_b((size_t) s_use * N * sizeof(float)) : nullptr;
    if (swift_mix_mode >= 0 && moe_metadata_mode(std::getenv("STRATA_PF_KV_AB_PROBE")) == 1)
        std::fprintf(stderr, "strata prefill: Swift mixed images mode=%d path=lm rows=%lld bytes=%llu\n",
                     swift_mix_mode, (long long) s_use, (unsigned long long) s_use * N * sizeof(float));
    lb.acc = (float*) carve_b((size_t) s_use * N * 4);
    lb.mixed_h = (uint16_t*) carve_b((size_t) s_use * N * 2);
    lb.inj = (float*) carve_b((size_t) s_use * HC * 4);
    lb.ids = (int32_t*) carve_b((size_t) s_use * K * 4);
    lb.w = (float*) carve_b((size_t) s_use * K * 4);
    lb.R = r_dev ? (float*) carve_b((size_t) s_use * D * 4) : nullptr;
    lb.tab = (int32_t*) carve_b(tab * 4);
    lb.tab_n = tab;
    lb.R2 = r_dev ? nullptr : (float*) carve_b((size_t) m.T * D * 4);
    lb.xa = fz ? carve_b(fused::act_bytes(s_use, N)) : nullptr;
    lb.qsa_steps = qsa_steps_reuse ? reinterpret_cast<int32_t*>(carve_b(size_t(s_use) * step_bytes)) : nullptr;
    lb.qsa_steps_probe = qsa_steps_probe;
    lb.hc_ffn_up = hc_extra ? reinterpret_cast<uint16_t*>(carve_b(hc_extra)) : nullptr;
    lb.hc_up_views_mode = hc_views_mode;
    lb.qsa_rope_angles = rope_extra ? reinterpret_cast<QsaRopePair*>(carve_b(rope_extra)) : nullptr;
    lb.qsa_rope_mode = rope_mode;
    for (int b = 0; b < 2; ++b)
        for (cudaEvent_t* e : {&lb.ev_in[b], &lb.ev_done[b], &lb.ev_out[b]})
            if (*e == nullptr && cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
                cudaGetLastError();
                *e = nullptr;
                why = "the copy events";
                lm_release();
                return 0;
            }
    lb.r_dev = r_dev;
    lb.residual_slots_mode = r_dev ? -1 : residual_slots_mode;
    lb.no_residual_host = no_residual_host;
    lb.S = s_use;
    return s_use;
}

// A layer split: every stage gets the same super-chunk (the smallest any of them fits), re-sized until they agree.
int64_t Prefill::lm_prepare_chain(int64_t n, std::string& why) {
    // a later stage's hand_in_ still points at the last chunk a chunk-major prompt handed it (run_impl never clears it):
    // with no hand-off in flight that is stale, not in use (a short prompt first would otherwise turn layer-major off
    // for every later prompt)
    for (Prefill* p = this; p->next_ != nullptr; p = p->next_)
        if (p->next_run_.valid()) { why = "a layer split's chunk hand-off is in flight"; return 0; }
    for (Prefill* p = next_; p != nullptr; p = p->next_) {
        p->hand_in_ = nullptr;
        p->hand_ev_ = nullptr;
        p->hand_pieces_ = 0;
    }
    int64_t cap = 0;
    for (int round = 0; round < 4; ++round) {
        bool same = true;
        for (Prefill* p = this; p != nullptr; p = p->next_) {
            Impl::LmBufs& lb = p->impl_->lm;
            if (lb.S > 0 && lb.S == cap) continue;
            if (lb.S > 0) p->lm_release();
            const int64_t s = p->lm_prepare(n, why, cap);
            if (s <= 0) {
                if (p != this)
                    why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                lm_release_chain();
                return 0;
            }
            if (cap > 0 && s != cap) same = false;
            cap = s;
        }
        if (same) {
            // even super-chunks (STRATA_PREFILL_LM_EVEN, default on): n split into the same number of super-chunks
            // of near-equal size (32K at a 28K fit: 2 x 16K, not 28K + 4K), so a stage's residual rows fit VRAM
            // and a layer split's stages overlap on every super-chunk
            const int64_t T = impl_->T;
            const int64_t k = (n + cap - 1) / cap;
            const int64_t even = ((n + k - 1) / k + T - 1) / T * T;
            if (k < 2 || even >= cap || !lm_even_env()) return cap;
            for (Prefill* p = this; p != nullptr; p = p->next_) {
                p->lm_release();
                if (p->lm_prepare(n, why, even) != even) {
                    if (p != this)
                        why = "layers " + std::to_string(p->stage_lb_) + ".." + std::to_string(p->stage_le_) + ": " + why;
                    lm_release_chain();
                    return 0;
                }
            }
            return even;
        }
    }
    why = "the layer split's stages found no common super-chunk";
    lm_release_chain();
    return 0;
}

void Prefill::lm_release_chain() {
    for (Prefill* p = this; p != nullptr; p = p->next_)
        if (p->impl_) p->lm_release();
}

bool Prefill::run_layer_major(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    Seg one;
    one.tokens = tokens;
    one.n = n;
    one.pos0 = pos0;
    return lm_run(std::vector<Seg>{one}, 0, nullptr, err);
}

// Several prompts in ONE layer-major pass (PAR-H, 2026-10-30): the super-chunk is a list of sub-chunks, each from one
// prompt ("segment") with its own sessions; a layer's attention halves run per sub-chunk against that segment's
// session (GDN / QSA / PLE state), and the layer's experts are staged ONCE for every sub-chunk of the super-chunk -
// the streamed experts cost is shared by the prompts.  A single segment with no sessions given is exactly the usual run.
bool Prefill::run_multi(const std::vector<Seg>& segs, std::string& err) {
    err.clear();
    if (segs.empty()) { err = "prefill: no prompt"; return false; }
    int64_t total = 0;
    for (const Seg& sg : segs) {
        if (sg.n < 0 || (sg.n > 0 && sg.tokens == nullptr)) { err = "prefill: invalid prompt segment"; return false; }
        if (sg.n > std::numeric_limits<int64_t>::max() - total) { err = "prefill: prompt length overflow"; return false; }
        total += sg.n;
    }
    if (total <= 0) { err = "prefill: empty prompt"; return false; }
    std::string why;
    if (remote_prefill() || hand_in_ != nullptr || !impl_) { err = "prefill: multi-prompt read declined (chunk hand-off in use)"; return false; }
    if (!tap_layers_.empty()) { err = "prefill: multi-prompt read declined (the DFlash2 prompt taps are for one prompt)"; return false; }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_force_ = true;
    struct ForceOff { Prefill* h; ~ForceOff() { for (Prefill* q = h; q != nullptr; q = q->next_) q->lm_force_ = false; } } force_off{this};
    if (lm_prepare_chain(total, why) <= 0) { err = "prefill: multi-prompt read declined: " + why; return false; }
    bool ok = lm_run(segs, 0, nullptr, err);
    std::string drain_err;
    if (!drain_pipeline(drain_err) && ok) {
        ok = false;
        err = drain_err;
    }
    for (Prefill* q = this; q != nullptr; q = q->next_) q->lm_mid_ = false;
    lm_release_chain();
    return ok;
}

