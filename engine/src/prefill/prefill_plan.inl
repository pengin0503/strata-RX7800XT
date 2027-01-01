// engine/src/prefill/prefill_plan.inl - KV staging, Prefill lifecycle, MMQ/fused/MoE sizing plans, and warm_gemm_libraries.
// Supports both RX 7800 XT (gfx1101 / HIP) and NVIDIA CUDA (sm_60..sm_120).
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_PREFILL_HIP_CUDA_SHIM)
#define STRATA_PREFILL_HIP_CUDA_SHIM 1
#define hipError_t cudaError_t
#define hipSuccess cudaSuccess
#define hipStream_t cudaStream_t
#define hipEvent_t cudaEvent_t
#define hipDeviceProp_t cudaDeviceProp
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipEventDisableTiming cudaEventDisableTiming
#define hipHostMallocDefault cudaHostAllocDefault
#define hipHostMallocMapped cudaHostAllocMapped
#define hipHostMallocPortable cudaHostAllocPortable
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipDeviceSynchronize cudaDeviceSynchronize
#define hipGetLastError cudaGetLastError
#define hipGetErrorString cudaGetErrorString
#define hipGetDevice cudaGetDevice
#define hipGetDeviceCount cudaGetDeviceCount
#define hipSetDevice cudaSetDevice
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipHostMalloc cudaHostAlloc
#define hipHostFree cudaFreeHost
#define hipHostGetDevicePointer cudaHostGetDevicePointer
#define hipMemcpyAsync cudaMemcpyAsync
#define hipMemsetAsync cudaMemsetAsync
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamSynchronize cudaStreamSynchronize
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamWaitEvent cudaStreamWaitEvent
#define hipEventCreateWithFlags cudaEventCreateWithFlags
#define hipErrorNotReady cudaErrorNotReady
#define hipErrorUnknown cudaErrorUnknown
#define hipStreamQuery cudaStreamQuery
#define hipEventQuery cudaEventQuery
#define hipEventRecord cudaEventRecord
#define hipEventSynchronize cudaEventSynchronize
#define hipEventDestroy cudaEventDestroy
#endif
namespace {
// Non-blocking Query fast paths before entering kernel-level Stream/Event Synchronize.
inline hipError_t pf_sync_stream_fast(hipStream_t s) {
    if (!s) return hipSuccess;
    const hipError_t q = hipStreamQuery(s);
    if (q == hipSuccess) return hipSuccess;
    if (q != hipErrorNotReady) return q;
    return hipStreamSynchronize(s);
}
inline hipError_t pf_sync_event_fast(hipEvent_t e) {
    if (!e) return hipSuccess;
    const hipError_t q = hipEventQuery(e);
    if (q == hipSuccess) return hipSuccess;
    if (q != hipErrorNotReady) return q;
    return hipEventSynchronize(e);
}
inline bool pf_mul_overflow(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return true;
    out = a * b;
    return false;
}
// the staging pool of a streamed session: every page of one layer (same sequence in init and bytes_needed)
// STRATA_KV_STAGE_OWN (A/B only): the staging pool gets its own allocation instead of borrowed expert slots
bool stage_own() {
    return env_cfg::is_set("STRATA_KV_STAGE_OWN");
}
int64_t qsa_selection_rows() {
    const int b = pf_env::parse_int(std::getenv("STRATA_QSA_SEL_BATCH"), 256);
    return b >= 16 && b <= 256 ? b : 256;
}

bool compact_score_slab(int64_t blocks, const strata::kernels::QsaShapes& s) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* e = std::getenv("STRATA_PF_QSA_SCORE_COMPACT");
    if (!e || std::strcmp(e, "1") != 0 || blocks < 32768 ||
        s.idx_block != 4 || s.idx_dim != 128 || s.idx_n_head != 4)
        return false;
    // Keep alternative algorithms and diagnostic replays in their stock layout.
    // They may interpret launch shape, row pitch and intermediate scores differently.
    for (const char* flag : {"STRATA_SELECT_TWO_PASS", "STRATA_SELECT_SIMT", "STRATA_SELECT_WMMA",
                             "STRATA_IDX_FP16_CHECK", "STRATA_QSA_INDEXER_INT8"})
        if (std::getenv(flag)) return false;
    cudaDeviceProp prop{};
    return cached_current_device_properties(prop) && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101");
#else
    (void) blocks; (void) s;
    return false;
#endif
}

bool paged_kv_state(const core::QsaState& st, const strata::kernels::QsaShapes& s) {
    return st.kv_mode == 1 && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid && !st.host.cold.active() &&
           st.host.k_q && st.host.v_q && st.host.k_scale && st.host.v_scale &&
           st.k_q && st.v_q && st.k_scale && st.v_scale && st.map.ctl &&
           st.map.page_table && st.map.page_table == st.page_table &&
           st.map.n_slots == st.n_slots && st.map.n_blocks == st.n_pages &&
           st.map.slot_block && st.map.slot_stamp && st.map.slot_ref && st.map.miss_block && st.map.miss_slot &&
           s.n_head_kv == 2 && s.head_dim == 256 &&
           paged_kv_supported(st.n_slots, strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s),
                              s.page_size, s.idx_block);
}
bool paged_kv_on(const core::ModelGeometry& g, const core::SessionState& ss, const strata::kernels::QsaShapes& s) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* e = std::getenv("STRATA_PF_KV_PAGED");
    if (!e || std::strcmp(e, "1") != 0 || ss.qsa_alloc < 1 || ss.layer_lo != 0 || ss.layer_hi != g.n_layers || stage_own()) return false;
    // Four-byte page mapping is shared with decode, but this prefill scheduling
    // candidate has only been packaged for gfx1101.
    cudaDeviceProp prop{};
    if (!cached_current_device_properties(prop) || !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) return false;
    for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i)
        if (!paged_kv_state(ss.qsa_states[i], s)) return false;
    return true;
#else
    (void) g; (void) ss; (void) s;
    return false;
#endif
}
void take_stage(Alloc& o_borrowed, const core::SessionState& ss, const strata::kernels::QsaShapes& s,
                strata::kernels::KvHostPools& st, bool paged, size_t chunk, bool& ok) {
    if (s.page_size <= 0 || s.n_head_kv <= 0 || s.head_dim <= 0) { ok = false; return; }
    if (paged && (!env_cfg::kv_host_dma() || chunk < (size_t) s.page_size)) return;
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    if (q0.kv_mode != 1) return;
    const bool own_stage = stage_own();
    if (own_stage && o_borrowed.count_only) return;
    if (!paged && q0.n_pages <= 0) return;
    const size_t pages = paged ? chunk / (size_t) s.page_size : (size_t) q0.n_pages;
    if (pages == 0) return;
    size_t rows = 0, elems_hd = 0;
    if (pf_mul_overflow(pages, (size_t) s.n_head_kv, rows) ||
        pf_mul_overflow(rows, (size_t) s.page_size, rows) ||
        pf_mul_overflow(rows, (size_t) s.head_dim, elems_hd)) {
        ok = false;
        return;
    }
    Alloc own;
    own.owned = o_borrowed.owned;
    Alloc& o = own_stage ? own : o_borrowed;
    const size_t scale_elems = rows * (size_t) (s.head_dim / 64);
    const size_t q4_bph = strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    size_t q4_elems = 0;
    if ((q0.kv_hybrid || q0.kv_q4) && pf_mul_overflow(rows, q4_bph, q4_elems)) {
        ok = false;
        return;
    }
    if (q0.kv_hybrid) {   // K8V4: the three runs of kKvHybrid; pools_of() then reads as the hybrid pools (mode 3)
        st.k_q = o.take<int8_t>(elems_hd, ok);
        st.k_scale = o.take<uint16_t>(scale_elems, ok);
        st.v_q4 = o.take<uint8_t>(q4_elems, ok);
    } else if (q0.kv_q4) {
        st.k_q4 = o.take<uint8_t>(q4_elems, ok);
        st.v_q4 = o.take<uint8_t>(q4_elems, ok);
    } else if (q0.kv_int8) {
        st.k_q = o.take<int8_t>(elems_hd, ok);
        st.v_q = o.take<int8_t>(elems_hd, ok);
        st.k_scale = o.take<uint16_t>(scale_elems, ok);
        st.v_scale = o.take<uint16_t>(scale_elems, ok);
    } else {
        st.k_pool = o.take<uint16_t>(elems_hd, ok);
        st.v_pool = o.take<uint16_t>(elems_hd, ok);
    }
}
strata::kernels::QsaAttnPools pools_of(const strata::kernels::KvHostPools& h, const int32_t* table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = h.k_pool; p.v_pool = h.v_pool; p.k_q = h.k_q; p.v_q = h.v_q; p.k_scale = h.k_scale; p.v_scale = h.v_scale;
    p.k_q4 = h.k_q4; p.v_q4 = h.v_q4;
    p.page_table = table;
    return p;
}
}  // namespace

Prefill::Prefill() : impl_(new Impl) {}
Prefill::~Prefill() {
    clear_taps();
    release();
}

bool Prefill::ensure_tap_storage(int64_t rows, size_t mine, int64_t hidden, std::string& err) {
#if defined(STRATA_HAVE_DFLASH2)
    if (rows <= 0 || hidden <= 0 || !core::tap_plan::rows_fit(size_t(rows), mine, size_t(hidden))) {
        err = "the DFlash2 tap staging size is invalid"; return false;
    }
    const size_t bytes = size_t(rows) * mine * size_t(hidden) * sizeof(float);
    if (tap_dev_ && bytes <= tap_alloc_bytes_) return true;
    // Reserve is called before use. Growth replaces disposable staging rather
    // than requiring old plus new VRAM at the same time on a capacity split.
    if (tap_dev_ && hipFree(tap_dev_) != hipSuccess) {
        (void)hipGetLastError(); err = "could not retire DFlash2 tap staging"; return false;
    }
    tap_dev_ = nullptr; tap_alloc_bytes_ = 0;
    if (hipMalloc((void**)&tap_dev_, bytes) != hipSuccess) {
        (void)hipGetLastError(); tap_dev_ = nullptr;
        err = "the prompt staging of the DFlash2 taps does not fit in VRAM"; return false;
    }
    tap_alloc_bytes_ = bytes; return true;
#else
    (void)rows; (void)mine; (void)hidden;
    err = "no DFlash2 in this build"; return false;
#endif
}

bool Prefill::reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err, bool block_input) {
#if defined(STRATA_HAVE_DFLASH2)
    const auto style = block_input ? core::tap_plan::Style::BlockInput : core::tap_plan::Style::Output;
    size_t mine = 0;
    for (int r : layers) {
        const int l = core::tap_plan::layer_of(r, style);
        if (r >= 0 && l >= stage_lb_ && (stage_le_ < 0 || l < stage_le_)) ++mine;
    }
    if (mine && !ensure_tap_storage(cap_rows, mine, n_embd, err)) return false;
    tap_layers_ = layers; tap_cap_ = cap_rows; tap_block_input_ = block_input;
    return true;
#else
    (void)layers; (void)cap_rows; (void)n_embd; (void)block_input;
    err = "no DFlash2 in this build"; return false;
#endif
}

void Prefill::clear_taps() {
    if (tap_dev_ != nullptr) {
        (void) hipFree(tap_dev_);
        tap_dev_ = nullptr;
    }
    tap_layers_.clear();
    tap_layers_.shrink_to_fit();
    tap_alloc_bytes_ = 0;
    tap_cap_ = 0;
    on_taps = nullptr;
}

void Prefill::reset() {
    release();
    impl_.reset(new Impl);
    stats_ = PrefillStats{};
}

void Prefill::release() {
    if (!impl_) return;
    impl_->hand_worker.reset();   // idle here (run drains the chain before it returns); joins its thread
    impl_->warmer.reset();
    impl_->stager.reset();
    impl_->mmq_ctx.reset();
    if (impl_->cs) (void) pf_sync_stream_fast(impl_->cs);
    if (impl_->copy) (void) pf_sync_stream_fast(impl_->copy);
    if (impl_->kv_copy) (void) pf_sync_stream_fast(impl_->kv_copy);
    if (impl_->ple_copy) (void) pf_sync_stream_fast(impl_->ple_copy);
    for (int i = 0; i < RING_MAX; ++i) {
        if (impl_->copied[i]) { (void) hipEventDestroy(impl_->copied[i]); impl_->copied[i] = nullptr; }
        if (impl_->used[i]) { (void) hipEventDestroy(impl_->used[i]); impl_->used[i] = nullptr; }
        impl_->stage_dev[i] = nullptr;
        impl_->stage_live[i] = false;
    }
    for (int b = 0; b < 2; ++b) {
        if (impl_->hand[b]) { (void) hipHostFree(impl_->hand[b]); impl_->hand[b] = nullptr; }
        if (impl_->hand_done[b]) { (void) hipEventDestroy(impl_->hand_done[b]); impl_->hand_done[b] = nullptr; }
        for (hipEvent_t& e : impl_->hand_ev[b])
            if (e) { (void) hipEventDestroy(e); e = nullptr; }
        if (impl_->ple_copied[b]) { (void) hipEventDestroy(impl_->ple_copied[b]); impl_->ple_copied[b] = nullptr; }
        if (impl_->ple_emb_host[b] && impl_->ple_pageable[b].empty()) (void) hipHostFree(impl_->ple_emb_host[b]);
        impl_->ple_emb_host[b] = nullptr;
        impl_->ple_pageable[b].clear(); impl_->ple_pageable[b].shrink_to_fit();
        impl_->ple_rows[b].clear(); impl_->ple_rows[b].shrink_to_fit();
        if (b == 0 && impl_->ple_raw_dev) { (void) hipFree(impl_->ple_raw_dev); impl_->ple_raw_dev = nullptr; }
    }
    impl_->hand_pieces = 0;
    if (impl_->p2p_ev) { (void) hipEventDestroy(impl_->p2p_ev); impl_->p2p_ev = nullptr; }
    if (impl_->copy) { (void) hipStreamDestroy(impl_->copy); impl_->copy = nullptr; }
    if (impl_->fr_xq) { (void) hipFree(impl_->fr_xq); impl_->fr_xq = nullptr; }
    impl_->fr_xq_rows = 0;
    if (impl_->fr_rec) { (void) hipFree(impl_->fr_rec); impl_->fr_rec = nullptr; }
    if (impl_->fr_scr) { (void) hipFree(impl_->fr_scr); impl_->fr_scr = nullptr; }
    if (impl_->i8_rec) { (void) hipFree(impl_->i8_rec); impl_->i8_rec = nullptr; }
    if (impl_->kv_copy) { (void) hipStreamDestroy(impl_->kv_copy); impl_->kv_copy = nullptr; }
    if (impl_->ple_copy) { (void) hipStreamDestroy(impl_->ple_copy); impl_->ple_copy = nullptr; }
    if (impl_->ple_raw_free) { (void) hipEventDestroy(impl_->ple_raw_free); impl_->ple_raw_free = nullptr; }
    if (impl_->kv_released) { (void) hipEventDestroy(impl_->kv_released); impl_->kv_released = nullptr; }
    if (impl_->kv_ready) { (void) hipEventDestroy(impl_->kv_ready); impl_->kv_ready = nullptr; }
    if (impl_->grp_host) { (void) hipHostFree(impl_->grp_host); impl_->grp_host = nullptr; }
    impl_->grp_dev = nullptr;
    impl_->grp_n = impl_->grp_tk = 0;
    if (impl_->lm.dev) { (void) hipFree(impl_->lm.dev); impl_->lm.dev = nullptr; }
    if (impl_->lm.R_host) { (void) hipHostFree(impl_->lm.R_host); impl_->lm.R_host = nullptr; }
    if (impl_->lm.tab_host) { (void) hipHostFree(impl_->lm.tab_host); impl_->lm.tab_host = nullptr; }
    if (impl_->lm.idsw_host) { (void) hipHostFree(impl_->lm.idsw_host); impl_->lm.idsw_host = nullptr; }
    impl_->lm.S = 0;
    impl_->lm.tab_n = impl_->lm.R_host_n = impl_->lm.tab_host_n = impl_->lm.idsw_host_n = 0;
    for (int b = 0; b < 2; ++b) {
        for (hipEvent_t* ep : {&impl_->lm.ev_in[b], &impl_->lm.ev_done[b], &impl_->lm.ev_out[b]})
            if (*ep) { (void) hipEventDestroy(*ep); *ep = nullptr; }
    }
    impl_->steps_up.release();
    impl_->tok_up.release();
    impl_->up_ring.release();
    if (impl_->cpu_x_stream) { (void) pf_sync_stream_fast(impl_->cpu_x_stream); (void) hipStreamDestroy(impl_->cpu_x_stream); impl_->cpu_x_stream = nullptr; }
    if (impl_->cpu_x_ready) { (void) hipEventDestroy(impl_->cpu_x_ready); impl_->cpu_x_ready = nullptr; }
    if (impl_->cpu_x_done) { (void) hipEventDestroy(impl_->cpu_x_done); impl_->cpu_x_done = nullptr; }
    for (float** pp : {&impl_->cpu_x, &impl_->cpu_rows, &impl_->cpu_ones})
        if (*pp) { (void) hipHostFree(*pp); *pp = nullptr; }
    impl_->cpu_x_n = impl_->cpu_rows_n = impl_->cpu_ones_n = 0;
    for (hipEvent_t& e : impl_->cpu_ev)
        if (e) { (void) hipEventDestroy(e); e = nullptr; }
    for (hipEvent_t& e : impl_->cpu_wall)
        if (e) { (void) hipEventDestroy(e); e = nullptr; }
    for (void* p : impl_->owned) (void) hipFree(p);
    impl_->owned.clear(); impl_->owned.shrink_to_fit();
    impl_->tok_dev = nullptr;
    impl_->ident_table = nullptr;
    impl_->ident_pages = 0;
    impl_->region = nullptr;
    impl_->region_bytes = 0;
    impl_->T = 0;
    impl_->T_max = 0;
    auto drop = [](auto& v) { v.clear(); v.shrink_to_fit(); };
    drop(impl_->tok_host); drop(impl_->steps_host);
    drop(impl_->ids_host); drop(impl_->slot_host); drop(impl_->src_host);
    drop(impl_->cnt); drop(impl_->off);
    drop(impl_->bounds_host); drop(impl_->xoff_host); drop(impl_->ws_chunks_host);
    drop(impl_->sub_first); drop(impl_->sub);
    drop(impl_->warm_prev);
    drop(impl_->cpu_nact); drop(impl_->cpu_actq); drop(impl_->cpu_jobs);
    drop(impl_->had_sx); drop(impl_->had_sh);
#if defined(STRATA_USE_HIP) && defined(__linux__)
    drop(impl_->swift_embed_hash);
#endif
    impl_->run_scratch.release_memory();
}

namespace {
constexpr int64_t GEMM_SCRATCH = 32ll << 20;        // FP16 elements for the largest dequantized dense weight
constexpr size_t GEMM_WS = 32u << 20;               // hipBLASLt / rocBLAS workspace

// THE ATTENTION HALF AND THE MoE HALF SHARE THEIR BUFFERS.  A layer runs its attention (GDN or QSA), writes it back
// into the residual, and only then its MoE, so the three sets of scratch are never live at once: one region the size
// of the largest holds them all.
uint64_t gdn_set_bytes(size_t T) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * C, ok); a.take<float>(T * ZV, ok); a.take<float>(T * 2 * HV, ok); a.take<float>(T * HV, ok);
    a.take<float>(T * HV, ok); a.take<float>(T * C, ok); a.take<float>(T * ZV, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    return ok ? a.used : ~uint64_t(0);
}
uint64_t qsa_set_bytes(size_t T, int64_t cap, int64_t score_cells, int64_t attn_batch,
                       const strata::kernels::QsaShapes& s) {
    if (cap < 0 || score_cells < 0 || attn_batch < 0) return ~uint64_t(0);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * kKvW, ok); a.take<float>(T * kKvW, ok); a.take<float>(T * kQFull, ok); a.take<float>(T * kQW, ok);
    a.take<float>(T * kIdxK, ok); a.take<float>(T * kIdxQW, ok); a.take<float>(T * kQW, ok);
    a.take<uint16_t>(T * (ZV + (pf_pad() ? ZV_PAD : 0)), ok);
    a.take<int32_t>(T * (size_t) cap, ok);
    a.take<float>((size_t) score_cells, ok);
    a.take<float>((size_t) attn_batch * strata::kernels::qsa_decode_attn_scratch_floats(cap, s), ok);
    return ok ? a.used : ~uint64_t(0);
}

constexpr int MMQ_GROUP = 16;                  // experts per MMQ launch (the gather is per expert, as blobs arrive)
constexpr size_t MMQ_TAIL = 4096;
static_assert(MMQ_GROUP == strata::prefill::i8grp::kGroupMax, "the int8 expert group and the MMQ group have the same size");
#if defined(STRATA_PREFILL_MMQ)
static_assert(strata::prefill::i8grp::kGroupMax == strata::prefill::mmq::kGatherGroupMax, "the int8 expert group and MMQ's gather group have the same size");
#endif

// STRATA_I8_COUNT=1 (diagnostic, off by default)
bool i8_count_on() {
    return env_cfg::flag_default_off("STRATA_I8_COUNT");
}
struct I8Count {
    int64_t layers = 0, layers_i8 = 0, ent = 0, ent_i8 = 0, groups_i8 = 0, min_avg = INT64_MAX, layers_few = 0, ent_few = 0;
};
I8Count& i8_count() {
    static I8Count c;
    return c;
}

size_t mmq_ids_rows(size_t T) {
    if (T > (size_t) INT64_MAX / (size_t) K) return 0;
    return (size_t) mmq::mmq_ids_table_rows((uint64_t) (T * (size_t) K), (uint64_t) T);
}
struct MmqPlan {
    bool any = false, fallback = true;
    std::vector<char> layer;                   // per layer: MMQ
    std::vector<char> wmma_only;               // per layer: in the MMQ grouping for the WMMA tiles only
    std::vector<char> fo;                      // per layer: no MMQ here but the native fused kernels cover its formats
    size_t gu_max = 0, d_max = 0;
    std::vector<char> direct;
    std::vector<uint32_t> d_over;
    std::vector<char> group_sort;
};

bool pf_wmma() {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return false;
#else
    const char* wmma_env = std::getenv("STRATA_PF_WMMA");
    if (wmma_env == nullptr || wmma_env[0] != '1') return false;
    static const bool dev_ok = [] {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return false;
        for (int d = 0; d < n; ++d) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess || major < 7) return false;
        }
        return true;
    }();
    return dev_ok;
#endif
}
bool gp100_fp16_default(const char* env) {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP) || !defined(STRATA_EXPERIMENTAL_SM60)
    (void) env;
    return false;
#else
    if (!kGp100Default || env != nullptr) return false;
    static const bool on = [] {
        Gp100PromptInputs in;
        in.mmq_ws = ws::mode() != 0;
        in.nibble = strata::core::nibble::config().on;
        in.peer_device = peer_device_requested().load();
        in.all_cc60 = true;
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) { cudaGetLastError(); in.all_cc60 = false; }
        for (int d = 0; in.all_cc60 && d < n; ++d) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
                cudaGetLastError();
                in.all_cc60 = false;
            } else if (major != 6 || minor != 0) {
                in.all_cc60 = false;
            }
        }
        return gp100_fp16_rule(in);
    }();
    return on;
#endif
}

const MmqPlan& mmq_plan() {
    static const MmqPlan plan = [] {
        MmqPlan p;
        const auto& lay = strata::kernels::cpu::expert_layout();
        const char* env = env_cfg::prefill_mmq_raw();
#if defined(STRATA_PF_OWN_ONLY)
        const bool gp100 = false;
        const bool on = fused::built() && (env == nullptr || pf_env::parse_int(env, 1) != 0);
#else
        const bool gp100 = mmq::built() && gp100_fp16_default(env);
        const bool on = mmq::built() && !gp100 && (env == nullptr || pf_env::parse_int(env, 1) != 0);
#endif
        const int64_t layers = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
        p.layer.assign((size_t) std::max<int64_t>(layers, 0), 0);
        p.fo.assign(p.layer.size(), 0);
        p.wmma_only.assign(p.layer.size(), 0);
        p.fallback = !on || layers <= 0;
        std::map<std::string, int64_t> mf_layers;
        const bool mf = strata::core::manifest::enabled();
        auto mf_note = [&](const char* path, const std::string& why, int gt, int dt) {
            if (mf) ++mf_layers[std::string(path) + "|" + why + "|gate_up " + strata::ggml_type_name((uint32_t) gt) + ", down " + strata::ggml_type_name((uint32_t) dt)];
        };
        for (int64_t l = 0; on && l < layers; ++l) {
            const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
            if (!mmq::fits(gt, kFF2) || !mmq::fits(dt, N)) {
                if (pf_wmma() && lay.native && (dt == 42 || dt == 20) && strata::kernels::iq_row_bytes(gt, N) > 0) {
                    p.layer[(size_t) l] = 1;
                    p.wmma_only[(size_t) l] = 1;
                    p.any = true;
                    p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
                    p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
                    mf_note("mmq-grouping, FP16 WMMA tiles", "MMQ has no tile for these formats; STRATA_PF_WMMA=1 computes them on FP16 tensor cores", gt, dt);
                    continue;
                }
                p.fallback = true;
                if (on && lay.native && fused::native_supported(gt, dt)) { p.fo[(size_t) l] = 1; p.any = true; }
#if defined(STRATA_PF_OWN_ONLY)
                if (on && !lay.native && fused::enabled()) { p.fo[(size_t) l] = 1; p.any = true; }
#endif
                if (mf) {
                    const bool fo = p.fo[(size_t) l] != 0;
                    const std::string why = std::string(!mmq::fits(gt, kFF2) ? "no MMQ tile for the gate/up format on every visible GPU" : "no MMQ tile for the down format on every visible GPU") +
                                            (fo ? "; the native fused kernels take it" : "; the dequantize + FP16 GEMM path takes it");
                    mf_note(fo ? "fused-native" : "fp16-gemm", why, gt, dt);
                }
                continue;
            }
            p.layer[(size_t) l] = 1;
            p.any = true;
            p.gu_max = std::max(p.gu_max, mmq::matrix_bytes(gt, kFF2, N));
            p.d_max = std::max(p.d_max, mmq::matrix_bytes(dt, N, kFF));
            mf_note("mmq", "an MMQ tile exists for both products on every visible GPU", gt, dt);
        }
        if (mf) {
            if (!on) {
                strata::core::manifest::instance().path("prefill", "experts", false,
                    !mmq::built() ? "this build has no MMQ (ggml sources were not available)"
                    : gp100 ? "Tesla P100 (compute capability 6.0): the FP16 path is the default there"
                            : "STRATA_PREFILL_MMQ=0",
                    "the expert products take the FP16 path");
            } else if (layers <= 0) {
                strata::core::manifest::instance().path("prefill", "experts", false, "no expert layout loaded", "");
            }
            for (const auto& [k, n] : mf_layers) {
                const size_t a = k.find('|'), b = k.find('|', a + 1);
                const std::string kind = k.substr(0, a);
                strata::core::manifest::instance().path("prefill", "experts: " + k.substr(b + 1), kind == "mmq" || kind[0] == 'm',
                                                        k.substr(a + 1, b - a - 1), kind + ", " + std::to_string(n) + " layers");
            }
        }
#if defined(STRATA_PF_OWN_ONLY)
        if (layers > 0) {
            const bool peer_off = strata::prefill::peer_keeps_mmq(strata::core::peer_portable(), kPfOwnOnlyBuild);
            const bool entry_on = staged_fo_on();
            strata::prefill::OwnOnlySplit big, small;
            const bool i8_gated = strata::kernels::native_expert_i8_floor_gated();
            for (int64_t l = 0; l < layers; ++l) {
                const bool fo = p.fo[(size_t) l] != 0 && !peer_off;
                bool i8 = false;
                bool unfolded = true;
                bool staged_ok = true;
                if (lay.native) {
                    const auto& f = lay.fmt[(size_t) l];
                    unfolded = !f.tail_off && !f.had_gu && !f.had_d;
                    staged_ok = !f.had_gu && !f.had_d && (!f.tail_off || fo);
                    if (unfolded)
                        i8 = strata::kernels::native_expert_i8_prompt(strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) 1 << 20);
                }
                strata::prefill::own_only_count_layer(big, small, fo, i8, i8_gated, entry_on, staged_ok);
            }
            {
                std::lock_guard<std::mutex> lk(g_own_line_mu);
                g_own_line.plan(layers, big, small, peer_off);
            }
            own_only_line_flush();
            {
                static std::atomic<bool> dense_mmq_said{false};
                if (!dense_mmq_said.load(std::memory_order_relaxed)) {
                    const std::string t = strata::prefill::dense_mmq_notice(std::getenv("STRATA_DENSE_MMQ"));
                    if (!t.empty() && !dense_mmq_said.exchange(true, std::memory_order_relaxed)) {
                        std::fprintf(stderr, "%s\n", t.c_str());
                    }
                }
            }
            std::string sw;
            for (const std::string& k : own_only_switches()) sw += (sw.empty() ? "" : " ") + k;
            if (mf) strata::core::manifest::instance().path("prefill", "own-only-build", true,
                "this engine was built without llama.cpp's MMQ prompt kernels",
                "switches on by default here (a switch you set is kept): " + (sw.empty() ? std::string("none") : sw));
        }
#endif
        p.direct.assign(p.layer.size(), 0);
        p.d_over.assign(p.layer.size(), 0);
        if (on && lay.native && mmq::direct_mode() == 1) {
            int64_t nd = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const auto& f = lay.fmt[(size_t) l];
                const int gt = f.gu_type, dt = f.d_type;
                if (!mmq::tab_fits(gt, kFF2) || !mmq::tab_fits(dt, N)) continue;
                if (mmq::overread_bytes(gt, N) != 0 || mmq::overread_bytes(dt, kFF) > mmq::kSlotGuard) continue;
                if (f.up_off != mmq::matrix_bytes(gt, kFF2, N) / 2 || f.down_off != 2 * f.up_off) continue;
                if (f.down_off > f.bytes || mmq::matrix_bytes(dt, N, kFF) != f.bytes - f.down_off) continue;
                p.direct[(size_t) l] = 1;
                p.d_over[(size_t) l] = (uint32_t) mmq::overread_bytes(dt, kFF);
                ++nd;
            }
            std::fprintf(stderr, "strata: prompt MMQ reads resident experts in place (STRATA_MMQ_DIRECT=1): %lld of %lld "
                                 "layers\n", (long long) nd, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-direct", nd > 0, nd > 0 ? "STRATA_MMQ_DIRECT=1" : "STRATA_MMQ_DIRECT=1, but no layer is eligible",
                                                    std::to_string(nd) + " of " + std::to_string(layers) + " layers read resident experts in place");
        }
        p.group_sort.assign(p.layer.size(), 0);
        if (on && detail::mmq_group_sort_requested() && !detail::mmq_resident_sort_requested() &&
            !detail::mmq_tier_sort_requested()) {
            int64_t ns = 0;
            for (int64_t l = 0; l < layers; ++l) {
                if (!p.layer[(size_t) l]) continue;
                const int gt = lay.native ? lay.fmt[(size_t) l].gu_type : 42, dt = lay.native ? lay.fmt[(size_t) l].d_type : 42;
                p.group_sort[(size_t) l] = mmq::whole_tiles(gt, kFF2, MMQ_GROUP) && mmq::whole_tiles(dt, N, MMQ_GROUP);
                ns += p.group_sort[(size_t) l];
            }
            std::fprintf(stderr, "strata: prompt MMQ sorts the full expert groups (STRATA_MMQ_GROUP_SORT=1): %lld of %lld "
                                 "layers\n", (long long) ns, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-group-sort", ns > 0, ns > 0 ? "STRATA_MMQ_GROUP_SORT=1" : "STRATA_MMQ_GROUP_SORT=1, but whole tiles are not guaranteed on every GPU",
                                                    std::to_string(ns) + " of " + std::to_string(layers) + " layers");
        }
        if (on && detail::mmq_tier_sort_requested()) {
            int64_t nt = 0;
            for (int64_t l = 0; l < layers; ++l) nt += p.layer[(size_t) l] ? 1 : 0;
            std::fprintf(stderr, "strata: prompt MMQ sorts experts by readiness tier and row count (STRATA_MMQ_TIER_SORT=1): "
                                 "%lld of %lld layers\n", (long long) nt, (long long) layers);
            strata::core::manifest::instance().path("prefill", "mmq-tier-sort", nt > 0, "STRATA_MMQ_TIER_SORT=1",
                                                    std::to_string(nt) + " of " + std::to_string(layers) + " layers");
        }
        return p;
    }();
    return plan;
}

bool fp16_bufs(const MmqPlan& mp) { return mp.fallback || pf_wmma(); }

bool i8_wants_identity() {
    static const bool on = [] {
        const auto& lay = strata::kernels::cpu::expert_layout();
        if (!lay.native) return false;
        for (const auto& f : lay.fmt) {
            if (f.tail_off || f.had_gu || f.had_d) continue;
            const strata::kernels::NativeExpertLayout L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
            if (strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20)) return true;
        }
        return false;
    }();
    return on;
}

bool pf_group_scratch() {
    if (!env_cfg::flag_default_off("STRATA_PF_GROUP_SCRATCH")) return false;
    static const bool ok = [] {
        const MmqPlan& mp = mmq_plan();
        const char* why = nullptr;
        if (!mp.any || fp16_bufs(mp)) why = "the prompt path runs the FP16 path here, not MMQ";
        else for (char c : mp.layer) if (!c) { why = "a layer does not take MMQ"; break; }
        if (why == nullptr) for (char c : mp.direct) if (c) { why = "STRATA_MMQ_DIRECT is on for a layer (its guard tables are per whole group)"; break; }
        if (why != nullptr)
            std::fprintf(stderr, "strata prefill: STRATA_PF_GROUP_SCRATCH=1 is ignored: %s%s", why, "\n");
        return why == nullptr;
    }();
    return ok;
}

struct MoeRange { int32_t a, b, rel; };

int64_t group_cap_rows(size_t T, int64_t n_expert) {
    const int64_t forced = pf_env::parse_i64(std::getenv("STRATA_PF_GROUP_CAP"), 0);
    const uint64_t t_u = (uint64_t) T;
    const uint64_t i64_max = (uint64_t) std::numeric_limits<int64_t>::max();
    if (forced > 0) return (int64_t) std::min<uint64_t>(std::max<uint64_t>((uint64_t) forced, t_u), i64_max);
    if (t_u > ~uint64_t(0) - 63ull) return std::numeric_limits<int64_t>::max();
    const uint64_t ne = (uint64_t) std::max<int64_t>(n_expert, 1);
    const uint64_t k_grp = (uint64_t) K * (uint64_t) MMQ_GROUP;
    const uint64_t avg = (t_u > ~uint64_t(0) / k_grp) ? (t_u / ne) * k_grp : (t_u * k_grp) / ne;
    const uint64_t cap_u = (avg > (~uint64_t(0) - 63ull - t_u) / 3ull)
                               ? i64_max
                               : ((t_u + 3ull * avg + 63ull) / 64ull) * 64ull;
    return (int64_t) std::min<uint64_t>(cap_u, i64_max);
}

size_t bounds_ints(int64_t n_expert) {
    return (size_t) (2 * (n_expert + n_expert / MMQ_GROUP + 2)) + (pf_group_scratch() ? (size_t) (3 * n_expert + 64) : 0);
}

bool pf_hc_region() {
    return env_cfg::flag_default_off("STRATA_PF_HC_REGION") && !gr_unfused();
}

uint64_t hc_set_bytes(size_t T, bool f16_io) {
    Alloc a; a.count_only = true; bool ok = true;
    a.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); a.take<float>(T * LR, ok); a.take<uint16_t>(T * LR, ok);
    a.take<float>(T * D, ok);
    if (bf16x2_hc(f16_io)) { a.take<uint16_t>(T * D, ok); a.take<uint16_t>(T * LR, ok); }
    return ok ? a.used : ~uint64_t(0);
}

bool fused_layout(size_t T, bool src) {
    return src && fused_ring() && mmq_plan().any && ring_slots(T) > STAGE && (int64_t) T >= stream_all_min();
}

template <class F>
void p1a_report(const std::vector<F>& fmt, size_t l, bool took) {
    static std::mutex mu;
    static std::vector<int> seen;
    static bool said = false;
    std::lock_guard<std::mutex> lk(mu);
    if (said || fmt.empty()) return;
    if (seen.empty()) seen.assign(fmt.size(), -1);
    if (l < seen.size() && seen[l] < 0) seen[l] = took ? 1 : 0;
    if (l + 1 != fmt.size()) return;
    said = true;
    const auto name = [](int t) -> std::string {
        switch (t) {
            case 7: return "Q5_1";
            case 8: return "Q8_0";
            case 12: return "Q4_K";
            case 13: return "Q5_K";
            default: return "type " + std::to_string(t);
        }
    };
    std::map<std::string, int> on, off;
    int n_on = 0, n_off = 0, n_unseen = 0;
    for (size_t i = 0; i < fmt.size(); ++i) {
        const std::string pair = name(fmt[i].gu_type) + "/" + name(fmt[i].d_type);
        if (seen[i] == 1) { ++on[pair]; ++n_on; }
        else if (seen[i] == 0) { ++off[pair]; ++n_off; }
        else ++n_unseen;
    }
    const auto list = [](const std::map<std::string, int>& m) {
        std::string s;
        for (const auto& kv : m) s += (s.empty() ? "" : ", ") + kv.first + " " + std::to_string(kv.second);
        return s.empty() ? std::string("none") : s;
    };
    if (n_on == 0) return;
    std::fprintf(stderr, "strata: prompt experts P1A (STRATA_PF_P1A=1): gate/up + down on the P1A kernels in %d of %zu layers (%s); "
                         "today's kernels in %d (%s); %d not on the fused path in this chunk\n",
                 n_on, fmt.size(), list(on).c_str(), n_off, list(off).c_str(), n_unseen);
}

bool p1a_pack() {
    bool any = false;
    if (fused::p1a_wanted() || fused::h11p_wanted()) {
        const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
        for (size_t l = 0; lay.native && l < lay.fmt.size() && !any; ++l)
            any = fused::p1a_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type) ||
                  fused::h11p_takes_pair(lay.fmt[l].gu_type, lay.fmt[l].d_type);
    }
#ifndef NDEBUG
    static std::atomic<int> first{-1};
    int want = -1;
    if (!first.compare_exchange_strong(want, (int) any)) assert(want == (int) any);
#endif
    return any;
}

struct MoeBufs { size_t gu, h, xq, hq; };

MoeBufs moe_bufs(size_t T, int64_t n_expert, bool fused, int64_t tail = -1) {
    if (!fused && pf_group_scratch()) {
        const size_t gc = (size_t) group_cap_rows(T, n_expert);
        return {gc * kFF2, gc * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) gc, kFF)};
    }
    if (!fused) return {T * K * kFF2, T * K * kFF, mmq::q8_bytes((int64_t) (T * K), N), mmq::q8_bytes((int64_t) (T * K), kFF)};
    const int64_t max_tail = std::max<int64_t>(stream_all_min() - 1, 0);
    const int64_t tail_tokens = tail >= 0 ? std::min<int64_t>(tail, max_tail) : max_tail;
    const size_t ts = (size_t) std::min<int64_t>((int64_t) T, tail_tokens);
    const size_t h_p1a = p1a_pack() ? (T * K * kFF * 2 + 3) / 4 : 0;
    return {std::max<size_t>(ts * K * kFF2, (fused::group_bytes((int64_t) (T * K), (int) n_expert) + 3) / 4),
            std::max<size_t>(std::max<size_t>(ts * K * kFF, (fused::act_bytes((int64_t) (T * K), kFF) + 3) / 4), h_p1a),
            std::max(mmq::q8_bytes((int64_t) (ts * K), N), fused::act_bytes((int64_t) T, N)),
            mmq::q8_bytes((int64_t) (ts * K), kFF)};
}

uint64_t moe_set_bytes(size_t T, int64_t n_expert, bool fused, int64_t tail = -1) {
    if (n_expert < 0) return ~uint64_t(0);
    const MmqPlan& mp = mmq_plan();
    const MoeBufs mb = moe_bufs(T, n_expert, fused, tail);
    Alloc a; a.count_only = true; bool ok = true;
    a.take<float>(T * n_expert, ok); a.take<float>(T * K, ok); a.take<int32_t>(T * K, ok); a.take<int32_t>(T * K, ok);
    a.take<int32_t>(T * K, ok);
    const size_t Tf = (size_t) strata::prefill::fp16_buf_tokens((int64_t) T, fused, stream_all_min());
    const bool use_fp16 = fp16_bufs(mp);
    if (use_fp16) a.take<uint16_t>(Tf * K * N, ok);
    a.take<float>(mb.gu, ok);
    if (use_fp16) a.take<uint16_t>(Tf * K * kFF, ok);
    a.take<float>(T * K * N, ok); a.take<float>(T * kFF, ok);
    a.take<float>(T * kFF, ok); a.take<uint16_t>(T * kFF, ok); a.take<float>(T * N, ok); a.take<float>(T, ok);
    if (mp.any) {
        a.take<uint8_t>(mb.xq, ok);
        a.take<float>(mb.h, ok);
        a.take<uint8_t>(mb.hq, ok);
        a.take<float>(T * K, ok); a.take<float>(T * K, ok); a.take<float>(MMQ_GROUP * 4, ok);
        a.take<float>(T * K, ok);
        if (strata::kernels::cpu::hadamard_spec().any()) a.take<float>(T * N, ok);
    }
    return ok ? a.used : ~uint64_t(0);
}
}  // namespace

// ---- Shared VRAM free-check & host pinned buffer helpers --------------------------------------------------
inline void query_vram_free(size_t& free_b, size_t& total_b) {
    free_b = 0;
    total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    (void) hipGetLastError();
}

inline std::string format_chunk_oom_err(int64_t chunk, size_t used, size_t failed_bytes) {
    size_t fb = 0, tb = 0;
    query_vram_free(fb, tb);
    return "prefill: device buffers for a chunk of " + std::to_string(chunk) + " tokens do not fit (" +
           std::to_string(fb >> 20) + " of " + std::to_string(tb >> 20) + " MiB free at the failure; " +
           std::to_string(used >> 20) + " MiB taken, the failing buffer wanted " +
           std::to_string(failed_bytes >> 20) + " MiB)";
}

template <typename T>
inline bool grow_host_pinned_cap(T*& p, size_t& have, size_t need_n, size_t alloc_n, bool clear_last_err = true,
                                 unsigned flags = cudaHostAllocDefault) {
    if (need_n == 0 || have >= need_n) return true;
    if (alloc_n < need_n) alloc_n = need_n;
    if (alloc_n > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
    if (p) cudaFreeHost(p);
    p = nullptr;
    have = 0;
    if (cudaHostAlloc((void**) &p, alloc_n * sizeof(T), flags) != hipSuccess) {
        if (clear_last_err) (void) hipGetLastError();
        p = nullptr;
        return false;
    }
    have = alloc_n;
    return true;
}

template <typename T>
inline bool grow_host_pinned(T*& p, size_t& have, size_t want_n, bool clear_last_err = true) {
    return grow_host_pinned_cap(p, have, want_n, want_n, clear_last_err);
}

// STRATA_PREFILL_WARM=0 turns it off.
void warm_gemm_libraries(int device) {
    if (env_cfg::prefill_warm_disabled()) return;
#if defined(STRATA_USE_HIP)
    static const std::pair<bool, std::vector<std::string>> dev_archs = [] {
        std::vector<std::string> archs;
        int n = 0;
        if (hipGetDeviceCount(&n) != hipSuccess) { (void) hipGetLastError(); return std::make_pair(false, std::move(archs)); }
        for (int i = 0; i < n; ++i) {
            hipDeviceProp_t p{};
            if (cached_device_properties(i, p)) archs.emplace_back(p.gcnArchName);
        }
        return std::make_pair(true, std::move(archs));
    }();
    if (dev_archs.first && !warm_gemm_wanted(dev_archs.second, env_cfg::prefill_warm_raw())) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata prefill: no hipBLAS warm-up: the cards are of more than one architecture "
                                 "(it slows prompts there, #3204); the first prompt loads the libraries (STRATA_PREFILL_WARM=1 asks for it)\n");
        return;
    }
#endif
    static std::mutex mu;
    static std::vector<int> warmed;   // per device: each card loads its own code objects
    if (device < 0) return;
    std::lock_guard<std::mutex> lk(mu);
    if (std::find(warmed.begin(), warmed.end(), device) != warmed.end()) return;
    int prev = 0;
    if (hipGetDevice(&prev) != hipSuccess) { (void) hipGetLastError(); return; }
    if (prev != device && hipSetDevice(device) != hipSuccess) { (void) hipGetLastError(); return; }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int64_t T = 64, Nn = 64, K = 320;
    constexpr size_t kAlign = 256;
    constexpr size_t x_bytes = ((size_t) T * K * 2 + kAlign - 1) & ~(kAlign - 1);
    constexpr size_t w_bytes = ((size_t) Nn * K * 2 + kAlign - 1) & ~(kAlign - 1);
    constexpr size_t y_bytes = ((size_t) T * Nn * 4 + kAlign - 1) & ~(kAlign - 1);
    uint8_t* slab = nullptr;
    hipStream_t st = nullptr;
    bool ok = hipStreamCreateWithFlags(&st, hipStreamNonBlocking) == hipSuccess &&
              hipMalloc((void**) &slab, x_bytes + w_bytes + y_bytes) == hipSuccess;
    if (ok) {
        auto* x = reinterpret_cast<uint16_t*>(slab);
        auto* w = reinterpret_cast<uint16_t*>(slab + x_bytes);
        auto* y = reinterpret_cast<float*>(slab + x_bytes + w_bytes);
        Gemm gm;
        std::string err;
        ok = gm.init((void*) st, T * K, err);
        if (ok) {
            ok = hipMemsetAsync(slab, 0, x_bytes + w_bytes, st) == hipSuccess;
        }
        if (ok) {
            gm.bf16(x, w, y, T, Nn, K);
            gm.f16(x, w, y, T, Nn, K);
            ok = hipGetLastError() == hipSuccess;
            const auto done = pf_sync_stream_fast(st);
            ok = ok && done == hipSuccess;
        }
    }
    (void) hipGetLastError();
    if (slab) (void) hipFree(slab);
    if (st) (void) hipStreamDestroy(st);
    if (prev != device) (void) hipSetDevice(prev);
    if (ok) warmed.push_back(device);
    if (ok)
        std::fprintf(stderr, "strata prefill: warmed the BF16 and FP16 GEMM libraries on GPU %d in %.0f ms (STRATA_PREFILL_WARM=0 skips)\n",
                     device, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}
