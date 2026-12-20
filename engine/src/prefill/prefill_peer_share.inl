// engine/src/prefill/prefill_peer_share.inl - Stage helper, multi-GPU peer setup, pipeline chunking, bytes_needed, and CPU share arming.
// RX 7800 XT (gfx1101, 16 GiB VRAM, Wave32, ROCm 10.2 / HIP) exclusive.
namespace {
// Layer split: STRATA_PREFILL_HELP=1 lends the idle stage's GPU.
bool split_help_env() {
    static std::atomic<int> cached{-1};
    return pf_env::cached_bool(cached, "STRATA_PREFILL_HELP", false);
}
// STRATA_PREFILL_HELP_FRAC sets the share for every T.
double split_help_frac(int64_t T) {
    static std::atomic<double> cached{-2.0};
    double fixed = cached.load(std::memory_order_acquire);
    if (fixed < -1.5) {
        const char* e = std::getenv("STRATA_PREFILL_HELP_FRAC");
        fixed = (e != nullptr && e[0] != '\0') ? std::clamp(pf_env::parse_double(e, 0.0), 0.0, 1.0) : -1.0;
        cached.store(fixed, std::memory_order_release);
    }
    if (fixed >= 0.0) return fixed;
    const double f = std::min(0.45, 0.5 - (double) T / 16384.0);
    return f >= 0.3 ? f : 0.0;
}
}  // namespace

namespace {
// APR: the down projections' sign vectors on the current device (the peer's or the helper's), one per layer,
// resolved once at setup into P.had_sh.
void peer_had_signs(PeerPrefill& P) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    P.had_sh.assign(lay.native ? lay.fmt.size() : 0, nullptr);
    for (size_t l = 0; l < P.had_sh.size(); ++l)
        if (lay.fmt[l].had_d)
            P.had_sh[l] = strata::kernels::hadamard_device_signs(lay.fmt[l].d_signs, (int) lay.fmt[l].n_ff);
}
}  // namespace

bool Prefill::set_stage_helper(Prefill* helper, std::string& err) {
    Impl& m = *impl_;
    m.help_pp.reset();
    if (helper == nullptr || helper == this || !split_help_env()) return true;
    const Impl& h = *helper->impl_;
    if (m.device < 0 || h.device < 0 || h.device == m.device || !mmq_plan().any) return true;
#if defined(STRATA_PF_OWN_ONLY)
    return true;   // (P4-SPLIT: the helper stage computes on MMQ only)
#endif
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = nullptr;   // stream-only: it holds no experts, it streams a share of this stage's
    pp->compact = true;
    pp->p2p = false;      // the mapped host route
    pp->out_pipe = true;
    bool ok;
    {
        const core::OnDevice on(m.device);
        ok = hipEventCreateWithFlags(&pp->ev_in, hipEventDisableTiming) == hipSuccess;
    }
    int prev = 0;
    const bool have_prev = hipGetDevice(&prev) == hipSuccess;
    pp->dev = h.device;
    ok = ok && hipSetDevice(pp->dev) == hipSuccess &&
         hipStreamCreateWithFlags(&pp->s, hipStreamNonBlocking) == hipSuccess &&
         hipStreamCreateWithFlags(&pp->s_out, hipStreamNonBlocking) == hipSuccess &&
         hipStreamCreateWithFlags(&pp->s_cp, hipStreamNonBlocking) == hipSuccess &&
         hipEventCreateWithFlags(&pp->ev_done, hipEventDisableTiming) == hipSuccess;
    for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
        ok = hipEventCreateWithFlags(&pp->ev_grp[i], hipEventDisableTiming) == hipSuccess;
    for (int b = 0; ok && b < 2; ++b) ok = hipEventCreateWithFlags(&pp->ev_dm[b], hipEventDisableTiming) == hipSuccess;
    // the ring's events; its slots are the helper stage's own ring, bound per prompt (bind_stage_helper)
    pp->pcopied.assign((size_t) kSplitHelpRing, nullptr);
    pp->pused.assign((size_t) kSplitHelpRing, nullptr);
    for (int i = 0; ok && i < kSplitHelpRing; ++i)
        ok = hipEventCreateWithFlags(&pp->pcopied[(size_t) i], hipEventDisableTiming) == hipSuccess &&
             hipEventCreateWithFlags(&pp->pused[(size_t) i], hipEventDisableTiming) == hipSuccess;
    if (ok) peer_had_signs(*pp);   // APR: on the helper's device
    if (have_prev) (void) hipSetDevice(prev);
    if (!ok) { err = "prefill: the layer split's prompt help (streams and events)"; return false; }
    helper_ = helper;
    m.help_pp = std::move(pp);
    return true;
}

bool Prefill::bind_stage_helper(int64_t T) {
    Impl& m = *impl_;
    if (!m.help_pp || helper_ == nullptr || m.pp) return false;
    const double frac = split_help_frac(T);
    if (frac <= 0.0 || T < stream_all_min() || m.src == nullptr || m.ring <= STAGE || fused_ring()) return false;
    const strata::kernels::cpu::ExpertLayout& lay = strata::kernels::cpu::expert_layout();
    for (int64_t l = stage_lb_; l < stage_le_; ++l) {
        if (!(mmq_plan().any && mmq_plan().layer[(size_t) l])) return false;   // the peer computes on MMQ only
        if (lay.native && fused::native_supported(lay.fmt[(size_t) l].gu_type, lay.fmt[(size_t) l].d_type)) return false;
    }
    Impl& h = *helper_->impl_;
    if (h.T < T || h.mixed == nullptr || h.Xq == nullptr || h.Hq == nullptr || h.GU == nullptr || h.H == nullptr ||
        h.Dm == nullptr || h.src_dev == nullptr || h.ids_identity == nullptr || h.bounds_dev == nullptr ||
        h.grp_gu == nullptr || h.grp_d == nullptr || !h.mmq_ctx || h.ring <= STAGE)
        return false;
    PeerPrefill& P = *m.help_pp;
    const size_t ids_rows = mmq_ids_rows((size_t) T);
    if (ids_rows == 0) return false;
    if (!P.p2p) {   // grown once to the largest chunk it helped
        auto grow = [](auto*& p, size_t& cap, size_t n) {
            if (cap >= n) return true;
            if (p) cudaFreeHost(p);
            p = nullptr;
            cap = 0;
            if (cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocPortable | cudaHostAllocMapped) != hipSuccess) {
                (void) hipGetLastError();
                p = nullptr;
                return false;
            }
            cap = n;
            return true;
        };
        size_t bounds_cap = P.host_bounds ? PeerPrefill::kHostBounds : 0;
        if (!grow(P.host_x, P.host_x_cap, (size_t) T * N) || !grow(P.host_rows, P.host_rows_cap, (size_t) T * K * N) ||
            !grow(P.host_src, P.host_src_cap, (size_t) T * K) || !grow(P.host_bounds, bounds_cap, PeerPrefill::kHostBounds))
            return false;
    }
    P.T_max = T;
    P.cap_rows = T * K;
    P.G = T;
    P.mixed = h.mixed;
    P.Xq_g = h.Xq;
    P.Hq_g = h.Hq;
    P.GU_g = h.GU;
    P.H_g = h.H;
    P.Dm_b[0] = h.Dm;
    P.Dm_b[1] = h.Dm + (size_t) T * N;
    P.src = h.src_dev;
    P.ident = h.ids_identity;
    P.bounds = h.bounds_dev;
    P.bounds_capacity = bounds_ints(h.g->n_expert);
    P.grp_gu = h.grp_gu;
    P.grp_d = h.grp_d;
    P.run_ctx = h.mmq_ctx.get();
    P.RP = (std::min)(h.ring, kSplitHelpRing);
    P.pstage.assign(h.stage_dev, h.stage_dev + P.RP);
    P.plive.assign((size_t) P.RP, 0);
    P.dm_live[0] = P.dm_live[1] = false;
    P.out_pending = false;
    P.ps_frac = frac;
    const core::OnDevice on(P.dev);
    mmq::iota(P.ident, (int64_t) ids_rows, P.s);
    return true;
}

namespace {
bool peer_layer_i8_ok(int64_t l) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || l < 0 || (size_t) l >= lay.fmt.size()) return false;
    const auto& f = lay.fmt[(size_t) l];
    if (f.tail_off || f.had_gu || f.had_d || f.n_embd != N || f.n_ff != kFF) return false;
    const auto L = strata::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff);
    return L.up_off == f.up_off && L.down_off == f.down_off && L.bytes == f.bytes &&
           strata::kernels::native_expert_i8_prompt(L, (int64_t) 1 << 20);
}
}  // namespace

bool Prefill::set_peer(core::PeerExperts* peer, int64_t cap_rows, std::string& err) {
    Impl& m = *impl_;
    if (peer == nullptr || !peer->valid()) { m.pp.reset(); return true; }
    static std::atomic<int> peer_host_cache{-1};
    const bool host_route_ok = pf_env::cached_bool(peer_host_cache, "STRATA_PF_PEER_HOST", true);
    if (!peer->p2p() && !host_route_ok) { err = "prefill peer: the two GPUs cannot access each other (no P2P)"; return false; }
    const MmqPlan& mp = mmq_plan();
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t n_layers_p = lay.native ? (int64_t) lay.fmt.size() : lay.n_layers;
    bool any_peer_i8 = false, any_peer_layer = false, all_peer_layers = n_layers_p > 0;
    for (int64_t l = 0; l < n_layers_p; ++l) {
        const bool i8_ok = peer_layer_i8_ok(l);
        if (i8_ok) any_peer_i8 = true;
#if defined(STRATA_PF_OWN_ONLY)
        const bool mmq_ok = mp.any && (size_t) l < mp.layer.size() && mp.layer[(size_t) l] != 0 && pf_wmma();
#else
        const bool mmq_ok = mp.any && (size_t) l < mp.layer.size() && mp.layer[(size_t) l] != 0;
#endif
        const bool ok_l = mmq_ok || i8_ok;
        if (ok_l) any_peer_layer = true;
        else all_peer_layers = false;
    }
    if (!any_peer_layer) {
#if defined(STRATA_PF_OWN_ONLY)
        err = "prefill peer: no layer supports peer int8 or WMMA prompt kernels";
#else
        err = "prefill peer: needs the MMQ or int8 prompt path";
#endif
        return false;
    }
    {
        for (const auto& f : lay.fmt)
            if (lay.native && f.tail_off) { err = "prefill peer: not for NVFP4 experts yet"; return false; }
    }
    if (strata::kernels::cpu::hadamard_spec().any()) {
        std::fprintf(stderr, "strata: prefill peer: not used for a Hadamard-folded (APR) pack\n");
        m.pp.reset();
        return true;
    }
    auto pp = std::make_unique<PeerPrefill>();
    pp->peer = peer;
    pp->p2p = peer->p2p();
    pp->T_max = m.T_max;
    pp->cap_rows = std::max<int64_t>(1, std::min<int64_t>(cap_rows, m.T_max * K));
    const int64_t R = pp->cap_rows;
    if (hipEventCreateWithFlags(&pp->ev_in, hipEventDisableTiming) != hipSuccess) { err = "prefill peer: event"; return false; }
    auto cleanup_primary = [&] {
        if (pp->ev_x) { (void) hipEventDestroy(pp->ev_x); pp->ev_x = nullptr; }
        if (pp->x_stream) { (void) hipStreamDestroy(pp->x_stream); pp->x_stream = nullptr; }
        if (pp->ev_in) { (void) hipEventDestroy(pp->ev_in); pp->ev_in = nullptr; }
    };
    if (!pp->p2p) {
        static std::atomic<int> peer_xs_cache{-1};
        if (pf_env::cached_bool(peer_xs_cache, "STRATA_PF_PEER_XSTREAM", true) &&
            (hipStreamCreateWithFlags(&pp->x_stream, hipStreamNonBlocking) != hipSuccess ||
             hipEventCreateWithFlags(&pp->ev_x, hipEventDisableTiming) != hipSuccess)) {
            cleanup_primary();
            err = "prefill peer: copy stream";
            return false;
        }
    }
    int prev = 0;
    const bool have_prev = hipGetDevice(&prev) == hipSuccess;
    const int target_dev = peer->device();
    if (hipSetDevice(target_dev) != hipSuccess) {
        cleanup_primary();
        err = "prefill peer: device select";
        return false;
    }
    pp->dev = target_dev;
    bool ok = hipStreamCreateWithFlags(&pp->s, hipStreamNonBlocking) == hipSuccess &&
              hipEventCreateWithFlags(&pp->ev_done, hipEventDisableTiming) == hipSuccess;
    {
        static std::atomic<int> peer_compact_cache{-1};
        pp->compact = pf_env::cached_bool(peer_compact_cache, "STRATA_PF_PEER_COMPACT", true) || !pp->p2p;
    }
    {
        static std::atomic<int> peer_out_pipe_cache{-1};
        pp->out_pipe = pf_env::cached_bool(peer_out_pipe_cache, "STRATA_PF_PEER_OUT_PIPE", true) || pp->compact;
    }
    if (ok && pp->out_pipe) {
        ok = hipStreamCreateWithFlags(&pp->s_out, hipStreamNonBlocking) == hipSuccess;
        for (int i = 0; ok && i < PeerPrefill::kGrpEv; ++i)
            ok = hipEventCreateWithFlags(&pp->ev_grp[i], hipEventDisableTiming) == hipSuccess;
    }
    auto take = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || hipMalloc(&p, bytes) != hipSuccess) { ok = false; return nullptr; }
        pp->owned.push_back(p);
        return p;
    };
    pp->mixed = (float*) take((size_t) m.T_max * N * 4);
    if (pp->compact) {
        pp->cap_rows = m.T_max * K;
        pp->G = m.T_max;
        const int64_t Gr = pp->G;
#if defined(STRATA_PF_OWN_ONLY)
        const bool need_mmq_peer_bufs = pf_wmma() && mp.any;
#else
        const bool need_mmq_peer_bufs = mp.any;
#endif
        if (need_mmq_peer_bufs) {
            pp->Xq_g = take(std::max<size_t>(mmq::q8_bytes(Gr, N), pf_wmma() ? (size_t) Gr * (size_t) N * sizeof(uint16_t) : (size_t) 0));
            pp->Hq_g = take(mmq::q8_bytes(Gr, kFF));
            pp->H_g = (float*) take((size_t) Gr * kFF * 4);
        }
        if (any_peer_i8) {
            pp->fr_xq = take((size_t) m.T_max * (size_t) (N / 32) * 36);
            pp->i8_rec = (uint8_t*) take(strata::prefill::i8grp::kRecBytes);
        }
        pp->GU_g = (float*) take((size_t) Gr * kFF2 * 4);
        pp->Dm_b[0] = (float*) take((size_t) Gr * N * 4);
        pp->Dm_b[1] = (float*) take((size_t) Gr * N * 4);
        for (int b = 0; b < 2 && ok; ++b) ok = hipEventCreateWithFlags(&pp->ev_dm[b], hipEventDisableTiming) == hipSuccess;
        const char* fs = std::getenv("STRATA_PF_PEER_STREAM");
        const double ps_default = (kPfOwnOnlyBuild && any_peer_i8) ? 0.0 : 0.35;
        const double ps_raw = fs ? pf_env::parse_double(fs, 0.0) : ps_default;
        pp->ps_frac = std::isfinite(ps_raw) ? std::clamp(ps_raw, 0.0, 1.0) : 0.0;
        if (pp->ps_frac > 0.0 && all_peer_layers && m.T_max >= stream_all_min()) {
            pp->RP = 48;
            if (const char* pr = std::getenv("STRATA_PF_PEER_RING"); pr != nullptr) pp->RP = std::clamp(pf_env::parse_int(pr, 48), 1, 256);
            pp->pstage.assign((size_t) pp->RP, nullptr);
            pp->pcopied.assign((size_t) pp->RP, nullptr);
            pp->pused.assign((size_t) pp->RP, nullptr);
            pp->plive.assign((size_t) pp->RP, 0);
            ok = ok && hipStreamCreateWithFlags(&pp->s_cp, hipStreamNonBlocking) == hipSuccess;
            uint8_t* pstage_base = ok ? (uint8_t*) take((size_t) pp->RP * (size_t) MAXBLOB()) : nullptr;
            for (int i = 0; ok && i < pp->RP; ++i) {
                pp->pstage[(size_t) i] = pstage_base + (size_t) i * (size_t) MAXBLOB();
                ok = ok && hipEventCreateWithFlags(&pp->pcopied[(size_t) i], hipEventDisableTiming) == hipSuccess &&
                     hipEventCreateWithFlags(&pp->pused[(size_t) i], hipEventDisableTiming) == hipSuccess;
            }
        } else {
            pp->ps_frac = 0.0;
        }
    } else {
        pp->Xq = take(mmq::q8_bytes(R, N));
        pp->Hq = take(mmq::q8_bytes(R, kFF));
        pp->GU = (float*) take((size_t) R * kFF2 * 4);
        pp->H = (float*) take((size_t) R * kFF * 4);
        pp->Dm = (float*) take((size_t) R * N * 4);
    }
    const int64_t Rt = pp->cap_rows;
    if (!pp->p2p && pp->compact) {
        static std::atomic<int> peer_sums_cache{-1};
        pp->sums = pf_env::cached_bool(peer_sums_cache, "STRATA_PF_PEER_SUMS", true);
    }
    if (pp->sums) {
        static std::atomic<int> peer_f16_cache{-1};
        pp->f16 = pf_env::cached_bool(peer_f16_cache, "STRATA_PF_PEER_F16", true) && N % 8 == 0;
        if (pp->f16) pp->sum16 = (uint16_t*) take((size_t) m.T_max * N * 2);
        static std::atomic<int> peer_gather_cache{-1};
        pp->gather = pf_env::cached_bool(peer_gather_cache, "STRATA_PF_PEER_GATHER", true);
        if (pp->gather) {
            pp->adds_cap = 3 * (size_t) Rt + 2 * NE + 64;
            pp->adds = (int32_t*) take(pp->adds_cap * 4);
            pp->tcur.assign((size_t) m.T_max, 0);
        }
        pp->sum = (float*) take((size_t) m.T_max * N * 4);
        pp->wk = (float*) take((size_t) m.T_max * K * 4);
        pp->pair = (int32_t*) take((size_t) Rt * 4);
    }
    pp->src = (int32_t*) take((size_t) Rt * 4);
    const uint64_t ident_rows = mmq::mmq_ids_table_rows((uint64_t) Rt, (uint64_t) m.T_max);
    if (ident_rows == 0) ok = false;
    pp->ident = (int32_t*) take((size_t) ident_rows * 4);
    pp->bounds_capacity = (size_t) (2 * (NE + NE / MMQ_GROUP + 2));
    pp->bounds = (int32_t*) take(pp->bounds_capacity * sizeof(int32_t));
    if (mp.gu_max > 0) pp->grp_gu = (uint8_t*) take(MMQ_GROUP * mp.gu_max + MMQ_TAIL);
    if (mp.d_max > 0) pp->grp_d = (uint8_t*) take(MMQ_GROUP * mp.d_max + MMQ_TAIL);
    if (ok) {
        pp->ctx = std::make_unique<mmq::Context>();
        pp->run_ctx = pp->ctx.get();
        mmq::iota(pp->ident, (int64_t) ident_rows, pp->s);
        peer_had_signs(*pp);
        ok = hipStreamSynchronize(pp->s) == hipSuccess;
    }
    if (ok && !pp->p2p) {
        auto host = [&](auto*& ptr, size_t& cap, size_t n) {
            if (cudaHostAlloc((void**) &ptr, n * sizeof(*ptr), cudaHostAllocPortable | cudaHostAllocMapped) != hipSuccess) {
                (void) hipGetLastError();
                ptr = nullptr;
                ok = false;
                return;
            }
            cap = n;
        };
        size_t bounds_cap = 0, w_cap = 0, sum_cap = 0, pair_cap = 0;
        size_t x16_cap = 0, sum16_cap = 0;
        if (pp->f16) host(pp->host_x16, x16_cap, (size_t) m.T_max * N);
        else host(pp->host_x, pp->host_x_cap, (size_t) m.T_max * N);
        if (ok && pp->sums) {
            host(pp->host_w, w_cap, (size_t) m.T_max * K);
            if (ok && pp->f16) host(pp->host_sum16, sum16_cap, (size_t) m.T_max * N);
            else if (ok) host(pp->host_sum, sum_cap, (size_t) m.T_max * N);
            if (ok) host(pp->host_pair, pair_cap, (size_t) pp->cap_rows);
            size_t adds_cap = 0;
            if (ok && pp->gather) host(pp->host_adds, adds_cap, pp->adds_cap);
        } else if (ok) {
            host(pp->host_rows, pp->host_rows_cap, (size_t) pp->cap_rows * N);
        }
        if (ok) host(pp->host_src, pp->host_src_cap, (size_t) pp->cap_rows);
        if (ok) host(pp->host_bounds, bounds_cap, PeerPrefill::kHostBounds);
        if (!ok) {
            if (have_prev) (void) hipSetDevice(prev);
            err = "prefill peer: the host route's pinned buffers (" +
                  std::to_string(((size_t) pp->cap_rows * N * 4 + (size_t) m.T_max * N * 4) >> 20) + " MiB) do not fit in RAM";
            return false;
        }
    }
    size_t fb = 0, tb = 0;
    query_vram_free(fb, tb);
    if (have_prev) (void) hipSetDevice(prev);
    if (!ok) { err = "prefill peer: the peer's buffers do not fit (raise --peer-reserve-mib or lower --peer-prefill-rows)"; return false; }
    std::fprintf(stderr, "strata prefill: peer GPU %d computes its experts' rows of each prompt chunk (up to %lld rows per "
                         "layer%s%s); %zu MiB left free on it\n", pp->dev, (long long) pp->cap_rows,
                 pp->p2p ? "" : (pp->sums ? (pp->f16 ? ", no P2P: through mapped host memory in FP16, one weighted sum per token back"
                                                     : ", no P2P: through mapped host memory, one weighted sum per token back")
                                          : ", no P2P: through mapped host memory"),
                 pp->compact ? (pp->ps_frac > 0.0 ? (", compact group buffers, streams " + std::to_string((int) (pp->ps_frac * 100 + 0.5)) +
                                                    "% of the primary's streamed experts through a " + std::to_string(pp->RP) + "-slot ring").c_str()
                                                 : ", compact group buffers") : "", fb >> 20);
    if (strata::kernels::cpu::hadamard_spec().any())
        std::fprintf(stderr, "strata prefill: warning: prompt processing on a P2P peer GPU is not validated end to end "
                             "with Hadamard-folded experts yet\n");
    m.pp = std::move(pp);
    return true;
}

void Prefill::set_pinned_share(double share) { g_pinned_share = share; }
void Prefill::set_ring_override(int slots) { g_ring_override = slots > 0 ? slots : 0; }
void Prefill::set_ring_budget(int slots, int64_t small_max) {
    g_ring_budget = slots > 0 ? slots : 0;
    g_ring_small_max = small_max > 0 ? small_max : 0;
}
double Prefill::pinned_share() { return g_pinned_share; }
int64_t Prefill::stream_all_min_tokens() { return stream_all_min(); }
int64_t Prefill::short_read_default(int64_t base) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (!lay.native || lay.fmt.empty()) return base;
    const bool cls = stream_floor_class_measured();
    bool sm120 = false;
#if defined(CUDART_VERSION) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    {
        int dev = 0, major = 0, minor = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess)
            sm120 = strata::sm120_default(major, minor);
        (void) cudaGetLastError();
    }
#endif
    return strata::prefill::short_read_default(base, cls, cls && layers_all_fused_only(), staged_fo_on(),
                                               trellis_g1151_all_fused() && layers_any_folded(), sm120 && layers_all_fused_only());
}
void Prefill::set_card_expert_share(int64_t resident_slots, int64_t total_pairs, double blob_mb, double link_gbps, int pool_workers) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    cudaDeviceProp prop{};
    const bool got = cached_current_device_properties(prop);
    g_sp_sm = got ? prop.multiProcessorCount : 0;
    g_sp_cc_major = got ? prop.major : 0;
    g_sp_cc_minor = got ? prop.minor : 0;
    g_sp_integrated = got ? prop.integrated != 0 : true;
#endif
    g_sp_blob_mb = blob_mb;
    g_sp_link_gbps = link_gbps;
    g_sp_pool_workers = pool_workers;
    g_sp_total.store(total_pairs, std::memory_order_release);
    g_sp_resident.store(resident_slots, std::memory_order_release);
}

namespace {
double g_pipe = -1.0;       // --prefill-pipe; < 0: not given (STRATA_PREFILL_PIPE, else 0)
double g_pipe_req = -1.0;   // the `pipe=` request key; < 0: none
double pipe_value() {
    if (g_pipe_req >= 0.0) return g_pipe_req;
    if (g_pipe >= 0.0) return g_pipe;
    static std::atomic<double> cached{-1.0};
    double env_val = cached.load(std::memory_order_acquire);
    if (env_val < 0.0) {
        const char* v = std::getenv("STRATA_PREFILL_PIPE");
        env_val = (v != nullptr && v[0] != '\0') ? std::max(0.0, pf_env::parse_double(v, 0.0)) : 0.0;
        cached.store(env_val, std::memory_order_release);
    }
    return env_val;
}
// the smallest chunk the rule picks (STRATA_PREFILL_PIPE_FLOOR, on the 256-token grid, 256..4096; default 512)
int64_t pipe_floor() {
    static std::atomic<int64_t> cached{0};
    int64_t res = cached.load(std::memory_order_acquire);
    if (res <= 0) {
        const char* v = std::getenv("STRATA_PREFILL_PIPE_FLOOR");
        const int64_t x = (v != nullptr && v[0] != '\0') ? pf_env::parse_i64(v, 512) : 512;
        const int64_t clamped = std::clamp<int64_t>(x, 256, 4096);
        res = std::clamp<int64_t>((clamped + 255) / 256 * 256, 256, 4096);
        cached.store(res, std::memory_order_release);
    }
    return res;
}
}  // namespace
void Prefill::set_pipe(double value) { g_pipe = value; }
void Prefill::set_pipe_request(double value) { g_pipe_req = value; }
double Prefill::pipe_setting() { return pipe_value(); }
namespace {
int64_t ratio_tokens(double ratio) { return ratio > 0.0 ? (int64_t) std::llround(std::min(ratio, 1048576.0)) : 0; }
}  // namespace
int64_t Prefill::pipe_key(double value) { return !(value > 0.0) ? -1 : value <= 1.0 ? 0 : ratio_tokens(value); }

int64_t Prefill::pipeline_chunk(int64_t n, int64_t cap, int stages, double ratio) {
    if (stages < 2 || n <= 0 || cap <= 0) return cap;
    const int64_t r = ratio_tokens(ratio), S1 = stages - 1;
    if (r == 0) {
        const int64_t k = (n + cap - 1) / cap;
        const int64_t last = n - (k - 1) * cap;
        if (k <= 1 || last < stream_all_min()) return cap;
        const int64_t per = (n + k - 1) / k;
        return std::min(cap, ((per + 255) / 256) * 256);
    }
    auto cost = [&](int64_t c) {
        const int64_t k = (n + c - 1) / c;
        return k * r + n + S1 * (r + std::min(c, n));
    };
    const int64_t today = std::min(n, cap);
    const int64_t today_cost = cost(today);
    const int64_t k_min = (n + cap - 1) / cap;
    const int64_t lo = pipe_floor();
    const int64_t k_max = ratio > 0.0 ? std::max<int64_t>(k_min, std::min<int64_t>(64, (n + lo - 1) / lo)) : k_min;
    int64_t best = today;
    int64_t best_cost = today_cost;
    for (int64_t k = k_min; k <= k_max; ++k) {
        const int64_t c = std::min(cap, std::max<int64_t>(lo, (((n + k - 1) / k + 255) / 256) * 256));
        const int64_t v = cost(c);
        if (v < best_cost) { best_cost = v; best = c; }
    }
    return (best < today && 100 * best_cost < 97 * today_cost) ? best : cap;
}
int Prefill::stage_count() const {
    int stages = 1;
    for (const Prefill* p = next_; p != nullptr; p = p->next_) ++stages;
    return stages;
}
int64_t Prefill::plan_chunk(int64_t n) const {
    const double pipe = pipe_value();
    const int stages = stage_count();
    if (pipe <= 0.0 || hand_in_ != nullptr || stages < 2) return 0;
    return pipeline_chunk(n, impl_->T, stages, pipe > 1.0 ? pipe : 0.0);
}
void Prefill::force_chunk(int64_t chunk, bool single, bool planned) {
    force_chunk_ = chunk;
    force_single_ = single;
    force_planned_ = planned;
}
void Prefill::log_plan(int64_t n, int64_t chunk, int stages) {
    const double pipe = pipe_value();
    std::fprintf(stderr, "strata prefill: %lld tokens in %lld-token chunks over %d stages (--prefill-pipe %s)\n",
                 (long long) n, (long long) chunk, stages,
                 pipe > 1.0 ? (std::to_string((long long) ratio_tokens(pipe)) + ": b/a").c_str()
                            : "1: today's chunk count, evened out");
}
int64_t Prefill::chain_experts_streamed() const {
    int64_t sum = 0;
    for (const Prefill* p = this; p != nullptr; p = p->next_) sum += p->stats_.experts_streamed;
    return sum;
}

uint64_t Prefill::bytes_needed(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk, bool src, int64_t tail) {
    return bytes_needed_impl(g, ss, chunk, false, src, tail);
}

uint64_t Prefill::bytes_needed_owned(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                      bool src) {
    return bytes_needed_impl(g, ss, chunk, true, src);
}

static uint64_t bytes_needed_raw(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                 bool owned_pages, bool src, int64_t tail) {
    const size_t T = (size_t) chunk;
    bool ok = true;
    Alloc o;
    o.count_only = true;
    if (owned_pages) o.granule = 2ull << 20;
    o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    o.take<uint8_t>(GEMM_WS, ok);
    if (gemm_dequant_side()) o.take<uint16_t>((size_t) GEMM_SCRATCH, ok);
    if (ss.hc_fp16_view_elements) o.take<uint16_t>(ss.hc_fp16_view_elements, ok);
    auto f = [&](size_t n) { o.take<float>(n, ok); };
    if (ring_bytes_on()) {
        f(T * N); f(T * D);
        if (gr_unfused()) f(T * D);
        f(T * HC);
    } else {
        f(T * N); f(T * D); f(T * D);
    }
    const bool hcr = pf_hc_region();
    if (!hcr) { o.take<uint16_t>(T * (D + (hc_pad() ? XN_PAD : 0)), ok); f(T * LR); o.take<uint16_t>(T * LR, ok); f(T * D); }
    f(T * HC); f(T * N); o.take<uint16_t>(T * N, ok); o.take<uint16_t>(T * N, ok);
    if (!emb_reuse_account()) f(T * N);
    const bool f16_io = prompt_f16();
    if (!hcr && bf16x2_hc(f16_io)) { o.take<uint16_t>(T * D, ok); o.take<uint16_t>(T * LR, ok); }
    if (bf16x2(f16_io)) o.take<uint16_t>(T * N, ok);
    o.take<int32_t>(T * strata::kernels::kStepCount, ok);
    strata::kernels::QsaShapes s = core::qsa_shapes(g);
    const int64_t cap = strata::kernels::qsa_selection_width(strata::kernels::kTopkMaxCells, s);
    const int64_t max_blocks = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    const auto score_slab = qsa_score_slab(max_blocks, qsa_selection_rows(), compact_score_slab(max_blocks, s));
    if (!score_slab.cells) return 1ull << 50;
    o.take<uint8_t>((size_t) std::max({gdn_set_bytes(T), qsa_set_bytes(T, cap, score_slab.cells, 32, s),
                                       moe_set_bytes(T, g.n_expert, fused_layout(T, src), tail),
                                       hcr ? hc_set_bytes(T, f16_io) : (uint64_t) 0}), ok);
    if (fp16_bufs(mmq_plan())) {
        for (int i = 0; i < DQ; ++i) { o.take<uint16_t>(kFF2 * kEmbd, ok); o.take<uint16_t>(kEmbd * kFF, ok); }
    }
    if (mmq_plan().any) {
        const MmqPlan& mp = mmq_plan();
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        o.take<int32_t>(ids_rows, ok);
        o.take<int32_t>(bounds_ints(g.n_expert), ok);
        o.take<uint8_t>(MMQ_GROUP * mp.gu_max + MMQ_TAIL, ok);
        o.take<uint8_t>(MMQ_GROUP * mp.d_max + MMQ_TAIL, ok);
        if (ws::mode() != 0) {
            o.take<int64_t>((size_t) g.n_expert, ok);
            o.take<int32_t>(4 * ws::max_chunks((int64_t) T * K, g.n_expert), ok);
        }
    } else if (i8_wants_identity()) {
        const size_t ids_rows = mmq_ids_rows(T);
        if (ids_rows == 0) ok = false;
        o.take<int32_t>(ids_rows, ok);
    }
    if (src) {
        if (owned_pages) {
            if (stage_slots(T) > 0) o.take<uint8_t>((size_t) stage_slots(T) * (size_t) MAXBLOB(), ok);
        } else {
            for (int i = 0; i < stage_slots(T); ++i) o.take<uint8_t>((size_t) MAXBLOB(), ok);
        }
    }
    if (ss.ple.ready()) {
        f(T * N);
        f((size_t) strata::kernels::NG_HC_DIM);
    }
    strata::kernels::KvHostPools stage;
    take_stage(o, ss, s, stage, paged_kv_on(g, ss, s), T, ok);
    return o.used + (8u << 20);
}

uint64_t Prefill::bytes_needed_impl(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                    bool owned_pages, bool src, int64_t tail) {
    const uint64_t need = bytes_needed_raw(g, ss, chunk, owned_pages, src, tail);
    const uint64_t cap = pf_vram_cap_bytes();
    if (cap > 0 && chunk > 256 && need > cap) return 1ull << 50;
    return need;
}

uint64_t Prefill::bytes_needed_no_ring(const core::ModelGeometry& g, const core::SessionState& ss, int64_t chunk,
                                        bool src) {
    const uint64_t raw = bytes_needed_raw(g, ss, chunk, false, src, -1);
    const uint64_t ring = src ? (uint64_t) stage_slots((size_t) chunk) * (uint64_t) MAXBLOB() : 0ull;
    return raw > ring ? raw - ring : 0;
}

int64_t Prefill::ring_default_slots() {
    const int r = g_pinned_share >= 0.9 ? (fused_ring() ? 1024 : 384) : 96;
    int64_t res = (int64_t) std::min(r, ring_cap());
    if (const int vcap = pf_vram_cap_ring_slots(); vcap > 0 && res > vcap) res = vcap;
    return res;
}

int64_t Prefill::ring_cap_for(int64_t old_chunk) {
    constexpr int64_t kKeepRingChunk = 6144;
    return old_chunk >= kKeepRingChunk ? ring_default_slots() : ring_max_slots();
}

int64_t Prefill::ring_max_slots() {
    int64_t res = g_pinned_share >= 0.9 ? (int64_t) ring_budget_slots() : (int64_t) std::min(96, ring_cap());
    if (const int vcap = pf_vram_cap_ring_slots(); vcap > 0 && res > vcap) res = vcap;
    return res;
}

int64_t Prefill::ring_slots_for(int64_t chunk) { return ring_slots((size_t) chunk); }
void Prefill::set_cpu_pool(kernels::cpu::ExpertPool* pool) { cpu_pool_ = pool; }

void Prefill::arm_cpu_share(bool applies, bool by_default) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0 && !g_share_default) {
        g_share_default = true;
        if (switch_point_on() && g_sp_resident.load(std::memory_order_acquire) >= 0 && strata::prefill::switch_point::card_known(sp_card())) {
            const int64_t lim = strata::prefill::switch_point::share_limit_for(strata::prefill::switch_point::floor_for_card(
                g_sp_resident.load(std::memory_order_acquire), g_sp_total.load(std::memory_order_acquire), sp_card()));
            if (lim > 0) g_share_limit_arch = lim;
        }
        if (g_share_limit_arch == 0 && link_rule_on()) {
            strata::prefill::share_rules::LinkRuleIn in;
            in.link_gbps = g_sp_link_gbps; in.pool_workers = g_sp_pool_workers;
            in.resident = g_sp_resident.load(std::memory_order_acquire); in.total = g_sp_total.load(std::memory_order_acquire); in.blob_mb = g_sp_blob_mb;
            const auto r = strata::prefill::share_rules::link_rule(in);
            if (r.arm) {
                g_share_limit_arch = r.limit;
                g_share_nt_arch = r.nt;
                std::fprintf(stderr, "prefill: CPU share rule: the card's link reads %.1f GB/s and %lld of %lld experts are not on it (%.1f GB, a stream floor of %.0f ms), %d pool workers: chunks up to %lld tokens take the share, "
                                     "experts of up to %d tokens go to the CPU. STRATA_PREFILL_CPU_SHARE_AUTO=0 keeps 3,072 and 8; STRATA_PREFILL_CPU_SHARE_MAX / _NT set them by hand.\n",
                             in.link_gbps, (long long) (in.total - in.resident), (long long) in.total, (double) (in.total - in.resident) * in.blob_mb / 1000.0, r.floor_ms,
                             in.pool_workers, (long long) r.limit, std::max<int>(r.nt, (int) strata::kernels::cpu::MAXT));
            }
        }
        std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks up to %lld tokens (the idle CPU "
                             "takes some of the experts the GPU would stream; answers can differ slightly from 0.1.40.3, "
                             "mean KL ~0.004 below 1024 tokens, ~0.011 at 1-3K). STRATA_PREFILL_CPU_SHARE=0 turns it off, "
                             "STRATA_PREFILL_CPU_SHARE_MAX=1024 keeps the old limit.\n", (long long) cpu_share_max());
    }
#elif defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (applies && by_default && cpu_share_explicit() == -2.0 && !g_share_default) {
        hipDeviceProp_t prop{};
        if (cached_current_device_properties(prop)) {
            if (strata::core::gfx12_prefill_share_default(prop.gcnArchName)) {
                g_share_default = true;
                g_share_limit_arch = strata::prefill::share_rules::gfx12_share_limit(fused::gfx12_iq2s_default());
                std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks up to %lld tokens on this gfx12 card (the idle CPU "
                                     "takes some of the experts the GPU would stream; answers can differ slightly: first-token KL ~0.02 at 1K tokens, "
                                     "prompts of 500-1,000 tokens +18..+31%%, 2K and up unchanged). STRATA_PREFILL_CPU_SHARE=0 or STRATA_GFX12_DEFAULTS=0 turns it off, "
                                     "STRATA_PREFILL_CPU_SHARE_MAX=1024 keeps a 1,024 limit.\n", (long long) cpu_share_max());
            } else if (!prop.integrated && strata::core::gfx11_prefill_share_default(prop.gcnArchName)) {
                g_share_default = true;
                g_share_limit_arch = strata::prefill::share_rules::default_share_limit();
                std::fprintf(stderr, "prefill: the CPU share is ON by default for prompt chunks up to %lld tokens on this gfx11 card (the idle CPU "
                                     "takes some of the experts the GPU would stream; answers can differ slightly: first-token KL ~0.01-0.02 below 3K tokens). "
                                     "STRATA_PREFILL_CPU_SHARE=0 or STRATA_GFX11_DEFAULTS=0 turns it off, "
                                     "STRATA_PREFILL_CPU_SHARE_MAX=1024 keeps a 1,024 limit.\n", (long long) cpu_share_max());
            }
        }
    }
#else
    (void) by_default;
#endif
    if (applies && cpu_share_on()) g_stream_min_share = cpu_share_max();
#if defined(STRATA_PF_OWN_ONLY)
    {
        std::lock_guard<std::mutex> lk(g_own_line_mu);
        g_own_line.mark_ready();
    }
    own_only_line_flush();
#endif
}

bool Prefill::arm_cpu_share_split(bool applies, double floor_ms, int pool_workers, bool all_cc120) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (!applies || cpu_share_explicit() != -2.0 || g_share_default) return false;
    if (!strata::prefill::share_rules::link_rule_enabled(true, true, true, all_cc120 ? 12 : 0, 0, link_rule_env())) return false;
    const auto r = strata::prefill::share_rules::link_rule_floor(floor_ms, pool_workers);
    if (!r.arm || r.limit <= strata::prefill::share_rules::kShareLimitNew) return false;
    g_share_default = true;
    g_share_limit_arch = r.limit;
    g_share_nt_arch = r.nt;
    std::fprintf(stderr, "prefill: CPU share rule on a layer split: the stages' links need %.0f ms to stream the experts the cards do not hold, %d pool workers: the CPU share is ON by default for chunks up to %lld tokens, "
                         "experts of up to %d tokens go to the CPU. STRATA_PREFILL_CPU_SHARE_AUTO=0 keeps the share off on a split; STRATA_PREFILL_CPU_SHARE=0 turns it off.\n",
                 floor_ms, pool_workers, (long long) r.limit, std::max<int>(r.nt, (int) strata::kernels::cpu::MAXT));
    return true;
#else
    (void) applies; (void) floor_ms; (void) pool_workers; (void) all_cc120;
    return false;
#endif
}

void Prefill::disarm_default_cpu_share() {
    if (!g_share_default) return;
    g_share_default = false;
    g_share_limit_arch = 0;
    g_share_nt_arch = 0;
    if (cpu_share_explicit() == -2.0) g_stream_min_share = 0;
}

void Prefill::set_share_blocked(bool blocked) { g_share_blocked.store(blocked, std::memory_order_release); }

void Prefill::fix_cpu_share(double share) { g_share_fixed = share >= 0.0 ? std::clamp(share, 0.0, 1.0) : -1.0; }

bool Prefill::cpu_share_balancing() { return cpu_share_env() < 0.0; }
bool Prefill::ring_bytes_enabled() { return ring_bytes_on(); }
size_t Prefill::slot_guard_bytes() { return mmq::direct_slot_guard(); }

bool Prefill::nibble_prompt_check(std::string& why) {
    const auto& lay = strata::kernels::cpu::expert_layout();
    if (mmq::direct_mode() != 0) {
        why = "STRATA_MMQ_DIRECT (the prompt MMQ would read the 4-bit slots in place)";
        return false;
    }
    for (int64_t l = 0; lay.native && l < (int64_t) lay.fmt.size(); ++l) {
        if (!core::nibble::layer(l).on) continue;
        const auto& f = lay.fmt[(size_t) l];
        const char* w = !mmq_plan().any || (size_t) l >= mmq_plan().layer.size() || !mmq_plan().layer[(size_t) l]
                            ? "no prompt MMQ for it (the FP16 path dequantizes GGUF blocks)"
                        : mmq_plan().wmma_only[(size_t) l] ? "the WMMA tiles read GGUF blocks"
                        : fused::native_supported(f.gu_type, f.d_type) ? "the fused prompt kernels read GGUF blocks"
                        : mmq::matrix_bytes(f.gu_type, kFF2, N) != (size_t) core::nibble::kRows * f.gu_row ||
                                  mmq::matrix_bytes(f.d_type, N, kFF) != f.bytes - f.down_off
                            ? "MMQ's matrices are not the blob's [gate | up] and down"
                            : nullptr;
        if (w != nullptr) {
            why = "layer " + std::to_string(l) + ": " + w;
            return false;
        }
    }
    return true;
}

#if defined(STRATA_PREFILL_HIP_CUDA_SHIM)
#undef STRATA_PREFILL_HIP_CUDA_SHIM
#undef hipError_t
#undef hipSuccess
#undef hipStream_t
#undef hipEvent_t
#undef hipDeviceProp_t
#undef hipStreamNonBlocking
#undef hipEventDisableTiming
#undef hipHostMallocDefault
#undef hipHostMallocMapped
#undef hipHostMallocPortable
#undef hipMemcpyHostToDevice
#undef hipMemcpyDeviceToHost
#undef hipMemcpyDeviceToDevice
#undef hipDeviceSynchronize
#undef hipGetLastError
#undef hipGetErrorString
#undef hipGetDevice
#undef hipGetDeviceCount
#undef hipSetDevice
#undef hipMalloc
#undef hipFree
#undef hipHostMalloc
#undef hipHostFree
#undef hipHostGetDevicePointer
#undef hipMemcpyAsync
#undef hipMemsetAsync
#undef hipStreamCreateWithFlags
#undef hipStreamSynchronize
#undef hipStreamDestroy
#undef hipStreamWaitEvent
#undef hipEventCreateWithFlags
#undef hipEventRecord
#undef hipEventDestroy
#endif
