// Modular fragment of src/prefill/moe_fused_iq.cu: format coverage, env switches, staging guard, and launch dispatch (HIP gfx1101 + CUDA).
// Opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (KL-gated).
bool kq_on() {
    const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        if (v != nullptr && v[0] != '\0') return v[0] == '1';
#if defined(__HIPCC__) && defined(_WIN32)
        const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
        if (off != nullptr && off[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess)
            return strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        cudaGetLastError();
#endif
        return false;
    }();
    return on;
}

// STRATA_PF_F16=1 (gfx1101): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's).
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0; }

#if defined(__HIPCC__)
bool tq_hip_requested();
bool tq_hip_device(const DevInfo& d);
bool q8gu_hip_requested();
bool q6k_hip_requested();
#endif

bool gu_covered(int t) {
    if (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS) return true;
    const DevInfo& d = dev_info();
    return false
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && (d.t75 || d.q2n))
           || ((t == T_Q4_K || t == T_Q5_K) && d.kq)
           || (t == T_Q8_0 && d.q8gu)
           || (t == T_Q6_K && d.q6k)
           || ((t == T_TQK6 || t == T_TQ2_T) && d.tq)
           || (t == T_NVFP4 && d.nvfp4)
#endif
#if defined(__HIPCC__)
           || (t == T_Q2_0 && d.w12)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())
           || ((t == T_TQK6 || t == T_TQ2_T) && tq_hip_device(d))
           || (t == T_Q8_0 && d.w12 && q8gu_hip_requested())
           || (t == T_Q6_K && d.w12 && q6k_hip_requested())
           || ((t == T_NVFP4 || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K) &&
               d.g11_wmma && !d.w12 && h11p_wanted())
#endif
        ;
}

bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0) && kq_on())
#endif
        ;
}

// Q8_0 down on gfx1101 (RX 7800 XT) takes the F16 matrix-core kernel by default (STRATA_GFX11_DEFAULTS=0 or STRATA_PF_Q8D_F16=0 turns it off).
#if defined(__HIPCC__)
static bool pf_disp_gfx11_defaults_off() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_GFX11_DEFAULTS");
        return v != nullptr && v[0] == '0';
    }();
    return off;
}
#endif

bool q8d_f16_default(const DevInfo& d) {
#if defined(__HIPCC__)
    if (d.w12 || !(d.g1151 || d.g11)) return false;
    if (d.g11 && pf_disp_gfx11_defaults_off()) return false;
    static const bool off = [] {
        const char* v = std::getenv("STRATA_PF_Q8D_F16");
        return v != nullptr && v[0] == '0';
    }();
    return !off;
#else
    (void) d;
    return false;
#endif
}

// Q5_0 down on gfx1101 (RX 7800 XT): enabled by default unless STRATA_PF_FUSED_Q50=0 or STRATA_GFX11_DEFAULTS=0.
bool q50_on(const DevInfo& d) {
#if defined(__HIPCC__)
    if (!d.w12 && !d.g1151 && !d.g11) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q50");
        return (v == nullptr || v[0] == '\0') ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    if (env >= 0) return env == 1;
    if (d.w12) return strata::core::kGfx12PromptDefaultsOn;
    if (d.g11) return !pf_disp_gfx11_defaults_off();
    return false;
#else
    (void) d;
    return false;
#endif
}

#if defined(__HIPCC__)
bool q8d_hip_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q8D");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool tq_hip_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TQ");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

static int tq_g1151_switch() {
    static const int sw = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G1151"));
    return sw;
}
static bool tq_g1151_defaults_off() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_GFX1151_DEFAULTS");
        return v != nullptr && v[0] == '0';
    }();
    return off;
}
#if defined(_WIN32)
constexpr bool kTqWin = true;
#else
constexpr bool kTqWin = false;
#endif

static int tq_g11_switch() {
    static const int sw = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G11"));
    return sw;
}
static bool tq_g11_with(const DevInfo& d, bool tq_req) {
    if (!d.g11 && !d.g1103) return false;
    const int g11_sw = tq_g11_switch();
    return strata::prefill::fused_tq_hip::g11_on(d.g11, tq_req, g11_sw, strata::prefill::fused_tq_hip::kG11DefaultOn) ||
           strata::prefill::fused_tq_hip::g1103_on(d.g1103, tq_req, g11_sw);
}
bool tq_hip_device(const DevInfo& d) {
    const bool tq_req = tq_hip_requested();
    return strata::prefill::fused_tq_hip::device_on(d.w12, d.g1151, kTqWin, tq_req, tq_g1151_switch(), tq_g1151_defaults_off(),
                                                   strata::prefill::fused_tq_hip::kG1151DefaultOn) || tq_g11_with(d, tq_req);
}
static bool tq_hip_pair(const DevInfo& d, bool gyro_s, bool gyro_m) {
    const bool tq_req = tq_hip_requested();
    return strata::prefill::fused_tq_hip::pair_on(d.w12, d.g1151, kTqWin, tq_req, tq_g1151_switch(), tq_g1151_defaults_off(),
                                                 strata::prefill::fused_tq_hip::kG1151DefaultOn, gyro_s, gyro_m) ||
           ((gyro_s || gyro_m) && tq_g11_with(d, tq_req));
}

bool q8gu_hip_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q8GU");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool q6k_hip_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q6K");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

bool h11p_w2_on() {
    return strata::prefill::h11p_w2::w2_env_enabled();
}
#endif

bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q5_0) return d.w12 ? q50_on(d) : q50_on(d) && f16::requested();
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d))) return true;
    if (t == T_Q8_0 && d.w12 && (q8d_hip_requested() || q8gu_hip_requested() || q6k_hip_requested())) return true;
    if (t == T_TQK7 || t == T_TQ2_T) return tq_hip_device(d);
    if (t == T_NVFP4) return d.g11_wmma && !d.w12 && h11p_wanted();
    if constexpr (D_ROWS_K % 256 == 0) {
        if (d.g11_wmma && !d.w12 &&
            (t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS ||
             t == T_IQ3_S || t == T_IQ4_XS || t == T_Q4_K || t == T_Q5_K)) {
            const char* v = std::getenv("STRATA_PF_MOE_FUSED_DEQUANT");
            if (v != nullptr && v[0] == '1') return true;
        }
    }
#else
    if (t == T_Q5_0) return d.q50;
    if (t == T_Q5_1) return d.kq;
    if (t == T_TQK7 || t == T_TQ2_T) return d.tq;
    if (t == T_NVFP4) return d.nvfp4;
    if (t == T_Q8_0) return d.kq8 || d.q8d || d.q8gu || d.q6k;
#endif
    (void) d;
    return d_covered(t);
}

#if !defined(__HIPCC__)
bool t75_pair_ok(const DevInfo& d, int gu_type, int d_type) {
    if (gu_type == T_Q2_0) return d_type == T_Q2_0;
    if (gu_type == T_Q4_K || gu_type == T_Q5_K) return d.kq && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8));
    if (gu_type == T_Q6_K) return d.q6k && d_type == T_Q8_0;
    if (gu_type == T_Q8_0) return d.q8gu && d_type == T_Q8_0;
    if (t75_bit(gu_type, true) == 0 || (d.t75_set & t75_bit(gu_type, true)) == 0) return false;
    return d_type == T_Q2_0 || (d_type == T_Q8_0 && d.q8d) || (t75_bit(d_type, false) != 0 && (d.t75_set & t75_bit(d_type, false)) != 0);
}

int t75_ww(const DevInfo& d, const NativeGeom& g, int ww) {
    if (ww != 4) return ww;
    const bool gu4 = g.gu_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.gu_type, true)) != 0;
    const bool d4 = g.d_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.d_type, false)) != 0;
    return gu4 && d4 ? 4 : 2;
}
#endif
#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }
#endif

template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
}

template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
#if STRATA_PF_WIDE_PARAMS
#if !defined(__HIPCC__)
    if (ws)
        native_ws_kernel<T, GU><<<grid, WS_THREADS, ws_smem_bytes(T), s>>>(b, g, tb, a, src, o, dm);
    else if (f16c_requested())
        native_kernel<T, GU, 2, 256, true><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, true, GU), s>>>(b, g, tb, a, src, o, dm);
    else
#else
    (void) ws;
#endif
    native_kernel<T, GU, 2, 256><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU), s>>>(b, g, tb, a, src, o, dm);
#else
    (void) ws; (void) grid; (void) b; (void) g; (void) tb; (void) a; (void) src; (void) o; (void) dm; (void) s;
#endif
}

#if !defined(__HIPCC__)
std::mutex g_staged_mu;
std::atomic<bool> g_staged_trusted{false};
strata::prefill::fused_tile::StagedGuard g_staged_guard;
int g_staged_fallbacks = 0;

bool staged_blobs_ok(const Batch& b, const NativeGeom& g) {
    if (g_staged_trusted.load(std::memory_order_acquire)) return true;
    namespace ft = strata::prefill::fused_tile;
    {
        std::lock_guard<std::mutex> lk(g_staged_mu);
        const ft::StagedGuard::Step st = g_staged_guard.next();
        if (st == ft::StagedGuard::Step::kTrust) {
            g_staged_trusted.store(true, std::memory_order_release);
            return true;
        }
        if (st == ft::StagedGuard::Step::kUnstaged) { ++g_staged_fallbacks; return false; }
    }
    char why[256];
    why[0] = 0;
    bool ok = ft::staged_geometry_ok(g.gu_row, g.d_row, g.up_off, g.down_off);
    if (!ok) {
        std::snprintf(why, sizeof why, "rows and offsets must be 2-byte aligned (gu_row %zu d_row %zu up_off %zu down_off %zu)", g.gu_row, g.d_row, g.up_off, g.down_off);
    } else {
        for (int e = b.e0; e < b.e1; ++e) {
            const uint8_t* p = b.blob[e - b.e0];
            cudaPointerAttributes pa{};
            ft::BlobMem m = ft::BlobMem::kUnknown;
            if (cudaPointerGetAttributes(&pa, p) != cudaSuccess) cudaGetLastError();
            else m = pa.type == cudaMemoryTypeDevice ? ft::BlobMem::kDevice : pa.type == cudaMemoryTypeManaged ? ft::BlobMem::kManaged : pa.type == cudaMemoryTypeHost ? ft::BlobMem::kHost : ft::BlobMem::kUnregistered;
            if (!ft::staged_blob_ok(m, reinterpret_cast<uintptr_t>(p))) {
                std::snprintf(why, sizeof why, "expert blobs must be in device memory at 2-byte aligned addresses (expert %d: %p, memory type %d)", e, (const void*) p, (int) pa.type);
                ok = false;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_staged_mu);
    if (g_staged_guard.report(ok))
        std::fprintf(stderr, "prefill fused experts (native): %s; this launch and every later one in this process take the unstaged kernel (same results, slower)\n", why);
    if (!ok) ++g_staged_fallbacks;
    return ok;
}
#endif

// STRATA_PF_FUSED_TILE=64|128 forces work item width (4 / 2), 0 when unset.
int forced_ww() {
    const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = iq_parse_env_int(v, 0);
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    return forced;
}

int pick_ww(int64_t n, int n_expert, bool staged, bool wide, int kq) {
    const int forced = forced_ww();
    if (forced) return forced;
    const DevInfo& d = dev_info();
    const strata::prefill::fused_tile::Pick pk = strata::prefill::fused_tile::pick({d.s120, d.s121, d.sms, d.s86}, n, n_expert, staged, wide, kq);
    using strata::prefill::fused_tile::Why;
    if (pk.why != Why::kBand) {
        const bool dbg = [] { const char* v = std::getenv("STRATA_PF_TILE_DEBUG"); return v != nullptr && v[0] == '1'; }();
        if (dbg) {
            const double avg = (double) n / std::max(n_expert, 1);
            const char* cls = pk.why == Why::kS121 ? "s121" : pk.why == Why::kS120Small ? "s120 small" : pk.why == Why::kStaged ? "staged" : pk.why == Why::kS86Wide ? "s86 wide" : pk.why == Why::kS86Kq ? "s86 kq" : pk.why == Why::kS120Kq ? "s120 kq" : "s120";
            std::fprintf(stderr, "strata: fused tile: rows %lld experts %d avg %.1f %s yes -> ww %d\n", (long long) n, n_expert, avg, cls, pk.ww);
        }
    }
    return pk.ww;
}

int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
#if !defined(__HIPCC__)
    {
        const DevInfo& dv = dev_info();
        if (dv.t75) {
            const int f = forced_ww();
            return t75_ww(dv, g, f != 0 ? f : strata::prefill::fused_tile::t75_pick(n, n_expert, g.gu_type == T_Q2_0));
        }
    }
    if ((staged || sw_on(g.d_type, false)) && !staged_blobs_ok(b, g)) return strata::prefill::fused_tile::kUnstagedWw;
#else
    (void) b;
    (void) g;
#endif
    return pick_ww(n, n_expert, staged, wide, kq);
}
