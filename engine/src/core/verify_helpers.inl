// Split from verify.cpp: anonymous-namespace helpers, env flags, and stream policies.
namespace {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
const bool g_dbg = ::strata::platform::env_flag("STRATA_VERIFY_DEBUG");
inline int verify_helper_parse_int(const char* raw, int default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(raw, &end, 10);
    if (end == raw || errno == ERANGE) return default_val;
    if (v < -2147483647L - 1L) return -2147483647 - 1;
    if (v > 2147483647L) return 2147483647;
    return static_cast<int>(v);
}
inline int64_t verify_helper_parse_i64(const char* raw, int64_t default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(raw, &end, 10);
    if (end == raw || errno == ERANGE) return default_val;
    return static_cast<int64_t>(v);
}
inline float verify_helper_parse_float(const char* raw, float default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || errno == ERANGE || !std::isfinite(v)) return default_val;
    return v;
}
inline double verify_helper_parse_double(const char* raw, double default_val) noexcept {
    if (raw == nullptr || raw[0] == '\0') return default_val;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(raw, &end);
    if (end == raw || errno == ERANGE || !std::isfinite(v)) return default_val;
    return v;
}
inline cudaError_t verify_helper_sync_stream(cudaStream_t cs) noexcept {
    const cudaError_t q = cudaStreamQuery(cs);
    const cudaError_t se = (q == cudaErrorNotReady) ? cudaStreamSynchronize(cs) : q;
    if (se != cudaSuccess) (void) cudaGetLastError();
    return se;
}
inline bool env_is_one(const char* name) { const char* v = std::getenv(name); return v != nullptr && v[0] == '1'; }
inline bool env_default_on(const char* name) { return ::strata::platform::env_bool(name, true); }
inline int env_opt_bool(const char* name) {
    if (!::strata::platform::env_flag(name)) return -1;
    return ::strata::platform::parse_env_int(name, 0) != 0 ? 1 : 0;
}
inline std::chrono::seconds verify_timeout_s() {
    static const std::chrono::seconds kCached = []() {
        constexpr int kDefSec = 30;   // #5718: ROCm/Linux memory-pressure reclaim can delay a layer past 20 s
        const int s = ::strata::platform::parse_env_int("STRATA_VERIFY_TIMEOUT_S", kDefSec);
        return std::chrono::seconds(s > 0 ? s : kDefSec);
    }();
    return kCached;
}
inline bool verify_strict_fence() {
    return ::strata::platform::env_bool("STRATA_VERIFY_STRICT_FENCE", false);
}
inline void verify_publish_store_fence(bool strict_fence) {
#if defined(__x86_64__) || defined(_M_X64)
    if (strict_fence) std::atomic_thread_fence(std::memory_order_seq_cst);
    else std::atomic_thread_fence(std::memory_order_release);
    strata_store_fence();
#else
    (void) strict_fence;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    strata_store_fence();
#endif
}
inline void verify_write_doorbell(volatile uint32_t* flag, uint32_t val) {
    *flag = val;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
    strata_store_fence();
#endif
}
#if defined(STRATA_USE_HIP)
inline bool device_is_gfx12() {
    static strata::core::PerDeviceFlag<> gfx12_dev;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return gfx12_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
    });
}
#endif
inline bool g_lfuse() { return env_is_one("STRATA_LFUSE"); }
// STRATA_ROUTE_RESIDENT=<margin logits> (+ STRATA_ROUTE_RESIDENT_RANKS=lo-hi, default 6-9): residency-biased routing.
struct RouteResidentCfg;
RouteResidentCfg& route_resident_cfg();
struct RouteResidentCfg {
    float margin = 0.0f;
    int lo = 6, hi = 9;
    RouteResidentCfg() {
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT")) margin = verify_helper_parse_float(v, 0.0f);
        if (const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS")) {
            int parsed_lo = lo, parsed_hi = hi;
            if (std::sscanf(v, "%d-%d", &parsed_lo, &parsed_hi) == 2 && parsed_lo <= parsed_hi) {
                lo = parsed_lo;
                hi = parsed_hi;
            }
        }
#if defined(STRATA_USE_HIP)
        // Share the existing per-device telemetry storage only, not the
        // Flash-Next policy. The Swift rank labels are one-based.
        if (kCompiledGeometry.n_expert == 256 && kCompiledGeometry.n_expert_used == 8) {
            const float swift = SwiftResident::parse(std::getenv("STRATA_SWIFT_RESIDENT_MARGIN"));
            if (swift > 0.f) { margin = swift; lo = 7; hi = 8; }
        }
#endif
    }
    // #1578: one counter block per GPU.  A layer split inits a verifier per stage; a block allocated on whichever device
    // was current at the first init is unreachable from the other stage's kernels without P2P (illegal memory access).
    // The Verifier asks for its device's block in init (outside graph capture) and keeps the pointer: a launch never
    // picks the block by the host thread's current device.  nullptr (the allocation failed): the kernel runs without counters.
    std::mutex mu;
    std::map<int, unsigned long long*> blocks;
    unsigned long long* stats_on(int dev) {
        if (margin <= 0.0f || dev < 0) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        const auto it = blocks.find(dev);
        if (it != blocks.end()) return it->second;
        unsigned long long* p = nullptr;
        {
            const OnDevice on(dev);
            if (cudaMalloc((void**) &p, 8 * sizeof(unsigned long long)) != cudaSuccess ||
                cudaMemsetAsync(p, 0, 8 * sizeof(unsigned long long), nullptr) != cudaSuccess ||
                verify_helper_sync_stream(nullptr) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                p = nullptr;
                std::fprintf(stderr, "route-resident: the counters could not be allocated on GPU %d; it runs without them\n", dev);
            }
        }
        if (p != nullptr && blocks.empty()) {
            std::atexit([] {
                RouteResidentCfg& c = route_resident_cfg();
                std::map<int, unsigned long long*> snap;
                float snap_margin = 0.0f;
                int snap_lo = 0, snap_hi = 0;
                {
                    std::lock_guard<std::mutex> lk(c.mu);
                    snap = c.blocks;
                    snap_margin = c.margin;
                    snap_lo = c.lo;
                    snap_hi = c.hi;
                }
                for (const auto& kv : snap) {
                    if (kv.second == nullptr) continue;
                    unsigned long long h[8] = {};   // (the counter block allocated above: 8 words)
                    if (cudaSetDevice(kv.first) != cudaSuccess ||
                        cudaMemcpyAsync(h, kv.second, sizeof(h), cudaMemcpyDeviceToHost, nullptr) != cudaSuccess ||
                        verify_helper_sync_stream(nullptr) != cudaSuccess) {
                        (void) cudaGetLastError();
                        continue;
                    }
                    char who[32] = "";
                    if (snap.size() > 1) std::snprintf(who, sizeof who, " (GPU %d)", kv.first);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T>8 (prompt reads): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, snap_margin, snap_lo, snap_hi, h[0], h[1], h[0] ? 100.0 * h[1] / h[0] : 0.0, h[2], h[3]);
                    std::fprintf(stderr, "route-resident%s: margin=%g ranks=%d-%d windows T<=8 (decode): tail_nonres=%llu swaps=%llu (%.1f%%) nonres_entries before=%llu after=%llu\n",
                                 who, snap_margin, snap_lo, snap_hi, h[4], h[5], h[4] ? 100.0 * h[5] / h[4] : 0.0, h[6], h[7]);
                }
            });
        }
        blocks[dev] = p;
        return p;
    }
};
RouteResidentCfg& route_resident_cfg() {
    // Shared by all stage threads and still alive when stats_on's atexit handler runs.
    static RouteResidentCfg c;
    return c;
}

// A local class cannot have a member template. Keep allocation and layout in init.
struct MappedBump {
    uint8_t* h = nullptr;
    uint8_t* m = nullptr;
    size_t used = 0;
    bool overflow = false;
    template <typename U> void take(size_t bytes, U*& hp, U*& mp) {
        if (overflow || bytes > (std::numeric_limits<size_t>::max)() - 63u) {
            overflow = true;
            hp = nullptr;
            mp = nullptr;
            return;
        }
        const size_t aligned = (bytes + 63u) & ~size_t(63u);
        if (aligned > (std::numeric_limits<size_t>::max)() - used) {
            overflow = true;
            hp = nullptr;
            mp = nullptr;
            return;
        }
        if (h != nullptr) {
            hp = reinterpret_cast<U*>(h + used);
            mp = reinterpret_cast<U*>(m + used);
        }
        used += aligned;
    }
};

// session_init allocates the full ordinal array but initializes only this stage's range.
bool owns_qsa(const SessionState& s, int64_t qi, int64_t count) {
    return s.qsa_states != nullptr && s.qsa_ord0 >= 0 && qi >= s.qsa_ord0 && qi < count &&
           qi - s.qsa_ord0 < s.qsa_alloc;
}

inline bool g_lfuse_gate() { return env_default_on("STRATA_LFUSE_GATE"); }
inline bool g_lfuse_pair() { return env_default_on("STRATA_LFUSE_PAIR"); }
inline bool g_qdedup() { return strata::core::resolve_fusion_flag("STRATA_VERIFY_QDEDUP", /*fallback_mega_fuse=*/true); }
// S26 STRATA_QFUSE=1: activation q8_1 images written by their producers (the GDN output norm) - the same bytes
// fork F4 (Eddoursul): 2-4 token dense projections read an interleaved copy of the q8_1 activations (bitwise the same
// outputs); STRATA_MMVQ_IL=0 keeps native_mmvq's multi-column kernels
inline bool g_mmvq_il() { return env_default_on("STRATA_MMVQ_IL"); }
// STRATA_SELECT_LONG=1 (opt-in): a window graph past select_long_at() cells takes the long-context QSA select
// (qsa_block_topk_long's multi-CTA top-k through topk_scratch_, qsa_block_scores_long's shuffle-free decode scorer;
// both compute capability 6.x by default, the same ids and score bits).  Each costs ~6 more kernels a call, which only
// a longer context pays back (4x GP100: 0.5 ms a window more at 1K, even at 30K, 4.0-4.7 ms less at 300K), so the
// verifier keeps a second set of window graphs for it.  Off: no scratch, no second graphs.
inline bool select_long_explicit_wide_masks() {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const int mode = strata::kernels::qsa_verify_masks_mode(std::getenv("STRATA_VERIFY_QSA_WIDE_MASKS"));
    if (mode >= 0) return mode == 1 || env_opt_bool("STRATA_AB_DECODE_PROBE") == 1;
    const char* v = std::getenv("STRATA_QSA_WIDE_MASKS");
    return v != nullptr && std::strcmp(v, "1") == 0;
#else
    return false;
#endif
}

inline bool select_long_on() {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    // Preserve explicit wide-masks A/B probe when requested; otherwise honor STRATA_SELECT_LONG=1
    // (default ON on discrete RDNA3 via gfx11_extra.hpp) for bit-exact block_scores_dx + block_topk_multi.
    const bool on = [] {
        const int mode = strata::kernels::qsa_verify_masks_mode(std::getenv("STRATA_VERIFY_QSA_WIDE_MASKS"));
        if (mode >= 0) return mode == 1 || env_opt_bool("STRATA_AB_DECODE_PROBE") == 1;
        const char* wm = std::getenv("STRATA_QSA_WIDE_MASKS");
        if (wm != nullptr && std::strcmp(wm, "1") == 0) return true;
        const char* v = std::getenv("STRATA_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        return strata::kernels::qsa_topk_multi_scratch_ints(1) > 0;
    }();
    return on;
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_LONG");
        if (v == nullptr || v[0] != '1') return false;
        if (strata::kernels::qsa_topk_multi_scratch_ints(1) <= 0) {
            std::fprintf(stderr, "strata verify: STRATA_SELECT_LONG=1 needs the CUDA build with STRATA_EXPERIMENTAL_SM60; "
                                 "ignored\n");
            return false;
        }
        return true;
    }();
    return on;
#endif
}
// STRATA_SELECT_LONG_AT: the threshold in cells (default 65536; 0: always)
inline int64_t select_long_at() {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    if (select_long_explicit_wide_masks()) {
        return verify_helper_parse_i64(std::getenv("STRATA_SELECT_LONG_AT"), (int64_t) 131072);
    }
    return verify_helper_parse_i64(std::getenv("STRATA_SELECT_LONG_AT"), (int64_t) 65536);
#elif defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return (int64_t) 65536;
#else
    const int64_t cached = verify_helper_parse_i64(std::getenv("STRATA_SELECT_LONG_AT"), (int64_t) 65536);
    return cached;
#endif
}
// QSA select variant for a single-slot window with contiguous positions: 2 when every visible cell is below the
// selection width (the identity path needs no indexer query or block scores), 1 for the long-context select,
// else 0. `cap` is qsa_selection_width(kTopkMaxCells, shapes).
inline bool verify_dense_qsa_candidate() {
#if defined(STRATA_USE_HIP) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const bool enabled = env_opt_bool("STRATA_VERIFY_QSA_DENSE") == 1;
    if (!enabled) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static strata::core::PerDeviceFlag<> gfx1101;
    return gfx1101.get(dev, [](int d) {
        cudaDeviceProp p{};
        return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101");
    });
#else
    return false;
#endif
}
inline int verify_select_variant(int64_t pos0, int T, int64_t cap, bool dense_on) {
    if (dense_on && strata::kernels::qsa_dense_contiguous_window(pos0, T, cap)) return 2;
    // Short-circuit on position threshold first so short/medium contexts skip select_long_on() env lookups.
    return (pos0 + T >= select_long_at() && select_long_on()) ? 1 : 0;
}
// STRATA_QFUSE_HC: hyper-connection read writes consumer q8_1 image (opt-in or via STRATA_DECODE_MEGA_FUSE on gfx1101; gfx12 default).
inline bool g_qfuse_hc() {
#if defined(STRATA_USE_HIP)
    const int forced = env_opt_bool("STRATA_QFUSE_HC");
    if (forced >= 0) return forced == 1;
    return strata::core::decode_mega_fuse_enabled() || device_is_gfx12();
#else
    return false;
#endif
}
// STRATA_GRAPH_PRIO=1 (opt-in, CUDA only): the window graph's kernel nodes keep their capturing stream's priority.
[[maybe_unused]] inline bool graph_prio_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    return ::strata::platform::parse_env_int("STRATA_GRAPH_PRIO", 0) != 0;
#endif
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline cudaError_t prio_capture_deps(cudaStream_t s, cudaStreamCaptureStatus* st, const cudaGraphNode_t** deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(s, st, nullptr, nullptr, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaStreamGetCaptureInfo_v3(s, st, nullptr, nullptr, deps, nullptr, n);
#else
    return cudaStreamGetCaptureInfo_v2(s, st, nullptr, nullptr, deps, n);
#endif
}
inline cudaError_t prio_node_deps(cudaGraphNode_t node, cudaGraphNode_t* deps, size_t* n) {
#if CUDART_VERSION >= 13000
    return cudaGraphNodeGetDependencies(node, deps, nullptr, n);
#elif CUDART_VERSION >= 12030
    return cudaGraphNodeGetDependencies_v2(node, deps, nullptr, n);
#else
    return cudaGraphNodeGetDependencies(node, deps, n);
#endif
}
#endif
// STRATA_SIDE_MIXER=1 / =2: mixer branch streams (default 0 on HIP/Metal; 2 on CUDA sm_120 unless STRATA_SM120_PERF=0).
inline int g_side_mixer() {
    const int env = [] {
        const char* v_sm = std::getenv("STRATA_SIDE_MIXER");
        return v_sm != nullptr ? (std::max)(0, (std::min)(2, verify_helper_parse_int(v_sm, 0))) : -1;
    }();
    if (env >= 0) return env;
#if defined(STRATA_USE_HIP) || defined(STRATA_GPU_METAL)
    return 0;
#else
    static std::atomic<int> per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        v = 1 + (ok && strata::sm120_default(maj, mnr) ? 2 : 0);
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v - 1;
#endif
}
// STRATA_ROUTE_PRIOR=lambda: residency-biased routing (read once).
inline float g_route_prior() {
    const float cached = [] {
        const char* const env_s = std::getenv("STRATA_ROUTE_PRIOR");
        return strata::route_prior_resolve(env_s, false, false, 0.0);
    }();
    return cached;
}
// STRATA_ROUTE_WIN=1: non-native router in one launch pair per layer (opt-in on gfx1101).
inline bool route_window_on() {
#if defined(STRATA_HIP_GFX906)
    return env_default_on("STRATA_ROUTE_WIN");
#else
    return env_is_one("STRATA_ROUTE_WIN");
#endif
}
// Route 256-expert top-8 MoE models through the batched native router
// (bf16_gemv_fp32_mmvf_multi + native_router_topk) in verify.cpp.
// Default ON on HIP (gfx1101: -1.2 ms/round, +8.7% to +21.9% decode); opt-out via =0.
inline bool native_router_256_on() {
    const bool on = [] {
        const char* v = std::getenv("STRATA_NATIVE_ROUTER_256");
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
        return v == nullptr || v[0] != '0';
#else
        return v != nullptr && v[0] == '1' && v[1] == '\0';
#endif
    }();
    return on;
}
inline bool g_qfuse() { const bool on = strata::core::resolve_fusion_flag("STRATA_QFUSE", /*fallback_mega_fuse=*/true); return on; }

// Opt-in (default OFF): STRATA_LM_HEAD_LORA_PATH=<path.lhl> (+ STRATA_LM_HEAD_LORA_SCALE=1.0).
// Applies low-rank output.weight LoRA (e.g. LPFchan Rank-37 converted via tools/convert_lmhead_lora.py)
// to head_logits_ from head_mixed_ before sampling. Unset/empty => bit-exact no-op.
struct LmHeadLoraRuntime {
    strata::kernels::lm_head_lora::LmHeadLoraConfig cfg;
    strata::kernels::lm_head_lora::LmHeadLora lora;
    void* d_a = nullptr;
    void* d_b = nullptr;
    float* d_z = nullptr;
    int d_z_cap_t = 0;
    int gpu_device = -1;
    cudaStream_t d_z_stream = nullptr;
    bool gpu_ready = false;
    bool force_cpu = false;
    bool ready = false;
    std::mutex d_z_mu;

    LmHeadLoraRuntime() = default;
    LmHeadLoraRuntime(const LmHeadLoraRuntime&) = delete;
    LmHeadLoraRuntime& operator=(const LmHeadLoraRuntime&) = delete;
    ~LmHeadLoraRuntime() {
        std::lock_guard<std::mutex> lk(d_z_mu);
        if (d_z) { (void) cudaFree(d_z); d_z = nullptr; }
        if (d_b) { (void) cudaFree(d_b); d_b = nullptr; }
        if (d_a) { (void) cudaFree(d_a); d_a = nullptr; }
        d_z_cap_t = 0;
        d_z_stream = nullptr;
        gpu_device = -1;
        gpu_ready = false;
    }
};
inline LmHeadLoraRuntime& lm_head_lora_runtime() {
    struct Holder {
        LmHeadLoraRuntime r;
        Holder() {
            r.cfg = strata::kernels::lm_head_lora::config_from_env();
            if (!r.cfg.enabled) return;
            const char* cpu_env = std::getenv("STRATA_LM_HEAD_LORA_CPU");
            r.force_cpu = (cpu_env != nullptr && cpu_env[0] == '1');
            std::string err;
            if (!r.lora.load_from_file(r.cfg.path, &err)) {
                std::fprintf(stderr, "strata verify: STRATA_LM_HEAD_LORA_PATH='%s' failed to load: %s (disabled)\n",
                             r.cfg.path.c_str(), err.c_str());
                return;
            }
            r.ready = r.lora.is_active() && r.lora.effective_scale(r.cfg.scale) != 0.0f;
            if (r.ready) {
                const auto fp = r.lora.footprint();
                if (!r.force_cpu) {
                    const bool is_f16 = (r.lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16);
                    const size_t a_bytes = is_f16 ? r.lora.a_f16.size() * sizeof(uint16_t)
                                                  : r.lora.a_f32.size() * sizeof(float);
                    const size_t b_bytes = is_f16 ? r.lora.b_f16.size() * sizeof(uint16_t)
                                                  : r.lora.b_f32.size() * sizeof(float);
                    const void* h_a = is_f16 ? (const void*) r.lora.a_f16.data() : (const void*) r.lora.a_f32.data();
                    const void* h_b = is_f16 ? (const void*) r.lora.b_f16.data() : (const void*) r.lora.b_f32.data();
                    int dev = -1;
                    if (a_bytes > 0 && b_bytes > 0 &&
                        cudaGetDevice(&dev) == cudaSuccess && dev >= 0 &&
                        cudaMalloc(&r.d_a, a_bytes) == cudaSuccess &&
                        cudaMalloc(&r.d_b, b_bytes) == cudaSuccess &&
                        cudaMemcpyAsync(r.d_a, h_a, a_bytes, cudaMemcpyHostToDevice, nullptr) == cudaSuccess &&
                        cudaMemcpyAsync(r.d_b, h_b, b_bytes, cudaMemcpyHostToDevice, nullptr) == cudaSuccess &&
                        verify_helper_sync_stream(nullptr) == cudaSuccess) {
                        r.gpu_device = dev;
                        r.gpu_ready = true;
                    } else {
                        if (r.d_a) { cudaFree(r.d_a); r.d_a = nullptr; }
                        if (r.d_b) { cudaFree(r.d_b); r.d_b = nullptr; }
                        (void) cudaGetLastError();
                    }
                }
                std::fprintf(stderr,
                             "strata verify: STRATA_LM_HEAD_LORA_PATH loaded '%s' (rank=%u, n_embd=%u, n_vocab=%u, "
                             "alpha=%g, scale=%g, eff_scale=%g, payload=%.2f MiB, backend=%s)\n",
                             r.cfg.path.c_str(), r.lora.rank, r.lora.n_embd, r.lora.n_vocab,
                             r.lora.alpha, r.cfg.scale, r.lora.effective_scale(r.cfg.scale), fp.payload_mib,
                             r.gpu_ready ? "GPU" : "CPU");
            }
        }
    };
    static Holder holder;
    return holder.r;
}
inline bool lm_head_lora_apply_device(LmHeadLoraRuntime& rt, const float* d_mixed, float* d_logits,
                                      int T, int64_t n_embd, int64_t n_vocab, cudaStream_t cs,
                                      bool& applied, std::string& err) {
    applied = false;
    if (!rt.ready || T <= 0 || n_embd <= 0 || n_vocab <= 0 || rt.lora.rank == 0 ||
        d_mixed == nullptr || d_logits == nullptr) return true;
    if ((int64_t) rt.lora.n_embd != n_embd || (int64_t) rt.lora.n_vocab != n_vocab) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata verify: lm_head_lora dim mismatch (lora %ux%u vs model %lldx%lld); skipped\n",
                         rt.lora.n_embd, rt.lora.n_vocab, (long long) n_embd, (long long) n_vocab);
        }
        return true;
    }
    int cur_dev = -1;
    if (rt.gpu_ready && rt.gpu_device >= 0 && cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev == rt.gpu_device) {
        std::lock_guard<std::mutex> lk(rt.d_z_mu);
        if (rt.d_z_stream != nullptr && rt.d_z_stream != cs) {
            (void) verify_helper_sync_stream(rt.d_z_stream);
        }
        if (T > rt.d_z_cap_t) {
            if (rt.d_z) {
                (void) verify_helper_sync_stream(cs);
                (void) cudaFree(rt.d_z);
                rt.d_z = nullptr;
                rt.d_z_cap_t = 0;
                rt.d_z_stream = nullptr;
            }
            const int cap = (std::max)(T, 16);
            const size_t rank = (size_t) rt.lora.rank;
            if ((size_t) cap > (std::numeric_limits<size_t>::max)() / (rank * sizeof(float))) {
                err = "verify: lm_head_lora GPU scratch size overflow";
                return false;
            }
            if (cudaMalloc(&rt.d_z, (size_t) cap * rank * sizeof(float)) != cudaSuccess) {
                (void) cudaGetLastError();
                err = "verify: lm_head_lora GPU scratch alloc failed";
                return false;
            }
            rt.d_z_cap_t = cap;
        }
        const bool is_f16 = (rt.lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16);
        strata::kernels::lm_head_lora_apply_gpu(
            d_mixed, d_logits, rt.d_a, rt.d_b, rt.d_z, T, (int) rt.lora.rank, (int) n_embd, (int) n_vocab,
            rt.lora.effective_scale(rt.cfg.scale), is_f16, cs);
        rt.d_z_stream = cs;
        applied = true;
        return true;
    }
    if ((size_t) T > (std::numeric_limits<size_t>::max)() / ((size_t) n_embd * sizeof(float)) ||
        (size_t) T > (std::numeric_limits<size_t>::max)() / ((size_t) n_vocab * sizeof(float))) {
        err = "verify: lm_head_lora host buffer size overflow";
        return false;
    }
    const size_t mixed_elems = (size_t) T * (size_t) n_embd;
    const size_t logits_elems = (size_t) T * (size_t) n_vocab;
    if (mixed_elems == 0 || logits_elems == 0) return true;
    thread_local std::vector<float> h_mixed;
    thread_local std::vector<float> h_logits;
    if (h_mixed.size() < mixed_elems) h_mixed.resize(mixed_elems);
    if (h_logits.size() < logits_elems) h_logits.resize(logits_elems);
    if (cudaMemcpyAsync(h_mixed.data(), d_mixed, mixed_elems * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        cudaMemcpyAsync(h_logits.data(), d_logits, logits_elems * sizeof(float), cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
        verify_helper_sync_stream(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: lm_head_lora D2H copy failed";
        return false;
    }
    strata::kernels::lm_head_lora::apply_lm_head_lora_cpu_batch(
        rt.lora, h_mixed.data(), h_logits.data(), (uint32_t) T, rt.cfg.scale);
    if (cudaMemcpyAsync(d_logits, h_logits.data(), logits_elems * sizeof(float), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
        verify_helper_sync_stream(cs) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "verify: lm_head_lora H2D copy failed";
        return false;
    }
    applied = true;
    return true;
}
#define VDBG(...) do { if (g_dbg) { std::fprintf(stderr, "verify dbg: " __VA_ARGS__); std::fflush(stderr); } } while (0)

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    bool overflow = false;
    template <typename T> T* take(uint64_t n) {
        if (overflow || n > ((std::numeric_limits<uint64_t>::max)() - 255ull) / sizeof(T)) {
            overflow = true;
            return nullptr;
        }
        const uint64_t bytes = (n * sizeof(T) + 255ull) & ~255ull;
        if (bytes > (std::numeric_limits<uint64_t>::max)() - used) {
            overflow = true;
            return nullptr;
        }
        T* p = base ? (T*) (base + used) : nullptr;
        used += bytes;
        return p;
    }
};

// #649 (HIP, opt-in A/Bs for the gfx1030 verify timeouts; CUDA never reads them)
//   STRATA_VERIFY_COHERENT=1  the handshake words and rows in explicitly coherent (fine-grained) host memory
//   STRATA_DOORBELL_STORE=1   the GPU stores each step's ring instead of read-modify-writing it over PCIe
bool env_on(const char* name) {
    return ::strata::platform::env_bool(name, false);
}
#if defined(STRATA_USE_HIP)
const bool g_coherent = env_on("STRATA_VERIFY_COHERENT");
const bool g_doorbell_store = env_on("STRATA_DOORBELL_STORE");
#endif
const bool g_trace = env_on("STRATA_VERIFY_TRACE");
// STRATA_LAUNCH_PROBE (STRIX-TDR): process start, and the first windows' launch timing
const Clock::time_point g_proc_t0 = Clock::now();
Clock::time_point probe_proc_t0() { return g_proc_t0; }
const bool g_no_multi_gr = env_on("STRATA_NO_MULTI_GR");   // #783 PR-g: per-token GR reads/writes and generic-T kernels again
const bool g_no_batch_kv = env_on("STRATA_NO_BATCH_KV_STEP");   // #783 PR-d: per-token K/V and indexer appends again
// STRATA_BATCH_SELF_COMMIT=1 (opt-in): a batch window whose rows are each another slot's one token keeps them itself,
// as a one-token window does (record_window): the GDN conv histories and states advance inside the window graph, and
// no commit graph runs after it.  Such a window's commit is unconditional (each slot keeps its one row), and the rest
// of the commit graph only repeats what the window wrote: the indexer tails are put back and appended again from the
// same rows, the PLE histories are put back to the window's own snapshot.
// Read at the first use, not at program start: the engine sets the Windows gfx1151 parallel-request defaults (arch_defaults.cpp) in main(),
// after namespace-scope constants are initialised, so a constant here would never see them.
bool batch_self_commit_on() { return env_on("STRATA_BATCH_SELF_COMMIT"); }
#define g_batch_self_commit (batch_self_commit_on())
// STRATA_QSA_SLOTS=1 (opt-in): in a batch window, a QSA layer's block scores, top-k and attention run as one launch
// each over the window's rows (up to 8 per launch, each row reading its own slot's indexer keys and K/V) instead of
// one call per row; every row is computed by the same kernel with the same arithmetic as its own call.  Not with a
// streamed KV cache (a row's block resolve could evict the blocks an earlier row of the same slot selected).
bool qsa_slots_on() { return env_on("STRATA_QSA_SLOTS"); }
#define g_qsa_slots (qsa_slots_on())
// STRATA_BATCH_QSA_STREAM_OPT=1 (opt-in, default OFF): in a batch window (both kv_mode==1 streamed KV and
// kv_mode==0 resident KV), group contiguous rows of the same slot so scores read idx_pooled once per slot, run top-k
// once across all rows, resolve distinct streamed slots in parallel in a single epoch per slot (falling back to the
// per-slot/per-row loop if any slot's ntok*max_pages_per_q exceeds its n_slots), and run batched multi-slot attention.
bool batch_qsa_stream_opt_on() { return env_on("STRATA_BATCH_QSA_STREAM_OPT"); }
// STRATA_BATCH_SIDE_MIXER=1 (opt-in, default OFF): enable STRATA_SIDE_MIXER=1/2 branches in batch windows
// (GDN gates + wg on side_/side2_; QSA indexer + scores + top-k on side_, q_chain on side2_).
bool batch_side_mixer_on() { return env_on("STRATA_BATCH_SIDE_MIXER"); }
// STRATA_BATCH_ATTN_ROWS=1 / STRATA_BATCH_GDN_GROUPS=1 (opt-in, #2234): see record_window and capture_commit_batch.  Read at the
// first use, like the switches above (main() sets platform defaults after the namespace-scope constants are initialised).
bool env_nonzero(const char* name) {
    return ::strata::platform::parse_env_int(name, 0) != 0;
}
std::atomic<bool> g_mk_off{false};
bool g_megakernel() {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    return env_nonzero("STRATA_MEGAKERNEL") && !g_mk_off.load(std::memory_order_relaxed);
#else
    return false;
#endif
}
bool batch_attn_rows_on() { return env_nonzero("STRATA_BATCH_ATTN_ROWS"); }
bool batch_gdn_groups_on() { return env_nonzero("STRATA_BATCH_GDN_GROUPS"); }
#define g_batch_attn_rows (batch_attn_rows_on())
#define g_batch_gdn_groups (batch_gdn_groups_on())

// every row of a batch window is another slot's (no slot has proposal rows)
bool batch_self_commits(const int* rows, int S) { return g_batch_self_commit && one_row_per_slot(rows, S); }

// The shared expert runs on its own stream, forked off and joined back per layer (`sh_fork` in record_window).  The
// overlap pays off on CUDA, where it was added (cfd3b72).  On HIP a cross-stream event dependency costs more than the
// shared expert takes to run, so there the fork starts off: same binary, same 48,067-token prompt, three runs each on a
// Radeon AI PRO R9700 (gfx1201, ROCm 6.4.3), the fork off decodes at 62.9 t/s against 43.4 t/s with it on.  The
// profiler turns the fork off to time the stages, so a profiled run never showed that.  #816 reports the same fall on a
// gfx1030 (RX 6800, Windows, 42.5 -> 56.4 t/s).  STRATA_SH_STREAM overrides either default: `=1` forks, `=0` does not.
// Strix Halo (gfx1151, unified memory) is the exception: the fork pays there (+1.8% UD-IQ4_XS, +6.7% UD-Q4_K_XL decode
// at 8K, ids identical), so the gfx1151 arch table sets STRATA_SH_STREAM=1 on Linux.  On Windows gfx1151 the fork is slower (0.2.7,
// Qwen IQ3_S: decode -6.4% with it, ids identical), so there the table leaves it out and this default (off on HIP) applies.
// Read on first use, after that table ran.
bool sh_stream_on() {
#if defined(STRATA_USE_HIP)
    return ::strata::platform::env_bool("STRATA_SH_STREAM", false);
#else
    return ::strata::platform::env_bool("STRATA_SH_STREAM", true);
#endif
}

// 0.2.2: the zero-doorbell window graph has one host wait, the PLE flag (layer 1's wait kernel spins until the host has read
// the window's PLE rows).  Raised after the launch returns, it can deadlock HIP on the very first launch of a graph: the
// stall report of a hung first window (gfx1151, 910-token prompt, about 1 run in 6) shows the host inside hipGraphLaunch
// waiting for a runtime lock while the runtime's worker waits for the GPU, which is spinning on this flag; the raise that
// would free it sits behind the launch.  So the first launch of each window graph reads the rows and raises the flag BEFORE
// the launch (the wait then passes at once); later launches keep the order that overlaps the read with layer 0 (reading
// first costs about 1.4% decode on gfx1151).  Mode 0: never, 1: every launch, 2: the first launch of each graph.  Default:
// 2 on HIP, 0 elsewhere (the CUDA path is unchanged).  STRATA_VERIFY_EARLY_PLE_FLAG=0 / 1 / 2 forces a mode.
int early_ple_flag_mode() {
    if (::strata::platform::env_flag("STRATA_VERIFY_EARLY_PLE_FLAG")) {
        const int x = ::strata::platform::parse_env_int("STRATA_VERIFY_EARLY_PLE_FLAG", 0);
        return x < 0 ? 0 : (std::min)(2, x);
    }
#if defined(STRATA_USE_HIP)
    return 2;
#else
    return 0;
#endif
}

// Head hyper-connection read for the window's tokens in one launch set (CUDA default on; HIP opt-in STRATA_HEAD_MIX_MULTI=1).
bool head_mix_multi_enabled() {
#if defined(STRATA_USE_HIP)
    return env_nonzero("STRATA_HEAD_MIX_MULTI");
#else
    const int e = env_opt_bool("STRATA_HEAD_MIX_MULTI");
    return e < 0 || e != 0;
#endif
}

// Turing series (STRATA_SM75_PERF=1) defaults for CUDA switches below, read per device.
bool device_is_sm75() {
#if defined(STRATA_USE_HIP)
    return false;
#else
    static std::atomic<int> per_dev[64];   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        v = ok && strata::sm75_default(maj, mnr) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}

// Folded host-flag wait (wait_copy_i32_from_mapped, copy_rows_from_mapped_after).
bool fuse_wait_on() {
#if defined(STRATA_USE_HIP)
    const int env = env_opt_bool("STRATA_FUSE_WAIT");
    if (env >= 0) return env != 0;
    return strata::core::decode_mega_fuse_enabled() || strata::core::is_zero_copy_moe_mailbox_enabled() || device_is_gfx12();
#else
    if (::strata::platform::env_flag("STRATA_FUSE_WAIT")) {
        const int env = ::strata::platform::parse_env_int("STRATA_FUSE_WAIT", 0);
        return env == 1 || env == 2;
    }
    return device_is_sm75();
#endif
}

bool fuse_rows_on() {
#if defined(STRATA_USE_HIP)
    return fuse_wait_on();
#else
    return ::strata::platform::parse_env_int("STRATA_FUSE_WAIT", 0) == 1;
#endif
}

// STRATA_FUSE_CONVAB=1: GDN conv + a/b projections in one launch (HIP; CUDA always false).
bool fuse_convab_on() {
#if defined(STRATA_USE_HIP)
    return strata::core::resolve_fusion_flag("STRATA_FUSE_CONVAB", /*fallback_mega_fuse=*/true);
#else
    return false;
#endif
}

// STRATA_FUSE_HITS: moe_hit_add folded into the combine (HIP; CUDA always false).
bool fuse_hits_on() {
#if defined(STRATA_USE_HIP)
    const int env = env_opt_bool("STRATA_FUSE_HITS");
    if (env >= 0) return env != 0;
    return strata::core::decode_mega_fuse_enabled() || strata::core::is_zero_copy_moe_mailbox_enabled() || device_is_gfx12();
#else
    return false;
#endif
}

bool one_token_self_commit() {
#if defined(STRATA_USE_HIP)
    return env_nonzero("STRATA_ONE_TOKEN_COMMIT");   // HIP: opt-in (=1)
#else
    const int e = env_opt_bool("STRATA_ONE_TOKEN_COMMIT");
    return e < 0 || e != 0;
#endif
}

bool mapped(size_t bytes, void** h, void** d) {
    if (h == nullptr || d == nullptr) return false;
    if (bytes == 0) { *h = nullptr; *d = nullptr; return true; }
#if defined(STRATA_USE_HIP)
    if (g_coherent || strata::core::is_zero_copy_moe_mailbox_enabled()) {
        if (hipHostMalloc(h, bytes, hipHostMallocMapped | hipHostMallocCoherent |
                                        (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(*h, 0, bytes);
        if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) hipHostFree(*h);
            *h = nullptr;
            *d = nullptr;
            return false;
        }
        return true;
    }
#endif
    if (strata::core::host_alloc_guarded(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::memset(*h, 0, bytes);
    if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        strata::core::host_free_guarded(*h);
        *h = nullptr;
        *d = nullptr;
        return false;
    }
    return true;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively (run with --native)";
        return false;
    }
    return true;
}

}  // namespace

namespace {
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// #267: every live verifier (a layer split has one per stage), for the release before the engine ends
constexpr int kLiveMax = 16;
std::atomic<Verifier*> g_live[kLiveMax];
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "strata: released the verify window's GPU waits (#267): the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
// the same, silent, with one bound for all of them (kfd_quiet.hpp, EXIT: an integrated gfx11's stop on a signal)
bool release_live_verifiers_within(int ms) {
    const Clock::time_point t0 = Clock::now();
    bool all = true;
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const int64_t left = (int64_t) ms - (int64_t) ms_since(t0);
            if (!v->release_gpu_waits(left > 0 ? (int) left : 0)) all = false;
        }
    return all;
}
// #649: the host side of STRATA_VERIFY_TRACE - a ring of the last kTraceN handshake events of every verifier
struct TraceEv {
    int64_t t_ns;
    const void* who;
    int64_t window, step, layer, aux;
    uint32_t seq, flag, a, b;
    const char* what;
};
constexpr uint64_t kTraceN = 4096;
TraceEv g_trace_ring[kTraceN];
std::atomic<uint64_t> g_trace_next{0};
int64_t trace_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished (#267)"
                   : "; its GPU waits were released but the GPU did not finish within 5 s (#267)";
}
// #267 test hook: STRATA_TEST_VERIFY_STALL=N withholds the last layer's flag in the N-th window (1-based), so the
// GPU spins on a flag nobody raises - the bounded window wait and the release are then what ends it.  Unset: never.
const int64_t g_test_stall = verify_helper_parse_i64(std::getenv("STRATA_TEST_VERIFY_STALL"), (int64_t) 0);
// The overlapped split's hand-off wait on the GPU is bounded: STRATA_SPLIT_WAIT_MS (default 30000, 0 = no bound).
// The host's own per-layer wait (20 s, #267) normally ends a stalled window first; this bound is the backstop for
// a host that is gone (a killed process must not leave a kernel spinning on its card).
const unsigned long long g_split_wait_ns = [] {
    const char* e = std::getenv("STRATA_SPLIT_WAIT_MS");
    if (e == nullptr || e[0] == '\0') return 30000ull * 1000000ull;
    errno = 0;
    char* end = nullptr;
    const long long ms = std::strtoll(e, &end, 10);
    if (end == e) return 30000ull * 1000000ull;
    if (errno == ERANGE) return ms > 0 ? (std::numeric_limits<unsigned long long>::max)() : 30000ull * 1000000ull;
    if (ms <= 0) return 0ull;
    constexpr unsigned long long kMaxMs = (std::numeric_limits<unsigned long long>::max)() / 1000000ull;
    const unsigned long long ums = static_cast<unsigned long long>(ms);
    return ums >= kMaxMs ? (std::numeric_limits<unsigned long long>::max)() : ums * 1000000ull;
}();
// test hook: STRATA_TEST_HANDOFF_DROP=N - the writing stage's N-th window (1-based) leaves its hand-off flag down, as
// if the publish were lost; the reading stage's bounded wait (or the host's) must then end the window cleanly.
const int64_t g_test_drop = verify_helper_parse_i64(std::getenv("STRATA_TEST_HANDOFF_DROP"), (int64_t) 0);
}  // namespace
