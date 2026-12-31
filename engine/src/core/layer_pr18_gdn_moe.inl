// Included by engine/src/core/layer.cpp inside namespace strata::core.
Pr18RuntimeHooks& pr18_layer_hooks() {
    static Pr18RuntimeHooks hooks;
    return hooks;
}

namespace {
bool g_shared_early = true, g_fused_gr = false, g_fast_attn = true;
bool g_publish_kernel = true, g_fused_gdn = true, g_fast_select = true;
bool native_bf16_projections = false, native_flash_attn_short = false;
bool g_kv_int8 = false, g_kv_q4 = false, g_kv_hybrid = false, g_kv_int8_rot = false;

constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr int TPR = 32;  // threads per row for row-split GEMVs (measured vs 64)
constexpr float RMS_EPS = 1e-6f;
const std::string EMBEDDING_NAME = "token_embd.weight";

std::mutex& pr18_layer_hooks_mutex() { static std::mutex mu; return mu; }

bool pr18_stream_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing((cudaStream_t) stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

// Opt-in M1 RDNA3 64 MiB Infinity Cache (MALL) one-time model-load hook (lock-free after first call).
void pr18_ensure_model_loaded(Pr18RuntimeHooks& hooks) {
    static std::atomic<bool> once{false};
    if (once.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(pr18_layer_hooks_mutex());
    if (!once.load(std::memory_order_relaxed)) {
        if (!hooks.model_loaded()) (void) hooks.on_model_load(kRx7800XtSafeHipCapMiB, false, 32768u);
        if (hooks.model_loaded()) once.store(true, std::memory_order_release);
    }
}

inline void pr18_prefetch_r(const void* p) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

inline bool pr18_unlikely(bool cond) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_expect(cond, 0) != 0;
#else
    return cond;
#endif
}

inline void pr18_maybe_ensure_mall_pin(Pr18RuntimeHooks& hooks) {
    if (pr18_unlikely(hooks.flags().rdna3_mall_pin)) pr18_ensure_model_loaded(hooks);
}

inline bool pr18_env_flag_cached(std::atomic<int>& cache, const char* name) noexcept {
    const int v = cache.load(std::memory_order_relaxed);
    if (v >= 0) return v != 0;
    const char* e = std::getenv(name);
    const int parsed = (e != nullptr && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    cache.store(parsed, std::memory_order_relaxed);
    return parsed != 0;
}

inline bool pr18_route_per_token() noexcept {
    static std::atomic<int> cache{-1};
    return pr18_env_flag_cached(cache, "STRATA_ROUTE_PER_TOKEN");
}

inline bool pr18_route_proj_per_token() noexcept {
    static std::atomic<int> cache{-1};
    return pr18_env_flag_cached(cache, "STRATA_ROUTE_PROJ_PER_TOKEN");
}

struct Pr18LayerRouteScratch {
    std::vector<float> host_logits;
    std::vector<uint8_t> hot_mask;
    std::vector<uint8_t> prev_active_flat;  // flat [layers x n_expert] table avoids per-layer heap allocs
    std::size_t prev_active_stride = 0;
    std::size_t prev_active_layers = 0;
    std::vector<RoutedExpertCandidate> candidates;
};

Pr18LayerRouteScratch& pr18_route_scratch() { thread_local Pr18LayerRouteScratch scratch; return scratch; }

// Opt-in O2 ReMoE Trust-KL router logit temporal-locality booster (0 MiB extra VRAM, no-op when OFF).
bool pr18_maybe_apply_remoe_logits(Pr18RuntimeHooks& hooks, int64_t layer, int64_t n_expert, int64_t k,
                                   float* d_logits, void* stream) {
    if (!hooks.flags().remoe_trustkl_router) return false;
    if (d_logits == nullptr || layer < 0 || n_expert <= 0 || k <= 0 || k > n_expert ||
        static_cast<uint64_t>(n_expert) > (std::numeric_limits<std::size_t>::max)() / sizeof(float) ||
        pr18_stream_capturing(stream)) {
        return false;
    }
    auto& sc = pr18_route_scratch();
    const std::size_t ne = static_cast<std::size_t>(n_expert);
    if (sc.host_logits.size() < ne) sc.host_logits.resize(ne);
    if (sc.hot_mask.size() < ne) sc.hot_mask.resize(ne);
    if (cudaMemcpyAsync(sc.host_logits.data(), d_logits, ne * sizeof(float),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    RouterStepResult step{};
    {
        std::lock_guard<std::mutex> lock(pr18_layer_hooks_mutex());
        const auto& tracker = hooks.hotset_tracker();
        const auto& tcfg = tracker.config();
        const std::size_t ulayer = static_cast<std::size_t>(layer);
        const bool covers = static_cast<uint64_t>(layer) < static_cast<uint64_t>(tcfg.num_layers);
        const std::size_t limit = covers ? (std::min)(ne, static_cast<std::size_t>(tcfg.experts_per_layer)) : 0u;
        const uint8_t* prev_row = (sc.prev_active_stride == ne && ulayer < sc.prev_active_layers)
                                      ? (sc.prev_active_flat.data() + ulayer * ne)
                                      : nullptr;
        uint8_t* hot_out = sc.hot_mask.data();
        const uint32_t u32_layer = static_cast<uint32_t>(layer);
        for (std::size_t e = 0; e < ne; ++e) {
            const bool vram_hot = (e < limit) && tracker.is_expert_in_vram(u32_layer, static_cast<uint32_t>(e));
            const bool recent = (prev_row != nullptr) && (prev_row[e] != 0u);
            hot_out[e] = (vram_hot || recent) ? 1u : 0u;
        }
        step = hooks.on_layer_route_logits(sc.host_logits.data(), ne, hot_out, static_cast<std::size_t>(k));
    }
    if (step.applied_alpha > 0.0f && !step.rejected_and_backed_off) {
        if (cudaMemcpyAsync(d_logits, sc.host_logits.data(), ne * sizeof(float),
                            cudaMemcpyHostToDevice, (cudaStream_t) stream) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
    return false;
}

// Opt-in M2 O(1) EWMA hotset tracking & lag-1 temporal locality update (Delta-KLD = 0.0, no-op when OFF).
void pr18_maybe_track_hotset(Pr18RuntimeHooks& hooks, int64_t layer, int64_t n_expert, int64_t k,
                             const int32_t* d_ids, const float* d_weights, void* stream) {
    const auto& f = hooks.flags();
    if (!f.online_hotset_tracker && !f.remoe_trustkl_router) return;
    if (d_ids == nullptr || d_weights == nullptr || layer < 0 || n_expert <= 0 ||
        k <= 0 || k > 64 || pr18_stream_capturing(stream)) return;
    int32_t h_ids[64];
    float h_weights[64];
    const std::size_t kk = static_cast<std::size_t>(k);
    if (cudaMemcpyAsync(h_ids, d_ids, kk * sizeof(int32_t), cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpyAsync(h_weights, d_weights, kk * sizeof(float), cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    auto& sc = pr18_route_scratch();
    const std::size_t ulayer = static_cast<std::size_t>(layer);
    const std::size_t ne = static_cast<std::size_t>(n_expert);
    if (ulayer + 1u > (std::numeric_limits<std::size_t>::max)() / ne) return;
    if (sc.prev_active_stride != ne) {
        sc.prev_active_stride = ne;
        sc.prev_active_layers = ulayer + 1;
        sc.prev_active_flat.assign(sc.prev_active_layers * ne, 0u);
    } else if (ulayer >= sc.prev_active_layers) {
        sc.prev_active_layers = ulayer + 1;
        sc.prev_active_flat.resize(sc.prev_active_layers * ne, 0u);
    }
    uint8_t* prev_row = sc.prev_active_flat.data() + ulayer * ne;
    std::memset(prev_row, 0, ne);
    for (std::size_t i = 0; i < kk; ++i) {
        const int32_t eid = h_ids[i];
        if (eid >= 0 && static_cast<std::size_t>(eid) < ne) prev_row[static_cast<std::size_t>(eid)] = 1u;
    }
    if (!f.online_hotset_tracker) return;

    std::lock_guard<std::mutex> lock(pr18_layer_hooks_mutex());
    const auto& tracker = hooks.hotset_tracker();
    const auto& tcfg = tracker.config();
    const bool covers = static_cast<uint64_t>(layer) < static_cast<uint64_t>(tcfg.num_layers);
    const uint32_t u32_layer = static_cast<uint32_t>(layer);
    sc.candidates.clear();
    if (sc.candidates.capacity() < kk) sc.candidates.reserve(kk);
    for (std::size_t i = 0; i < kk; ++i) {
        const int32_t eid = h_ids[i];
        const bool hot = covers && eid >= 0 && static_cast<uint32_t>(eid) < tcfg.experts_per_layer &&
                         tracker.is_expert_in_vram(u32_layer, static_cast<uint32_t>(eid));
        const double w = std::isfinite(h_weights[i]) ? static_cast<double>(h_weights[i]) : 0.0;
        sc.candidates.push_back(RoutedExpertCandidate{eid, w, hot});
    }
    (void) hooks.on_layer_route(u32_layer, sc.candidates);
}

constexpr uint64_t align16(uint64_t n) noexcept { return (n + 15u) & ~uint64_t{15}; }
constexpr uint64_t pos_u64(int64_t n) noexcept { return n > 0 ? static_cast<uint64_t>(n) : 0u; }
constexpr uint64_t q8k_bytes(int64_t n) noexcept {
    return n > 0 ? static_cast<uint64_t>(n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK : 0u;
}
constexpr uint64_t q8_0_bytes(int64_t n) noexcept { return n > 0 ? static_cast<uint64_t>(n / 32) * 34u : 0u; }

uint64_t sum_aligned16(const uint64_t* parts, int count) noexcept {
    uint64_t total = 0;
    for (int i = 0; i < count; ++i) total += align16(parts[i]);
    return total;
}

uint64_t slice_aligned16(void* base, const uint64_t* parts, void** ptrs, int count) noexcept {
    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t total = 0;
    for (int i = 0; i < count; ++i) {
        ptrs[i] = p;
        const uint64_t al = align16(parts[i]);
        p += al;
        total += al;
    }
    return total;
}

void fill_gdn_buffer_parts(const ModelGeometry& g, uint64_t (&parts)[16]) noexcept {
    const uint64_t embd = pos_u64(g.n_embd), C = pos_u64(g.ssm_conv_channels), V = pos_u64(g.ssm_value_dim);
    const uint64_t vh = pos_u64(g.ssm_v_heads), ss = pos_u64(g.ssm_state_size);
    const uint64_t conv_hist = g.ssm_d_conv > 1 ? static_cast<uint64_t>(g.ssm_d_conv - 1) : 0u;
    const uint64_t sz[16] = {
        q8k_bytes(g.n_embd), q8_0_bytes(g.n_embd), embd * 2u, C * 4u, C * 4u, C * 4u,
        vh * 4u, vh * 4u, vh * 4u, vh * ss * 4u, V * 4u, V * 4u,
        q8k_bytes(g.ssm_value_dim), q8_0_bytes(g.ssm_value_dim), ss * vh * ss * 4u, C * conv_hist * 4u,
    };
    std::memcpy(parts, sz, sizeof sz);
}

void fill_moe_buffer_parts(const ModelGeometry& g, int64_t k, uint64_t (&parts)[9]) noexcept {
    const uint64_t embd = pos_u64(g.n_embd), kk = pos_u64(k);
    const uint64_t sz[9] = {
        embd * 2u, embd * 2u, pos_u64(g.n_expert) * 4u, kk * 4u, kk * 4u, embd * 4u,
        strata::kernels::shared_expert_scratch_bytes(g.n_ff), q8_0_bytes(g.n_embd), q8k_bytes(g.n_embd),
    };
    std::memcpy(parts, sz, sizeof sz);
}

struct LazyWeightName {
    const LayerView* view = nullptr;
    const char* name = "";
    LazyWeightName(const char* n) noexcept : view(nullptr), name(n) {}
    LazyWeightName(const LayerView& v, const char* n) noexcept : view(&v), name(n) {}
    std::string str() const { return view ? view->name(name) : std::string(name); }
};

bool sform_of(const WeightRef& r, strata::kernels::SForm& f, LazyWeightName name, std::string& err) {
    if (!r.quantized()) { err = name.str() + " is not a quantized tensor, so it has no S-form"; return false; }
    f.code_bits = r.code_bits; f.code_bias = r.code_bias; f.group_elems = r.group_elems;
    f.codebook = r.codebook_iq4nl ? strata::kernels::Codebook::Iq4Nl : strata::kernels::Codebook::Affine;
    f.has_offset = r.has_offset; f.act_kind = r.act_kind;
    return true;
}

struct Planes {
    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    const float* offset = nullptr;  // null when the form has none
};

// S2, S4, and S8 all split by loader-recorded plane sizes; refuse on any mismatch.
bool plane_ptrs(const WeightRef& r, LazyWeightName name, Planes& out, std::string& err) {
    if (r.data == nullptr) { err = name.str() + ": weight data pointer is null"; return false; }
    if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {
        err = name.str() + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";
        return false;
    }
    const bool planes_overflow = r.codes_bytes > r.bytes || r.scales_bytes > r.bytes - r.codes_bytes ||
                                 r.offset_bytes != r.bytes - r.codes_bytes - r.scales_bytes;
    const uint64_t end = planes_overflow ? 0 : (r.codes_bytes + r.scales_bytes + r.offset_bytes);
    if (r.codes_bytes == 0 || r.scales_bytes == 0 || planes_overflow) {
        const std::string ns = name.str();
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "
                      "offsets %llu) - what the loader recorded is not the layout that was loaded",
                      ns.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,
                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,
                      (unsigned long long) r.offset_bytes);
        err = buf;
        return false;
    }
    if (r.has_offset != (r.offset_bytes != 0)) {
        err = name.str() + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +
              std::to_string(r.offset_bytes) + " B";
        return false;
    }
    const uint8_t* base = (const uint8_t*) r.data;
    out.codes = base;
    out.scales = (const float*) (base + r.codes_bytes);
    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;
    return true;
}

inline bool resolve_quantized_weight(const WeightRef& w, bool is_native, const LayerView& v, const char* name,
                                     strata::kernels::SForm& f, Planes& p, std::string& err) {
    if (is_native) return true;
    const LazyWeightName lwn{v, name};
    return sform_of(w, f, lwn, err) && plane_ptrs(w, lwn, p, err);
}

inline void quantize_pair_activations(const WeightRef& wa, const WeightRef& wb, const float* x,
                                      uint8_t* x_q8_0, uint8_t* x_q8k, int64_t n, void* stream) {
    using namespace strata::kernels;
    if (wa.native_data && wb.native_data) return;
    const bool need_q8_0 = (!wa.native_data && (wa.code_bits == 2 || !wa.wants_q8k())) ||
                           (!wb.native_data && (wb.code_bits == 2 || !wb.wants_q8k()));
    const bool need_q8_k = (!wa.native_data && wa.code_bits != 2 && wa.wants_q8k()) ||
                           (!wb.native_data && wb.code_bits != 2 && wb.wants_q8k());
    if (need_q8_k && need_q8_0 && quantize_pair_images_try(x, n, x_q8_0, x_q8k, nullptr, stream)) return;
    if (need_q8_k) quantize_q8_K(x, x_q8k, n, stream);
    if (need_q8_0) quantize_q8_0(x, x_q8_0, n, stream);
}

void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                  int64_t n_in, int64_t n_out, bool split, void* stream) {
    using namespace strata::kernels;
    if (native_bf16_projections) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}

// Per-tensor activation contract: S2 (code_bits==2) and legacy (!wants_q8k) use Q8_0; K-quants use Q8_K.
bool gemv_quantized(const WeightRef& w, const Planes& p, const strata::kernels::SForm& f, const uint8_t* x80,
                    const uint8_t* xq8k, float* y, int64_t n_in, int64_t n_out, LazyWeightName name, void* stream,
                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace strata::kernels;
    if (!y || n_in <= 0 || n_out <= 0) { err = name.str() + ": invalid GEMV output pointer or dimensions"; return false; }
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1 ||
            n_in > (std::numeric_limits<int>::max)() || n_out > (std::numeric_limits<int>::max)()) {
            err = name.str() + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y, (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) { err = name.str() + ": " + error.what(); return false; }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name.str() + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
        if (w.has_offset || p.offset != nullptr) { err = name.str() + ": an S2 form must have no offset plane"; return false; }
        if (w.group_elems != 64 || w.code_bias != -1) {
            err = name.str() + ": an S2 form must be group 64 with bias -1, this one is group " +
                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);
            return false;
        }
        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);
        return true;
    }
    if (!w.wants_q8k()) s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);
    else s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);
    return true;
}

}  // namespace

void layer_set_native_bf16(bool enabled) { native_bf16_projections = enabled; }
void layer_set_native_flash_attn_short(bool enabled) { native_flash_attn_short = enabled; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
void qsa_set_kv_int8_rotate(bool enabled) { g_kv_int8_rot = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_kv_q4 = enabled; }
bool qsa_kv_q4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }

uint64_t gdn_buffers_bytes(const ModelGeometry& g) {
    uint64_t parts[16];
    fill_gdn_buffer_parts(g, parts);
    return sum_aligned16(parts, 16);
}

uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) {
    uint64_t parts[16];
    void* ptr[16];
    fill_gdn_buffer_parts(g, parts);
    const uint64_t total = slice_aligned16(base, parts, ptr, 16);
    b.x_q8k = (uint8_t*) ptr[0];  b.x_q8_0 = (uint8_t*) ptr[1];  b.x_bf16 = (uint16_t*) ptr[2];
    b.qkv   = (float*)   ptr[3];  b.conv_out = (float*) ptr[4];  b.h      = (float*)    ptr[5];
    b.alpha = (float*)   ptr[6];  b.beta     = (float*) ptr[7];  b.gate   = (float*)    ptr[8];
    b.o     = (float*)   ptr[9];  b.z        = (float*) ptr[10]; b.y      = (float*)    ptr[11];
    b.y_q8k = (uint8_t*) ptr[12]; b.y_q8_0   = (uint8_t*) ptr[13];
    b.state = (float*)   ptr[14]; b.conv_state = (float*) ptr[15];
    return total;
}

void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream) {
    if (!b.state || !b.conv_state || g.ssm_state_size <= 0 || g.ssm_v_heads <= 0 ||
        g.ssm_conv_channels <= 0 || g.ssm_d_conv < 1) return;
    const uint64_t st = static_cast<uint64_t>(g.ssm_state_size) * static_cast<uint64_t>(g.ssm_v_heads) *
                        static_cast<uint64_t>(g.ssm_state_size) * sizeof(float);
    const uint64_t st_al = align16(st);
    const uint64_t cs = static_cast<uint64_t>(g.ssm_conv_channels) * static_cast<uint64_t>(g.ssm_d_conv - 1) * sizeof(float);
    if (reinterpret_cast<const uint8_t*>(b.conv_state) == reinterpret_cast<const uint8_t*>(b.state) + st_al) {
        if (st_al + cs > 0) cudaMemsetAsync(b.state, 0, st_al + cs, (cudaStream_t) stream);
    } else {
        if (st > 0) cudaMemsetAsync(b.state, 0, st, (cudaStream_t) stream);
        if (cs > 0) cudaMemsetAsync(b.conv_state, 0, cs, (cudaStream_t) stream);
    }
}

static void st_begin(int64_t layer, int slot, void* stream);
static void st_end(int64_t layer, int slot, void* stream);

bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,
               const float* mixed, float* out, void* stream, std::string& err) {
    const LayerView v(tables, layer);
    const int64_t C = g.ssm_conv_channels;
    const WeightRef* w_qkv = v.get("attn_qkv.weight"), *w_gate = v.get("attn_gate.weight"), *w_out = v.get("ssm_out.weight");
    const WeightRef* w_alpha = v.get("ssm_alpha.weight"), *w_beta = v.get("ssm_beta.weight"), *w_conv = v.get("ssm_conv1d.weight");
    const WeightRef* w_norm = v.get("ssm_norm.weight"), *w_dt = v.get("ssm_dt.bias"), *w_a = v.get("ssm_a");
    const char* missing = !w_qkv ? "attn_qkv.weight" : !w_gate ? "attn_gate.weight"
                        : !w_out ? "ssm_out.weight" : !w_alpha ? "ssm_alpha.weight"
                        : !w_beta ? "ssm_beta.weight" : !w_conv ? "ssm_conv1d.weight"
                        : !w_norm ? "ssm_norm.weight" : !w_dt ? "ssm_dt.bias" : !w_a ? "ssm_a" : nullptr;
    if (missing) { err = v.name(missing) + " is missing"; return false; }
    if (!mixed || !out || g.n_embd <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 || g.ssm_v_heads <= 0 || C <= 0) {
        err = v.name("gdn_layer") + ": invalid input/output pointers or geometry";
        return false;
    }
    if (!w_conv->data || !w_norm->data || !w_dt->data || !w_a->data || !w_alpha->data || !w_beta->data) {
        err = v.name("gdn_layer") + ": null GDN weight data pointer";
        return false;
    }
    const float* conv_kernel = (const float*) w_conv->data, *ssm_norm = (const float*) w_norm->data;
    const float* dt = (const float*) w_dt->data, *ssm_a = (const float*) w_a->data;
    pr18_prefetch_r(w_gate);
    pr18_prefetch_r(w_out);
    strata::kernels::SForm f_qkv{}, f_gate{}, f_out{};
    Planes p_qkv{}, p_gate{}, p_out{};
    if (!resolve_quantized_weight(*w_qkv,  w_qkv->native_data != nullptr,  v, "attn_qkv.weight",  f_qkv,  p_qkv,  err) ||
        !resolve_quantized_weight(*w_gate, w_gate->native_data != nullptr, v, "attn_gate.weight", f_gate, p_gate, err) ||
        !resolve_quantized_weight(*w_out,  w_out->native_data != nullptr,  v, "ssm_out.weight",   f_out,  p_out,  err))
        return false;
    using namespace strata::kernels;
    cudaStream_t st = (cudaStream_t) stream;
    st_begin(layer, 8, stream);
    const bool native_gdn = native_gdn_enabled();
    quantize_pair_activations(*w_qkv, *w_gate, mixed, b.x_q8_0, b.x_q8k, g.n_embd, stream);
    st_end(layer, 8, stream);
    st_begin(layer, 9, stream);
    if (!gemv_quantized(*w_qkv, p_qkv, f_qkv, b.x_q8_0, b.x_q8k, b.qkv, g.n_embd, C,
                        {v, "attn_qkv.weight"}, stream, err, mixed)) return false;
    st_end(layer, 9, stream);
    st_begin(layer, 10, stream);
    const bool fused_pre = g_fused_gdn && native_gdn && native_bf16_projections && g.ssm_d_conv == 4 && g.ssm_state_size == 128;
    if (fused_pre) {
        fused_gdn_conv_l2(b.conv_state, b.qkv, conv_kernel, b.h, (int) C, (int) (2 * g.ssm_k_heads), RMS_EPS, stream);
    } else try {
        if (native_gdn) native_gdn_conv_silu(b.conv_state, b.qkv, conv_kernel,
            native_gdn_preprocess_fusion_enabled() ? nullptr : b.conv_out, b.h, C, g.ssm_d_conv, stream);
        else {
            gdn_conv_step(b.conv_state, b.qkv, conv_kernel, b.conv_out, C, g.ssm_d_conv, stream);
            if (cudaMemcpyAsync(b.h, b.conv_out, (size_t) C * 4, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                err = v.name("gdn_conv_silu") + ": conv output copy failed";
                return false;
            }
            silu_inplace(b.h, C, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_conv_silu") + ": " + error.what(); return false; }
    st_end(layer, 10, stream);
    st_begin(layer, 11, stream);
    const int64_t qk = g.ssm_state_size * g.ssm_k_heads;
    if (!fused_pre) try {
        if (native_gdn) {
            if (native_gdn_preprocess_fusion_enabled())
                native_gdn_l2_norm(b.h, 2 * g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
            else {
                native_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
                native_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
            }
        } else {
            gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
            gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_l2_norm") + ": " + error.what(); return false; }
    if (!native_gdn) scale_inplace(b.h, qk, 1.0f / std::sqrt((float) g.ssm_state_size), stream);
    st_end(layer, 11, stream);
    st_begin(layer, 12, stream);
    if (fused_pre) {
        fused_gdn_ab(mixed, (const uint16_t*) w_alpha->data, (const uint16_t*) w_beta->data, dt, ssm_a, b.gate, b.beta,
                     (int) g.n_embd, (int) g.ssm_v_heads, stream);
    } else {
        if (!native_bf16_projections) f32_to_bf16_bulk(mixed, b.x_bf16, g.n_embd, stream);
        project_bf16(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.n_embd, g.ssm_v_heads, true, stream);
        project_bf16(mixed, b.x_bf16, (const uint16_t*) w_beta->data, b.beta, g.n_embd, g.ssm_v_heads, true, stream);
        try {
            if (native_gdn) {
                if (native_gdn_preprocess_fusion_enabled())
                    native_gdn_beta_and_gate(b.beta, b.alpha, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
                else {
                    native_gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
                    native_gdn_gate(b.alpha, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
                }
            } else {
                gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
                gdn_gate(b.alpha, dt, ssm_a, b.gate, 1, g.ssm_v_heads, stream);
            }
        } catch (const std::exception& error) { err = v.name("gdn_gate") + ": " + error.what(); return false; }
    }
    st_end(layer, 12, stream);
    st_begin(layer, 13, stream);
    GdnShapes gs{g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads};
    const bool fused_gdn = g_fused_gdn && native_gdn && g.ssm_state_size == 128;
    if (!fused_gdn) try {
        if (native_gdn) native_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
        else gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
    } catch (const std::exception& error) { err = v.name("gdn_step") + ": " + error.what(); return false; }
    st_end(layer, 13, stream);
    st_begin(layer, 14, stream);
    if (!gemv_quantized(*w_gate, p_gate, f_gate, b.x_q8_0, b.x_q8k, b.z, g.n_embd, g.ssm_value_dim,
                        {v, "attn_gate.weight"}, stream, err, mixed,
                        w_qkv->native_data != nullptr && w_gate->native_data != nullptr)) return false;
    try {
        if (fused_gdn)
            fused_gdn_step_norm(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.z, ssm_norm, RMS_EPS, b.y,
                                (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream);
        else if (native_gdn)
            native_gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
        else
            gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
    } catch (const std::exception& error) { err = v.name("gdn_out_norm") + ": " + error.what(); return false; }
    st_end(layer, 14, stream);
    st_begin(layer, 15, stream);
    if (!w_out->native_data) {
        if (w_out->code_bits == 2 || !w_out->wants_q8k()) quantize_q8_0(b.y, b.y_q8_0, g.ssm_value_dim, stream);
        else quantize_q8_K(b.y, b.y_q8k, g.ssm_value_dim, stream);
    }
    if (!gemv_quantized(*w_out, p_out, f_out, b.y_q8_0, b.y_q8k, out, g.ssm_value_dim, g.n_embd,
                        {v, "ssm_out.weight"}, stream, err, b.y)) return false;
    st_end(layer, 15, stream);
    return true;
}

// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) {
    uint64_t parts[9];
    fill_moe_buffer_parts(g, k, parts);
    return sum_aligned16(parts, 9);
}

uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {
    uint64_t parts[9];
    void* ptr[9];
    fill_moe_buffer_parts(g, k, parts);
    const uint64_t total = slice_aligned16(base, parts, ptr, 9);
    b.x_bf16 = (uint16_t*) ptr[0]; b.x_f16 = (uint16_t*) ptr[1]; b.logits = (float*) ptr[2];
    b.ids    = (int*)      ptr[3]; b.weights = (float*)  ptr[4]; b.shared = (float*) ptr[5];
    b.sh_scratch = (float*) ptr[6]; b.x_q8_0 = (uint8_t*) ptr[7]; b.x_q8k = (uint8_t*) ptr[8];
    return total;
}

bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, void* stream, std::string& err, const Doorbell* db,
               strata::kernels::SwiftRouterT1Plan* resident) {
    using namespace strata::kernels;
    if (resident) resident->used = false;
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr || w_router->data == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (!x || g.n_embd <= 0 || g.n_expert <= 0) { err = "moe_route: invalid input or geometry"; return false; }
    if (k < 1 || k > 64 || k > g.n_expert) { err = "moe_route: k must be 1..min(64, n_expert)"; return false; }
    if (db != nullptr && (!db->d_x_f || !db->d_ids || !db->d_weights || !db->d_seq)) {
        err = "moe_route: incomplete doorbell device pointers";
        return false;
    }
    if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    auto& pr18 = pr18_layer_hooks();
    const auto& pr18_flags = pr18.flags();
    pr18_maybe_ensure_mall_pin(pr18);
    project_bf16(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);
    if (pr18_unlikely(pr18_flags.remoe_trustkl_router))
        (void) pr18_maybe_apply_remoe_logits(pr18, layer, g.n_expert, k, b.logits, stream);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool fused = resident != nullptr && db == nullptr &&
        try_swift_router_t1_plan(b.logits, b.ids, b.weights, g.n_expert, k, *resident, stream);
#else
    constexpr bool fused = false;
#endif
    if (resident) resident->used = fused;
    if (!fused) {
        if (native_router_enabled() && g.n_expert == 512 && k == 10) {
            try { native_router_top10(b.logits, b.ids, b.weights, stream); }
            catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
        } else {
            router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
        }
    }
    if (db != nullptr && g_publish_kernel) {
        doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq, stream);
    } else if (db != nullptr) {
        if (cudaMemcpyAsync(db->d_x_f, x, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess ||
            cudaMemcpyAsync(db->d_ids, b.ids, (size_t) k * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess ||
            cudaMemcpyAsync(db->d_weights, b.weights, (size_t) k * 4, cudaMemcpyDeviceToDevice, (cudaStream_t) stream) != cudaSuccess) {
            err = "moe_route: the doorbell handoff copy failed";
            return false;
        }
        doorbell_ring(db->d_seq, stream);
    }
    if (pr18_unlikely(pr18_flags.online_hotset_tracker || pr18_flags.remoe_trustkl_router))
        pr18_maybe_track_hotset(pr18, layer, g.n_expert, k, b.ids, b.weights, stream);
    return true;
}

bool moe_route_window(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                      const float* x, float* logits, int32_t* ids, float* weights, int n, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (n == 0) return true;
    if (n < 0 || !x || !logits || !ids || !weights || g.n_embd <= 0 || g.n_expert <= 0 || k < 1 || k > 64 || k > g.n_expert) {
        err = "moe_route_window: invalid arguments or geometry";
        return false;
    }
    if (n == 1) {
        MoEBuffers mb = b;
        mb.logits = logits; mb.ids = ids; mb.weights = weights;
        return moe_route(tables, g, layer, k, mb, x, stream, err, nullptr);
    }
    const bool batched = native_bf16_projections && !(native_router_enabled() && g.n_expert == 512 && k == 10) &&
                         !pr18_route_per_token();
    if (!batched) {
        for (int t = 0; t < n; ++t) {
            MoEBuffers mb = b;
            mb.logits = logits + t * g.n_expert; mb.ids = ids + t * k; mb.weights = weights + t * k;
            if (!moe_route(tables, g, layer, k, mb, x + t * g.n_embd, stream, err, nullptr)) return false;
        }
        return true;
    }
    const LayerView v(tables, layer);
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    if (w_router == nullptr || w_router->data == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }
    if (pr18_route_proj_per_token()) {
        for (int t = 0; t < n; ++t)
            bf16_gemv_fp32_mmvf(x + t * g.n_embd, (const uint16_t*) w_router->data, logits + t * g.n_expert, g.n_embd, g.n_expert, stream);
    } else {
        bf16_gemv_fp32_mmvf_cols(x, (const uint16_t*) w_router->data, logits, g.n_embd, g.n_expert, n, stream);
    }
    router_top10(logits, n, (int) g.n_expert, (int) k, ids, weights, stream);
    return true;
}

bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b,
                const float* x, void* stream, std::string& err) {
    using namespace strata::kernels;
    const LayerView v(tables, layer);
    const WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight"), *w_sgate = v.get("ffn_gate_shexp.weight");
    const WeightRef* w_sup = v.get("ffn_up_shexp.weight"), *w_sdown = v.get("ffn_down_shexp.weight");
    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight" : !w_sgate ? "ffn_gate_shexp.weight"
                        : !w_sup ? "ffn_up_shexp.weight" : !w_sdown ? "ffn_down_shexp.weight" : nullptr;
    if (missing) { err = v.name(missing) + " is missing"; return false; }
    if (!x || !w_ginp->data || g.n_embd <= 0 || g.n_ff <= 0) { err = v.name("moe_shared") + ": invalid input or geometry"; return false; }
    SForm f_gate{}, f_up{}, f_down{};
    Planes p_gate{}, p_up{}, p_down{};
    const bool sgate_native = w_sgate->native_data != nullptr && native_mmvq_supported(w_sgate->native_type);
    const bool sup_native   = w_sup->native_data != nullptr   && native_mmvq_supported(w_sup->native_type);
    const bool sdown_native = w_sdown->native_data != nullptr && native_mmvq_supported(w_sdown->native_type);
    if (!resolve_quantized_weight(*w_sgate, sgate_native, v, "ffn_gate_shexp.weight", f_gate, p_gate, err) ||
        !resolve_quantized_weight(*w_sup,   sup_native,   v, "ffn_up_shexp.weight",   f_up,   p_up,   err) ||
        !resolve_quantized_weight(*w_sdown, sdown_native, v, "ffn_down_shexp.weight", f_down, p_down, err))
        return false;
    if (w_ginp->kind != WeightKind::Bf16InF32) {
        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " + std::to_string((int) w_ginp->kind) +
              " (" + std::to_string(w_ginp->bytes) + " B); the scalar gate reads it as bf16, so it must be form 1 (" +
              std::to_string((uint64_t) g.n_embd * 2) + " B)";
        return false;
    }
    f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    quantize_pair_activations(*w_sgate, *w_sup, x, b.x_q8_0, b.x_q8k, g.n_embd, stream);
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type; native.gate_data = w_sgate->native_data;
    native.up_type   = w_sup->native_type;   native.up_data   = w_sup->native_data;
    native.down_type = w_sdown->native_type; native.down_data = w_sdown->native_data;
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1
                : w_sup->native_q8_1   ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    pr18_maybe_ensure_mall_pin(pr18_layer_hooks());
    try {
        shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset,
                      f_up, p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales,
                      p_down.offset, (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared,
                      g.n_embd, g.n_ff, /*tpr=*/TPR, stream, x, &native);
    } catch (const std::exception& error) { err = v.name("shared_expert") + ": " + error.what(); return false; }
    return true;
}

bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!parts || !out || !b.weights || !b.shared || g.n_embd <= 0) {
        err = "moe_combine_parts: invalid pointers or geometry";
        return false;
    }
    try {
        if (native_moe_combine_enabled()) native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
        else moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    } catch (const std::exception& error) {
        err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
        return false;
    }
    return true;
}

bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                const float* x, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!moe_shared(tables, g, layer, b, x, stream, err)) return false;
    return moe_combine_parts(g, layer, k, b, parts, out, stream, err);
}

bool layer_verify_compatible(std::string& why) {
    if (!native_bf16_projections) why = "the native BF16 projections are off";
    else if (!g_fused_gr) why = "the fused hyper-connection read is off";
    else if (!g_fused_gdn || !strata::kernels::native_gdn_enabled()) why = "the fused native GDN kernels are off";
    else if (!g_fast_attn || native_flash_attn_short) why = "the split-K decode attention is off";
    else if (!g_fast_select) why = "the block top-k selection is off";
    else if (!strata::kernels::native_qsa_indexer_enabled()) why = "the native QSA indexer is off";
    else return true;
    return false;
}

void layer_set_publish_kernel(bool enabled) { g_publish_kernel = enabled; }
void layer_set_fused_gdn(bool enabled) { g_fused_gdn = enabled; }
void layer_set_fast_select(bool enabled) { g_fast_select = enabled; }
void layer_set_fast_attn(bool enabled) { g_fast_attn = enabled; }
void layer_set_fused_gr(bool enabled) { g_fused_gr = enabled; }
bool layer_fused_gr() { return g_fused_gr; }
void layer_set_shared_early(bool enabled) { g_shared_early = enabled; }
bool layer_shared_early() { return g_shared_early; }

bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
               const float* x, const float* parts, float* out, void* stream, std::string& err, const Doorbell* db) {
    if (!moe_route(tables, g, layer, k, b, x, stream, err, db)) return false;
    return moe_finish(tables, g, layer, k, b, x, parts, out, stream, err);
}
