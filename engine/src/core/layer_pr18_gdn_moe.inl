// Included by engine/src/core/layer.cpp inside namespace strata::core.
namespace { bool g_shared_early = true; bool g_fused_gr = false; bool g_fast_attn = true; bool g_publish_kernel = true; bool g_fused_gdn = true; bool g_fast_select = true; }
Pr18RuntimeHooks& pr18_layer_hooks() {
    static Pr18RuntimeHooks hooks;
    return hooks;
}
namespace {
std::mutex& pr18_layer_hooks_mutex() {
    static std::mutex mu;
    return mu;
}

bool pr18_stream_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing((cudaStream_t) stream, &status) == cudaSuccess &&
           status != cudaStreamCaptureStatusNone;
}

// Opt-in M1 RDNA3 64 MiB Infinity Cache (MALL) one-time model-load hook (lock-free after first call).
void pr18_ensure_model_loaded(Pr18RuntimeHooks& hooks) {
    static std::atomic<bool> once{false};
    if (once.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(pr18_layer_hooks_mutex());
    if (!once.load(std::memory_order_relaxed)) {
        if (!hooks.model_loaded()) {
            (void) hooks.on_model_load(kRx7800XtSafeHipCapMiB, false, 32768u);
        }
        once.store(true, std::memory_order_release);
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

inline bool pr18_env_flag_cached(std::atomic<int>& cache, const char* name) noexcept {
    int v = cache.load(std::memory_order_relaxed);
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
    // Flat contiguous [layers x n_expert] table avoids per-layer heap allocations and pointer chasing.
    std::vector<uint8_t> prev_active_flat;
    std::size_t prev_active_stride = 0;
    std::size_t prev_active_layers = 0;
    std::vector<RoutedExpertCandidate> candidates;
};

Pr18LayerRouteScratch& pr18_route_scratch() {
    thread_local Pr18LayerRouteScratch scratch;
    return scratch;
}

// Opt-in O2 ReMoE Trust-KL router logit temporal-locality booster (0 MiB extra VRAM, no-op when OFF).
bool pr18_maybe_apply_remoe_logits(Pr18RuntimeHooks& hooks, int64_t layer, int64_t n_expert, int64_t k,
                                   float* d_logits, void* stream) {
    if (!hooks.flags().remoe_trustkl_router) {
        return false;
    }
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
        const bool tracker_covers_layer =
            (static_cast<uint64_t>(layer) < static_cast<uint64_t>(tcfg.num_layers));
        const std::size_t tracker_limit =
            tracker_covers_layer ? (std::min)(ne, static_cast<std::size_t>(tcfg.experts_per_layer)) : 0u;
        const uint8_t* prev_row =
            (sc.prev_active_stride == ne && ulayer < sc.prev_active_layers)
                ? (sc.prev_active_flat.data() + ulayer * ne)
                : nullptr;
        uint8_t* hot_out = sc.hot_mask.data();
        const uint32_t u32_layer = static_cast<uint32_t>(layer);
        for (std::size_t e = 0; e < ne; ++e) {
            const bool vram_hot = (e < tracker_limit) &&
                                  tracker.is_expert_in_vram(u32_layer, static_cast<uint32_t>(e));
            const bool recent = (prev_row != nullptr) && (prev_row[e] != 0u);
            hot_out[e] = (vram_hot || recent) ? 1u : 0u;
        }
        step = hooks.on_layer_route_logits(sc.host_logits.data(), ne, hot_out,
                                           static_cast<std::size_t>(k));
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
    if (!f.online_hotset_tracker && !f.remoe_trustkl_router) {
        return;
    }
    if (d_ids == nullptr || d_weights == nullptr || layer < 0 || n_expert <= 0 ||
        k <= 0 || k > 64 || pr18_stream_capturing(stream)) {
        return;
    }
    int32_t h_ids[64];
    float h_weights[64];
    const std::size_t kk = static_cast<std::size_t>(k);
    if (cudaMemcpyAsync(h_ids, d_ids, kk * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpyAsync(h_weights, d_weights, kk * sizeof(float),
                        cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }

    auto& sc = pr18_route_scratch();
    const std::size_t ulayer = static_cast<std::size_t>(layer);
    const std::size_t ne = static_cast<std::size_t>(n_expert);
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
        if (eid >= 0 && static_cast<std::size_t>(eid) < ne) {
            prev_row[static_cast<std::size_t>(eid)] = 1u;
        }
    }

    if (!f.online_hotset_tracker) {
        return;
    }

    std::lock_guard<std::mutex> lock(pr18_layer_hooks_mutex());
    const auto& tracker = hooks.hotset_tracker();
    const auto& tcfg = tracker.config();
    const bool tracker_covers_layer =
        (static_cast<uint64_t>(layer) < static_cast<uint64_t>(tcfg.num_layers));
    const uint32_t u32_layer = static_cast<uint32_t>(layer);
    sc.candidates.clear();
    if (sc.candidates.capacity() < kk) sc.candidates.reserve(kk);
    for (std::size_t i = 0; i < kk; ++i) {
        const int32_t eid = h_ids[i];
        const bool hot = tracker_covers_layer && eid >= 0 &&
                         (static_cast<uint32_t>(eid) < tcfg.experts_per_layer) &&
                         tracker.is_expert_in_vram(u32_layer, static_cast<uint32_t>(eid));
        const double w = std::isfinite(h_weights[i]) ? static_cast<double>(h_weights[i]) : 0.0;
        sc.candidates.push_back(RoutedExpertCandidate{eid, w, hot});
    }
    (void) hooks.on_layer_route(u32_layer, sc.candidates);
}
}  // namespace
namespace {constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr float RMS_EPS = 1e-6f;
const std::string EMBEDDING_NAME = "token_embd.weight";
// qwen4exp.attention.layer_norm_rms_epsilon, used for BOTH norms here
/// A Q8_K buffer needs `n` a multiple of 256 and `n/256` blocks of 292 bytes.
uint64_t q8k_bytes(int64_t n) { return n > 0 ? (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK : 0; }
/// `s_gemv_q8k` takes the canonical-form attributes; a `WeightRef` carries them, and a tensor that is NOT
/// quantized has none.  Returns false and names the tensor rather than building a form out of zeroes - which
/// would decode every code as `0 + bias` and produce a perfectly finite wrong answer.
struct LazyWeightName {
    const LayerView* view = nullptr;
    const char* name = "";
    LazyWeightName(const char* n) noexcept : view(nullptr), name(n) {}
    LazyWeightName(const LayerView& v, const char* n) noexcept : view(&v), name(n) {}
    std::string str() const { return view ? view->name(name) : std::string(name); }
};
bool sform_of(const WeightRef& r, strata::kernels::SForm& f, LazyWeightName name, std::string& err) {    if (!r.quantized()) {        err = name.str() + " is not a quantized tensor, so it has no S-form";        return false;    }    f.code_bits = r.code_bits;    f.code_bias = r.code_bias;    f.group_elems = r.group_elems;    f.codebook = r.codebook_iq4nl ? strata::kernels::Codebook::Iq4Nl : strata::kernels::Codebook::Affine;    f.has_offset = r.has_offset;    f.act_kind = r.act_kind;
// carried, not derived - see the note on `SForm::act_kind`
return true;}
/// The three canonical planes of a quantized tensor, located INSIDE the loaded region.
//
//
// **THIS FUNCTION USED TO RE-DERIVE THE LAYOUT, AND THAT IS HOW A WIDTH BUG SURVIVED A ROUND.**  It computed
/// `n_groups = n_in / group_elems` and then `scales_bytes = n_out * n_groups * sizeof(float)` - 4 bytes per
/// scale for every tensor.  90 of the 303 quantized tensors hold fp16 scales in the pack (all 58 Q2_0 expert
/// tensors, plus Q4_0, Q5_0, Q8_0 and IQ4_NL), so for those the computed plane was TWICE the real one and the
/// three planes did not add up to the tensor.  The first diagnosis was "the manifest's `group_elems` must be
/// wrong, the real group is 64"; it is not, and an audit of all 303 tensors against `scales_fp16` found zero
/// inconsistencies.  **The unexamined input was the scale WIDTH, not the group COUNT.**
//
//
// The loader now widens fp16 scales to f32 on the way into the arena and records the resulting plane sizes in
/// the `WeightRef`, so this function has nothing left to derive - it reads what was loaded.  The redundancy is
/// deliberate: the sizes come from ONE place (the index, checked against the manifest by `pack_index.py` and
/// against the span by the loader), and this function only checks that they describe the tensor it was given.
//
//
// **THE PLANE KEY IS `offsets`, NOT `mins`, AND THAT COST 136 MiB.**  `tools/pack_index.py` and
/// `tools/pack_budget.py` both looked for `mins` and both therefore omitted the offset plane of 54 Q4_K/Q5_K
/// tensors - so the arena was sized without it AND the bytes were never copied.  Two tools agreeing is only
/// evidence when they do not share the assumption that is wrong.  This function refuses rather than guessing,
/// which is what caught it.
struct Planes {    const uint8_t* codes = nullptr;    const float* scales = nullptr;    const float* offset = nullptr;
///< null when the form has none
};
bool plane_ptrs(const WeightRef& r, LazyWeightName name, Planes& out, std::string& err) {
// S2, S4 AND S8 ALL SPLIT THE SAME WAY.  The plane LOCATION does not depend on the code width - the three
// sizes come from the index and are checked against the tensor below - so the guard is here to catch a
// tensor that is not quantized at all, not to pick a decoder.  WHICH KERNEL reads the planes is the
// caller's choice and the two differ: an S2 tensor's activation contract is Q8_0 (`s2_gemv_q8`) while a
// K-quant's is Q8_K (`s_gemv_q8k`).  This used to accept only 4 and 8, which refused `attn_q` - a Q2_0
// tensor and the reason the QSA layer could not be composed at all.
if (r.data == nullptr) {        err = name.str() + ": weight data pointer is null";        return false;    }    if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {        err = name.str() + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";        return false;    }    const bool planes_overflow = r.codes_bytes > r.bytes || r.scales_bytes > r.bytes - r.codes_bytes ||                                 r.offset_bytes != r.bytes - r.codes_bytes - r.scales_bytes;    const uint64_t end = planes_overflow ? 0 : (r.codes_bytes + r.scales_bytes + r.offset_bytes);    if (r.codes_bytes == 0 || r.scales_bytes == 0 || planes_overflow) {        const std::string ns = name.str();        char buf[320];        std::snprintf(buf, sizeof buf,                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "                      "offsets %llu) - what the loader recorded is not the layout that was loaded",                      ns.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,                      (unsigned long long) r.offset_bytes);        err = buf;        return false;    }    if (r.has_offset != (r.offset_bytes != 0)) {        err = name.str() + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +              std::to_string(r.offset_bytes) + " B";        return false;    }    const uint8_t* base = (const uint8_t*) r.data;    out.codes = base;    out.scales = (const float*) (base + r.codes_bytes);    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;    return true;}
constexpr int TPR = 32;
bool native_bf16_projections = false;
bool native_flash_attn_short = false;

void project_bf16(const float* x, const uint16_t* x_bf16, const uint16_t* weights, float* out,
                  int64_t n_in, int64_t n_out, bool split, void* stream) {
    using namespace strata::kernels;
    if (native_bf16_projections) bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
    else if (split) bf16_gemv_split(x_bf16, weights, out, n_in, n_out, TPR, stream);
    else bf16_gemv(x_bf16, weights, out, n_in, n_out, stream);
}

///< threads per row for the row-split GEMVs.
/// **MEASURED, NOT ASSUMED, AND 64 IS NOT BETTER.**  `dense_pass.exe` drives the same split kernels at
/// threads_per_row 64 and reports 248.5 GB/s, so matching it looked like free performance.  It is not:
/// TPR=64 gives 11.75 tok/s against 32's 11.99 with experts, and 20.19 against 20.26 without - identical
/// inside noise and marginally worse on both.  That is also what the stage table predicts, because the GEMVs
/// are only ~16% of a token, so a few percent there cannot move the total.  Kept at 32; the sweep that would
/// actually settle it is per-tensor, not global, and belongs with the fusion work rather than before it.
///< threads per row for the row-split GEMVs
/// Writes the sequence number into MAPPED PINNED memory.  A KERNEL, not cudaEventRecord - round 199 found
/// that an event record inside a capture is silently dropped, while this is captured normally and the host can
/// read its result MID-GRAPH.  One thread: it is a store.
// (the ring kernel lives in src/kernels/cuda/elementwise.cu; this file is HOST code)
/// WHICH ACTIVATION A QUANTIZED WEIGHT WANTS, AND IT IS A PROPERTY OF THE **TENSOR**, NOT OF ITS ROLE.
//
//
// Rounds 205-215 ran `gdn_layer` and `qsa_layer` on the assumption that a name implies a family: `attn_qkv` is
/// a K-quant, `attn_q` is Q2_0, and so on.  **The pack does not work that way.**  The same name is quantized
/// per LAYER, and the spread is wide:
//
//
//     attn_qkv     IQ4_XS x13, Q3_K x18, Q2_0 x1,  Q4_K x4      (36 GDN layers)
///     attn_gate    Q3_K x25,  IQ4_XS x4, Q4_K x3,  Q2_0 x4
///     attn_q       Q3_K x6,   IQ4_XS x4, Q2_0 x2                (12 QSA layers)
//
//
// `docs/activation-contract.md` fixes the rule per TYPE, and it is short:
//
//
//     code_bits == 2           ->  Q8_0,  via `quantize_q8_0` + `s2_gemv_q8`
///     anything else quantized  ->  Q8_K,  via `quantize_q8_K` + `s_gemv_q8k_split`
//
//
// Getting it wrong is worth 0.6-1.4% on the GEMV - a plausible vector, not a broken one - which is exactly
/// what Gate C1 exists to find and what nothing before C1 would have.  `s_gemv_q8k`'s own guard is what caught
/// it here (`code_bits 2 has no Q8_K contract`).
//
//
// `x80` and `xq8k` are the two quantized images of the SAME activation; a caller produces both once and this
/// picks.  Producing only the one it thinks it needs is how the assumption gets baked in again.
bool gemv_quantized(const WeightRef& w, const Planes& p, const strata::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, LazyWeightName name, void* stream,                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace strata::kernels;
    if (!y || n_in <= 0 || n_out <= 0) {
        err = name.str() + ": invalid GEMV output pointer or dimensions";
        return false;
    }
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1 ||
            n_in > (std::numeric_limits<int>::max)() || n_out > (std::numeric_limits<int>::max)()) {
            err = name.str() + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // Plan v0.3 P3: a caller whose previous native projection quantized the SAME x into the shared
            // scratch, with no native projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                        (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) {
            err = name.str() + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name.str() + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name.str() + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name.str() + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  This used to be
// `code_bits == 2 ? Q8_0 : Q8_K`, which is CORRECT ONLY BY LUCK: every legacy tensor in this pack apart
// from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's.  Q5_0 and Q5_K are both 8-bit with
// bias -16 and differ only in `has_offset`; IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index (LEDGER L54/L55).
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}}
// namespace
void layer_set_native_bf16(bool enabled) { native_bf16_projections = enabled; }
void layer_set_native_flash_attn_short(bool enabled) { native_flash_attn_short = enabled; }
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_hybrid = false, g_kv_int8_rot = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
void qsa_set_kv_int8_rotate(bool enabled) { g_kv_int8_rot = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_kv_q4 = enabled; }
bool qsa_kv_q4() { return g_kv_q4; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
uint64_t gdn_buffers_bytes(const ModelGeometry& g) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd),
// x_q8k
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
(uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) C * 4,
// qkv
(uint64_t) C * 4,
// conv_out
(uint64_t) C * 4,
// h
(uint64_t) g.ssm_v_heads * 4,
// alpha
(uint64_t) g.ssm_v_heads * 4,
// beta
(uint64_t) g.ssm_v_heads * 4,
// gate
(uint64_t) g.ssm_v_heads * g.ssm_state_size * 4,
// o
(uint64_t) V * 4,
// z
(uint64_t) V * 4,
// y
q8k_bytes(V),
// y_q8k
(uint64_t) (V / 32) * 34,
// y_q8_0
(uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4,
// state
(uint64_t) C * (g.ssm_d_conv - 1) * 4,
// conv_state
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd), (uint64_t) (g.n_embd / 32) * 34, (uint64_t) g.n_embd * 2, (uint64_t) C * 4,        (uint64_t) C * 4, (uint64_t) C * 4,        (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4,        (uint64_t) g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) V * 4, (uint64_t) V * 4, q8k_bytes(V),        (uint64_t) (V / 32) * 34,
        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) C * (g.ssm_d_conv - 1) * 4,
    };    uint8_t* p = (uint8_t*) base;    void* ptr[16];    uint64_t total = 0;    for (int i = 0; i < 16; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_q8k = (uint8_t*) ptr[0];    b.x_q8_0 = (uint8_t*) ptr[1];    b.x_bf16 = (uint16_t*) ptr[2];    b.qkv = (float*) ptr[3];    b.conv_out = (float*) ptr[4];    b.h = (float*) ptr[5];    b.alpha = (float*) ptr[6];    b.beta = (float*) ptr[7];    b.gate = (float*) ptr[8];    b.o = (float*) ptr[9];    b.z = (float*) ptr[10];    b.y = (float*) ptr[11];    b.y_q8k = (uint8_t*) ptr[12];    b.y_q8_0 = (uint8_t*) ptr[13];    b.state = (float*) ptr[14];    b.conv_state = (float*) ptr[15];    return total;}
void gdn_buffers_zero_state(const GdnBuffers& b, const ModelGeometry& g, void* stream) {
    if (!b.state || !b.conv_state || g.ssm_state_size <= 0 || g.ssm_v_heads <= 0 ||
        g.ssm_conv_channels <= 0 || g.ssm_d_conv < 1) return;
    const uint64_t st = (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * sizeof(float);
    const uint64_t st_al = (st + 15) & ~(uint64_t) 15;
    const uint64_t cs = (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * sizeof(float);
    if (reinterpret_cast<const uint8_t*>(b.conv_state) == reinterpret_cast<const uint8_t*>(b.state) + st_al) {
        cudaMemsetAsync(b.state, 0, st_al + cs, (cudaStream_t) stream);
    } else {
        cudaMemsetAsync(b.state, 0, st, (cudaStream_t) stream);
        cudaMemsetAsync(b.conv_state, 0, cs, (cudaStream_t) stream);
    }
}
// Forward-declared because `gdn_layer` and `qsa_layer` are both defined above the timer's own definition, and
// the sub-stage marks live inside them.
static void st_begin(int64_t layer, int slot, void* stream);
static void st_end(int64_t layer, int slot, void* stream);
bool gdn_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const GdnBuffers& b,               const float* mixed, float* out, void* stream, std::string& err) {    const LayerView v(tables, layer);    const int64_t C = g.ssm_conv_channels;
// ---- resolve.  Every one of these was shape-checked by `check_layer` at load time, so a miss here is a
//      NAME problem and not a geometry one, and the message says which name.
const WeightRef* w_qkv = v.get("attn_qkv.weight");    const WeightRef* w_gate = v.get("attn_gate.weight");    const WeightRef* w_out = v.get("ssm_out.weight");    const WeightRef* w_alpha = v.get("ssm_alpha.weight");    const WeightRef* w_beta = v.get("ssm_beta.weight");    const WeightRef* w_conv = v.get("ssm_conv1d.weight");    const WeightRef* w_norm = v.get("ssm_norm.weight");    const WeightRef* w_dt = v.get("ssm_dt.bias");    const WeightRef* w_a = v.get("ssm_a");    const char* missing = !w_qkv ? "attn_qkv.weight" : !w_gate ? "attn_gate.weight"                          : !w_out ? "ssm_out.weight" : !w_alpha ? "ssm_alpha.weight"                          : !w_beta ? "ssm_beta.weight" : !w_conv ? "ssm_conv1d.weight"                          : !w_norm ? "ssm_norm.weight" : !w_dt ? "ssm_dt.bias"                          : !w_a ? "ssm_a" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
    if (!mixed || !out || g.n_embd <= 0 || g.ssm_state_size <= 0 || g.ssm_k_heads <= 0 || g.ssm_v_heads <= 0 || C <= 0) {
        err = v.name("gdn_layer") + ": invalid input/output pointers or geometry";
        return false;
    }
    if (!w_conv->data || !w_norm->data || !w_dt->data || !w_a->data || !w_alpha->data || !w_beta->data) {
        err = v.name("gdn_layer") + ": null GDN weight data pointer";
        return false;
    }
// The conv kernel and the two norms are F32 source types, and the loader copied them verbatim - so their
// device bytes ARE f32 and can be handed straight to the kernels that want `const float*`.
const float* conv_kernel = (const float*) w_conv->data;    const float* ssm_norm = (const float*) w_norm->data;    const float* dt = (const float*) w_dt->data;    const float* ssm_a = (const float*) w_a->data;
    pr18_prefetch_r(w_gate);
    pr18_prefetch_r(w_out);
    strata::kernels::SForm f_qkv{}, f_gate{}, f_out{};
    Planes p_qkv{}, p_gate{}, p_out{};
    if (!w_qkv->native_data && (!sform_of(*w_qkv, f_qkv, {v, "attn_qkv.weight"}, err) || !plane_ptrs(*w_qkv, {v, "attn_qkv.weight"}, p_qkv, err))) return false;
    if (!w_gate->native_data && (!sform_of(*w_gate, f_gate, {v, "attn_gate.weight"}, err) || !plane_ptrs(*w_gate, {v, "attn_gate.weight"}, p_gate, err))) return false;
    if (!w_out->native_data && (!sform_of(*w_out, f_out, {v, "ssm_out.weight"}, err) || !plane_ptrs(*w_out, {v, "ssm_out.weight"}, p_out, err))) return false;
    using namespace strata::kernels;    cudaStream_t st = (cudaStream_t) stream;
// ---- 1. the activation, in EVERY format a weight on this layer might ask for.  BOTH quantized images are
//         produced, because which one is wanted is a property of the TENSOR and the pack mixes them by
//         layer - producing only the "right" one is how the per-role assumption gets baked back in.
st_begin(layer, 8, stream);
    // Plan v0.3 P3: only launch the canonical activation quantize kernels actually consumed by this layer's weights.
    const bool native_gdn = native_gdn_enabled();
    if (!w_qkv->native_data || !w_gate->native_data) {
        const bool need_q8_0 = (!w_qkv->native_data && (w_qkv->code_bits == 2 || !w_qkv->wants_q8k())) ||
                               (!w_gate->native_data && (w_gate->code_bits == 2 || !w_gate->wants_q8k()));
        const bool need_q8_k = (!w_qkv->native_data && w_qkv->code_bits != 2 && w_qkv->wants_q8k()) ||
                               (!w_gate->native_data && w_gate->code_bits != 2 && w_gate->wants_q8k());
        if (need_q8_k) quantize_q8_K(mixed, b.x_q8k, g.n_embd, stream);
        if (need_q8_0) quantize_q8_0(mixed, b.x_q8_0, g.n_embd, stream);
    }
    st_end(layer, 8, stream);
// ---- 2. qkv = wqkv @ x, with the activation THIS layer's `attn_qkv` asks for
st_begin(layer, 9, stream);    if (!gemv_quantized(*w_qkv, p_qkv, f_qkv, b.x_q8_0, b.x_q8k, b.qkv, g.n_embd, C,                        {v, "attn_qkv.weight"}, stream, err, mixed)) return false;    st_end(layer, 9, stream);
// ---- 3. conv, then SiLU on the WHOLE conv output - before the q|k|v split, which is what
//         `ref/gdn.py` L262 says and what makes the split a reshape rather than a copy.
st_begin(layer, 10, stream);
// Plan v0.3 P3: under the native contract, conv + SiLU + both L2 norms are one kernel, and alpha/beta with their
// epilogues another (`fused_gdn.hpp`).
const bool fused_pre = g_fused_gdn && native_gdn && native_bf16_projections && g.ssm_d_conv == 4 &&
                       g.ssm_state_size == 128;
if (fused_pre) {
    fused_gdn_conv_l2(b.conv_state, b.qkv, conv_kernel, b.h, (int) C, (int) (2 * g.ssm_k_heads), RMS_EPS, stream);
} else
try {
    if (native_gdn) native_gdn_conv_silu(b.conv_state, b.qkv, conv_kernel, b.conv_out, b.h, C, g.ssm_d_conv, stream);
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
// ---- 4. q,k = l2_norm; v is NOT normalised.  The three views are contiguous runs of the same buffer:
//         q at [0, 2048), k at [2048, 4096), v at [4096, 10240), each 128-wide heads.    const
st_begin(layer, 11, stream);    int64_t qk = g.ssm_state_size * g.ssm_k_heads;
if (!fused_pre) try {
    if (native_gdn) {
        native_gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        native_gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    } else {
        gdn_l2_norm(b.h, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
        gdn_l2_norm(b.h + qk, g.ssm_k_heads, g.ssm_state_size, RMS_EPS, stream);
    }
} catch (const std::exception& error) { err = v.name("gdn_l2_norm") + ": " + error.what(); return false; }
// The recurrence needs another 1/sqrt(S) beyond Q/K normalization. The legacy
// recurrence consumes prescaled Q; native path applies it after the readout dot.
// Keep the scale at that backend-specific boundary to preserve rounding order.
if (!native_gdn) scale_inplace(b.h, qk, 1.0f / std::sqrt((float) g.ssm_state_size), stream);
st_end(layer, 11, stream);
// ---- 5. beta and the gate. The weights are BF16. Native single-token CUDA MMVF
//         consumes F32 activations; the legacy path rounds them to BF16 first.
//
//         THE ROW-SPLIT FORM, and here the case is stronger than the router's: `ssm_v_heads` is **48**, so
//         the plain one-thread-per-row form puts 48 threads on a 48-SM GPU and each walks 2,560 elements
//         alone.  Measured 0.1072 ms each, against 0.0277 for the split - and there are two of them, in all
//         36 GDN layers.
st_begin(layer, 12, stream);
    if (fused_pre) {
        fused_gdn_ab(mixed, (const uint16_t*) w_alpha->data, (const uint16_t*) w_beta->data, dt, ssm_a, b.gate, b.beta,
                     (int) g.n_embd, (int) g.ssm_v_heads, stream);
    } else {
    if (!native_bf16_projections) f32_to_bf16_bulk(mixed, b.x_bf16, g.n_embd, stream);
    project_bf16(mixed, b.x_bf16, (const uint16_t*) w_alpha->data, b.alpha, g.n_embd, g.ssm_v_heads, true, stream);
    project_bf16(mixed, b.x_bf16, (const uint16_t*) w_beta->data, b.beta, g.n_embd, g.ssm_v_heads, true, stream);
    }
    if (!fused_pre) try {
        if (native_gdn) {
            native_gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
            native_gdn_gate(b.alpha, dt, ssm_a, b.gate, g.ssm_v_heads, stream);
        } else {
            gdn_beta_gate(b.beta, g.ssm_v_heads, stream);
            gdn_gate(b.alpha, dt, ssm_a, b.gate, 1, g.ssm_v_heads, stream);
        }
    } catch (const std::exception& error) { err = v.name("gdn_gate") + ": " + error.what(); return false; }
    st_end(layer, 12, stream); st_begin(layer, 13, stream);
    GdnShapes gs{g.ssm_state_size, g.ssm_k_heads, g.ssm_v_heads};
    // Plan v0.3 P3: with the native contract the step and the output norm are one kernel (after the z GEMV).
    const bool fused_gdn = g_fused_gdn && native_gdn && g.ssm_state_size == 128;
    if (!fused_gdn) try {
        if (native_gdn) native_gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
        else gdn_step(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.o, gs, stream);
    } catch (const std::exception& error) {
        err = v.name("gdn_step") + ": " + error.what();
        return false;
    }
    st_end(layer, 13, stream); st_begin(layer, 14, stream);
// ---- 6. the recurrence.  q and k are the (16, 128) views; v is the (48, 128) view.  The stage marks for
// it live at the end of the alpha/beta/gate line above, because the gate and the step are one sequence.
// ---- 7. z, then y = rms_norm(o) * ssm_norm * sigmoid(z).  SIGMOID, not SiLU.
// qkv's native quantize of `mixed` is still in the shared q8_1 scratch: nothing native ran in between.
if (!gemv_quantized(*w_gate, p_gate, f_gate, b.x_q8_0, b.x_q8k, b.z, g.n_embd, g.ssm_value_dim, {v, "attn_gate.weight"}, stream, err, mixed,
                    w_qkv->native_data != nullptr && w_gate->native_data != nullptr)) return false;
try {
    if (fused_gdn) fused_gdn_step_norm(b.state, b.h, b.h + qk, b.h + 2 * qk, b.gate, b.beta, b.z, ssm_norm, RMS_EPS, b.y,
                                       (int) g.ssm_k_heads, (int) g.ssm_v_heads, stream);
    else if (native_gdn) native_gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
    else gdn_out_norm(b.o, b.z, ssm_norm, b.y, g.ssm_v_heads, g.ssm_state_size, RMS_EPS, stream);
} catch (const std::exception& error) { err = v.name("gdn_out_norm") + ": " + error.what(); return false; }
st_end(layer, 14, stream);
// ---- 8. out = ssm_out @ y, whose activation is whatever THIS layer's `ssm_out` asks for
st_begin(layer, 15, stream);
    if (!w_out->native_data) {
        if (w_out->code_bits == 2 || !w_out->wants_q8k())
            quantize_q8_0(b.y, b.y_q8_0, g.ssm_value_dim, stream);
        else
            quantize_q8_K(b.y, b.y_q8k, g.ssm_value_dim, stream);
    }    if (!gemv_quantized(*w_out, p_out, f_out, b.y_q8_0, b.y_q8k, out, g.ssm_value_dim, g.n_embd,                        {v, "ssm_out.weight"}, stream, err, b.y)) return false;    st_end(layer, 15, stream);    return true;}
// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) g.n_embd * 2,
// x_f16
(uint64_t) g.n_expert * 4,
// logits
(uint64_t) k * 4,
// ids (int32)
(uint64_t) k * 4,
// weights
(uint64_t) g.n_embd * 4,
// shared
strata::kernels::shared_expert_scratch_bytes(g.n_ff),
// the shared expert's own scratch
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
q8k_bytes(g.n_embd),
// x_q8k
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2, (uint64_t) g.n_embd * 2, (uint64_t) g.n_expert * 4,        (uint64_t) k * 4, (uint64_t) k * 4, (uint64_t) g.n_embd * 4,        strata::kernels::shared_expert_scratch_bytes(g.n_ff),        (uint64_t) (g.n_embd / 32) * 34, q8k_bytes(g.n_embd),    };    uint8_t* p = (uint8_t*) base;    void* ptr[9];    uint64_t total = 0;    for (int i = 0; i < 9; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_bf16 = (uint16_t*) ptr[0];    b.x_f16 = (uint16_t*) ptr[1];    b.logits = (float*) ptr[2];    b.ids = (int*) ptr[3];    b.weights = (float*) ptr[4];    b.shared = (float*) ptr[5];    b.sh_scratch = (float*) ptr[6];    b.x_q8_0 = (uint8_t*) ptr[7];    b.x_q8k = (uint8_t*) ptr[8];    return total;}
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, void* stream, std::string& err, const Doorbell* db, strata::kernels::SwiftRouterT1Plan* resident) {
    using namespace strata::kernels;
    if (resident) resident->used = false;
    const LayerView v(tables, layer);    const WeightRef* w_router = v.get("ffn_gate_inp.weight");    if (w_router == nullptr || w_router->data == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }    if (!x || g.n_embd <= 0 || g.n_expert <= 0) { err = "moe_route: invalid input or geometry"; return false; }    if (k < 1 || k > 64 || k > g.n_expert) { err = "moe_route: k must be 1..min(64, n_expert)"; return false; }    if (db != nullptr && (!db->d_x_f || !db->d_ids || !db->d_weights || !db->d_seq)) { err = "moe_route: incomplete doorbell device pointers"; return false; }
// ---- the router's activation.  The router's weight is BF16 and that is the one `ref/moe.py` singles out.
if (!native_bf16_projections) f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
// ---- logits = ffn_gate_inp @ bf16(x).  The weight is BF16, so this is `bf16_gemv` and not `s_gemv` -
//      and using the fp16 activation here instead is the 8.100e-03 error that flips a selection.
//
//      **THE ROW-SPLIT VARIANT, BECAUSE THE PLAIN ONE'S PARALLELISM IS THE OUTPUT WIDTH.**  `bf16_gemv` is
//      one thread per output row: for the router that is 512 threads over 48 SMs, each walking 2,560
//      elements sequentially, and it measured **0.2711 ms for a 2.6 MB weight** - about 65x its
//      memory-bound floor and the largest single item left inside the MoE after the top-10 was fixed.
//      `bf16_gemv_split` exists for precisely this case; its own header says so.  Measured here:
//      LEDGER L41 -> L42.
auto& pr18 = pr18_layer_hooks();
const auto& pr18_flags = pr18.flags();
if (pr18_unlikely(pr18_flags.rdna3_mall_pin)) {
    pr18_ensure_model_loaded(pr18);
}
project_bf16(x, b.x_bf16, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, true, stream);
if (pr18_unlikely(pr18_flags.remoe_trustkl_router)) {
    (void) pr18_maybe_apply_remoe_logits(pr18, layer, g.n_expert, k, b.logits, stream);
}
// ---- routing: softmax over ALL experts, stable descending argsort with ties by index, gather, renormalise
// the native fused router is canonical-512x10 only; anything else takes the generic top-k kernel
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
    } else router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream);
}
// ---- THE DOORBELL, AND IT IS THE WHOLE POINT OF THE PROTOCOL.  The routed experts' INPUT (`x`) and the
//      miss list (`ids`, `weights`) are published to the host HERE, before anything that depends on them,
//      so a CPU pool can start on them while the GPU keeps working.  Both the copy and the ring are
//      captured into `G[l]` like anything else - a kernel writing mapped pinned memory, which round 209
//      measured the host seeing 0.050 ms into a 39.8 ms graph.
if (db != nullptr && g_publish_kernel) {
    strata::kernels::doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq,
                                      stream);
} else if (db != nullptr) {        if (cudaMemcpyAsync(db->d_x_f, x, (size_t) g.n_embd * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_ids, b.ids, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess ||            cudaMemcpyAsync(db->d_weights, b.weights, (size_t) k * 4, cudaMemcpyDeviceToDevice,                            (cudaStream_t) stream) != cudaSuccess) {            err = "moe_route: the doorbell handoff copy failed";            return false;        }
// THE RING IS LAST, so a host that sees it knows every byte above is in place.  Ordering within a
// stream is what makes that true; it is not a timing assumption.
// THE RING LIVES IN A .cu: this file is compiled by the HOST compiler, where `__global__` and `<<<>>>` do
// not exist.  The sequence value is read from the HOST copy and incremented, which is what makes the
// write idempotent across replays of the same graph - a captured literal would ring the same number
// forever and the host would never see a change.
strata::kernels::doorbell_ring(db->d_seq, stream);    }
if (pr18_unlikely(pr18_flags.online_hotset_tracker || pr18_flags.remoe_trustkl_router)) {
    pr18_maybe_track_hotset(pr18, layer, g.n_expert, k, b.ids, b.weights, stream);
}
return true;}
// The verify window's routing: n tokens' logits in one BF16 projection and their top-k in one launch, each token
// bitwise what `moe_route` gives it (the projection is the same kernel per column, the top-k kernel is per token).
// Anything else (a native router, the canonical BF16 GEMVs, a doorbell) takes the per-token `moe_route`.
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
    const bool route_proj_per_token = pr18_route_proj_per_token();
    if (route_proj_per_token)
        for (int t = 0; t < n; ++t)
            bf16_gemv_fp32_mmvf(x + t * g.n_embd, (const uint16_t*) w_router->data, logits + t * g.n_expert, g.n_embd,
                                g.n_expert, stream);
    else
        bf16_gemv_fp32_mmvf_cols(x, (const uint16_t*) w_router->data, logits, g.n_embd, g.n_expert, n, stream);
    router_top10(logits, n, (int) g.n_expert, (int) k, ids, weights, stream);
    return true;
}
bool moe_shared(const WeightTable& tables, const ModelGeometry& g, int64_t layer, const MoEBuffers& b,                const float* x, void* stream, std::string& err) {    using namespace strata::kernels;    const LayerView v(tables, layer);    const WeightRef* w_ginp = v.get("ffn_gate_inp_shexp.weight");    const WeightRef* w_sgate = v.get("ffn_gate_shexp.weight");    const WeightRef* w_sup = v.get("ffn_up_shexp.weight");    const WeightRef* w_sdown = v.get("ffn_down_shexp.weight");    const char* missing = !w_ginp ? "ffn_gate_inp_shexp.weight" : !w_sgate ? "ffn_gate_shexp.weight"                          : !w_sup ? "ffn_up_shexp.weight" : !w_sdown ? "ffn_down_shexp.weight" : nullptr;    if (missing) { err = v.name(missing) + " is missing"; return false; }
    if (!x || !w_ginp->data || g.n_embd <= 0 || g.n_ff <= 0) { err = v.name("moe_shared") + ": invalid input or geometry"; return false; }
// ---- the shared expert.  Its three weights are quantized, so they need their planes.
SForm f_gate{}, f_up{}, f_down{};
    Planes p_gate{}, p_up{}, p_down{};
    const bool sgate_native = w_sgate->native_data != nullptr && native_mmvq_supported(w_sgate->native_type);
    const bool sup_native = w_sup->native_data != nullptr && native_mmvq_supported(w_sup->native_type);
    const bool sdown_native = w_sdown->native_data != nullptr && native_mmvq_supported(w_sdown->native_type);
    if (!sgate_native && (!sform_of(*w_sgate, f_gate, {v, "ffn_gate_shexp.weight"}, err) || !plane_ptrs(*w_sgate, {v, "ffn_gate_shexp.weight"}, p_gate, err))) return false;
    if (!sup_native && (!sform_of(*w_sup, f_up, {v, "ffn_up_shexp.weight"}, err) || !plane_ptrs(*w_sup, {v, "ffn_up_shexp.weight"}, p_up, err))) return false;
    if (!sdown_native && (!sform_of(*w_sdown, f_down, {v, "ffn_down_shexp.weight"}, err) || !plane_ptrs(*w_sdown, {v, "ffn_down_shexp.weight"}, p_down, err))) return false;
// `ffn_gate_inp_shexp` is a 1-D BF16 vector, so THE ARENA HOLDS 2 BYTES PER ELEMENT, not 4 - the loader
// re-rounded it to the engine form like any other BF16 tensor.  Reading it as f32 is 5120 bytes past the
// end of a 5120-byte tensor inside a 4.5 GiB arena, where nothing faults.  Refuse here rather than trust
// the layout check to have run: this function is reachable without it.
if (w_ginp->kind != WeightKind::Bf16InF32) {        err = v.name("ffn_gate_inp_shexp.weight") + " is engine form " +              std::to_string((int) w_ginp->kind) + " (" + std::to_string(w_ginp->bytes) +              " B); the scalar gate reads it as bf16, so it must be form 1 (" +              std::to_string((uint64_t) g.n_embd * 2) + " B)";        return false;    }
// THE SHARED EXPERT'S WEIGHTS ARE NOT ONE FAMILY: `ffn_gate_shexp` is Q2_0 on 21 layers and a K-quant on
// the rest, `ffn_up_shexp` Q2_0 on 13, and `ffn_down_shexp` is LEGACY in every layer (IQ4_NL/Q4_0/Q5_0/
// Q8_0/Q2_0, `n_in` 640 so Q8_K is impossible).  So BOTH quantized images of the activation are produced
// and each projection takes the one its own form asks for.
// ONE pass over `x` produces the bf16 image and both quantized images (was three kernels): which quantized
// one is wanted is a property of the TENSOR and the pack mixes them by layer, so both are produced.
    f32_to_bf16_bulk(x, b.x_bf16, g.n_embd, stream);
    if (!w_sgate->native_data || !w_sup->native_data) {
        const bool need_q8_0 = (!w_sgate->native_data && (w_sgate->code_bits == 2 || !w_sgate->wants_q8k())) ||
                               (!w_sup->native_data && (w_sup->code_bits == 2 || !w_sup->wants_q8k()));
        const bool need_q8_k = (!w_sgate->native_data && w_sgate->code_bits != 2 && w_sgate->wants_q8k()) ||
                               (!w_sup->native_data && w_sup->code_bits != 2 && w_sup->wants_q8k());
        if (need_q8_k) quantize_q8_K(x, b.x_q8k, g.n_embd, stream);
        if (need_q8_0) quantize_q8_0(x, b.x_q8_0, g.n_embd, stream);
    }
    NativeSharedWeights native;
    native.gate_type = w_sgate->native_type; native.gate_data = w_sgate->native_data;
    native.up_type = w_sup->native_type; native.up_data = w_sup->native_data;
    native.down_type = w_sdown->native_type; native.down_data = w_sdown->native_data;
    // The NativeDense owner publishes one shared workspace for this ordered session stream.
    native.q8_1 = w_sgate->native_q8_1 ? w_sgate->native_q8_1 :
                  w_sup->native_q8_1 ? w_sup->native_q8_1 : w_sdown->native_q8_1;
    if (auto& pr18 = pr18_layer_hooks(); pr18_unlikely(pr18.flags().rdna3_mall_pin)) {
        pr18_ensure_model_loaded(pr18);
    }
    try {
        shared_expert(b.x_q8_0, b.x_q8k, b.x_bf16, f_gate, p_gate.codes, p_gate.scales, p_gate.offset,
                      f_up, p_up.codes, p_up.scales, p_up.offset, f_down, p_down.codes, p_down.scales,
                      p_down.offset, (const uint16_t*) w_ginp->data, b.sh_scratch, b.shared,
                      g.n_embd, g.n_ff, /*tpr=*/32, stream, x, &native);
    } catch (const std::exception& error) {
        err = v.name("shared_expert") + ": " + error.what();
        return false;
    }
    return true;
}
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace strata::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!parts || !out || !b.weights || !b.shared || g.n_embd <= 0) { err = "moe_combine_parts: invalid pointers or geometry"; return false; }
    // ---- the combination: sum of w[i] * parts[i], plus the shared output ADDED PLAIN.
//
// **`parts` IS COMBINED WITH `b.weights`, WHICH `moe_route` WROTE FOR *THIS* LAYER.**  That is the whole
// reason this is a separate function: a caller that passes the previous layer's expert vectors gets
// `sum_j w_l[j] * expert_{ids_{l-1},j}(x_{l-1})`, which is finite, fluent and not the model.
try {
    if (native_moe_combine_enabled()) native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
    else moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
} catch (const std::exception& error) {
    err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
    return false;
}
return true;}
bool moe_finish(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,
                const float* x, const float* parts, float* out, void* stream, std::string& err) {
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    if (!moe_shared(tables, g, layer, b, x, stream, err)) return false;
    return moe_combine_parts(g, layer, k, b, parts, out, stream, err);
}
bool layer_verify_compatible(std::string& why) {
    // Plan v0.3 P6: the verify window reproduces exactly this configuration's per-token arithmetic.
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
bool moe_layer(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, const float* parts, float* out, void* stream, std::string& err,               const Doorbell* db) {
// The two halves in sequence.  `moe_route` publishes `ids`/`weights` for THIS layer and `moe_finish`
// combines `parts` with them, so a caller of this wrapper must have `parts` ready BEFORE the call - which
// is what `session_token` (the uncaptured path) does and what the captured loop CANNOT, which is why the
// loop uses the halves separately.
if (!moe_route(tables, g, layer, k, b, x, stream, err, db)) return false;    return moe_finish(tables, g, layer, k, b, x, parts, out, stream, err);}
