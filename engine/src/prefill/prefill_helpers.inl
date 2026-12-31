// engine/src/prefill/prefill_helpers.inl - Projection helpers, ColdTrace, PrefillEventTimer, PLE/GDN/QSA helpers, and KvaTap.
namespace {

const core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
// Stream-scoped Query-before-Synchronize helper with guarded null-stream fallback (avoids unconditional device stalls).
inline void pf_sync_stream_or_device(void* stream) {
    if (stream != nullptr) {
        (void) pf_sync_stream_fast((hipStream_t) stream);
        return;
    }
    if (cudaStreamQuery(nullptr) == cudaErrorNotReady) (void) cudaDeviceSynchronize();
}

inline int pf_parse_flag01(const char* s) {
    return (s && (s[0] == '0' || s[0] == '1') && !s[1]) ? (s[0] - '0') : -1;
}

inline bool pf_is_gfx1101(int device) {
#if defined(STRATA_USE_HIP)
    cudaDeviceProp prop{};
    return cached_device_properties(device, prop) && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101");
#else
    (void) device;
    return false;
#endif
}

// Shared hyper-connection weight names (zero per-half/per-layer/per-chunk std::string heap allocations).
static const std::string kPfHcNames[2][4] = {
    {"hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight"},
    {"hc_ffn_norm.weight",  "hc_ffn_down.weight",  "hc_ffn_up.weight",  "hc_ffn_inject.weight"},
};

// STRATA_COLD_TRACE=1 (diagnostic): the wall time of the first 80 dense projections of the process, each synchronized, to show
// which first calls pay a one-time cost (library / code object loads).
struct ColdTrace {
    std::atomic<int> n{0};
    std::mutex mu;
    std::chrono::steady_clock::time_point t0;
    bool begin(void* stream = nullptr) {
        if (n.load(std::memory_order_relaxed) >= 80) return false;
        if (const env_cfg::RunEnvSnapshot* snap = env_cfg::active_run_env()) {
            if (!snap->cold_trace) return false;
        } else {
            const char* e = std::getenv("STRATA_COLD_TRACE");
            if (e == nullptr || e[0] != '1') return false;
        }
        pf_sync_stream_or_device(stream);
        std::lock_guard<std::mutex> lk(mu);
        if (n.load(std::memory_order_relaxed) >= 80) return false;
        t0 = std::chrono::steady_clock::now();
        return true;
    }
    void end(const char* what, const std::string& name, int64_t T, int64_t N, int64_t K, void* stream = nullptr) {
        pf_sync_stream_or_device(stream);
        double ms = 0.0;
        int idx = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            idx = n.fetch_add(1, std::memory_order_relaxed) + 1;
        }
        std::fprintf(stderr, "strata cold-trace: #%d %s %s T=%lld N=%lld K=%lld %.2f ms\n", idx, what, name.c_str(), (long long) T,
                     (long long) N, (long long) K, ms);
    }
};
struct HcReq8ScratchSlot {
    std::mutex mu;
    uint16_t* ptr = nullptr;
    int64_t cap = 0;
};
struct HcReq8ScratchTable {
    static constexpr int kMaxDevices = 64;
    HcReq8ScratchSlot slots[kMaxDevices];
    ~HcReq8ScratchTable() {
        for (int d = 0; d < kMaxDevices; ++d) {
            if (slots[d].ptr) {
                int prev = -1;
                const bool had_prev = (cudaGetDevice(&prev) == cudaSuccess);
                if (cudaSetDevice(d) == cudaSuccess) {
                    (void) cudaFree(slots[d].ptr);
                }
                slots[d].ptr = nullptr;
                slots[d].cap = 0;
                if (had_prev && prev >= 0 && prev != d) (void) cudaSetDevice(prev);
            }
        }
    }
};
HcReq8ScratchTable& hc_req8_scratch_table() {
    static HcReq8ScratchTable table;
    return table;
}
ColdTrace g_cold;
using ProjectionName = ProjectionLabel<core::LayerView>;

bool native_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const ProjectionName& name,
                 std::string& err, int64_t ldy = 0, int64_t ldx = 0, int64_t* pfg_ld = nullptr) {
    if (!w->native_data) { err = "prefill: " + name.diagnostic() + " has no native GGUF blocks (run with --native)"; return false; }
    if (T <= 0) return true;
    void* const sync_stream = gm.stream();
    const bool ct = g_cold.begin(sync_stream);
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy, 0.0f, ldx, pfg_ld);
    if (ct) g_cold.end("native", name.diagnostic(), T, w->ne1, w->ne0, sync_stream);
    return true;
}
// Materialize gate/up only on the reference path. Down and the shared
// scalar gate are intentionally outside the contrast.
bool native_shared_gate_up(Gemm& gm, const core::WeightRef* gate, const core::WeightRef* up, const uint16_t* x,
                           float* gtmp, float* utmp, uint16_t* h, int64_t t, const core::LayerView& v,
                           void* stream, std::string& err, int64_t layer, int64_t pos,
                           int kv_ab_probe_override = -1) {
    if (t <= 0) return true;
    int64_t control_ld = 0, gate_ld = 0, up_ld = 0;
    auto receipt = [&](int mode, int64_t ld) {
        std::fprintf(stderr, "strata prefill: gfx1101 shared PFG mode=%d layer=%lld pos=%lld rows=%lld stride=%lld\n",
                     mode, (long long)layer, (long long)pos, (long long)t, (long long)ld);
    };
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11)
    constexpr int q8 = (int) strata::quant::Type::Q8_0;
    constexpr uint64_t payload = 512 * 2048 / 32 * strata::quant::kBlockQ8_0;
    if (gate->native_type == q8 && up->native_type == q8 && gate->native_bytes == payload &&
        up->native_bytes == payload && gate->ne0 == up->ne0 && gate->ne1 == up->ne1) {
        const bool observe = kv_ab_probe_override >= 0 ? (kv_ab_probe_override != 0) : [&] {
            const char* probe = std::getenv("STRATA_PF_KV_AB_PROBE");
            return probe && std::strcmp(probe, "1") == 0;
        }();
        if (gm.native_shared_pfg(x, gate->native_data, up->native_data, h, t, gate->ne1, gate->ne0,
                                 observe ? &control_ld : nullptr)) {
            if (observe && control_ld > 0) receipt(1, control_ld);
            return true;
        }
    }
#endif
    if (!native_proj(gm, gate, x, gtmp, t, ProjectionName(v, "ffn_gate_shexp.weight"), err, 0, 0,
                     control_ld ? &gate_ld : nullptr)) return false;
    if (!native_proj(gm, up, x, utmp, t, ProjectionName(v, "ffn_up_shexp.weight"), err, 0, 0,
                     control_ld ? &up_ld : nullptr)) return false;
    swiglu_pair(gtmp, utmp, h, t, stream);
    if (control_ld && control_ld == gate_ld && control_ld == up_ld) receipt(0, control_ld);
    return true;
}

bool bf16_proj(Gemm& gm, const core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const ProjectionName& name,
               std::string& err, int64_t ldy = 0, const uint16_t* X_lo = nullptr, int64_t ldx = 0,
               void* stream = nullptr, bool x_f16 = false) {
    if (w->kind != core::WeightKind::Bf16InF32 || !w->data || w->hc_fp16) { err = "prefill: " + name.diagnostic() + " is not a resident BF16 tensor"; return false; }
    if (T <= 0) return true;
    void* const sync_stream = stream ? stream : gm.stream();
    const uint16_t* wb = (const uint16_t*) w->data;
    std::unique_lock<std::mutex> scratch_lock;
    if (w->q8_scale != nullptr) {
        // STRATA_HC_REQ8: the GEMM takes bf16, so the int8 codes are expanded into a mutex-protected per-device scratch
        if (w->elements <= 0) { err = "prefill: empty STRATA_HC_REQ8 tensor"; return false; }
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= HcReq8ScratchTable::kMaxDevices) {
            err = "prefill: invalid device for STRATA_HC_REQ8 scratch";
            return false;
        }
        auto& slot = hc_req8_scratch_table().slots[dev];
        scratch_lock = std::unique_lock<std::mutex>(slot.mu);
        if (w->elements > slot.cap) {
            if (w->elements > std::numeric_limits<size_t>::max() / 2u) {
                err = "prefill: the STRATA_HC_REQ8 scratch size overflow";
                return false;
            }
            if (slot.ptr) {
                pf_sync_stream_or_device(sync_stream);
                (void) cudaFree(slot.ptr);
                slot.ptr = nullptr;
                slot.cap = 0;
            }
            if (cudaMalloc((void**) &slot.ptr, (size_t) w->elements * 2) != cudaSuccess) {
                slot.ptr = nullptr; slot.cap = 0; err = "prefill: the STRATA_HC_REQ8 scratch"; return false;
            }
            slot.cap = w->elements;
        }
        strata::kernels::hc_q8_to_bf16(w->data, w->q8_scale, slot.ptr, (long long) w->elements, sync_stream);
        wb = slot.ptr;
    }
    const bool ct = g_cold.begin(sync_stream);
    gm.bf16(X, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 0.0f, ldx, x_f16);
    if (ct) g_cold.end("bf16", name.diagnostic(), T, w->ne1, w->ne0, sync_stream);
    if (X_lo) gm.bf16(X_lo, wb, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy, 1.0f);
    return true;
}

}  // namespace

namespace {
// STRATA_PREFILL_TIMING=1: the prompt path's GPU time by phase.  Events are recorded on the compute stream in order;
// the time between two consecutive marks is charged to the phase of the first, so a gap where the GPU waits (for the
// host's expert grouping, or for an expert's copy) lands on the phase that was waiting.  Events are reused: the marks
// are folded at every MoE layer's host sync, after which all of them have completed.
enum PfPhase { kPfStart, kPfHc, kPfGdn, kPfQsa, kPfQsaIdx, kPfQsaSel, kPfQsaAttn, kPfRouter, kPfHostGroup, kPfGather,
               kPfWaitCopy, kPfDequant, kPfGemmGU, kPfGemmD, kPfCombine, kPfPle, kPfKvStage, kPfGdnConv, kPfGdnRec, kPfGdnOut, kPfHcWrite,
               kPfHcDown, kPfHcUp, kPfHcInj, kPfHcMix, kPfQsaIdxG, kPfQsaPrep,
               kPfCount };
const char* const kPfNames[kPfCount] = {"embed+steps", "hc read", "gdn", "qsa proj", "qsa indexer", "qsa select",
                                        "qsa attn", "router+shared", "host grouping", "gather", "wait copy", "dequant",
                                        "gemm gate/up", "gemm down", "combine", "ple", "kv stage", "gdn conv+gates",
                                        "gdn recurrence", "gdn out proj", "hc write", "hc read: down+silu", "hc read: up", "hc read: inject", "hc read: mix", "qsa: indexer gemms", "qsa: norm/rope/kv append/q prep"};
// multi-GPU: the peer's own timeline (STRATA_PREFILL_TIMING): marks on the peer stream, folded with the primary's
enum PePhase { kPeIdle, kPeMoeIn, kPeMoeGemm, kPeMoeOut, kPeCount };
const char* const kPeNames[kPeCount] = {"idle", "moe in", "moe gemm", "moe out"};

template <int kCount, bool kDedupeRepeats = false, bool kPeerDevice = false>
class PrefillEventTimer {
public:
    PrefillEventTimer() = default;
    PrefillEventTimer(const PrefillEventTimer&) = delete;
    PrefillEventTimer& operator=(const PrefillEventTimer&) = delete;
    bool on = env_cfg::prefill_timing();
    int dev = -1;
    std::vector<cudaEvent_t> ev;
    std::vector<int> ph;
    size_t used = 0;
    double ms[kCount] = {};

    void mark(int phase, cudaStream_t s) {
        if (!on) return;
        // a mark in the phase already running adds nothing to the totals (the gaps are charged to the earlier mark's
        // phase either way), but every event record is a submission of its own under WDDM (~80 us on a 6900 XT,
        // Windows 11): compute() marks "dequant" once per expert, which put ~16 records per MMQ group on the stream
        // and charged the launch gaps they made to "dequant".  The same totals, a fraction of the records.
        if constexpr (kDedupeRepeats) {
            if (strata::prefill::timer_mark_repeats(ph.data(), used, phase)) return;
        }
        if (ev.empty()) { ev.reserve(64); ph.reserve(64); }
        if (used == ev.size()) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreate(&e) != cudaSuccess) return;
            ev.push_back(e);
            ph.push_back(0);
        }
        ph[used] = phase;
        if (cudaEventRecord(ev[used], s) != cudaSuccess) return;
        ++used;
    }

    // every recorded mark has completed (the stream was synchronized): charge the gaps, keep the last mark
    void fold() {
        if (!on || used < 2) return;
        for (size_t i = 0; i + 1 < used; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, ev[i], ev[i + 1]) == cudaSuccess) ms[ph[i]] += t;
        }
        std::swap(ev[0], ev[used - 1]);
        std::swap(ph[0], ph[used - 1]);
        used = 1;
    }

    std::string format_phases(const char* const* names, double& total_out) const {
        double total = 0.0;
        for (double x : ms) total += x;
        total_out = total;
        std::string line;
        line.reserve(256);
        char b[96];
        for (int i = 0; i < kCount; ++i) {
            if (ms[i] <= 0.0) continue;
            std::snprintf(b, sizeof b, " %s %.0f (%.1f%%)", names[i], ms[i], total > 0 ? 100.0 * ms[i] / total : 0.0);
            line += b;
        }
        return line;
    }

    ~PrefillEventTimer() {
        if (ev.empty()) return;
        if constexpr (kPeerDevice) {
            if (dev < 0) return;
            int prev = 0;
            const bool have_prev = (cudaGetDevice(&prev) == cudaSuccess);
            if (cudaSetDevice(dev) == cudaSuccess) {
                for (cudaEvent_t e : ev) if (e) cudaEventDestroy(e);
                if (have_prev) cudaSetDevice(prev);
            }
        } else {
            for (cudaEvent_t e : ev) if (e) cudaEventDestroy(e);
        }
    }
};

using PfTimer = PrefillEventTimer<kPfCount, true, false>;
using PeTimer = PrefillEventTimer<kPeCount, false, true>;

// ---- Shared run_impl / lm_run helpers (debug dump, embeddings, PLE, HC, GDN, QSA) -------------------------

inline bool dump_final_residuals_64(const float* R_dev, int64_t T, int64_t p0, int64_t c0, cudaStream_t cs,
                                    std::string& err) {
    const char* dump = env_cfg::prefill_dump_r_path();
    if (!dump || !*dump || T <= 0 || p0 < 0) return true;
    if (!pf_copy_ok(pf_sync_stream_fast((hipStream_t) cs), err, "sampled residual dump fence")) return false;
    return write_prefill_dump(dump, c0 == 0 ? "wb" : "ab", "STRATA_PREFILL_DUMP_R", err, [&](std::FILE* f) {
        std::vector<float> row((size_t) D);
        for (int64_t t = (64 - p0 % 64) % 64; t < T; t += 64) {
            if (!pf_copy_ok(cudaMemcpy(row.data(), R_dev + t * D, row.size() * sizeof(float), cudaMemcpyDeviceToHost),
                            err, "sampled residual dump readback")) return false;
            const int64_t pos = p0 + t;
            if (std::fwrite(&pos, sizeof pos, 1, f) != 1 ||
                std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size()) return false;
        }
        return true;
    });
}

inline int swift_mmq_identity_mode(const core::ModelGeometry& g, bool full_stage) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int mode = moe_metadata_mode(std::getenv("STRATA_PF_SWIFT_MMQ_IDS_LAZY"));
    if (mode >= 0 && full_stage && N == 2048 && K == 8 &&
        moe_metadata_gfx1101() && strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g))
        return mode;
#else
    (void) g; (void) full_stage;
#endif
    return -1;
}

inline int swift_embedding_run_mode(const core::ModelGeometry& g, bool full_stage) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const int mode = swift_embed_mode(std::getenv("STRATA_PF_SWIFT_EMBED"));
    if (mode >= 0 && full_stage && N == kSwiftEmbedCols && HC == kSwiftEmbedStreams &&
        strata::kernels::cpu::is_swift_iq3_xxs(strata::kernels::cpu::expert_layout(), g) && moe_metadata_gfx1101())
        return mode;
#else
    (void) g; (void) full_stage;
#endif
    return -1;
}

template <typename ImplT>
bool try_batched_embed_gather(ImplT& m, const core::ModelGeometry& g, const int64_t* tokens, int64_t c0, int64_t T,
                              int64_t p0, const float* const* embd_rows, bool allow_batched, cudaStream_t cs,
                              bool& batched_out, bool& residual_out, int swift_mode, std::string& err) {
    residual_out = false;
    if (T <= 0) { batched_out = false; return true; }
    bool batched = allow_batched && m.tok_dev != nullptr;
    const core::NativeEmbed* nemb = core::native_embed();
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (swift_mode >= 0 && batched && !embd_rows && m.R && !(uintptr_t(m.R) & 15u) &&
        nemb && nemb->swift_residual_ready(T) && size_t(T) <= m.tok_host.size()) {
        if (swift_mode > 0) {
            for (int64_t t = 0; t < T; ++t) {
                const int64_t id = tokens[c0 + t];
                if (!nemb->swift_token_valid(id)) {
                    err = "prefill: Swift embedding token lies outside its native vocabulary";
                    return false;
                }
                m.tok_host[size_t(t)] = int32_t(id);
            }
            const bool mapped = !nemb->in_vram();
            size_t unique = size_t(T);
            bool dedup = false;
            if (swift_mode == 2 && mapped && T >= 512) {
                unique = swift_embed_plan(m.tok_host, T, m.swift_embed_hash);
                dedup = swift_embed_use_dedup(T, unique, mapped);
                if (!dedup) for (int64_t t = 0; t < T; ++t) m.tok_host[size_t(t)] = int32_t(tokens[c0 + t]);
            }
            if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), size_t(T), cs)) {
                err = "prefill: the Swift embedding descriptor upload failed";
                return false;
            }
            nemb->gather_swift_residual(m.tok_dev, T, m.R, dedup, cs);
            if (env_cfg::is_true_token(std::getenv("STRATA_PF_KV_AB_PROBE")))
                std::fprintf(stderr, "strata prefill: Swift embedding requested=%d actual=%d pos=%lld rows=%lld decoded=%zu mapped=%d\n",
                             swift_mode, dedup ? 2 : 1, (long long) p0, (long long) T, dedup ? unique : size_t(T), int(mapped));
            batched_out = residual_out = true;
            return true;
        }
        if (env_cfg::is_true_token(std::getenv("STRATA_PF_KV_AB_PROBE")))
            std::fprintf(stderr, "strata prefill: Swift embedding requested=0 actual=0 pos=%lld rows=%lld decoded=%lld mapped=%d\n",
                         (long long) p0, (long long) T, (long long) T, int(!nemb->in_vram()));
    }
#else
    (void) swift_mode;
#endif
    const core::WeightRef* wemb = nemb ? nullptr : m.wt->find("token_embd.weight");
    if (batched && nemb == nullptr &&
        (wemb == nullptr || wemb->codebook_iq4nl || wemb->ne0 != g.n_embd || wemb->group_elems <= 0 ||
         (wemb->code_bits != 2 && wemb->code_bits != 4 && wemb->code_bits != 8)))
        batched = false;
    if (batched && (size_t) T > m.tok_host.size()) batched = false;
    for (int64_t t = 0; batched && t < T; ++t) {
        const int64_t tok = tokens[c0 + t];
        if ((embd_rows && embd_rows[p0 + t]) || tok < 0 || tok > INT32_MAX || (wemb && tok >= wemb->ne1)) batched = false;
        else m.tok_host[(size_t) t] = (int32_t) tok;
    }
    if (batched) {
        if (!m.tok_up.upload(m.tok_dev, m.tok_host.data(), (size_t) T, cs)) {
            err = "prefill: the token id upload failed";
            return false;
        }
        if (nemb) {
            nemb->gather_dev(m.tok_dev, T, m.emb, cs);
        } else {
            const auto* codes = (const uint8_t*) wemb->data;
            const auto* scales = (const float*) (codes + wemb->codes_bytes);
            const auto* offsets = wemb->has_offset ? (const float*) (codes + wemb->codes_bytes + wemb->scales_bytes)
                                                   : nullptr;
            strata::kernels::embedding_gather_dev(codes, scales, offsets, m.tok_dev, (int) T, wemb->ne0,
                                                  wemb->code_bits, wemb->code_bias, wemb->group_elems,
                                                  (uint64_t) (wemb->ne0 / (8 / wemb->code_bits)),
                                                  (uint64_t) (wemb->ne0 / wemb->group_elems), m.emb, cs);
        }
    }
    batched_out = batched;
    return true;
}

inline bool ple_prefill_recompute_enabled(int device) {
#if defined(__linux__) && defined(STRATA_USE_HIP)
    return env_cfg::is_true_token(std::getenv("STRATA_PLE_PREFILL_RECOMPUTE")) && pf_is_gfx1101(device);
#else
    (void) device;
    return false;
#endif
}

#include "prefill_ple_block.inl"

inline bool hc_acquire_views(const core::WeightRef*& wd, const core::WeightRef*& wu,
                            core::WeightRef& wd_view, core::WeightRef& wu_view,
                            uint16_t* up, uint64_t capacity, cudaStream_t cs, std::string& err) {
    if (!wu->data && wu->hc_up_exact_q8) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        if (!up || wu->kind != core::WeightKind::Bf16InF32 || wu->elements <= 0 ||
            uint64_t(wu->elements) != capacity) {
            err = "prefill: compact exact HC Up view exceeds the planned scratch";
            return false;
        }
        // The view and both HC GEMMs are ordered on cs. Reuse only after
        // that half's consumer, not another stream or the decode graph.
        strata::kernels::hc_exact_q8_to_bf16(wu->hc_up_exact_q8, up, size_t(wu->elements), cs);
        static std::atomic_flag noted = ATOMIC_FLAG_INIT;
        if (!noted.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "strata HC Up compact Q8: prefill BF16 restore\n");
        wu_view = *wu;
        wu_view.data = up;
        wu_view.hc_up_exact_q8 = nullptr;
        wu = &wu_view;
        return true;
#else
        err = "prefill: compact exact HC Up requires Linux HIP";
        return false;
#endif
    }
    if (wu->hc_fp16) {
        if (!up || !wu->data || wu->elements <= 0 || uint64_t(wu->elements) > capacity) {
            err = "prefill: exact HC FP16 Up view exceeds the planned scratch";
            return false;
        }
        strata::kernels::hc_exact_fp16_to_bf16(static_cast<const uint16_t*>(wu->data), up, size_t(wu->elements), cs);
        wu_view = *wu;
        wu_view.data = up;
        wu_view.hc_fp16 = false;
        wu = &wu_view;
        return true;
    }
    if (!wd->data && wd->hc_q8 && !wu->data && wu->hc_q8) {
        wd_view = *wd;
        wu_view = *wu;
        wd_view.data = core::NativeDense::hc_bf16_view(*wd, cs, 0, 0);
        wu_view.data = core::NativeDense::hc_bf16_view(*wu, cs, 1, 0);
        if (!wd_view.data || !wu_view.data) {
            err = "prefill: the Q8_0 hyper-connection projections could not be dequantized";
            return false;
        }
        wd = &wd_view;
        wu = &wu_view;
    }
    return true;
}

// Per-run hoisted GDN env flags (eliminates 4-7 std::getenv calls per GDN layer per chunk).
struct GdnRunEnv {
    bool ab = false;
    bool kv_ab_probe_true = false;
    bool kv_ab_probe_eq1 = false;
    const char* fp32_bundle = nullptr;
    bool bundle_any = false;
    static GdnRunEnv load(const char* kv_ab_probe_raw = nullptr, bool has_probe_raw = false) {
        GdnRunEnv e;
#if defined(STRATA_USE_HIP) && defined(__linux__)
        e.ab = env_cfg::is_true_token(std::getenv("STRATA_PF_GDN_AB"));
        e.fp32_bundle = std::getenv("STRATA_PF_GDN_FP32_BUNDLE");
        e.bundle_any = (e.fp32_bundle != nullptr) ||
                       (std::getenv("STRATA_PF_GDN_CONV_BUNDLE") != nullptr) ||
                       (std::getenv("STRATA_PF_GDN_GRAM_GATE") != nullptr);
#endif
        const char* probe = has_probe_raw ? kv_ab_probe_raw : std::getenv("STRATA_PF_KV_AB_PROBE");
        e.kv_ab_probe_true = env_cfg::is_true_token(probe);
        e.kv_ab_probe_eq1 = probe != nullptr && std::strcmp(probe, "1") == 0;
        return e;
    }
};

template <typename ImplT>
bool run_gdn_mixer(ImplT& m, const core::ModelGeometry& g, const core::LayerView& v, float* gdn_state_base,
                   int64_t gdn_ord0, int64_t gdn_index, uint64_t gdn_floats, int64_t T, int64_t ld_y,
                   bool kva_state_only, bool kva_gdn_norm, cudaStream_t cs, PfTimer& pt, std::string& err,
                   int64_t layer, int64_t pos, const GdnRunEnv* gdn_env = nullptr) {
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    if (T <= 0) return true;
    const GdnRunEnv fallback_env = gdn_env ? GdnRunEnv{} : GdnRunEnv::load();
    const GdnRunEnv& ge = gdn_env ? *gdn_env : fallback_env;
    if (gdn_index < gdn_ord0) { err = "prefill GDN: invalid layer ordinal"; return false; }
    pt.mark(kPfGdn, cs);
    float* state = gdn_state_base + (size_t) (gdn_index - gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, ProjectionName(v, "attn_qkv.weight"), err)) return false;
    if ((!kva_state_only || kva_gdn_norm) &&
        !native_proj(m.gemm, wg, m.mixed_h, m.z, T, ProjectionName(v, "attn_gate.weight"), err)) return false;
    bool paired_ab = false;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    if (N == 2048 && HV == 32 && !m.f16_io && !m.mixed_bf_lo && ge.ab) {
        auto eligible = [](const core::WeightRef* w) {
            return w->kind == core::WeightKind::Bf16InF32 && !w->q8_scale && !w->hc_fp16 &&
                   w->ne0 == N && w->ne1 == HV;
        };
        if (eligible(wa) && eligible(wb))
            paired_ab = strata_pf_gdn_ab_bf16(m.mixed_bf, (const uint16_t*)wa->data,
                                              (const uint16_t*)wb->data, m.ab, T, cs);
        if (paired_ab && ge.kv_ab_probe_true)
            std::fprintf(stderr, "strata prefill: GDN paired AB layer=%lld rows=%lld\n", (long long)layer, (long long)T);
    }
#endif
    if (!paired_ab) {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, ProjectionName(v, "ssm_alpha.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, ProjectionName(v, "ssm_beta.weight"), err, 2 * HV, m.mixed_bf_lo)) return false;
    }
    pt.mark(kPfGdnConv, cs);
    const GdnGateWork work{m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta};
    const GdnGateWork* job = nullptr;
#if defined(STRATA_USE_HIP) && defined(__linux__)
    const char* fp32_bundle = !kva_state_only && T >= 2048 ? ge.fp32_bundle : nullptr;
    if (!kva_state_only && T >= 2048 && ge.bundle_any) job = &work;
#endif
    auto gates = [&] { gdn_gates(work.ab, work.dt, work.ssm_a, work.gate, work.beta, T, cs); };
    if (!job) gates();
    bool fused_gdn = false, prepared_fp32 = false;
#if defined(STRATA_USE_HIP)
    GdnOnceRoute gram = GdnOnceRoute::other, decay = GdnOnceRoute::other, rms = GdnOnceRoute::other;
    GdnOnceRoute conv_norm = GdnOnceRoute::other, v_half = GdnOnceRoute::other;
    GdnScanRoute scan;
    if (!kva_state_only)
        fused_gdn = gdn_conv_recurrence_fused(conv, m.qkv, (const float*) wc->data, m.hbuf, state, m.gate, m.beta, m.z,
                                              (const float*) wnm->data, EPS, EPS, m.y, m.y_h, T, cs, ld_y, &gram, &decay, &rms, &conv_norm, &v_half, &scan, job);
#if defined(__linux__)
    if (!fused_gdn && fp32_bundle) {
        const auto mode = gdn_conv_fp32_bundle(fp32_bundle, conv, m.qkv, (const float*) wc->data,
                                               m.hbuf, T, EPS, work, cs);
        prepared_fp32 = mode == GdnOnceRoute::once;
        if (mode != GdnOnceRoute::other && ge.kv_ab_probe_true)
            std::fprintf(stderr, "strata prefill: gfx1101 GDN FP32 bundle mode=%d layer=%lld pos=%lld rows=%lld\n",
                         (int) mode, (long long) layer, (long long) pos, (long long) T);
    }
#endif
    if (job && !fused_gdn && !prepared_fp32) gates();
    if (fused_gdn && (gram != GdnOnceRoute::other || decay != GdnOnceRoute::other || conv_norm != GdnOnceRoute::other || v_half != GdnOnceRoute::other ||
                      scan.gram_gate != GdnOnceRoute::other || scan.factors != GdnOnceRoute::other || scan.bundle != GdnOnceRoute::other || scan.direct_out != GdnOnceRoute::other || scan.causal_p != GdnOnceRoute::other)) {
        if (ge.kv_ab_probe_eq1) {
            auto receipt = [&](const char* stage, GdnOnceRoute mode) {
                if (mode != GdnOnceRoute::other)
                    std::fprintf(stderr, "strata prefill: gfx1101 GDN %s once mode=%d layer=%lld pos=%lld rows=%lld "
                                         "HK=16 HV=32 H16=1 BF16=0\n",
                                 stage, (int) mode, (long long) layer, (long long) pos, (long long) T);
            };
            receipt("conv bundle", scan.bundle);
            receipt("Gram", gram);
            receipt("Gram gate", scan.gram_gate);
            receipt("factors", scan.factors);
            receipt("compact scan", scan.compact);
            receipt("decay", decay);
            receipt("RMS", rms);
            receipt("conv norm", conv_norm);
            receipt("V half", v_half);
            receipt("direct out", scan.direct_out);
            receipt("causal P", scan.causal_p);
        }
    }
#else
    (void) layer; (void) pos;
#endif
    if (!fused_gdn && !prepared_fp32) gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, EPS, cs);
    pt.mark(kPfGdnRec, cs);
    if (!fused_gdn) {
        if (kva_state_only && !kva_gdn_norm) {
            gdn_recurrence_state_only(state, m.hbuf, m.gate, m.beta, m.y, T, cs);
        } else {
            gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.y, m.y_h, T, cs, ld_y);
        }
    }
    pt.mark(kPfGdnOut, cs);
    if (!kva_state_only)
        if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, ProjectionName(v, "ssm_out.weight"), err, 0, ld_y)) return false;
    return true;
}

// Shelf-style all-visible selection, shared by both prefill walks. Only
// chronological identity rows are eligible; scores, keys and attention
// remain unchanged for every mixed or sparse batch.
struct DenseQsa {
    uint64_t launches = 0, rows = 0;
    static bool enabled(int device, bool full_stage, bool old) {
#if defined(STRATA_USE_HIP)
        if (!full_stage || old || !env_cfg::is_true_token(std::getenv("STRATA_SHELF_QSA_DENSE")) ||
            std::getenv("STRATA_SEL_OVERLAP") || std::getenv("STRATA_IDX_FP16_CHECK") ||
            std::getenv("STRATA_QSA_DUMP") || strata::kernels::qsa_two_pass_on()) return false;
        return pf_is_gfx1101(device);
#else
        (void) device; (void) full_stage; (void) old;
        return false;
#endif
    }
    template<class ImplT>
    void emit(ImplT& m, const strata::kernels::QsaShapes& s, const int32_t* steps, int64_t count) {
#if defined(STRATA_USE_HIP)
        if (!count) return;
        // This kernel returns before addressing scores. m.sel_ids aliases
        // other layers' scratch, so rebuild once per layer, not per run.
        strata::kernels::qsa_block_topk_ref(nullptr, steps, count, m.max_blocks, m.cap, s, m.sel_ids, m.cs);
        ++launches;
        rows += count;
#else
        (void) m; (void) s; (void) steps; (void) count;
#endif
    }
    void report() const {
        if (env_cfg::is_true_token(std::getenv("STRATA_SHELF_QSA_PROBE")))
            std::fprintf(stderr, "prefill Shelf QSA dense: batches=%llu rows=%llu\n",
                         (unsigned long long) launches, (unsigned long long) rows);
    }
};

template<class ImplT>
void qsa_select_tile(ImplT& m, const core::QsaState& st, const strata::kernels::QsaShapes& s,
                     const int32_t* steps, int64_t offset, int64_t nb, int64_t pitch, int64_t active,
                     bool old, bool scored = false) {
    using namespace strata::kernels;
    const auto* q = m.q_idx + offset * kIdxQW;
    if (!scored && (old || !qsa_block_scores_tc(st.idx_pooled, st.idx_dead, q, steps, nb, pitch, s,
                                                 m.sel_scores, m.cs, active)))
        qsa_block_scores(st.idx_pooled, st.idx_dead, q, steps, nb, pitch, s, m.sel_scores, m.cs, active);
    qsa_block_topk(m.sel_scores, steps, nb, pitch, m.cap, s, m.sel_ids + offset * m.cap, m.cs, active);
}

template <typename ImplT>
void run_qsa_kv_append(ImplT& m, const core::QsaState& st, const strata::kernels::QsaShapes& s, int64_t T, int64_t p0,
                       bool staged, cudaStream_t cs) {
    if (T <= 0) return;
    const bool kv_host_dma = env_cfg::kv_host_dma();
    // A dense staging image cannot be sent by D2H memcpy to a packed pool. Mirror each cell
    // via the append kernel instead; this also preserves adjacent cells on partial-page writes.
    const bool host_by_dma = !st.host.cold.active() && core::kv_host_dma_use(kv_host_dma, staged, m.stage.present());
    const strata::kernels::KvHostPools* host_w = host_by_dma ? nullptr : &st.host;
    if (st.kv_hybrid) {
        if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, cs);
        strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
        const strata::kernels::KvHostPools hk = strata::kernels::kv_hybrid_k_half(st.host),
                                           hv = strata::kernels::kv_hybrid_v_half(st.host),
                                           sk = strata::kernels::kv_hybrid_k_half(m.stage),
                                           sv = strata::kernels::kv_hybrid_v_half(m.stage);
        const bool mirror = !host_by_dma && st.host.present();
        kv_append(m.Kc, m.Kc, T, p0, st.page_table, s.page_size, nullptr, nullptr,
                  st.k_q, st.k_q, st.k_scale, st.k_scale, cs, mirror ? &hk : nullptr,
                  staged ? &sk : nullptr);
        strata::kernels::kv_append_q4(st.v_q4, st.v_q4, st.page_table, p0, T, m.Vc, m.Vc, s, cs,
                                      mirror ? &hv : nullptr, staged ? &sv : nullptr);
    } else {
        if (st.kv_rot) {
            strata::kernels::fwht256_inplace_cuda(m.Kc, T * 2, cs);
            strata::kernels::fwht256_inplace_cuda(m.Vc, T * 2, cs);
        }
#if defined(STRATA_USE_HIP)
        if (m.kv_paged && m.stage.present() && kv_host_dma) {
            strata::kernels::KvHostPools cache;
            cache.k_q = st.k_q; cache.v_q = st.v_q; cache.k_scale = st.k_scale; cache.v_scale = st.v_scale;
            if (kv_append_paged_dma(m.Kc, m.Vc, T, p0, st.page_table, cache, st.host, m.stage, s, cs)) return;
        }
#endif
        if (st.kv_q4)
            strata::kernels::kv_append_q4(st.k_q4, st.v_q4, st.page_table, p0, T, m.Kc, m.Vc, s, cs,
                                          host_w, staged ? &m.stage : nullptr);
        else
            kv_append(m.Kc, m.Vc, T, p0, st.page_table, s.page_size, st.kv_int8 ? nullptr : st.k_pool,
                      st.kv_int8 ? nullptr : st.v_pool, st.k_q, st.v_q, st.k_scale, st.v_scale, cs,
                      host_w, staged ? &m.stage : nullptr);
    }
    if (host_by_dma && T > 0)
        strata::kernels::kv_unstage_to_host(pools_of(m.stage, m.ident_table), st.host,
                                            core::qsa_kv_format(st), p0 / s.page_size,
                                            (p0 + T + s.page_size - 1) / s.page_size, s, cs);
}

inline void report_qsa_score_slab(const QsaScoreSlab& slab, int64_t tiles, int64_t peak_pitch) {
    if (slab.compact && tiles > 0)
        std::fprintf(stderr, "strata prefill: compact QSA score slab cells=%lld reference=%lld tiles=%lld peak_pitch=%lld\n",
                     (long long) slab.cells, (long long)(slab.rows_max * slab.pitch_max),
                     (long long) tiles, (long long) peak_pitch);
}

// The source rows were appended into the pinned authoritative image and into
// already-resident pages on cs. Resolve a bounded union, finish reading it,
// then allow the next union to evict it. No full-prefix image or DMA.
struct PagedQsaWave {
    int mode = -1;
    int64_t deferred = 0;
    DenseQsa* producer = nullptr;
    int64_t groups = 0, ran = 0, covered = 0;
};

template <typename ImplT>
bool run_qsa_paged_attn(ImplT& m, const core::QsaState& st, const strata::kernels::QsaShapes& s,
                        int64_t T, int64_t p0, int64_t ld, bool old_attn, bool fuse_gate, bool allow_pattn,
                        cudaStream_t cs, std::string& err, strata::prefill::PrefillQsaStepView view,
                        PagedQsaWave* wave = nullptr) {
    using namespace strata::kernels;
    // An omitted prefix is legal only with the exact block-prefix resolver:
    // its dense union reads the last row's steps, not the scratch IDs.
    if (wave && (!m.kv_strict_pages || s.page_size != 4 || s.idx_block != 4 || !wave->producer)) {
        err = "prefill: paged QSA page-wave lost its strict resolver";
        return false;
    }
    if (!paged_kv_state(st, s) || m.attn_batch <= 0) {
        err = "prefill: the paged KV layout or slot capacity changed";
        return false;
    }
    if (T <= 0) return true;
    const QsaAttnPools pools = core::qsa_attn_pools(st);
    const auto kv_fmt = core::qsa_kv_format(st);
    const bool rotate = st.kv_rot || st.kv_hybrid;
    const bool gate_asked = !old_attn && (!st.kv_rot || st.kv_q4 || st.kv_hybrid) && fuse_gate;
#if !defined(STRATA_GPU_METAL)
    const bool use_pattn = allow_pattn && pattn_mode() != 0;
#endif
    const int64_t ld16 = ld > 0 ? ld : ZV;
    const uint64_t scratch = uint64_t(m.attn_batch) * qsa_decode_attn_scratch_floats(m.cap, s);
    // WMMA's arithmetic policy uses the original logical T, not a resolve
    // group. The MALL override, however, chooses a kernel from the batch
    // working set. Preserve the old boundaries if that override is enabled.
    const bool causal_groups = m.kv_strict_pages && !universal_kv_mall_hint_enabled();
    // Both prefill walks generate these immutable per-subchunk steps
    // with qsa_step_fill. Preserve the generic path if the indexer's
    // width does not correspond to this score-slab cap.
    const bool contiguous = p0 >= 0 && T > 0 && T <= INT32_MAX && p0 <= INT32_MAX - T &&
                            s.idx_top_k == m.cap - s.idx_block + 1;
    for (int64_t at = 0; at < T;) {
        const PagedKvSpan span = contiguous ? paged_kv_contiguous_span(p0 + at, T - at, st.n_slots, m.cap,
                                                                    s.page_size, causal_groups)
                                            : paged_kv_span(view.host + at * kStepCount, T - at, st.n_slots, m.cap,
                                                            s.page_size, causal_groups);
        if (span.rows <= 0) {
            err = "prefill: cannot cover the requested QSA pages in the resident KV pool";
            return false;
        }
        const int64_t begin = at + span.resolve_first;
        kv_stream_resolve(st.map, pools, st.host, kv_fmt,
                          m.sel_ids + begin * m.cap, view.device + begin * kStepCount,
                          span.resolve_rows, m.cap, s, cs, m.kv_strict_pages);
        if (m.kv_strict_pages && !m.kv_strict_pages_reported) {
            std::fprintf(stderr, "strata prefill: exact QSA page candidates (paged resolve)\n");
            m.kv_strict_pages_reported = true;
        }
        if (causal_groups && !m.kv_causal_group_reported) {
            const int64_t disjoint = st.n_slots / paged_kv_pages_per_sparse_row(m.cap, s.page_size);
            if (span.resolve_rows > disjoint) {
                std::fprintf(stderr, "strata prefill: exact QSA page candidates expanded causal group %lld->%lld\n",
                             (long long) disjoint, (long long) span.resolve_rows);
                m.kv_causal_group_reported = true;
            }
        }
        auto* q = m.q + at * kQW;
        auto* out = m.attn + at * kQW;
        auto* qf = m.Qf + at * kQFull;
        auto* output16 = m.attn_h + at * ld16;
        auto* ids = m.sel_ids + at * m.cap;
        auto* steps = view.device + at * kStepCount;
        bool mapped = false;
        if (wave) {
            ++wave->groups;
#if defined(STRATA_USE_HIP) && defined(__linux__)
            mapped = !old_attn && qsa_prompt_attn_page_wave(q, pools, ids, steps, m.cap, s, gate_asked ? nullptr : out,
                span.rows, cs, wave->mode, gate_asked ? qf : nullptr,
                gate_asked ? output16 : nullptr, gate_asked ? ld16 : 0, T);
#endif
            if (mapped) {
                ++wave->ran;
                wave->covered += span.rows;
            } else if (paged_wave_restore_dense(wave->deferred, at, span.rows, mapped)) {
                // Keep the resolve+copy order. Only attention reads these
                // dense IDs, so materialize the full prefix before fallback.
                wave->producer->emit(m, s, view.device, wave->deferred);
                wave->deferred = 0;
            }
        }
        const bool gated = gate_asked && (mapped ||
            qsa_prompt_attn_batch_gated(q, pools, ids, steps, m.cap, s, qf, output16, ld16, span.rows, cs, T));
        if (!gated) {
            const bool tensor = mapped || (!old_attn &&
                qsa_prompt_attn_batch(q, pools, ids, steps, m.cap, s, out, span.rows, cs, T));
            bool pattn = false;
#if !defined(STRATA_GPU_METAL)
            pattn = !tensor && use_pattn &&
                qsa_pattn_batch(q, pools, ids, steps, m.cap, s, m.attn_scratch, scratch, out, span.rows, cs);
#else
            (void) allow_pattn;
            (void) scratch;
#endif
            if (!tensor && !pattn)
                for (int64_t sub = 0; sub < span.rows; sub += m.attn_batch) {
                    const int64_t nr = (std::min)(m.attn_batch, span.rows - sub);
                    qsa_decode_attn_batch(q + sub * kQW, pools, ids + sub * m.cap, steps + sub * kStepCount,
                                          m.cap, s, m.attn_scratch, out + sub * kQW, nr, cs);
                }
            if (rotate) fwht256_inplace_cuda(out, span.rows * kNHead, cs);
            gate_attn(out, qf, output16, span.rows, cs, ld);
        }
        at += span.rows;
    }
    return true;
}

// Call after the existing request synchronization, before exposing a result.
// Overflow is sticky; a missing D2H transfer is not evidence of success.
inline bool check_paged_kv(const core::SessionState& ss, std::string& err) {
    uint64_t misses = 0, lookups = 0, calls = 0;
    for (int64_t i = ss.qsa_ord0; i < ss.qsa_ord0 + ss.qsa_alloc; ++i) {
        const auto& map = ss.qsa_states[i].map;
        uint64_t ctl[strata::kernels::kKvCtlInts / 2]{};
        if (!map.ctl || cudaMemcpy(ctl, map.ctl, sizeof(ctl), cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "prefill: cannot check the paged KV residency counters";
            return false;
        }
        int32_t overflow = 0;
        std::memcpy(&overflow, reinterpret_cast<const uint8_t*>(ctl) + 3 * sizeof(int32_t), sizeof(overflow));
        if (overflow != 0) {
            err = "prefill: paged KV residency overflow; result refused";
            return false;
        }
        misses += ctl[2]; lookups += ctl[3]; calls += ctl[4];
    }
    std::fprintf(stderr, "strata prefill: paged KV (no full-prefix staging), resident-map cumulative misses=%llu lookups=%llu calls=%llu\n",
                 (unsigned long long) misses, (unsigned long long) lookups, (unsigned long long) calls);
    return true;
}

struct QsaRopeUse {
    int64_t heads = 0, reused = 0;  // Head rows, each with 32 rotated pairs.
    void note(QsaRopeRowsPath path, int64_t head_rows) {
        if (path == QsaRopeRowsPath::None) return;
        heads += head_rows;
        if (path == QsaRopeRowsPath::SharedAngles) reused += head_rows;
    }
};

template <typename ImplT>
void run_qsa_query_prep(ImplT& m, const core::QsaState& st, const core::WeightRef* wqn, const core::WeightRef* wiqn,
                        int64_t T, int64_t p0, cudaStream_t cs, QsaQuerySpan query,
                        QsaRopeChunk angles = {}, QsaRopeUse* rope_use = nullptr) {
    if (T <= 0 && query.rows <= 0) return;
    const bool fuse_nr = qsa_fuse_nr();
    const auto& rope_sc = strata::kernels::rope_scaling();
    if (T > 0) {
        if (fuse_nr) {
            const auto path = rms_rope_rows(m.Qf, kQFull, 2 * kHeadDim, m.q, kQW, (const float*) wqn->data,
                T, kNHead, kHeadDim, EPS, p0, rope_sc, cs, angles);
            if (rope_use) rope_use->note(path, T * kNHead);
        } else {
            split_q(m.Qf, m.q, T, cs);
            rms_rows(m.q, (const float*) wqn->data, T * kNHead, kHeadDim, kHeadDim, EPS, cs);
            rope(m.q, T, kNHead, kHeadDim, kQW, p0, rope_sc, cs);
        }
        if (st.kv_rot) strata::kernels::fwht256_inplace_cuda(m.q, T * kNHead, cs);
    }
    if (query.rows > 0) {
        float* const q = m.q_idx + query.q0;
        if (fuse_nr) {
            const auto path = rms_rope_rows(q, kIdxQW, kIdxK, q, kIdxQW, (const float*) wiqn->data,
                query.rows, kIdxQHeads, kIdxK, EPS, query.pos, rope_sc, cs, angles);
            if (rope_use) rope_use->note(path, query.rows * kIdxQHeads);
        } else {
            rms_rows(q, (const float*) wiqn->data, query.rows * kIdxQHeads, kIdxK, kIdxK, EPS, cs);
            rope(q, query.rows, kIdxQHeads, kIdxK, kIdxQW, query.pos, rope_sc, cs);
        }
    }
}

template <typename ImplT>
bool run_qsa_indexer_append(ImplT& m, const core::QsaState& st, const strata::kernels::QsaShapes& s,
                            const core::WeightRef* wikn, int64_t T, int64_t p0, cudaStream_t cs, PfTimer& pt,
                            std::string& err, strata::prefill::PrefillQsaStepView view, int64_t layer = -1,
                            int swift_wave = -1, bool probe = false) {
    if (T <= 0) return true;
    const strata::kernels::QsaIndexerBuffers ib{st.idx_tail, st.idx_dead, st.idx_pooled, st.idx_block_pos};
    pt.mark(kPfQsaIdx, cs);
    try {
        const bool per_token = env_cfg::indexer_per_token();
        const auto& rope_sc = strata::kernels::rope_scaling();
        if (!per_token) {
            const bool fused = strata::kernels::native_qsa_indexer_append_batch(
                m.idx_raw, T, p0, 0, (const float*) wikn->data, EPS, ib, s, st.max_cells,
                rope_sc, cs, layer, swift_wave == 1);
            if (swift_wave >= 0 && probe && fused == (swift_wave == 1)) {
                const int64_t blocks = (p0 + T) / 4 - p0 / 4;
                if (blocks) std::fprintf(stderr,
                    "strata prefill: Swift QSA index wave mode=%d layer=%lld pos=%lld rows=%lld blocks=%lld\n",
                    swift_wave, (long long) layer, (long long) p0, (long long) T, (long long) blocks);
            }
        }
        for (int64_t t = 0; per_token && t < T; ++t) {
            const int32_t* step_t = view.device + t * strata::kernels::kStepCount;
            strata::kernels::native_qsa_indexer_append(m.idx_raw + t * kIdxK, step_t + strata::kernels::kStepPos, 0,
                                                       (const float*) wikn->data, EPS, ib, s, st.max_cells,
                                                       rope_sc, cs);
        }
    } catch (const std::exception& e) { err = std::string("prefill indexer: ") + e.what(); return false; }
    return true;
}

// ---- KVA (STRATA_KVA, research): the capture and oracle taps of the late layers' block inputs ---------------
//
// A capture run writes, for every layer at or after the split and every chunk, the chunk's multi-stream residual
// R [T, hc*n_embd] as it ENTERS the layer - exactly the vector a projector would have to produce.  One file per
// layer (`L<layer>.bin`), rows in position order, bf16 (fp32 with STRATA_KVA_CAPTURE_FP32, for parity runs): a
// reader seeks straight to a position.  The oracle mode replays such a file in place of a projector, which is how
// the state-only path is checked against the full one before any weights are fitted.
struct KvaTap {
    std::string dir;
    bool fp32 = false;
    std::vector<std::FILE*> f;      // one per layer, opened on first use
    std::vector<int64_t> next_pos;  // where the next record must start (0: nothing written yet)
    std::vector<float> host;        // one chunk's rows, fp32
    std::vector<uint16_t> bf;       // their bf16 image
    std::string err;

    KvaTap() = default;
    KvaTap(const KvaTap&) = delete;
    KvaTap& operator=(const KvaTap&) = delete;

    bool open(const std::string& d, bool is_fp32) {
        close();
        dir = d;
        fp32 = is_fp32;
        f.assign(128, nullptr);
        next_pos.assign(128, 0);
        return true;
    }
    ~KvaTap() { close(); }
    void close() {
        for (std::FILE*& p : f) { if (p != nullptr) std::fclose(p); p = nullptr; }
    }
    /// A new cold read starts: a capture file holds one prompt's rows, so every layer starts over.
    void begin_prompt() {
        close();
        if (next_pos.empty()) next_pos.assign(f.size(), 0);
        for (int64_t& p : next_pos) p = 0;
    }
    std::string path(int64_t layer) const { return dir + "/L" + std::to_string((long long) layer) + ".bin"; }

    /// The chunk's rows of `layer` from the device residual `R` - a capture.
    bool write(int64_t layer, const float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (T < 0 || D <= 0 || p0 < 0) { err = "kva capture: invalid dimensions"; return false; }
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva capture: layer out of range"; return false; }
        if (next_pos[(size_t) layer] != p0) {
            err = "kva capture: layer " + std::to_string((long long) layer) + " expects position " +
                  std::to_string((long long) next_pos[(size_t) layer]) + ", got " + std::to_string((long long) p0) +
                  " (a capture needs one cold, in-order read)";
            return false;
        }
        if (T == 0) return true;
        if (T > std::numeric_limits<int64_t>::max() / D ||
            (uint64_t) (T * D) > std::numeric_limits<size_t>::max() / 4u) {
            err = "kva capture: buffer size overflow";
            return false;
        }
        const size_t n = (size_t) (T * D);
        host.resize(n);
        if (cudaMemcpyAsync(host.data(), R, n * 4u, cudaMemcpyDeviceToHost, cs) != cudaSuccess ||
            pf_sync_stream_fast((hipStream_t) cs) != hipSuccess) {
            err = "kva capture: the residual copy failed";
            return false;
        }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "wb");
            if (p == nullptr) { err = "kva capture: cannot write " + path(layer); return false; }
        }
        if (fp32) {
            if (std::fwrite(host.data(), 4, (size_t) T * D, p) != (size_t) T * D) {
                err = "kva capture: short write to " + path(layer);
                return false;
            }
        } else {
            bf.resize((size_t) T * D);
            for (size_t i = 0; i < bf.size(); ++i) {   // round to nearest even, NaN-safe, as STRATA_PREFILL_DUMP_R_ALL does
                uint32_t u;
                std::memcpy(&u, &host[i], 4);
                if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0) u |= 0x00400000u;
                else u += 0x7fffu + ((u >> 16) & 1u);
                bf[i] = (uint16_t) (u >> 16);
            }
            if (std::fwrite(bf.data(), 2, bf.size(), p) != bf.size()) {
                err = "kva capture: short write to " + path(layer);
                return false;
            }
        }
        if (std::fflush(p) != 0) {
            err = "kva capture: flush failed for " + path(layer);
            return false;
        }
        next_pos[(size_t) layer] = p0 + T;
        return true;
    }

    /// The chunk's rows of `layer` into the device residual `R` - an oracle replay.
    bool read(int64_t layer, float* R, int64_t T, int64_t p0, int64_t D, cudaStream_t cs) {
        if (T < 0 || D <= 0 || p0 < 0) { err = "kva oracle: invalid dimensions"; return false; }
        if (layer < 0 || layer >= (int64_t) f.size()) { err = "kva oracle: layer out of range"; return false; }
        std::FILE*& p = f[(size_t) layer];
        if (p == nullptr) {
            p = std::fopen(path(layer).c_str(), "rb");
            if (p == nullptr) { err = "kva oracle: cannot read " + path(layer); return false; }
        }
        if (T == 0) return true;
        const int64_t esz = fp32 ? 4 : 2;
        if (T > std::numeric_limits<int64_t>::max() / D ||
            (uint64_t) (T * D) > std::numeric_limits<size_t>::max() / 4u ||
            p0 > std::numeric_limits<int64_t>::max() / D ||
            (p0 * D) > std::numeric_limits<int64_t>::max() / esz) {
            err = "kva oracle: offset or buffer size overflow";
            return false;
        }
        const int64_t n = T * D;
        const long long off = (long long) ((int64_t) p0 * D * esz);
#if defined(_WIN32)
        const bool seek_ok = _fseeki64(p, off, SEEK_SET) == 0;
#else
        const bool seek_ok = fseeko(p, (off_t) off, SEEK_SET) == 0;
#endif
        if (!seek_ok) { err = "kva oracle: cannot seek " + path(layer); return false; }
        host.resize((size_t) n);
        if (fp32) {
            const size_t got = std::fread(host.data(), 4, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
        } else {
            bf.resize((size_t) n);
            const size_t got = std::fread(bf.data(), 2, (size_t) n, p);
            if (got != (size_t) n) {
                err = "kva oracle: short read of " + path(layer) + " at position " + std::to_string((long long) p0) +
                      ": wanted " + std::to_string((long long) n) + " values, got " + std::to_string((long long) got);
                return false;
            }
            for (size_t i = 0; i < bf.size(); ++i) {   // bf16 -> fp32: the top half, exactly
                const uint32_t u = (uint32_t) bf[i] << 16;
                std::memcpy(&host[i], &u, 4);
            }
        }
        if (cudaMemcpyAsync(R, host.data(), (size_t) n * 4, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            pf_sync_stream_fast((hipStream_t) cs) != hipSuccess) {
            err = "kva oracle: the upload failed";
            return false;
        }
        return true;
    }
};
}  // namespace
