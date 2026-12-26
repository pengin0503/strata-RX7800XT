// src/q4lite/q4_engine.cu - see q4_engine.hpp
#include "q4_engine.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "q4_elastic.hpp"
#include "q4_env.hpp"

#include "q4_glue.hpp"
#include "q4_mixers.hpp"
#include "q4_loop.hpp"
#include "q4_hc.hpp"
#include "q4_moe.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "ling32_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/mrope.hpp"
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <utility>

namespace strata::q4lite {

namespace L = strata::ling32::gpu;

namespace {
bool cu_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
template <class T>
bool dalloc(T** p, size_t n, const char* what, std::string& err) {
    return cu_ok(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)), what, err);
}
// Pinned host staging buffer (cudaMallocHost / cudaFreeHost) with optional pageable fallback.
// Eliminates synchronous CPU bounce copies on ROCm/HIP SDMA and CUDA async H2D/D2H transfers.
template <class T>
struct PinnedHostBuf {
    T* ptr = nullptr;
    size_t count = 0;
    std::vector<T> fallback;

    PinnedHostBuf() = default;
    ~PinnedHostBuf() { free(); }
    PinnedHostBuf(const PinnedHostBuf&) = delete;
    PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

    bool alloc(size_t n, bool allow_fallback = true) {
        if (n == 0) { free(); return true; }
        if (n <= count && (ptr != nullptr || (allow_fallback && fallback.size() >= n))) return true;
        free();
        T* p = nullptr;
        if (cudaMallocHost(reinterpret_cast<void**>(&p), n * sizeof(T)) == cudaSuccess && p != nullptr) {
            ptr = p;
            count = n;
            return true;
        }
        (void)cudaGetLastError();
        if (!allow_fallback) return false;
        fallback.resize(n);
        count = n;
        return true;
    }
    void free() {
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
        fallback.clear();
        fallback.shrink_to_fit();
        count = 0;
    }
    T* data() { return ptr ? ptr : fallback.data(); }
    const T* data() const { return ptr ? ptr : fallback.data(); }
    size_t size() const { return count; }
    bool is_pinned() const { return ptr != nullptr; }
    void swap(PinnedHostBuf& o) noexcept {
        std::swap(ptr, o.ptr);
        std::swap(count, o.count);
        fallback.swap(o.fallback);
    }
};

// the routed-expert math of one layer (KEXP's kernels: per-expert codes 1..8; xr is the FWHT-128 rotated input)
struct MoeScratch {
    gpu::GroupWork gw;
    int* ctr = nullptr;
    bool tc = false;          // tensor-core grouped kernels for batches of >= tc_min_n tokens
    int tc_min_n = 64, tc_mode = 0;
    unsigned tc_mask = 0;     // the expert codes of the model
};
// the codes of the loaded experts: the tensor-core kernels have codes 1 and 3..8 (code 2, or no experts loaded yet: the scalar grouped kernels)
bool tc_codes_ok(const GpuModel& m, MoeScratch& ms) {
    unsigned mask = 0;
    for (int code = 0; code < 16; ++code) if (m.has_code[code]) mask |= 1u << code;
    ms.tc_mask = mask;
    return mask != 0 && (mask & ~((1u << 1) | (1u << 3) | (1u << 4) | (1u << 5) | (1u << 6) | (1u << 7) | (1u << 8))) == 0;
}
void moe_routed(const GpuModel& m, MoeScratch& ms, int grouped_min_n, int il, int N, const int* d_idx, const float* d_xr, float* d_gu, float* d_act, float* d_ye, cudaStream_t s,
                bool q4_fused_on = true, int q4_fused_blk = 4) {
    const Q4Cfg& c = m.cfg;
    const int lb = il * c.n_exp;
    const int P = N * c.top_k;
    // Hoisted fusion toggle (R33: evaluated once per forward() to avoid 80x std::getenv per decode token)
    if (N == 1 && q4_fused_on && gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)) {
        gpu::moe_experts_fused(m.d_sec4, m.d_experts, lb, d_idx, c.top_k, c.D, c.I_moe, d_xr, 0.0f, false, d_gu, d_ye, ms.ctr, m.d_slab_ptrs, s, q4_fused_blk);
    } else if (ms.tc && N >= ms.tc_min_n && ms.gw.perm && tc_codes_ok(m, ms)) {
        gpu::grouped_tc_route(ms.gw, d_idx, P, s);
        gpu::grouped_tc_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, ms.tc_mode, ms.tc_mask, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::grouped_tc_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, ms.tc_mode, ms.tc_mask, s);
    } else if (grouped_min_n > 0 && N >= grouped_min_n && ms.gw.perm) {
        gpu::grouped_route(ms.gw, d_idx, P, s);
        gpu::grouped_gu(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_xr, d_gu, s);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::grouped_dn(ms.gw, m.d_sec4, m.d_experts, lb, m.d_slab_ptrs, P, c.top_k, c.D, c.I_moe, d_act, d_ye, s);
    } else {
        gpu::moe_gu(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_xr, false, d_gu, s, m.d_slab_ptrs);
        gpu::moe_act(m.d_sec4, m.d_experts, lb, d_idx, d_gu, N, c.top_k, c.I_moe, 0.0f, false, d_act, false, s, m.d_slab_ptrs);
        gpu::moe_dn(m.d_sec4, m.d_experts, lb, d_idx, N, c.top_k, c.n_exp, c.D, c.I_moe, d_act, false, d_ye, s, m.d_slab_ptrs);
    }
}
// STRATA_Q4_TIMING=1: the host time of the PLE gather of single-token forwards (printed when the engine is destroyed)
double g_ple_ms = 0;
long g_ple_calls = 0;

}  // namespace

struct Q4Engine::Impl {
    cudaStream_t s = nullptr, s2 = nullptr;   // s2: the shared expert runs beside the router and the routed experts
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    std::unique_ptr<Mixers> mix;
    std::unique_ptr<LoopAdapter> loop;   // opt.loop_passes >= 2
    bool loop_bypass = false;            // set_loop_bypass: the stock single pass
    float *loop_anchor = nullptr, *loop_mprev = nullptr;   // [max_tokens, hc*D]: the core's input state, the previous pass's exit state
    strata::kernels::PleTable* ple = nullptr;
    PleHash hash;
    int32_t ple_ctx[2];
    std::vector<int32_t> ids_hist;     // all tokens fed so far (PLE needs only the last two; kept for debugging)
    // device buffers
    int* d_ids = nullptr;
    float *h = nullptr, *hn = nullptr, *u = nullptr, *x = nullptr, *y = nullptr, *t = nullptr, *raw = nullptr;
    float *xr = nullptr, *rlog = nullptr, *rw = nullptr, *sh_a = nullptr, *sh_y = nullptr, *sg = nullptr, *gu = nullptr, *act = nullptr, *ye = nullptr;
    int* ridx = nullptr;
    float *ple_emb = nullptr, *ple_key = nullptr, *ple_kn = nullptr, *ple_qn = nullptr, *ple_val = nullptr, *ple_gv = nullptr, *ple_gvn = nullptr, *ple_hist = nullptr, *ple_tmp = nullptr;
    float *lg = nullptr, *xlast = nullptr;
    int* d_argmax = nullptr;
    float* ple_snap = nullptr;         // speculative window: PLE conv history before the window
    int32_t ple_ctx_save[2] = {0, 0};
    int spec_pos0 = 0, spec_n = 0;
    bool spec_open = false;
    std::vector<int> spec_ids;
    // graph-based speculative windows (spec_launch): one verify graph and one commit graph per window size n = 2..16
    int* d_keep = nullptr;             // device: the accepted count of the last window
    int* d_p0 = nullptr;               // device: the position of the window's first token
    int h_p0 = 0;
    bool win_req = false, win_mode = false;
    int win_state[17] = {0};           // per n: 0 fresh, 1 warmed up (one eager window), 2 graphs captured
    cudaGraphExec_t gwin[17] = {nullptr}, gcom[17] = {nullptr};
    uint32_t win_sig = 0;              // dynamic env signature for captured window graphs
    int win_start_ctx[2] = {0, 0};
    // sampling windows (host accept): the verify graph without the accept kernel, the commit launched later with the host's keep
    bool win_sample = false;
    int win_n = 0;
    int win_stateS[17] = {0}, win_stateCS[17] = {0};
    cudaGraphExec_t gwinS[17] = {nullptr}, gcomS[17] = {nullptr};
    gpu::FilteredLogitsRow* d_filt = nullptr;
    gpu::FilteredLogitsRow* h_filt = nullptr;
    int* h_commit_stage = nullptr;
    float *rot = nullptr, *trot = nullptr, *shr = nullptr, *ple_embr = nullptr;   // FWHT-128 domain copies (all dense S_K weights live in that domain)
    bool rot_owned = false, u_owned = false, act_owned = false, ple_embr_owned = false;
    bool moe_tc_min_n_from_env = false;
    // embed_tokens on the host (12 GB cards): the S8_K rows of the N tokens are copied to d_embrows, embed_s8k then reads them with the ids 0..N-1 (d_iota)
    uint8_t *d_embrows = nullptr, *h_embstage = nullptr;
    int* d_iota = nullptr;
    size_t embrow_bytes = 0;
    MoeScratch moe;
    int32_t* d_mrope = nullptr;                 // --vision: the device table [max_ctx][3] of M-RoPE (t, h, w) per cell (mrope.hpp)
    const float* const* embd_rows = nullptr;    // set_embd_rows: picture rows of the next forward() (null entries = the token's own embedding)
    unsigned int* rctr = nullptr;   // the fused router's ticket counter
    bool graphs = true, graph_ready = false, gdn_pos_dirty = false, has_ple = false;
    std::vector<cudaGraphExec_t> gexec;   // decode graphs: one per segment between two eager points (slot 0; the graphs capture the slot's state pointers, so every slot has its own set)
    uint32_t gexec_sig = 0;               // dynamic env + n_logits signature for slot 0 decode graphs
    // --parallel: batch slots.  Slot 0's state lives in pos_ / ple_ctx / ple_hist; select_slot swaps the current slot's values into slots[cur] and loads the new one's.
    struct SlotSt { int pos = 0; int32_t ctx[2] = {0, 0}; float* hist = nullptr; std::vector<cudaGraphExec_t> gexec; uint32_t gexec_sig = 0; };
    int nslots = 1, cur = 0;
    std::vector<SlotSt> slots;
    std::vector<cudaGraphExec_t>& gx() { return cur == 0 ? gexec : slots[cur].gexec; }
    uint32_t& gx_sig() { return cur == 0 ? gexec_sig : slots[cur].gexec_sig; }
    // forward_batch: one token per row, row r = slot bslot[r] at position bpos[r]
    bool batch = false;
    std::vector<int> bslot, bpos;
    // forward_segments: the joint read of several prompts; segment j = n[j] consecutive tokens of slot sg_slot[j] from position sg_pos[j], starting at row sg_row0[j].  sg_lrow = the rows whose logits are wanted
    bool seg = false;
    std::vector<int> sg_slot, sg_row0, sg_n, sg_pos, sg_lrow;
    PinnedHostBuf<float> ple_host;     // pinned PLE H2D staging (pageable fallback if cudaMallocHost fails)
    std::vector<uint32_t> ple_rows;
    PinnedHostBuf<int> h_ids_stage;    // pinned ids H2D staging (true async SDMA from pageable caller memory)
    PinnedHostBuf<int> h_argmax_stage; // pinned argmax D2H staging
    PinnedHostBuf<float> h_logits_stage; // lazy pinned logits D2H staging (capped at 64 MiB)
    bool logits_pin_failed = false;
    static constexpr size_t kMaxPinnedLogitsBytes = 64ULL * 1024 * 1024;
    float* ensure_logits_stage(size_t elems) {
        if (logits_pin_failed || elems == 0 || elems > kMaxPinnedLogitsBytes / sizeof(float)) return nullptr;
        if (h_logits_stage.is_pinned() && h_logits_stage.size() >= elems) return h_logits_stage.data();
        if (!h_logits_stage.alloc(elems, /*allow_fallback=*/false)) {
            logits_pin_failed = true;
            return nullptr;
        }
        return h_logits_stage.data();
    }
    std::vector<int32_t> mrope_host;   // reusable host staging for set_mm_positions (zero per-call alloc)
    // the PLE rows of the NEXT prefill chunk, gathered on the host while the GPU runs this one (hint_next): valid for exactly these ids and this context
    std::vector<int32_t> hint, pre_ids;
    PinnedHostBuf<float> pre_host;     // pinned double-buffer swapped with ple_host on hint_next hit
    std::vector<uint32_t> pre_rows;
    int32_t pre_ctx[2] = {0, 0};
    bool pre_valid = false;
    int V = 0;
};

Q4Engine::Q4Engine() : p_(new Impl) {}
Q4Engine::~Q4Engine() { destroy(); }

bool Q4Engine::init(GpuModel& model, const EngineOptions& o, strata::kernels::PleTable* ple, std::string& err) {
    destroy();
    m_ = &model;
    opt = o;
    if (opt.logits_rows <= 0) opt.logits_rows = opt.max_tokens;
#if defined(STRATA_USE_HIP)
    constexpr int kTcDefault = 0;   // the HIP tensor-core paths are Ling's (gemv_sk g_tc_min_n), not these kernels
#else
    constexpr int kTcDefault = 1;   // CUDA sm_70+: tensor-core prefill is the default (STRATA_Q4_TC_MIN_N=0 / STRATA_Q4_MOE_TC=0 turn it off)
#endif
    if (opt.tc_min_n < 0) opt.tc_min_n = kTcDefault ? env_int("STRATA_Q4_TC_MIN_N", 32) : 0;
    if (opt.tc_mode < 0) opt.tc_mode = env_int("STRATA_Q4_TC_MODE", 0);
#if defined(STRATA_USE_HIP)
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", 1);   // HIP: the WMMA grouped experts are on by default (gfx11 / gfx12, golden unchanged); STRATA_Q4_MOE_TC=0 turns them off
#else
    if (opt.moe_tc < 0) opt.moe_tc = env_int("STRATA_Q4_MOE_TC", kTcDefault);
#endif
    gpu::g_dense_tc_min_n = opt.tc_min_n;   // process-wide switch of the dense projections (q4_model.hpp gemv_dense): batches with N >= tc_min_n go to the tensor-core GEMM
    gpu::g_dense_tc_mode = opt.tc_mode;
#if defined(STRATA_USE_HIP)
    bool hip_gfx11_or_12 = false, hip_gfx12 = false;
    {
        cudaDeviceProp dp{};
        if (cudaGetDeviceProperties(&dp, opt.device) == cudaSuccess) {
            hip_gfx12 = std::strncmp(dp.gcnArchName, "gfx12", 5) == 0;
            hip_gfx11_or_12 = hip_gfx12 || std::strncmp(dp.gcnArchName, "gfx11", 5) == 0;
        }
    }
#endif
    {   // STRATA_Q4_PF_I8 (0.2.27): prompt batches on the int8 tensor cores (CUDA sm_80+; the experts and the dense projections have their own overrides).  0 = off, 1 = two int8 activation slices, 2 = one.
        const auto slices = [](int v) { return v == 1 ? 2 : v == 2 ? 1 : 0; };
        int pf_default = 0;   // default ON for CUDA sm_80+ (0.2.27) and HIP gfx11 / gfx12 WMMA cards (faster on every card measured, golden in band); sm_70 / sm_75 / Pascal and RDNA2 and older stay as they were.  Kill switch: STRATA_Q4_PF_I8=0
#if !defined(STRATA_USE_HIP)
        {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, opt.device) == cudaSuccess && maj >= 8) pf_default = 1;
        }
#else
        if (hip_gfx11_or_12) pf_default = 1;
#endif
        const int all = env_int("STRATA_Q4_PF_I8", pf_default);
        gpu::g_pf_i8_moe = slices(env_int("STRATA_Q4_PF_I8_MOE", all));
        gpu::g_pf_i8_dense = slices(env_int("STRATA_Q4_PF_I8_DENSE", all));
#if defined(STRATA_USE_HIP)
        // HIP: with the int8 dense GEMM on, the trunk projections of prompt batches (N >= 16) take the register-direct int8 WMMA kernel (q4_moe_i8_direct.inc) instead of Ling's fp16 GEMM;
        // STRATA_Q4_PF_I8_TRUNK=0 keeps them on Ling's (the shared expert still uses the int8 GEMM)
        if (gpu::g_pf_i8_dense > 0 && gpu::g_dense_tc_min_n == 0 && env_int("STRATA_Q4_PF_I8_TRUNK", 1) != 0) gpu::g_dense_tc_min_n = 16;
#endif
    }
    const Q4Cfg& c = model.cfg;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
#if !defined(STRATA_USE_HIP)
    {   // STRATA_Q4_D_PDL=1: programmatic dependent launch (sm_90+) for the kernels that use launch_pdl (Ling's single-token GEMVs, the hc up/mix kernel)
        int ccmaj = 0;
        cudaDeviceGetAttribute(&ccmaj, cudaDevAttrComputeCapabilityMajor, opt.device);
        if (env_starts_one("STRATA_Q4_D_PDL") && ccmaj >= 9) strata::ling32::gpu::g_pdl_on = true;
    }
#endif
#if defined(STRATA_USE_HIP)
    {   // AMD wave32 WMMA (gfx11 / gfx12): the trunk projections of prompt batches go through Ling's WMMA GEMM (exact integer weights, group-scaled hi/lo activations, tc mode 2), as the Ling engine's defaults do;
        // other AMD targets (RDNA2) keep the dp4a / float GEMV.  STRATA_Q4_TC_MIN_N=0 turns it off, n > 0 sets the batch size from which it is used.
        if (hip_gfx11_or_12) {
            ling32::gpu::g_tc_min_n = env_int("STRATA_Q4_TC_MIN_N", 16);
            ling32::gpu::g_tc_mode = 2;
            if (hip_gfx12) {
                if (ling32::gpu::g_w2_nt == 0) ling32::gpu::g_w2_nt = 4;
                if (ling32::gpu::g_w2_etn == 0) ling32::gpu::g_w2_etn = 2;
                if (ling32::gpu::g_w2_pack < 0) ling32::gpu::g_w2_pack = 1;
            } else {
                ling32::gpu::g_w2_pack = 0;
            }
        }
    }
#endif
    Impl& I = *p_;
    I.V = c.V;
    I.ple = ple;
    auto fail_init = [&]() { destroy(); return false; };
    if (!cu_ok(cudaStreamCreateWithFlags(&I.s, cudaStreamNonBlocking), "stream", err)) return fail_init();
    const char* one_stream_v = std::getenv("STRATA_Q4_ONE_STREAM");
    const bool one_stream_init = one_stream_v != nullptr && one_stream_v[0] != '\0' && one_stream_v[0] != '0';
    if (!opt.profile && !one_stream_init) {
        if (!cu_ok(cudaStreamCreateWithFlags(&I.s2, cudaStreamNonBlocking), "stream 2", err) || !cu_ok(cudaEventCreateWithFlags(&I.ev_fork, cudaEventDisableTiming), "event", err) ||
            !cu_ok(cudaEventCreateWithFlags(&I.ev_join, cudaEventDisableTiming), "event", err))
            return fail_init();
    }
    const size_t M = opt.max_tokens, D = c.D, HD = c.hcD();
    const size_t gu_elems = static_cast<size_t>(c.top_k) * 2 * c.I_moe;
    const size_t act_elems = static_cast<size_t>(c.top_k) * c.I_moe;
    const size_t ye_elems = static_cast<size_t>(c.top_k) * D;
    bool ok = dalloc(&I.d_ids, M, "ids", err) && dalloc(&I.h, M * HD, "h", err) && dalloc(&I.hn, M * HD, "hn", err) &&
              dalloc(&I.x, M * D, "x", err) && dalloc(&I.y, M * D, "y", err) && dalloc(&I.t, M * c.hc_rank, "t", err) && dalloc(&I.raw, M * c.hc, "raw", err) &&
              dalloc(&I.xr, M * D, "xr", err) && dalloc(&I.rlog, M * c.n_exp, "rlog", err) && dalloc(&I.rw, M * c.top_k, "rw", err) && dalloc(&I.ridx, M * c.top_k, "ridx", err) &&
              dalloc(&I.sh_a, M * c.I_shared, "sh_a", err) && dalloc(&I.sh_y, M * D, "sh_y", err) && dalloc(&I.sg, M, "sg", err) &&
              dalloc(&I.gu, M * gu_elems, "gu", err) && dalloc(&I.ye, M * ye_elems, "ye", err) &&
              dalloc(&I.lg, static_cast<size_t>(opt.logits_rows) * c.V, "logits", err) && dalloc(&I.xlast, static_cast<size_t>(opt.logits_rows) * D, "xlast", err) &&
              dalloc(&I.trot, M * c.hc_rank, "trot", err) && dalloc(&I.shr, M * c.I_shared, "shr", err);
    if (!ok) return fail_init();
    // Non-overlapping lifetime aliasing between f_hc_read (hn/rot/u) and f_moe routed path (gu/act/ye), all serialized on stream s.
    if (gu_elems >= HD) { I.rot = I.gu; I.rot_owned = false; }
    else { if (!dalloc(&I.rot, M * HD, "rot", err)) return fail_init(); I.rot_owned = true; }
    if (ye_elems >= HD) { I.u = I.ye; I.u_owned = false; }
    else { if (!dalloc(&I.u, M * HD, "u", err)) return fail_init(); I.u_owned = true; }
    if (HD >= act_elems) { I.act = I.hn; I.act_owned = false; }
    else { if (!dalloc(&I.act, M * act_elems, "act", err)) return fail_init(); I.act_owned = true; }
    if (model.h_embed) {
        I.embrow_bytes = static_cast<size_t>(D / 256) * 262;
        std::vector<int> iota(M);
        for (size_t i = 0; i < M; ++i) iota[i] = static_cast<int>(i);
        ok = cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_embrows), M * I.embrow_bytes), "embed rows", err) && cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_embstage), M * I.embrow_bytes), "embed stage", err) &&
             dalloc(&I.d_iota, M, "iota", err) && cu_ok(cudaMemcpy(I.d_iota, iota.data(), M * sizeof(int), cudaMemcpyHostToDevice), "iota H2D", err);
        if (!ok) return fail_init();
    }
    bool has_ple = false;
    if (ple != nullptr) {
        for (const Layer& l : model.layers) has_ple = has_ple || l.ple.present;
    }
    I.has_ple = has_ple;
#if defined(STRATA_USE_HIP)
    // HIP graphs cost more than they save on RDNA3 (gfx1101): off unless STRATA_Q4_GRAPH=1
    I.graphs = env_starts_one("STRATA_Q4_GRAPH");
#else
    I.graphs = env_default_on("STRATA_Q4_GRAPH");
#endif
    if (has_ple) {
        const size_t pe = static_cast<size_t>(c.ple_dim);
        // Non-overlapping lifetime aliasing with f_hc_read / mixer scratch (all serialized on stream s before f_hc_read).
        I.ple_key = I.rot;
        I.ple_kn = I.hn;
        I.ple_qn = I.u;
        I.ple_val = I.y;
        if (pe <= HD) { I.ple_embr = I.hn; I.ple_embr_owned = false; }
        else { if (!dalloc(&I.ple_embr, M * pe, "ple_embr", err)) return fail_init(); I.ple_embr_owned = true; }
        ok = dalloc(&I.ple_emb, M * pe, "ple_emb", err) &&
             dalloc(&I.ple_gv, M * HD, "ple_gv", err) && dalloc(&I.ple_gvn, M * HD, "ple_gvn", err) &&
             dalloc(&I.ple_hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist", err) && dalloc(&I.ple_tmp, HD * (c.ple_conv_k - 1) * c.ngram, "ple_tmp", err) &&
             dalloc(&I.ple_snap, HD * (c.ple_conv_k - 1) * c.ngram, "ple_snap", err);
        if (!ok) return fail_init();
        I.ple_host.alloc(M * pe, /*allow_fallback=*/true);
        I.ple_rows.resize(M * c.ngram_heads * (c.ngram - 1));
        I.pre_rows.resize(I.ple_rows.size());
        I.hash.init(c.ngram, c.ngram_heads, c.ngram_vocab_base, c.V, c.ngram_seed, 0, c.eos_id);
    }
    if (!dalloc(&I.d_argmax, static_cast<size_t>(std::max(opt.logits_rows, 16)), "argmax", err) || !dalloc(&I.d_keep, 8, "keep", err) || !dalloc(&I.d_p0, 8, "p0", err)) return fail_init();
    (void)I.h_ids_stage.alloc(M, /*allow_fallback=*/false);
    (void)I.h_argmax_stage.alloc(static_cast<size_t>(std::max(opt.logits_rows, 16)), /*allow_fallback=*/false);
    if (!gpu::moe_init(opt.device)) { err = "moe_init failed"; return fail_init(); }
    if (!dalloc(&I.moe.ctr, 32, "moe ctr", err)) return fail_init();
    if (!cu_ok(cudaMemsetAsync(I.moe.ctr, 0, 32 * sizeof(int), I.s), "moe ctr memset", err)) return fail_init();
    if (!dalloc(&I.rctr, 32, "router ctr", err)) return fail_init();
    if (!cu_ok(cudaMemsetAsync(I.rctr, 0, 32 * sizeof(unsigned int), I.s), "router ctr memset", err)) return fail_init();
    opt.moe_tc_min_n = env_int("STRATA_Q4_D_GRP", opt.moe_tc_min_n);   // routed experts of windows with at least this many tokens: the grouped kernels (each selected expert read once for all its tokens); default 16
    I.moe_tc_min_n_from_env = env_set("STRATA_Q4_MOE_TC_MIN_N");
    if (opt.moe_tc_min_tokens < 0) opt.moe_tc_min_tokens = env_int("STRATA_Q4_MOE_TC_MIN_N", 64);
    if (opt.moe_tc_mode < 0) opt.moe_tc_mode = env_int("STRATA_Q4_MOE_TC_MODE", 0);
    I.moe.tc_min_n = opt.moe_tc_min_tokens;
    I.moe.tc_mode = opt.moe_tc_mode;
    I.moe.tc = opt.moe_tc > 0 && gpu::grouped_tc_available(opt.device);   // the expert codes are read per call (the experts may be loaded after init)
    if ((opt.moe_tc_min_n > 0 && opt.moe_tc_min_n <= static_cast<int>(M)) || I.moe.tc) {
        if (!gpu::grouped_alloc(I.moe.gw, static_cast<int>(M) * c.top_k, c.n_exp)) { err = "grouped_alloc failed"; return fail_init(); }
    }
    if (opt.loop_passes >= 2) {   // the owner's Loop: loaded before the mixers so that they know the core range
        I.loop.reset(new LoopAdapter);
        if (!I.loop->load(opt.loop_file, opt.loop_coda, opt.loop_passes, c.D, c.hc, c.n_layers, opt.max_tokens, opt.device, err)) return fail_init();
        opt.loop_core_start = I.loop->core_start();
        opt.loop_core_end = I.loop->core_end();
        if (!dalloc(&I.loop_anchor, M * HD, "loop anchor", err) || !dalloc(&I.loop_mprev, M * HD, "loop mprev", err)) return fail_init();
        I.graphs = false;   // the decode graphs know nothing of the extra passes
        std::fprintf(stderr, "q4lite: %s\n", I.loop->summary().c_str());
    }
    I.mix = make_mixers();
    if (!I.mix || !I.mix->init(model, opt, err)) {
        if (err.empty()) err = "the token mixers failed to initialise";
        return fail_init();
    }
    I.nslots = std::max(1, I.mix->slots());
    I.cur = 0;
    I.slots.assign(I.nslots, {});
    if (I.nslots > 1) {
        I.bslot.reserve(static_cast<size_t>(I.nslots));
        I.bpos.reserve(static_cast<size_t>(I.nslots));
        I.sg_slot.reserve(static_cast<size_t>(I.nslots));
        I.sg_row0.reserve(static_cast<size_t>(I.nslots));
        I.sg_n.reserve(static_cast<size_t>(I.nslots));
        I.sg_pos.reserve(static_cast<size_t>(I.nslots));
        I.sg_lrow.reserve(static_cast<size_t>(I.nslots));
    }
    for (int k = 1; k < I.nslots; ++k)
        if (I.ple_hist && !dalloc(&I.slots[k].hist, HD * (c.ple_conv_k - 1) * c.ngram, "ple_hist (slot)", err)) return fail_init();
    I.slots[0].hist = I.ple_hist;
    if (I.nslots > 1 && opt.logits_rows < I.nslots) {
        err = "--parallel: logits_rows (" + std::to_string(opt.logits_rows) + ") < slots (" + std::to_string(I.nslots) + ")";
        return fail_init();
    }
    for (int k = 0; k < I.nslots; ++k) {   // every slot starts empty
        select_slot(k);
        reset();
    }
    select_slot(0);
#if defined(__HIP_PLATFORM_AMD__)
    if (env_is_one("STRATA_SWIFT_TELEMETRY") || env_is_one("STRATA_VERBOSE")) {
        const std::string s_master = strata::swift_master::master_summary();
        std::fprintf(stderr, "[swift_master][q4_engine] %s invariants=[SCR=0B KV_FP8=0 HC_Q8=0]\n",
                     s_master.c_str());
    }
#endif
    return true;
}

int Q4Engine::slots() const { return p_ ? p_->nslots : 1; }
size_t Q4Engine::state_bytes() const { return p_ && p_->mix ? p_->mix->state_bytes() : 0; }
int Q4Engine::slot() const { return p_ ? p_->cur : 0; }
int Q4Engine::slot_pos(int k) const { return !p_ || k < 0 || k >= p_->nslots ? 0 : (k == p_->cur ? pos_ : p_->slots[k].pos); }

// the engine's per-sequence values (position, PLE context, PLE conv history, decode graphs) follow the slot; the mixers switch their state
bool Q4Engine::select_slot(int k) {
    Impl& I = *p_;
    if (k < 0 || k >= I.nslots) return false;
    if (k == I.cur) return true;
    if (I.spec_open) return false;   // a speculative window belongs to its slot until it is committed
    Impl::SlotSt& a = I.slots[I.cur];
    a.pos = pos_;
    a.ctx[0] = I.ple_ctx[0];
    a.ctx[1] = I.ple_ctx[1];
    a.hist = I.ple_hist;
    I.cur = k;
    const Impl::SlotSt& b = I.slots[k];
    pos_ = b.pos;
    I.ple_ctx[0] = b.ctx[0];
    I.ple_ctx[1] = b.ctx[1];
    I.ple_hist = b.hist;
    I.mix->set_slot(k);
    I.gdn_pos_dirty = true;   // the new slot's GDN host trackers are re-synced before its next graph decode
    I.pre_valid = false;
    I.hint.clear();
    return true;
}

void Q4Engine::destroy() {
    if (!p_) return;
    Impl& I = *p_;
    if (g_ple_calls > 0 && env_set("STRATA_Q4_TIMING")) { std::fprintf(stderr, "q4lite timing: PLE gather (host) %.1f us per single-token forward over %ld calls\n", 1000.0 * g_ple_ms / g_ple_calls, g_ple_calls); g_ple_calls = 0; g_ple_ms = 0; }
    for (cudaGraphExec_t g : I.gexec) if (g) cudaGraphExecDestroy(g);
    I.gexec.clear();
    I.gexec_sig = 0;
    I.win_sig = 0;
    for (size_t k = 0; k < I.slots.size(); ++k) {
        for (cudaGraphExec_t g : I.slots[k].gexec) if (g) cudaGraphExecDestroy(g);
        I.slots[k].gexec.clear();
        if (I.slots[k].hist && I.slots[k].hist != I.ple_hist) cudaFree(I.slots[k].hist);
    }
    I.slots.clear();
    I.nslots = 1;
    I.cur = 0;
    for (int n = 0; n < 17; ++n) {
        if (I.gwin[n]) { cudaGraphExecDestroy(I.gwin[n]); I.gwin[n] = nullptr; }
        if (I.gcom[n]) { cudaGraphExecDestroy(I.gcom[n]); I.gcom[n] = nullptr; }
        if (I.gwinS[n]) { cudaGraphExecDestroy(I.gwinS[n]); I.gwinS[n] = nullptr; }
        if (I.gcomS[n]) { cudaGraphExecDestroy(I.gcomS[n]); I.gcomS[n] = nullptr; }
        I.win_state[n] = I.win_stateS[n] = I.win_stateCS[n] = 0;
    }
    if (I.d_keep) { cudaFree(I.d_keep); I.d_keep = nullptr; }
    if (I.d_p0) { cudaFree(I.d_p0); I.d_p0 = nullptr; }
    I.graph_ready = false;
    if (I.mix) { I.mix->destroy(); I.mix.reset(); }
    if (I.loop) { I.loop->destroy(); I.loop.reset(); }
    if (I.loop_anchor) { cudaFree(I.loop_anchor); I.loop_anchor = nullptr; }
    if (I.loop_mprev) { cudaFree(I.loop_mprev); I.loop_mprev = nullptr; }
    gpu::grouped_free(I.moe.gw);
    gpu::dense_release();
    if (I.moe.ctr) { cudaFree(I.moe.ctr); I.moe.ctr = nullptr; }
    if (I.rctr) { cudaFree(I.rctr); I.rctr = nullptr; }
    if (I.rot && I.rot_owned) cudaFree(I.rot);
    if (I.u && I.u_owned) cudaFree(I.u);
    if (I.act && I.act_owned) cudaFree(I.act);
    if (I.ple_embr && I.ple_embr_owned) cudaFree(I.ple_embr);
    I.rot = I.u = I.act = I.ple_embr = nullptr;
    I.ple_key = I.ple_kn = I.ple_qn = I.ple_val = nullptr;
    I.rot_owned = I.u_owned = I.act_owned = I.ple_embr_owned = false;
    I.moe_tc_min_n_from_env = false;
    float** fp[] = {&I.h, &I.hn, &I.x, &I.y, &I.t, &I.raw, &I.xr, &I.rlog, &I.rw, &I.sh_a, &I.sh_y, &I.sg, &I.gu, &I.ye, &I.ple_emb,
                    &I.ple_gv, &I.ple_gvn, &I.ple_hist, &I.ple_tmp, &I.lg, &I.xlast, &I.trot, &I.shr, &I.ple_snap};
    for (float** p : fp) if (*p) { cudaFree(*p); *p = nullptr; }
    if (I.d_ids) { cudaFree(I.d_ids); I.d_ids = nullptr; }
    if (I.d_embrows) { cudaFree(I.d_embrows); I.d_embrows = nullptr; }
    if (I.d_mrope) { strata::kernels::mrope_table_set(nullptr); cudaFree(I.d_mrope); I.d_mrope = nullptr; }
    if (I.d_iota) { cudaFree(I.d_iota); I.d_iota = nullptr; }
    if (I.h_embstage) { cudaFreeHost(I.h_embstage); I.h_embstage = nullptr; }
    if (I.d_argmax) { cudaFree(I.d_argmax); I.d_argmax = nullptr; }
    if (I.d_filt) { cudaFree(I.d_filt); I.d_filt = nullptr; }
    if (I.h_filt) { cudaFreeHost(I.h_filt); I.h_filt = nullptr; }
    if (I.h_commit_stage) { cudaFreeHost(I.h_commit_stage); I.h_commit_stage = nullptr; }
    I.ple_host.free();
    I.pre_host.free();
    I.h_ids_stage.free();
    I.h_argmax_stage.free();
    I.h_logits_stage.free();
    I.logits_pin_failed = false;
    I.mrope_host.clear(); I.mrope_host.shrink_to_fit();
    I.ple_rows.clear(); I.ple_rows.shrink_to_fit();
    I.pre_rows.clear(); I.pre_rows.shrink_to_fit();
    I.hint.clear(); I.hint.shrink_to_fit();
    I.pre_ids.clear(); I.pre_ids.shrink_to_fit();
    I.spec_ids.clear(); I.spec_ids.shrink_to_fit();
    I.ids_hist.clear(); I.ids_hist.shrink_to_fit();
    I.spec_open = false;
    if (I.ridx) { cudaFree(I.ridx); I.ridx = nullptr; }
    if (I.s) { cudaStreamDestroy(I.s); I.s = nullptr; }
    if (I.s2) { cudaStreamDestroy(I.s2); I.s2 = nullptr; }
    if (I.ev_fork) { cudaEventDestroy(I.ev_fork); I.ev_fork = nullptr; }
    if (I.ev_join) { cudaEventDestroy(I.ev_join); I.ev_join = nullptr; }
    m_ = nullptr;
}

void Q4Engine::set_loop_bypass(bool b) { p_->loop_bypass = b; }
bool Q4Engine::loop_loaded() const { return p_->loop != nullptr; }

void Q4Engine::set_graphs(bool on) { if (p_) p_->graphs = on && p_->graphs; }

void Q4Engine::reset() {
    Impl& I = *p_;
    pos_ = 0;
    I.ids_hist.clear();
    I.ple_ctx[0] = I.ple_ctx[1] = m_ ? m_->cfg.eos_id : 248044;
    I.pre_valid = false;
    I.hint.clear();
    if (I.ple_hist) {
        const cudaError_t ce = cudaMemsetAsync(I.ple_hist, 0, sizeof(float) * m_->cfg.hcD() * (m_->cfg.ple_conv_k - 1) * m_->cfg.ngram, I.s);
        if (ce != cudaSuccess) std::fprintf(stderr, "[q4_engine] reset cudaMemsetAsync failed: %s\n", cudaGetErrorString(ce));
    }
    if (I.mix) { if (I.nslots > 1) I.mix->reset_slot(I.cur); else I.mix->reset(); }   // with batch slots: the current slot only
    const cudaError_t se = cudaStreamSynchronize(I.s);
    if (se != cudaSuccess) std::fprintf(stderr, "[q4_engine] reset cudaStreamSynchronize failed: %s\n", cudaGetErrorString(se));
}

bool Q4Engine::mm_enabled() const { return p_ && p_->d_mrope != nullptr; }

bool Q4Engine::enable_mm(std::string& err) {
    if (!p_ || !m_) { err = "enable_mm: engine not initialised"; return false; }
    Impl& I = *p_;
    if (I.d_mrope) return true;
    if (!cu_ok(cudaSetDevice(opt.device), "cudaSetDevice", err)) return false;
    const size_t n = static_cast<size_t>(opt.max_ctx) * 3;
    if (!cu_ok(cudaMalloc(reinterpret_cast<void**>(&I.d_mrope), n * sizeof(int32_t)), "mrope table", err)) { I.d_mrope = nullptr; return false; }
    if (!set_mm_positions(nullptr, 0, err)) { cudaFree(I.d_mrope); I.d_mrope = nullptr; return false; }
    strata::kernels::mrope_table_set(I.d_mrope);
    return true;
}

bool Q4Engine::set_mm_positions(const int32_t* tab, int cells, std::string& err) {
    if (!p_ || !p_->d_mrope) { err = "pictures are not enabled"; return false; }
    Impl& I = *p_;
    const int total = opt.max_ctx;
    if (cells < 0 || cells > total) { err = "set_mm_positions: too many cells"; return false; }
    I.mrope_host.resize(static_cast<size_t>(total) * 3);
    for (int c = 0; c < total; ++c) {
        for (int a = 0; a < 3; ++a) I.mrope_host[static_cast<size_t>(c) * 3 + a] = (tab && c < cells) ? tab[static_cast<size_t>(c) * 3 + a] : c;   // cells past the table: text (identity)
    }
    if (!cu_ok(cudaMemcpyAsync(I.d_mrope, I.mrope_host.data(), I.mrope_host.size() * sizeof(int32_t), cudaMemcpyHostToDevice, I.s), "mrope upload", err)) return false;
    return cu_ok(cudaStreamSynchronize(I.s), "mrope sync", err);
}

void Q4Engine::set_embd_rows(const float* const* rows) { if (p_) p_->embd_rows = rows; }

void Q4Engine::hint_next(const int* ids, int n) {
    if (!p_) return;
    if (ids && n > 0) p_->hint.assign(ids, ids + n);
    else p_->hint.clear();
}

std::string Q4Engine::profile_report(bool reset) {
    std::string r;
    double tot = 0;
    for (auto& kv : prof_ms_) tot += kv.second;
    char b[160];
    for (auto& kv : prof_ms_) {
        std::snprintf(b, sizeof b, "  %-18s %8.3f ms/call  %5.1f %%\n", kv.first.c_str(), kv.second / std::max(1, prof_calls_), tot > 0 ? 100.0 * kv.second / tot : 0.0);
        r += b;
    }
    std::snprintf(b, sizeof b, "  total %.3f ms/call over %d calls\n", tot / std::max(1, prof_calls_), prof_calls_);
    r += b;
    if (reset) { prof_ms_.clear(); prof_calls_ = 0; }
    return r;
}

bool Q4Engine::last_streams(std::vector<float>& out, int rows, std::string& err) {
    if (!p_ || !m_ || rows < 0) { err = "last_streams: invalid engine state or rows"; return false; }
    const size_t HD = m_->cfg.hcD();
    out.resize(static_cast<size_t>(rows) * HD);
    if (!cu_ok(cudaMemcpyAsync(out.data(), p_->h, out.size() * sizeof(float), cudaMemcpyDeviceToHost, p_->s), "streams D2H", err)) return false;
    return cu_ok(cudaStreamSynchronize(p_->s), "streams sync", err);
}


// ---- --parallel: one decode step of B sequences.  Row r runs ids[r] in slot slots[r] (distinct slots) at that slot's next position; the dense, hyper-connection, router and expert work
// is one batch over the B rows, the GDN / attention recurrences run per slot.  Returns the logits of every row (logits [B][V]) and / or the greedy token of every row.
bool Q4Engine::forward_batch(const int* slots, const int* ids, int B, std::vector<float>* logits, std::string& err, int* argmax_out) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_batch: the engine has one slot (--parallel N)"; return false; }
    if (B < 1 || B > I.nslots || B > opt.max_tokens || B > opt.logits_rows) { err = "forward_batch: B must be 1.." + std::to_string(std::min(I.nslots, std::min(opt.max_tokens, opt.logits_rows))); return false; }
    if (I.spec_open) { err = "forward_batch: a speculative window is open"; return false; }
    I.bslot.assign(slots, slots + B);
    I.bpos.resize(B);
    for (int i = 0; i < B; ++i) {
        const int k = slots[i];
        if (k < 0 || k >= I.nslots) { err = "forward_batch: slot out of range"; return false; }
        for (int j = 0; j < i; ++j) if (slots[j] == k) { err = "forward_batch: a slot twice"; return false; }
        I.bpos[i] = slot_pos(k);
        if (I.bpos[i] + 1 > opt.max_ctx) { err = "forward_batch: context full in slot " + std::to_string(k); return false; }
        if (opt.kv_elastic) {   // the KV chunks of that slot's pools
            I.mix->set_slot(k);
            const bool ok = I.mix->ensure_ctx(I.bpos[i] + 1, err);
            I.mix->set_slot(I.cur);
            if (!ok) return false;
        }
    }
    I.pre_valid = false;
    I.hint.clear();
    // the routed experts of a batched step: the tensor-core grouped kernels from 8 rows (the scalar grouped ones are slow for 16..63 rows: 16 slots 141 -> 206 tok/s, 32 slots 226 -> 380);
    // an explicit STRATA_Q4_MOE_TC_MIN_N keeps the user's value (cached at init to avoid per-token getenv())
    const int tc_saved = I.moe.tc_min_n;
    if (!I.moe_tc_min_n_from_env && B >= 8) I.moe.tc_min_n = std::min(tc_saved, 8);
    I.batch = true;
    const bool ok = forward(ids, B, B, logits, err, argmax_out);
    I.batch = false;
    I.moe.tc_min_n = tc_saved;
    return ok;
}

// ---- --parallel: the joint read of several prompts (BCO).  Segment j = lens[j] consecutive tokens of slot slots[j] (distinct) from that slot's position; ids holds the segments one after the other.
// The dense, hyper-connection, router and expert work is one pass over all the rows (each routed expert is read once for every prompt); the recurrences / attention run per segment on the slot's state.
// logits [n][V] = the logits of the last token of each segment with want[j] != 0, in segment order.
bool Q4Engine::forward_segments(const int* slots, const int* lens, const int* want, int nseg, const int* ids, std::vector<float>* logits, std::string& err) {
    Impl& I = *p_;
    if (I.nslots < 2) { err = "forward_segments: the engine has one slot (--parallel N)"; return false; }
    if (I.loop && !I.loop_bypass) { err = "forward_segments: not with the Loop"; return false; }
    if (I.spec_open) { err = "forward_segments: a speculative window is open"; return false; }
    if (nseg < 1) { err = "forward_segments: no segment"; return false; }
    int N = 0, nl = 0;
    I.sg_slot.assign(slots, slots + nseg);
    I.sg_n.assign(lens, lens + nseg);
    I.sg_row0.resize(nseg);
    I.sg_pos.resize(nseg);
    I.sg_lrow.clear();
    for (int j = 0; j < nseg; ++j) {
        const int k = slots[j];
        if (k < 0 || k >= I.nslots) { err = "forward_segments: slot out of range"; return false; }
        for (int i = 0; i < j; ++i) if (slots[i] == k) { err = "forward_segments: a slot twice"; return false; }
        if (lens[j] < 1) { err = "forward_segments: an empty segment"; return false; }
        I.sg_row0[j] = N;
        I.sg_pos[j] = slot_pos(k);
        if (lens[j] > opt.max_tokens - N) { err = "forward_segments: too many tokens in one pass (at most " + std::to_string(opt.max_tokens) + ")"; return false; }
        N += lens[j];
        if (lens[j] > opt.max_ctx - I.sg_pos[j]) { err = "forward_segments: context full in slot " + std::to_string(k); return false; }
        if (want[j]) I.sg_lrow.push_back(N - 1);
    }
    nl = static_cast<int>(I.sg_lrow.size());
    if (N > opt.max_tokens) { err = "forward_segments: " + std::to_string(N) + " tokens in one pass (at most " + std::to_string(opt.max_tokens) + ")"; return false; }
    if (nl > opt.logits_rows) { err = "forward_segments: too many logits rows"; return false; }
    if (opt.kv_elastic) {   // the KV chunks of each slot's pools
        for (int j = 0; j < nseg; ++j) {
            I.mix->set_slot(slots[j]);
            const bool ok = I.mix->ensure_ctx(I.sg_pos[j] + lens[j], err);
            I.mix->set_slot(I.cur);
            if (!ok) return false;
        }
    }
    I.pre_valid = false;
    I.hint.clear();
    I.batch = true;
    I.seg = true;
    const bool ok = forward(ids, N, nl, nl > 0 ? logits : nullptr, err, nullptr);
    I.seg = false;
    I.batch = false;
    return ok;
}


}  // namespace strata::q4lite

#include "q4_engine_spec.inl"
