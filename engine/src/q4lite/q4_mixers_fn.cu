// src/q4lite/q4_mixers_fn.cu - the production Mixers of strata-q4-lite: GatedDeltaNet (q4_gdn) and QSA attention (q4_attn) layers on the Flash-Next kernels at the q4_lite
// geometry.  The projections are Ling's S_K GEMVs (float activations) / fp32 GEMVs on the GpuModel weights; everything between them is q4_gdn.cu / q4_attn.cu.
//
// Speculative verify (checkpoint / rollback): after checkpoint() the next forward of N <= 16 tokens runs every GDN layer in verify mode (outputs only, the recurrent
// state and the conv history are NOT written; the inputs are kept) and every attention layer with an undo record for the indexer's raw tail.  rollback(pos0, n_keep)
// then commits the first n_keep tokens (n_keep = N accepts the whole window).  A window that is not followed by rollback() is committed in full by the next forward.
#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_mixers.hpp"
#include "q4_router.hpp"
#include "q4_kv_elastic.hpp"

#include "ling32_kernels.hpp"
#include "strata/kernels/fwht.cuh"

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_bf16_router_w3_gfx1101.hpp"
#include "../kernels/hip/swift_moe_decode_w3_gfx1101.hpp"
#include "../kernels/hip/swift_moe_q81_parity_w4_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_bf16_router_w5_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp"
#include "../kernels/hip/swift_w9_split_gate_up_mmvq_gfx1101.hpp"
#include "../kernels/hip/swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp"
#include "../kernels/hip/swift_w11_no_sh_fork_fused_router_gfx1101.hpp"
#include "../kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include "../common/device_math.cuh"
#include <cstdio>
#include "q4_env.hpp"
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace strata::q4lite {
namespace {

#define MX_CK(x, err) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { (err) = std::string(#x) + ": " + cudaGetErrorString(e_); return false; } } while (0)

inline bool mixers_dev_is_warp32(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp prop{};
    const bool ok = cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.warpSize == 32;
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

inline bool is_aligned16(const void* p) { return ::strata::src_common::is_aligned16(p); }

__global__ void __launch_bounds__(32, 8)
fwht128_wave32_kernel(const float* __restrict__ x, float* __restrict__ y, int n128) {
    ::strata::kernels::fwht128_block_impl(x, y, n128);
}

inline void mixer_fwht128(const float* x, float* y, int M, int K, bool wave32_on, cudaStream_t s) {
    if (wave32_on && (K & 127) == 0 && is_aligned16(x) && is_aligned16(y)) {
        const int n128 = M * (K >> 7);
        if (n128 > 0 && n128 <= 256) {
            fwht128_wave32_kernel<<<n128, 32, 0, s>>>(x, y, n128);
            return;
        }
    }
    strata::ling32::gpu::fwht128(x, y, M, K, s);
}

class Q4Mixers final : public Mixers {
public:
    ~Q4Mixers() override { destroy(); }

    bool init(const GpuModel& m, const EngineOptions& opt, std::string& err) override {
        destroy();
        m_ = &m;
        const Q4Cfg& c = m.cfg;
        MX_CK(cudaSetDevice(opt.device), err);
        dev_ = opt.device;
        refresh_env();
        MX_CK(cudaStreamCreate(&own_), err);
        gs_.hk = c.gdn_kheads; gs_.hv = c.gdn_vheads; gs_.S = c.gdn_kdim; gs_.conv_k = c.conv_k;
        as_.nh = c.n_head; as_.nkv = c.n_kv; as_.hd = c.head_dim; as_.n_rot = c.rope_dim;
        as_.ixh = c.ix_heads; as_.ixd = c.ix_dim; as_.ixb = c.ix_group; as_.ix_budget = c.ix_budget;
        maxn_ = std::max(opt.max_tokens, kGdnVerifyMax);
        max_ctx_ = (opt.max_ctx + 3) / 4 * 4;
        D_ = c.D;
        if (!attn_set_kv_format(opt.kv_format)) { err = "unknown --kv format"; return false; }
        if (!attn_global_init(as_, max_ctx_, err)) return false;
        global_ = true;
        const int nl = c.n_layers;
        // the owner's Loop (opt.loop_passes >= 2): the core layers get T - 1 extra state slots, slot = il + pass * n_layers (set_pass picks the pass)
        T_ = std::max(1, opt.loop_passes);
        nl_ = nl;
        pass_ = 0;
        // --parallel: S_ batch slots, each with its own GDN / conv / KV state (state index = il + pass * nl + slot * nl * T_); the Loop runs with one slot
        S_ = T_ > 1 ? 1 : std::max(1, std::min(opt.slots, maxn_));
        slot_ = 0;
        base_ = 0;
        gdn_.assign(nl * T_ * S_, {});
        attn_.assign(nl * T_ * S_, {});
        pos_.assign(nl * T_ * S_, 0);
        pending_n_.assign(nl * T_ * S_, 0);
        kes_.clear();
        kes_.push_back(opt.kv_elastic);
        for (KvElastic* k : opt.kv_elastic_more) kes_.push_back(k);
        if (S_ > 1 && opt.kv_elastic && static_cast<int>(kes_.size()) < S_) { err = "--parallel with elastic KV needs one KvElastic per slot"; return false; }
        // arena
        size_t total = 0;
        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t M = (size_t) maxn_;
        const size_t proj = al(M * c.conv_dim() * 4) + al(M * c.val_dim() * 4) + 2 * al(M * gs_.hv * 4) + al(M * c.val_dim() * 4) + al(M * 2 * c.q_dim() * 4) + 2 * al(M * c.kv_dim() * 4) +
                            al(M * as_.ix_width() * 4) + al(M * c.q_dim() * 4) + al(M * c.val_dim() * 4);
        const size_t gsc = al(gdn_scratch_bytes(gs_, maxn_)), asc = al(attn_scratch_bytes(as_, maxn_, max_ctx_));
        size_t per_gdn = al(gdn_state_bytes(gs_)) + al(gdn_hist_bytes(gs_)) + al((size_t) gs_.hv * 4) + al(gdn_verify_bytes(gs_));
        ke_ = opt.kv_elastic;
        size_t per_attn = al(ke_ ? attn_state_bytes_ext(as_, max_ctx_) : attn_state_bytes(as_, max_ctx_)) + al((size_t) (2 * as_.hd + 2 * as_.ixd) * 4) + al(attn_verify_bytes(as_));
        int n_g = 0, n_a = 0;
        for (int il = 0; il < nl; ++il) (c.is_full[il] ? n_a : n_g)++;
        int x_g = 0, x_a = 0;   // the Loop's extra slots
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) (c.is_full[il] ? x_a : x_g)++;
        // slots 1.. need no verify buffers (MTP runs in slot 0 only)
        const size_t per_gdn_nv = per_gdn - al(gdn_verify_bytes(gs_)), per_attn_nv = per_attn - al(attn_verify_bytes(as_));
        KW_ = S_ > 1 ? std::min(8, S_) : 0;   // worker streams of the batched recurrences, each with its own N = 1 scratch
        const size_t wscr = static_cast<size_t>(KW_) * (al(gdn_scratch_bytes(gs_, 1)) + al(attn_scratch_bytes(as_, 1, max_ctx_)) + al(attn_decode_dev_bytes()));
        total = proj + gsc + asc + al(attn_decode_dev_bytes()) + al(attn_win_dev_bytes(as_)) + per_gdn * (n_g + x_g) + per_attn * (n_a + x_a) +
                static_cast<size_t>(S_ - 1) * (per_gdn_nv * n_g + per_attn_nv * n_a) + wscr;
        MX_CK(cudaMalloc(&arena_, total), err);
        arena_bytes_ = total;
        uint8_t* p = (uint8_t*) arena_;
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return (void*) r; };
        pj_qkv_ = (float*) take((size_t) maxn_ * c.conv_dim() * 4);
        pj_z_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        pj_a_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
        pj_b_ = (float*) take((size_t) maxn_ * gs_.hv * 4);
        pj_y_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        pj_q_ = (float*) take((size_t) maxn_ * 2 * c.q_dim() * 4);
        pj_k_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
        pj_v_ = (float*) take((size_t) maxn_ * c.kv_dim() * 4);
        pj_ix_ = (float*) take((size_t) maxn_ * as_.ix_width() * 4);
        pj_o_ = (float*) take((size_t) maxn_ * c.q_dim() * 4);
        pj_r_ = (float*) take((size_t) maxn_ * c.val_dim() * 4);
        gdn_assign_scratch(take(gsc));
        if (!attn_scratch_assign(as_, maxn_, max_ctx_, take(asc), asc_)) { err = "attn scratch"; return false; }
        if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), dec_)) { err = "attn decode buffers"; return false; }
        if (!attn_win_dev_assign(as_, take(attn_win_dev_bytes(as_)), win_)) { err = "attn window buffers"; return false; }
        wst_.assign(KW_, nullptr); wev_.assign(KW_, nullptr); wg_.assign(KW_, {}); wa_.assign(KW_, {}); wd_.assign(KW_, {});
        if (KW_ > 0) MX_CK(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming), err);
        for (int k = 0; k < KW_; ++k) {
            MX_CK(cudaStreamCreateWithFlags(&wst_[k], cudaStreamNonBlocking), err);
            MX_CK(cudaEventCreateWithFlags(&wev_[k], cudaEventDisableTiming), err);
            if (!gdn_scratch_assign(gs_, 1, take(gdn_scratch_bytes(gs_, 1)), wg_[k])) { err = "gdn worker scratch"; return false; }
            if (!attn_scratch_assign(as_, 1, max_ctx_, take(attn_scratch_bytes(as_, 1, max_ctx_)), wa_[k])) { err = "attn worker scratch"; return false; }
            if (!attn_decode_dev_assign(take(attn_decode_dev_bytes()), wd_[k])) { err = "attn worker decode buffers"; return false; }
        }
        int n_attn_seen = 0, np = 0;
        if (ke_) {   // Q4-ELASTIC: 2 virtual pools (K, V) per attention layer, the first kv_init_cells mapped now
            KvPoolSpec sp[4];
            np = attn_kv_pool_specs(as_, max_ctx_, sp);
            std::vector<KvElastic::Pool> pools;
            for (int a = 0; a < n_a + x_a; ++a)   // the Loop's extra attention slots are elastic too
                for (int j = 0; j < np; ++j) pools.push_back({sp[j].per_cell, sp[j].full});
            if (!ke_->init(pools, std::min(opt.kv_init_cells, max_ctx_), err)) return false;
            for (int k = 1; k < S_; ++k) {   // one KvElastic per extra slot: its own virtual pools, grown with that slot's context only
                std::vector<KvElastic::Pool> pk;
                for (int a = 0; a < n_a; ++a)
                    for (int j = 0; j < np; ++j) pk.push_back({sp[j].per_cell, sp[j].full});
                if (!kes_[k]->init(pk, std::min(opt.kv_init_cells, max_ctx_), err)) return false;
            }
        }
        auto assign_attn_st = [&](KvElastic* ke, int& seen, AttnState& st, const char* tag) -> bool {
            if (ke) {
                uint8_t* pl[4];
                for (int j = 0; j < np; ++j) pl[j] = ke->pool(seen * np + j);
                if (!attn_state_assign_ext(as_, max_ctx_, take(attn_state_bytes_ext(as_, max_ctx_)), pl, np, st)) { err = tag; return false; }
                ++seen;
                return true;
            }
            if (!attn_state_assign(as_, max_ctx_, take(attn_state_bytes(as_, max_ctx_)), st)) { err = tag; return false; }
            return true;
        };
        for (int il = 0; il < nl; ++il) {
            if (!c.is_full[il]) {
                G& g = gdn_[il];
                g.st.S = (float*) take(gdn_state_bytes(gs_));
                g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                float* ssm_a = (float*) take((size_t) gs_.hv * 4);
                const GdnLayer& L = m.layers[il].gdn;
                gdn_ssm_a_from_alog(L.A_log, ssm_a, gs_.hv, own_);
                g.w = GdnWeights{L.conv, ssm_a, L.dt_bias, L.norm};
                if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_)), g.vb)) { err = "gdn verify"; return false; }
            } else {
                A& a = attn_[il];
                if (!assign_attn_st(ke_, n_attn_seen, a.st, "attn state")) return false;
                float* gam = (float*) take((size_t) (2 * as_.hd + 2 * as_.ixd) * 4);
                const AttnLayer& L = m.layers[il].attn;
                attn_gamma_1pw(L.q_norm, gam, as_.hd, own_);
                attn_gamma_1pw(L.k_norm, gam + as_.hd, as_.hd, own_);
                attn_gamma_1pw(L.ix_q_ln, gam + 2 * as_.hd, as_.ixd, own_);
                attn_gamma_1pw(L.ix_k_ln, gam + 2 * as_.hd + as_.ixd, as_.ixd, own_);
                a.w = AttnWeights{gam, gam + as_.hd, gam + 2 * as_.hd, gam + 2 * as_.hd + as_.ixd};
                if (!attn_verify_assign(as_, take(attn_verify_bytes(as_)), a.vb)) { err = "attn verify"; return false; }
            }
        }
        for (int p = 1; p < T_; ++p)
            for (int il = opt.loop_core_start; il < opt.loop_core_end; ++il) {
                const int sl = il + p * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    g.st.S = (float*) take(gdn_state_bytes(gs_));
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                    if (!gdn_verify_assign(gs_, take(gdn_verify_bytes(gs_)), g.vb)) { err = "gdn verify"; return false; }
                } else {
                    A& a = attn_[sl];
                    if (!assign_attn_st(ke_, n_attn_seen, a.st, "attn state")) return false;
                    a.w = attn_[il].w;
                    if (!attn_verify_assign(as_, take(attn_verify_bytes(as_)), a.vb)) { err = "attn verify"; return false; }
                }
            }
        for (int k = 1; k < S_; ++k) {   // the batch slots 1..S-1: the same layers again, no verify buffers (T_ == 1 here: no Loop)
            int n_seen = 0;
            for (int il = 0; il < nl; ++il) {
                const int sl = il + k * nl;
                if (!c.is_full[il]) {
                    G& g = gdn_[sl];
                    g.st.S = (float*) take(gdn_state_bytes(gs_));
                    g.st.hist = (float*) take(gdn_hist_bytes(gs_));
                    g.w = gdn_[il].w;
                } else {
                    A& a = attn_[sl];
                    if (!assign_attn_st(ke_ ? kes_[k] : nullptr, n_seen, a.st, "attn state (slot)")) return false;
                    a.w = attn_[il].w;
                }
            }
        }
        MX_CK(cudaStreamSynchronize(own_), err);
        // warm-up of the graph-capturable decode kernels (lazy attributes / statics must not first run inside a stream capture)
        {
            int first = -1;
            for (int il = 0; il < nl && first < 0; ++il) if (c.is_full[il]) first = il;
            if (first >= 0) {
                MX_CK(cudaMemsetAsync(pj_q_, 0, (size_t) 2 * c.q_dim() * 4, own_), err);
                MX_CK(cudaMemsetAsync(pj_k_, 0, (size_t) c.kv_dim() * 4, own_), err);
                MX_CK(cudaMemsetAsync(pj_v_, 0, (size_t) c.kv_dim() * 4, own_), err);
                MX_CK(cudaMemsetAsync(pj_ix_, 0, (size_t) as_.ix_width() * 4, own_), err);
                attn_decode_set_pos(as_, dec_, 0, own_);
                if (!attn_decode_dev(as_, attn_[first].w, attn_[first].st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, err)) {
                    std::fprintf(stderr, "q4lite: graph-capturable attention decode unavailable (%s): attention layers stay eager\n", err.c_str());
                    err.clear();
                    cudaGetLastError();
                    dec_ok_ = false;
                } else {
                    MX_CK(cudaStreamSynchronize(own_), err);
                }
                // the window kernels (n = 2..4), eagerly once: verify + commit of one GDN and one attention layer
                if (win_ok_) {
                    int gfirst = -1;
                    for (int il = 0; il < nl && gfirst < 0; ++il) if (!c.is_full[il]) gfirst = il;
                    static constexpr int32_t one = 1;
                    MX_CK(cudaMemcpyAsync(gsc_.keep, &one, 4, cudaMemcpyHostToDevice, own_), err);
                    MX_CK(cudaMemsetAsync(pj_qkv_, 0, (size_t) 4 * c.conv_dim() * 4, own_), err);
                    MX_CK(cudaMemsetAsync(pj_z_, 0, (size_t) 4 * c.val_dim() * 4, own_), err);
                    MX_CK(cudaMemsetAsync(pj_a_, 0, (size_t) 4 * gs_.hv * 4, own_), err);
                    MX_CK(cudaMemsetAsync(pj_b_, 0, (size_t) 4 * gs_.hv * 4, own_), err);
                    for (int n = 2; n <= 4 && win_ok_; ++n) {
                        std::string e2;
                        attn_win_set_pos(as_, win_, 8, n, own_);
                        bool ok = attn_window_dev(as_, attn_[first].w, attn_[first].st, asc_, win_, attn_[first].vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, own_, e2, /*preserve_tail=*/true);
                        if (ok && gfirst >= 0) {
                            G& g = gdn_[gfirst];
                            ok = gdn_verify(gs_, g.w, g.st, gsc_, g.vb, pj_qkv_, pj_z_, pj_a_, pj_b_, n, pj_y_, own_, e2) &&
                                 gdn_commit_dev(gs_, g.w, g.st, gsc_, g.vb, n, gsc_.keep, own_, e2);
                        }
                        if (ok) ok = attn_window_commit_dev(as_, attn_[first].w, attn_[first].st, win_, attn_[first].vb, n, gsc_.keep, own_, e2, /*tail_preserved=*/true);
                        const cudaError_t se = cudaStreamSynchronize(own_);
                        const cudaError_t le = cudaGetLastError();
                        if (!ok || se != cudaSuccess || le != cudaSuccess) {
                            if (e2.empty()) e2 = cudaGetErrorString(se != cudaSuccess ? se : le);
                            std::fprintf(stderr, "q4lite: graph-capturable verify windows unavailable (%s)\n", e2.c_str());
                            win_ok_ = false;
                        }
                    }
                }
            }
        }
        reset();
        MX_CK(cudaStreamSynchronize(own_), err);
        return true;
    }

    bool dec_ok_ = true;   // the device-position decode attention passed its warm-up
    bool win_ok_ = true;   // the window kernels (n = 2..4) passed their warm-up
    void destroy() override {
        if (arena_) { cudaDeviceSynchronize(); cudaFree(arena_); arena_ = nullptr; }
        pool_stop();
        if (own_) { cudaStreamDestroy(own_); own_ = nullptr; }
        for (cudaStream_t& w : wst_) if (w) { cudaStreamDestroy(w); w = nullptr; }
        for (cudaEvent_t& e : wev_) if (e) { cudaEventDestroy(e); e = nullptr; }
        if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
        if (global_) { attn_global_release(); global_ = false; }
    }

    void reset() override {
        if (!m_) return;
        refresh_env();
        for (size_t il = 0; il < gdn_.size(); ++il) {
            if (gdn_[il].st.S) { gdn_state_reset(gs_, gdn_[il].st, own_); gdn_[il].pending = false; gdn_[il].vb.n = 0; }
            if (attn_state_present(attn_[il].st)) { attn_state_reset(as_, attn_[il].st, own_); attn_[il].vb.n = 0; }
            pos_[il] = 0;
        }
        const cudaError_t se = cudaStreamSynchronize(own_);
        verify_mode_ = false;
        if (se != cudaSuccess) {
            std::fprintf(stderr, "q4lite: Q4Mixers::reset sync failed: %s\n", cudaGetErrorString(se));
            return;
        }
        for (KvElastic* k : kes_) if (k) k->shrink_to_initial();   // a new context: the KV chunks above the first cells go back to the experts
    }

    // ---- batch slots (--parallel): every slot has its own recurrent state, conv history, KV and indexer state
    int slots() const override { return S_; }
    void set_slot(int k) override { slot_ = std::max(0, std::min(k, S_ - 1)); base_ = slot_ * nl_ * T_; }
    void reset_slot(int k) override {
        if (!m_ || k < 0 || k >= S_) return;
        const int lo = k * nl_ * T_, hi = lo + nl_ * T_;
        for (int i = lo; i < hi; ++i) {
            if (gdn_[i].st.S) { gdn_state_reset(gs_, gdn_[i].st, own_); gdn_[i].pending = false; gdn_[i].vb.n = 0; }
            if (attn_state_present(attn_[i].st)) { attn_state_reset(as_, attn_[i].st, own_); attn_[i].vb.n = 0; }
            pos_[i] = 0;
        }
        const cudaError_t se = cudaStreamSynchronize(own_);
        if (k == 0) verify_mode_ = false;
        if (se != cudaSuccess) {
            std::fprintf(stderr, "q4lite: Q4Mixers::reset_slot(%d) sync failed: %s\n", k, cudaGetErrorString(se));
            return;
        }
        if (k < static_cast<int>(kes_.size()) && kes_[k]) kes_[k]->shrink_to_initial();
    }
    // one decode token per row r of x [B][D]: row r belongs to slot slots[r] at position pos[r].  The projections run once over the B rows (the weights are read once);
    // only the recurrences / attention run per slot, on that slot's state (the kernels of the single-slot path, N = 1: the same arithmetic as a lone request)
    bool gdn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (B < 1 || B > maxn_) { err = "gdn_batch: B out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, B, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, B, pj_z_, c.val_dim(), s);
        if (B <= 4 || (wave32_on_ && B <= 16)) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, B, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, B, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, B, pj_b_, s); }
        if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                G& g = gdn_[sl];
                if (!g.st.S) { e = "gdn_batch: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
                if (!gdn_run(gs_, g.w, g.st, k >= 0 ? wg_[k] : gsc_, pj_qkv_ + static_cast<size_t>(r) * c.conv_dim(), pj_z_ + static_cast<size_t>(r) * c.val_dim(), pj_a_ + static_cast<size_t>(r) * gs_.hv,
                             pj_b_ + static_cast<size_t>(r) * gs_.hv, 1, pj_y_ + static_cast<size_t>(r) * c.val_dim(), st, e)) return false;
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        mixer_fwht128(pj_y_, pj_r_, B, c.val_dim(), wave32_on_, s);
        gemv_dense(W.out, pj_r_, B, y, D_, s);
        return true;
    }
    bool attn_batch(int il, const float* x, const float* xr, int B, const int* slots_of, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (B < 1 || B > maxn_) { err = "attn_batch: B out of range"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, B, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, B, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, B, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, B, pj_ix_, as_.ix_width(), s);
        if (!for_rows(B, s, err, [&](int r, int k, cudaStream_t st, std::string& e) {
                const int sl = il + slots_of[r] * nl_ * T_;
                A& a = attn_[sl];
                if (!attn_state_present(a.st)) { e = "attn_batch: layer " + std::to_string(il) + " is not an attention layer"; return false; }
                if (pos_of[r] != pos_[sl]) { e = "attn_batch: slot " + std::to_string(slots_of[r]) + " position " + std::to_string(pos_of[r]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
                const float* qp = pj_q_ + static_cast<size_t>(r) * 2 * c.q_dim();
                const float* kp = pj_k_ + static_cast<size_t>(r) * c.kv_dim();
                const float* vp = pj_v_ + static_cast<size_t>(r) * c.kv_dim();
                const float* ip = pj_ix_ + static_cast<size_t>(r) * as_.ix_width();
                float* op = pj_o_ + static_cast<size_t>(r) * c.q_dim();
                if (dec_ok_) {   // the same kernels as the single request's graph decode (device position record per worker)
                    const AttnDecodeDev& dd = k >= 0 ? wd_[k] : dec_;
                    attn_decode_set_pos(as_, dd, pos_of[r], st);
                    if (!attn_decode_dev(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, dd, qp, kp, vp, ip, op, st, e)) return false;
                } else if (!attn_run(as_, a.w, a.st, k >= 0 ? wa_[k] : asc_, qp, kp, vp, ip, 1, pos_of[r], op, st, e, opt_, nullptr)) {
                    return false;
                }
                pos_[sl] = pos_of[r] + 1;
                return true;
            })) return false;
        mixer_fwht128(pj_o_, pj_r_, B, c.q_dim(), wave32_on_, s);
        gemv_dense(W.o, pj_r_, B, y, D_, s);
        return true;
    }

    bool gdn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        if (N < 1 || N > maxn_) { err = "gdn_seg: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.qkv, xr, N, pj_qkv_, c.conv_dim(), s);
        gemv_dense(W.z, xr, N, pj_z_, c.val_dim(), s);
        if (N <= 4 || (wave32_on_ && N <= 16)) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else { L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s); }
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            G& g = gdn_[sl];
            if (!g.st.S) { err = "gdn_seg: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
            if (g.pending) { err = "gdn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_ + r * c.conv_dim(), pj_z_ + r * c.val_dim(), pj_a_ + r * gs_.hv, pj_b_ + r * gs_.hv, nn[j], pj_y_ + r * c.val_dim(), s, err)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        mixer_fwht128(pj_y_, pj_r_, N, c.val_dim(), wave32_on_, s);
        gemv_dense(W.out, pj_r_, N, y, D_, s);
        return true;
    }
    bool attn_seg(int il, const float* x, const float* xr, int N, int nseg, const int* slots_of, const int* row0, const int* nn, const int* pos_of, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        (void) x;
        if (N < 1 || N > maxn_) { err = "attn_seg: N out of range"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, N, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, N, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, N, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, N, pj_ix_, as_.ix_width(), s);
        for (int j = 0; j < nseg; ++j) {
            const int sl = il + slots_of[j] * nl_ * T_;
            A& a = attn_[sl];
            if (!attn_state_present(a.st)) { err = "attn_seg: layer " + std::to_string(il) + " is not an attention layer"; return false; }
            if (a.pending) { err = "attn_seg: a speculative window is open in slot " + std::to_string(slots_of[j]); return false; }
            if (pos_of[j] != pos_[sl]) { err = "attn_seg: slot " + std::to_string(slots_of[j]) + " position " + std::to_string(pos_of[j]) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[sl]); return false; }
            const size_t r = static_cast<size_t>(row0[j]);
            if (!attn_run(as_, a.w, a.st, asc_, pj_q_ + r * 2 * c.q_dim(), pj_k_ + r * c.kv_dim(), pj_v_ + r * c.kv_dim(), pj_ix_ + r * as_.ix_width(), nn[j], pos_of[j], pj_o_ + r * c.q_dim(), s, err, opt_, nullptr)) return false;
            pos_[sl] = pos_of[j] + nn[j];
        }
        mixer_fwht128(pj_o_, pj_r_, N, c.q_dim(), wave32_on_, s);
        gemv_dense(W.o, pj_r_, N, y, D_, s);
        return true;
    }

    bool gdn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_ + base_;   // the state slot of the current Loop pass (pass 0: the layer itself) and of the current batch slot
        G& g = gdn_[il];
        if (!g.st.S) { err = "gdn: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        if (g.pending) {   // an earlier window that was not rolled back: all of it was accepted
            if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, g.vb.n, s, err)) return false;
            pos_[il] += pending_n_[il];
            g.pending = false;
        }
        // (no position check for GDN layers: graph decode replays them without the host)
        if (N < 1 || N > maxn_) { err = "gdn: N out of range"; return false; }
        const GdnLayer& W = m_->layers[il % nl_].gdn;
        const Q4Cfg& c = m_->cfg;
        const bool do_verify = verify_mode_ && N <= kGdnVerifyMax;
        // Wave 10: write QKV directly into g.vb.qkv during verify so gdn_verify skips 30x D2D copies/step.
        // Kill-switch: STRATA_Q4_GDN_QKV_LEGACY_COPY=1 restores the pj_qkv_ -> vb.qkv copy.
        float* qkv_dst = (do_verify && !gdn_qkv_legacy_copy_ && g.vb.qkv) ? g.vb.qkv : pj_qkv_;
        gemv_dense(W.qkv, xr, N, qkv_dst, c.conv_dim(), s);
        gemv_dense(W.z, xr, N, pj_z_, c.val_dim(), s);
        if (N <= 4 || (N <= 16 && (eager_verify_opt_ || wave32_on_))) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, N, pj_a_, pj_b_, s);
        else {
            L::gemv_f32(W.a, gs_.hv, D_, x, N, pj_a_, s);
            L::gemv_f32(W.b, gs_.hv, D_, x, N, pj_b_, s);
        }
        if (do_verify) {
            if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, qkv_dst, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            g.pending = true;
            pending_n_[il] = N;
        } else {
            if (verify_mode_) { err = "gdn: a verify window holds at most 16 tokens"; return false; }
            if (!gdn_run(gs_, g.w, g.st, gsc_, pj_qkv_, pj_z_, pj_a_, pj_b_, N, pj_y_, s, err)) return false;
            pos_[il] = pos0 + N;
        }
        mixer_fwht128(pj_y_, pj_r_, N, c.val_dim(), wave32_on_, s);   // out_proj is stored in the FWHT-128 domain on K
        gemv_dense(W.out, pj_r_, N, y, D_, s);
        return true;
    }

    bool attn(int il, const float* x, const float* xr, int N, int pos0, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        il += pass_ * nl_ + base_;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        if (a.pending) { a.pending = false; pos_[il] += pending_n_[il]; }   // previous window accepted in full
        if (pos0 != pos_[il]) { err = "attn: position " + std::to_string(pos0) + " does not continue layer " + std::to_string(il) + " at " + std::to_string(pos_[il]) + " (after graph decode steps call set_decode_pos for each token)"; return false; }
        if (N < 1 || N > maxn_) { err = "attn: N out of range"; return false; }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        gemv_dense(W.q, xr, N, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, N, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, N, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, N, pj_ix_, as_.ix_width(), s);
        const bool vm = verify_mode_ && N <= kAttnVerifyMax;
        if (verify_mode_ && !vm) { err = "attn: a verify window holds at most 16 tokens"; return false; }
        if (!attn_run(as_, a.w, a.st, asc_, pj_q_, pj_k_, pj_v_, pj_ix_, N, pos0, pj_o_, s, err, opt_, vm ? &a.vb : nullptr)) return false;
        if (vm) { a.pending = true; pending_n_[il] = N; } else pos_[il] = pos0 + N;
        mixer_fwht128(pj_o_, pj_r_, N, c.q_dim(), wave32_on_, s);
        gemv_dense(W.o, pj_r_, N, y, D_, s);
        return true;
    }

    bool decode_graph_ok() const override { return m_ != nullptr && !verify_mode_ && dec_ok_; }

    // the position of the next decode token goes to the device (one 1-thread kernel); the host trackers move to the position after it
    bool set_decode_pos(int pos, cudaStream_t s, std::string& err) override {
        if (!m_ || pos < 0 || pos >= max_ctx_) { err = "set_decode_pos: position out of range (max_ctx " + std::to_string(max_ctx_) + ")"; return false; }
        attn_decode_set_pos(as_, dec_, pos, s);
        for (int il = base_; il < base_ + nl_ * T_; ++il) pos_[il] = pos + 1;
        return true;
    }

    // attn() for N = 1 at the device position: capturable (see q4_attn.hpp), the host position argument is gone
    bool attn_decode(int il, const float* x, const float* xr, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il + base_];
        if (!attn_state_present(a.st)) { err = "attn_decode: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il % nl_].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        gemv_dense(W.q, xr, 1, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, 1, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, 1, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, 1, pj_ix_, as_.ix_width(), s);
        if (!attn_decode_dev(as_, a.w, a.st, asc_, dec_, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err)) return false;
        mixer_fwht128(pj_o_, pj_r_, 1, c.q_dim(), wave32_on_, s);
        gemv_dense(W.o, pj_r_, 1, y, D_, s);
        return true;
    }

    void set_pass(int p) override { pass_ = p; }

    // ---- graph-capturable speculative windows (see q4_mixers.hpp)
    bool window_graph_ok(int n) const override { return m_ != nullptr && win_ok_ && n >= 1 && n <= kGdnVerifyMax; }

    bool set_window_pos(int pos, int n, cudaStream_t s, std::string& err) override {
        if (!m_ || n < 1 || n > kGdnVerifyMax || pos < 0 || pos + n > max_ctx_) { err = "set_window_pos: out of range"; return false; }
        attn_win_set_pos(as_, win_, pos, n, s);
        return true;
    }

    bool gdn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        G& g = gdn_[il];
        if (!g.st.S) { err = "gdn_window: layer " + std::to_string(il) + " is not a GDN layer"; return false; }
        const GdnLayer& W = m_->layers[il].gdn;
        const Q4Cfg& c = m_->cfg;
        // Wave 10: write QKV directly into g.vb.qkv during verify so gdn_verify skips 30x D2D copies/step (kill-switch: STRATA_Q4_GDN_QKV_LEGACY_COPY=1).
        float* qkv_dst = (!gdn_qkv_legacy_copy_ && g.vb.qkv) ? g.vb.qkv : pj_qkv_;
        gemv_dense(W.qkv, xr, n, qkv_dst, c.conv_dim(), s);
        gemv_dense(W.z, xr, n, pj_z_, c.val_dim(), s);
        if (n <= 16) gpu::gemv_f32_pair(W.a, W.b, gs_.hv, D_, x, n, pj_a_, pj_b_, s);   // windows up to 16 rows: the same per-token arithmetic for every n
        else { L::gemv_f32(W.a, gs_.hv, D_, x, n, pj_a_, s); L::gemv_f32(W.b, gs_.hv, D_, x, n, pj_b_, s); }
        if (!gdn_verify(gs_, g.w, g.st, gsc_, g.vb, qkv_dst, pj_z_, pj_a_, pj_b_, n, pj_y_, s, err)) return false;
        mixer_fwht128(pj_y_, pj_r_, n, c.val_dim(), wave32_on_, s);
        gemv_dense(W.out, pj_r_, n, y, D_, s);
        return true;
    }

    bool attn_window(int il, const float* x, const float* xr, int n, float* y, cudaStream_t s, std::string& err) override {
        namespace L = strata::ling32::gpu;
        A& a = attn_[il];
        if (!attn_state_present(a.st)) { err = "attn_window: layer " + std::to_string(il) + " is not an attention layer"; return false; }
        const AttnLayer& W = m_->layers[il].attn;
        const Q4Cfg& c = m_->cfg;
        (void) x;
        gemv_dense(W.q, xr, n, pj_q_, 2 * c.q_dim(), s);
        gemv_dense(W.k, xr, n, pj_k_, c.kv_dim(), s);
        gemv_dense(W.v, xr, n, pj_v_, c.kv_dim(), s);
        gemv_dense(W.ix_qk, xr, n, pj_ix_, as_.ix_width(), s);
        if (!attn_window_dev(as_, a.w, a.st, asc_, win_, a.vb, n, pj_q_, pj_k_, pj_v_, pj_ix_, pj_o_, s, err, /*preserve_tail=*/true)) return false;
        mixer_fwht128(pj_o_, pj_r_, n, c.q_dim(), wave32_on_, s);
        gemv_dense(W.o, pj_r_, n, y, D_, s);
        return true;
    }

    bool commit_window(int n, const int32_t* keep_dev, cudaStream_t s, std::string& err) override {   // slot 0 (and its Loop passes) only: the other slots have no verify buffers
        for (int il = 0; il < nl_ * T_; ++il) {
            if (gdn_[il].st.S) { if (!gdn_commit_dev(gs_, gdn_[il].w, gdn_[il].st, gsc_, gdn_[il].vb, n, keep_dev, s, err)) return false; }
            else if (attn_state_present(attn_[il].st)) { if (!attn_window_commit_dev(as_, attn_[il].w, attn_[il].st, win_, attn_[il].vb, n, keep_dev, s, err, /*tail_preserved=*/true)) return false; }
        }
        return true;
    }

    void window_committed(int pos0, int n_keep) override {
        for (int il = 0; il < nl_ * T_; ++il) { pos_[il] = pos0 + n_keep; gdn_[il].pending = false; attn_[il].pending = false; }
    }

    void sync_gdn_pos(int pos) override {
        for (int il = base_; il < base_ + nl_ * T_; ++il)
            if (gdn_[il].st.S) { pos_[il] = pos; gdn_[il].pending = false; }
    }

    void checkpoint() override { verify_mode_ = true; }

    bool rollback(int pos0, int n_keep, std::string& err) override {
        cudaError_t ce = cudaDeviceSynchronize();   // the engine's stream is not ours: order the commit after its work (rollback has no stream argument)
        if (ce != cudaSuccess) { err = std::string("rollback cudaDeviceSynchronize: ") + cudaGetErrorString(ce); return false; }
        if (!rollback_async(pos0, n_keep, own_, err)) return false;
        ce = cudaStreamSynchronize(own_);
        if (ce != cudaSuccess) { err = std::string("rollback cudaStreamSynchronize: ") + cudaGetErrorString(ce); return false; }
        return true;
    }

    bool rollback_async(int pos0, int n_keep, cudaStream_t s, std::string& err) override {
        if (n_keep < 0) { err = "rollback_async: negative n_keep"; return false; }
        bool gdn_keep_written = false;
        for (int il = 0; il < nl_ * T_; ++il) {   // slot 0 only (MTP)
            G& g = gdn_[il];
            if (g.pending) {
                if (n_keep > g.vb.n) { err = "rollback_async: n_keep exceeds the window"; return false; }
                // Wave 13b: write shared gsc_.keep once for the first pending GDN layer (-29 launches/rollback).
                if (!gdn_commit(gs_, g.w, g.st, gsc_, g.vb, n_keep, s, err, /*write_keep=*/!gdn_keep_written)) return false;
                if (n_keep > 0) gdn_keep_written = true;
                g.pending = false;
                pos_[il] = pos0 + n_keep;
            }
            A& a = attn_[il];
            if (a.pending) {
                if (n_keep > a.vb.n) { err = "rollback_async: n_keep exceeds the window"; return false; }
                if (!attn_rollback(as_, a.w, a.st, asc_, a.vb, n_keep, s, err, opt_)) return false;
                a.pending = false;
                pos_[il] = pos0 + n_keep;
            }
        }
        verify_mode_ = false;
        return true;
    }

    size_t state_bytes() const override { return arena_bytes_; }
    bool ensure_ctx(int cells, std::string& err) override { KvElastic* k = slot_ < static_cast<int>(kes_.size()) ? kes_[slot_] : nullptr; return !k || k->ensure(cells, err); }   // the current slot's pools

private:
    struct G { GdnWeights w; GdnState st; GdnVerifyBuf vb; bool pending = false; };
    struct A { AttnWeights w; AttnState st; AttnVerifyBuf vb; bool pending = false; };

    void gdn_assign_scratch(void* base) { gdn_scratch_assign(gs_, maxn_, base, gsc_); }

    const GpuModel* m_ = nullptr;
    GdnShape gs_;
    AttnShape as_;
    AttnOptions opt_;
    GdnScratch gsc_;
    AttnScratch asc_;
    AttnDecodeDev dec_;
    AttnWinDev win_;
    std::vector<G> gdn_;
    std::vector<A> attn_;
    std::vector<int> pos_;
    std::vector<int> pending_n_;
    std::vector<KvElastic*> kes_;   // one per batch slot (slot 0: opt.kv_elastic)
    int pass_ = 0, T_ = 1, nl_ = 40;
    int S_ = 1, slot_ = 0, base_ = 0;   // batch slots, the current slot, its first state index
    int KW_ = 0;                          // worker streams for the per-slot recurrences of a batched step (0: run them on the caller's stream)
    std::vector<cudaStream_t> wst_;
    std::vector<cudaEvent_t> wev_;
    cudaEvent_t ev_fork_ = nullptr;
    std::vector<GdnScratch> wg_;
    std::vector<AttnScratch> wa_;
    std::vector<AttnDecodeDev> wd_;   // one device position record per worker: a batched step runs the lone-request decode kernels (attn_decode_dev) of every slot, so the K/V formats give the same bits as a single request
    // the per-slot recurrences of a batched step: row r on worker k = r % K (its own stream, scratch and host thread: the launches of 64 slots x a few kernels are what limits a single thread)
    template <class F>
    bool for_rows(int B, cudaStream_t s, std::string& err, F&& fn) {   // fn(row, worker or -1, stream, error text) -> bool
        if (KW_ <= 1 || B <= 1) {
            for (int r = 0; r < B; ++r) if (!fn(r, -1, s, err)) return false;
            return true;
        }
        pool_start();
        const int K = std::min(KW_, B);
        if (!fork_workers(B, s, err)) return false;
        // Wave 10: reuse preallocated worker error/status slots + raw thunk (eliminates 80+ heap allocs/token across 40 layers).
        for (int k = 0; k < K; ++k) {
            wok_[k] = 1;
            if (!werrs_[k].empty()) werrs_[k].clear();
        }
        pool_run(K, [&](int k) {
            for (int r = k; r < B; r += K)
                if (!fn(r, k, wst_[k], werrs_[k])) { wok_[k] = 0; return; }
        });
        if (!join_workers(B, s, err)) return false;
        for (int k = 0; k < K; ++k) if (!wok_[k]) { err = werrs_[k]; return false; }
        return true;
    }
    void pool_start() {
        if (pool_started_) return;
        pool_started_ = true;
        werrs_.resize(static_cast<size_t>(KW_));
        wok_.assign(static_cast<size_t>(KW_), 1);
        int dev = dev_;
        if (const cudaError_t ge = cudaGetDevice(&dev); ge != cudaSuccess) dev = dev_;
        for (int k = 1; k < KW_; ++k)
            pool_th_.emplace_back([this, k, dev] {
                if (const cudaError_t se = cudaSetDevice(dev); se != cudaSuccess) {
                    std::fprintf(stderr, "q4lite: worker %d cudaSetDevice(%d) failed: %s\n", k, dev, cudaGetErrorString(se));
                }
                int seen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pm_);
                    pcv_.wait(lk, [&] { return pstop_ || pgen_ != seen; });
                    if (pstop_) return;
                    seen = pgen_;
                    const int act = pact_;
                    void (*const fn)(void*, int) = pjob_fn_;
                    void* const ctx = pjob_ctx_;
                    lk.unlock();
                    if (k < act) fn(ctx, k);
                    lk.lock();
                    if (k < act && --ppend_ == 0) pdone_.notify_all();
                }
            });
    }
    template <class Fn>
    void pool_run(int K, Fn&& f) {
        using Decayed = typename std::remove_reference<Fn>::type;
        auto thunk = [](void* ctx, int k) { (*static_cast<Decayed*>(ctx))(k); };
        {
            std::lock_guard<std::mutex> lk(pm_);
            pjob_fn_ = thunk;
            pjob_ctx_ = static_cast<void*>(&f);
            pact_ = K;
            ppend_ = K - 1;
            ++pgen_;
        }
        pcv_.notify_all();
        f(0);
        std::unique_lock<std::mutex> lk(pm_);
        pdone_.wait(lk, [&] { return ppend_ == 0; });
    }
    void pool_stop() {
        {
            std::lock_guard<std::mutex> lk(pm_);
            pstop_ = true;
        }
        pcv_.notify_all();
        for (std::thread& t : pool_th_) if (t.joinable()) t.join();
        pool_th_.clear();
        werrs_.clear();
        wok_.clear();
        pool_started_ = false;
        pstop_ = false;
    }
    std::vector<std::thread> pool_th_;
    std::vector<std::string> werrs_;
    std::vector<char> wok_;
    std::mutex pm_;
    std::condition_variable pcv_, pdone_;
    void (*pjob_fn_)(void*, int) = nullptr;
    void* pjob_ctx_ = nullptr;
    int pgen_ = 0, pact_ = 0, ppend_ = 0;
    bool pstop_ = false, pool_started_ = false;
    // fork: the workers wait for everything queued on s so far; join: s waits for the workers
    bool fork_workers(int B, cudaStream_t s, std::string& err) {
        MX_CK(cudaEventRecord(ev_fork_, s), err);
        for (int k = 0; k < std::min(KW_, B); ++k) MX_CK(cudaStreamWaitEvent(wst_[k], ev_fork_, 0), err);
        return true;
    }
    bool join_workers(int B, cudaStream_t s, std::string& err) {
        for (int k = 0; k < std::min(KW_, B); ++k) {
            MX_CK(cudaEventRecord(wev_[k], wst_[k]), err);
            MX_CK(cudaStreamWaitEvent(s, wev_[k], 0), err);
        }
        return true;
    }
    void refresh_env() {
        wave32_on_ = env_is_one("STRATA_Q4_MIXERS_WAVE32") && mixers_dev_is_warp32(dev_);
        gdn_qkv_legacy_copy_ = env_starts_one("STRATA_Q4_GDN_QKV_LEGACY_COPY");
        eager_verify_opt_ = env_default_on("STRATA_Q4_EAGER_VERIFY_OPT");
#if defined(__HIP_PLATFORM_AMD__)
        namespace sw3_br = strata::kernels::swift_w3;
        namespace sw3_moe = strata::kernels::swift_moe_w3;
        namespace sw4_q81 = strata::kernels::swift_moe_q81_w4;
        namespace sw5_br = strata::kernels::swift_w5;
        namespace sw5_gr = strata::kernels::swift_asm_gr_hc_vopd_w5;
        namespace sw5_kq = strata::kernels::swift_rdna3_asm_kq_vopd_w5;
        namespace sw5_iq = strata::kernels::swift_asm_moe_iq3s_w5;
        namespace sw9_gu = strata::kernels::swift_w9_split_gate_up_mmvq;
        namespace sw10_ep = strata::kernels::swift_w10_fused_swiglu_q8;
        namespace sw11_rf = strata::kernels::swift_w11_no_sh_fork_fused_router;
        namespace sw11_v4 = strata::kernels::swift_w11_vec4_moe_combine;
        static_assert(sw3_br::kScratchBytes == 0 && sw3_moe::kScratchBytes == 0 && sw3_moe::kLdsBytes == 0, "W3 scratch/LDS invariant");
        static_assert(sw4_q81::kScratchBytes == 0 && sw4_q81::kLdsBytes == 0 && sw4_q81::kWaveSize == 32, "W4 Q8_1 parity invariant");
        static_assert(sw5_br::kScratchBytes == 0 && sw5_gr::kScratchBytes == 0u && sw5_kq::kScratchBytes == 0 && sw5_iq::kScratchBytes == 0, "W5 scratch invariant");
        static_assert(sw9_gu::kScratchBytes == 0u && sw10_ep::kScratchBytes == 0u && sw11_v4::kScratchBytes == 0u, "W9-W11 scratch invariant");
        // Removed dead Wave 3-11 bridge queries.
        (void) sw3_moe::kQ81BlockBytes; (void) sw4_q81::kQ81BlockBytes; (void) sw5_kq::kWaveSize;
#endif
    }
    int dev_ = 0;
    bool wave32_on_ = false, gdn_qkv_legacy_copy_ = false, eager_verify_opt_ = true;
    int maxn_ = 0, max_ctx_ = 0, D_ = 0;
    bool verify_mode_ = false, global_ = false;
    cudaStream_t own_ = nullptr;   // the native Flash-Next kernels refuse the legacy default stream: warm-up and rollback use this one
    KvElastic* ke_ = nullptr;
    void* arena_ = nullptr;
    size_t arena_bytes_ = 0;
    float *pj_qkv_ = nullptr, *pj_z_ = nullptr, *pj_a_ = nullptr, *pj_b_ = nullptr, *pj_y_ = nullptr, *pj_q_ = nullptr, *pj_k_ = nullptr, *pj_v_ = nullptr, *pj_ix_ = nullptr,
          *pj_o_ = nullptr, *pj_r_ = nullptr;
};

}  // namespace

std::unique_ptr<Mixers> make_mixers() { return std::unique_ptr<Mixers>(new Q4Mixers()); }

}  // namespace strata::q4lite
