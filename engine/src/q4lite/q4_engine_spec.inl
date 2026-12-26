// src/q4lite/q4_engine_spec.inl - Q4Engine::forward and speculative window/commit methods split from q4_engine.cu.
#pragma once

#include <atomic>
#include <cstdlib>

namespace strata::q4lite {

namespace {

struct SpecEnvCfg {
    bool no_fuse = false;
    bool fused_ple = true;
    bool one_stream = false;
    bool sh_fwht_fuse = true;
    bool mi_n = true;
    bool q4_fused = true;
    bool mi_graph = true;
    bool mi_eager = true;
    bool d_router = true;
    bool router_n = true;
    bool seg_gather_legacy_copy = false;
    bool ple_overlap = true;
    bool ple_eager = true;
    bool spec_scalar_legacy_h2d = false;
    bool attn_eager = false;
    bool eager_verify_opt = true;
    bool spec_commit_legacy_ple = false;
    int q4_fused_blk = 4;
};

inline bool spec_env_nonzero(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline int spec_env_strtol_clamped(const char* name, int dflt, int min_v) {
    const int parsed = strata::platform::parse_env_int(name, dflt);
    return parsed < min_v ? min_v : parsed;
}

inline SpecEnvCfg spec_env_load() {
    static std::atomic<uint32_t> g_bits{0u};
    static std::atomic<int> g_q4_fused_blk{4};
    uint32_t bits = g_bits.load(std::memory_order_acquire);
    if ((bits & 1u) == 0u) {
        uint32_t b = 1u;
        if (spec_env_nonzero("STRATA_Q4_NOFUSE")) b |= (1u << 1);
        if (env_default_on("STRATA_Q4_FUSED_PLE")) b |= (1u << 2);
        if (spec_env_nonzero("STRATA_Q4_ONE_STREAM")) b |= (1u << 3);
        if (env_default_on("STRATA_Q4_D_SH_FWHT")) b |= (1u << 4);
        if (env_default_on("STRATA_Q4_D_MI_N")) b |= (1u << 5);
        if (strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", /*fallback_mega_fuse=*/true)) b |= (1u << 6);
        if (env_default_on("STRATA_Q4_D_MI")) b |= (1u << 7);
        if (strata::core::resolve_fusion_flag("STRATA_Q4_D_MI", /*fallback_mega_fuse=*/true)) b |= (1u << 8);
        if (env_default_on("STRATA_Q4_D_ROUTER")) b |= (1u << 9);
        if (env_default_on("STRATA_Q4_ROUTER_N")) b |= (1u << 10);
        if (env_starts_one("STRATA_Q4_SEG_GATHER_LEGACY_COPY")) b |= (1u << 11);
        if (env_default_on("STRATA_Q4_D_PLE")) b |= (1u << 12);
        if (strata::core::resolve_fusion_flag("STRATA_Q4_D_PLE_EAGER", /*fallback_mega_fuse=*/true)) b |= (1u << 13);
        if (env_starts_one("STRATA_Q4_SPEC_SCALAR_LEGACY_H2D")) b |= (1u << 14);
        if (spec_env_nonzero("STRATA_Q4_ATTN_EAGER")) b |= (1u << 15);
        if (env_default_on("STRATA_Q4_EAGER_VERIFY_OPT")) b |= (1u << 16);
        if (env_starts_one("STRATA_Q4_SPEC_COMMIT_LEGACY_PLE")) b |= (1u << 17);
        const int blk = spec_env_strtol_clamped("Q4_FUSED_BLK", 4, 1);
        g_q4_fused_blk.store(blk, std::memory_order_relaxed);
        g_bits.store(b, std::memory_order_release);
        bits = b;
    }
    SpecEnvCfg cfg;
    cfg.no_fuse = (bits & (1u << 1)) != 0u;
    cfg.fused_ple = (bits & (1u << 2)) != 0u;
    cfg.one_stream = (bits & (1u << 3)) != 0u;
    cfg.sh_fwht_fuse = (bits & (1u << 4)) != 0u;
    cfg.mi_n = (bits & (1u << 5)) != 0u;
    cfg.q4_fused = (bits & (1u << 6)) != 0u;
    cfg.mi_graph = (bits & (1u << 7)) != 0u;
    cfg.mi_eager = (bits & (1u << 8)) != 0u;
    cfg.d_router = (bits & (1u << 9)) != 0u;
    cfg.router_n = (bits & (1u << 10)) != 0u;
    cfg.seg_gather_legacy_copy = (bits & (1u << 11)) != 0u;
    cfg.ple_overlap = (bits & (1u << 12)) != 0u;
    cfg.ple_eager = (bits & (1u << 13)) != 0u;
    cfg.spec_scalar_legacy_h2d = (bits & (1u << 14)) != 0u;
    cfg.attn_eager = (bits & (1u << 15)) != 0u;
    cfg.eager_verify_opt = (bits & (1u << 16)) != 0u;
    cfg.spec_commit_legacy_ple = (bits & (1u << 17)) != 0u;
    cfg.q4_fused_blk = g_q4_fused_blk.load(std::memory_order_relaxed);
    return cfg;
}

}  // namespace

bool Q4Engine::forward(const int* ids, int N, int n_logits, std::vector<float>* logits, std::string& err, int* argmax_out) {
    if (!p_ || !m_ || !p_->mix) { err = "forward: engine not initialized"; return false; }
    if (!ids) { err = "forward: null ids"; return false; }
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (N < 1 || N > opt.max_tokens) { err = "forward: N must be 1.." + std::to_string(opt.max_tokens); return false; }
    if (!I.batch && pos_ > opt.max_ctx - N) { err = "forward: context full (" + std::to_string(opt.max_ctx) + ")"; return false; }   // (a batched step checks every slot's position in forward_batch / forward_segments)
    if (!I.batch && opt.kv_elastic && !I.mix->ensure_ctx(pos_ + N, err)) return false;   // Q4-ELASTIC: map the KV chunks this call needs (the expert tier gives them up); a batched step does it per slot
    if (m_->tracker && !m_->tracker->tick(N, I.s, err)) return false;   // Q4-ELASTIC: the usage counts are read, hot experts swapped in between two forward() calls (also in batched steps: the counts cover the rows of every slot)
    if (n_logits < 0 || n_logits > N || n_logits > opt.logits_rows) { err = "forward: n_logits out of range"; return false; }
    if (I.seg && n_logits > static_cast<int>(I.sg_lrow.size())) { err = "forward: n_logits exceeds segment row table"; return false; }
    const auto t0 = I.win_req ? std::chrono::steady_clock::time_point{} : std::chrono::steady_clock::now();
    const int D = c.D, HD = c.hcD();
    cudaStream_t s = I.s;
    if (!cap_.empty()) cap_.clear();
    auto capture = [&](int il, const char* tag, const float* d, int width) {
        if (!opt.capture) return;
        std::vector<float> v(static_cast<size_t>(N) * width);
        const cudaError_t me = cudaMemcpyAsync(v.data(), d, v.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
        const cudaError_t se = (me == cudaSuccess) ? cudaStreamSynchronize(s) : me;
        if (se != cudaSuccess) {
            std::fprintf(stderr, "q4lite: capture L%d.%s failed: %s\n", il, tag, cudaGetErrorString(se));
            return;
        }
        cap_["L" + std::to_string(il) + "." + tag] = std::move(v);
    };
    auto tprev = opt.profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    auto sec = [&](const char* name) {
        if (!opt.profile) return;
        if (const cudaError_t se = cudaStreamSynchronize(s); se != cudaSuccess) {
            std::fprintf(stderr, "q4lite: profile sync %s failed: %s\n", name, cudaGetErrorString(se));
        }
        const auto t = std::chrono::steady_clock::now();
        prof_ms_[name] += std::chrono::duration<double, std::milli>(t - tprev).count();
        tprev = std::chrono::steady_clock::now();
    };
    ++prof_calls_;
    if (!m_->embed.p && !m_->h_embed) { err = "embed_tokens is neither on the device nor on the host"; return false; }
    const int* ids_src = ids;
    if (I.h_ids_stage.is_pinned() && I.h_ids_stage.size() >= static_cast<size_t>(N)) {
        std::memcpy(I.h_ids_stage.data(), ids, static_cast<size_t>(N) * sizeof(int));
        ids_src = I.h_ids_stage.data();
    }
    if (!cu_ok(cudaMemcpyAsync(I.d_ids, ids_src, static_cast<size_t>(N) * sizeof(int), cudaMemcpyHostToDevice, s), "ids H2D", err)) return false;
    if (!m_->embed.p) {   // host-resident embedding table: gather the rows of the N tokens
        for (int i = 0; i < N; ++i) {
            if (ids[i] < 0 || ids[i] >= c.V) { err = "forward: token id out of range"; return false; }
            std::memcpy(I.h_embstage + static_cast<size_t>(i) * I.embrow_bytes, m_->h_embed + static_cast<size_t>(ids[i]) * I.embrow_bytes, I.embrow_bytes);
        }
        if (!cu_ok(cudaMemcpyAsync(I.d_embrows, I.h_embstage, static_cast<size_t>(N) * I.embrow_bytes, cudaMemcpyHostToDevice, s), "embed rows H2D", err)) return false;
    }

    const float* const* embd_in = I.embd_rows;   // pictures: consumed by this call (set_embd_rows)
    I.embd_rows = nullptr;
    bool embd_fail = false;
    if (embd_in) {
        bool any = false;
        for (int i = 0; i < N && !any; ++i) any = embd_in[i] != nullptr;
        if (!any) embd_in = nullptr;
    }
    // ---- the pieces of a forward pass: every one is plain kernel launches (no host work, no sync), so a run of them can be captured into a CUDA graph
    auto f_embed = [&](cudaStream_t st) {
        if (m_->embed.p) L::embed_s8k(m_->embed.p, D, I.d_ids, N, I.x, st);
        else L::embed_s8k(I.d_embrows, D, I.d_iota, N, I.x, st);
        L::fwht128(I.x, I.xr, N, D, st);   // the embedding rows are stored in the FWHT-128 domain
        if (embd_in) {   // pictures: the encoder's rows are in the true domain already: they replace the rotated rows (eager path only: the decode graphs never see this)
            for (int i = 0; i < N;) {
                if (!embd_in[i]) { ++i; continue; }
                int j = i + 1;
                while (j < N && embd_in[j] == embd_in[j - 1] + D) ++j;   // consecutive rows of one picture are one copy
                if (cudaMemcpyAsync(I.xr + static_cast<size_t>(i) * D, embd_in[i], static_cast<size_t>(j - i) * D * sizeof(float), cudaMemcpyHostToDevice, st) != cudaSuccess) embd_fail = true;
                i = j;
            }
        }
        gpu::hc_repeat(I.xr, N, c.hc, D, I.h, st);
    };
    // hyper-connection read: h -> x (the mixed input of the sub-layer) and raw (the inject weights); optionally xr = fwht128(x)
    // Lock-free atomic env cache (zero per-forward/per-layer getenv() calls, zero static-const caching).
    const SpecEnvCfg senv = spec_env_load();
    const bool no_fuse = senv.no_fuse;
    const bool fused_ple_env = senv.fused_ple;
    const bool s8f_on = d_s8f_on();
    const bool one_stream_env = senv.one_stream;
    const bool sh_fwht_fuse = senv.sh_fwht_fuse;
    const bool mi_n_env = senv.mi_n;
    const bool q4_fused_env = senv.q4_fused;
    const int q4_fused_blk = senv.q4_fused_blk;
    const bool mi_graph_env = senv.mi_graph;
    const bool mi_eager_env = senv.mi_eager;
    const uint32_t hc_env = gpu::hc_resolve_env_flags();
    const int d_router_env = senv.d_router ? 1 : 0;
    const int router_n_env = senv.router_n ? 1 : 0;
    auto f_hc_read = [&](const HcWeights& hw, bool want_xr, cudaStream_t st) {
        float* xr_fused = (want_xr && (D & 127) == 0) ? I.xr : nullptr;
        bool did_xr = false;
        if (!no_fuse && N == 1 && s8f_on && !hw.down.qp && !hw.up.qp && hw.down.p && hw.up.p && hw.down.code == 8 && hw.up.code == 8 && (!hw.inject.p || (!hw.inject.qp && hw.inject.code == 8)) &&
            gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N)) {
            gpu::hc_read_fused_f(I.h, hw.norm, hw.down.p, hw.up.p, hw.inject.p, c.hc, D, c.hc_rank, c.eps, I.hn, I.rot, I.t, I.raw, I.x, st, xr_fused, hc_env);   // file-form S8_K, no packed copy
            did_xr = (xr_fused != nullptr);
        } else if (!no_fuse && hw.down.qp && hw.up.qp && (!hw.inject.p || hw.inject.qp) && gpu::hc_fused_ok(c.hc, D, c.hc_rank, HD, N) && (N <= 4 || I.win_mode || (I.batch && !I.seg && opt.max_tokens >= 16))) {   // 5..16 rows only in a batched step (prompt chunks keep today's unfused path)
            gpu::hc_read_fused(I.h, hw.norm, hw.down.qp, hw.down.ep, hw.up.qp, hw.up.ep, hw.inject.p ? hw.inject.qp : nullptr, hw.inject.p ? hw.inject.ep : nullptr, c.hc, D, c.hc_rank, c.eps, N, I.hn,
                               I.rot, I.t, I.raw, I.x, st, xr_fused, hc_env);
            did_xr = (xr_fused != nullptr);
        } else {
            gpu::hc_norm(I.h, hw.norm, N, c.hc, D, c.eps, I.hn, st);
            L::fwht128(I.hn, I.rot, N, HD, st);
            gemv_dense(hw.down, I.rot, N, I.t, c.hc_rank, st);
            gpu::hc_down_act(I.t, N, c.hc_rank, c.hc, st);
            L::fwht128(I.t, I.trot, N, c.hc_rank, st);
            gemv_dense(hw.up, I.trot, N, I.u, HD, st);
            gpu::hc_mix(I.u, I.hn, N, c.hc, D, I.x, st);
            if (hw.inject.p) gemv_dense(hw.inject, I.rot, N, I.raw, c.hc, st);
        }
        if (want_xr && !did_xr) L::fwht128(I.x, I.xr, N, D, st);
    };
    auto f_inject = [&](cudaStream_t st) { gpu::hc_inject(I.h, I.y, I.raw, N, c.hc, D, st); };
    std::string stage_err;   // the SSD tier's failure (f_moe cannot return one)
    auto f_moe = [&](int il, cudaStream_t st, bool fuse_inject = false, bool xr_ready = false) {
        const MoeLayer& e = m_->layers[il].moe;
        if (!xr_ready) L::fwht128(I.x, I.xr, N, D, st);   // x in the FWHT-128 domain: the shared expert's dense weights and the routed experts read it
        // the shared expert on a second stream (fork / join with events: also inside a captured graph) beside the router and the routed experts
        const bool two = !opt.profile && I.s2 && !one_stream_env;
        cudaStream_t s2 = two ? I.s2 : st;
        if (two) {
            cudaError_t ce = cudaEventRecord(I.ev_fork, st);
            if (ce == cudaSuccess) ce = cudaStreamWaitEvent(s2, I.ev_fork, 0);
            if (ce != cudaSuccess && stage_err.empty()) stage_err = cudaGetErrorString(ce);
        }
        const bool sh_min = gpu::g_pf_i8_dense > 0 && N >= 32;   // ROCm/HIP gfx1101: shared expert uses int8 WMMA GEMM at N >= 32; trunk stays on fp16 WMMA GEMM
        const bool sh_tc = N > 1 && sh_min && gpu::dense_gemm(e.sh_gate.p, e.sh_gate.code, e.sh_gate.rows, e.sh_gate.cols, e.sh_gate.qp, e.sh_gate.ep, I.xr, N, I.sh_a, c.I_shared, s2) &&
                           gpu::dense_gemm(e.sh_up.p, e.sh_up.code, e.sh_up.rows, e.sh_up.cols, e.sh_up.qp, e.sh_up.ep, I.xr, N, I.shr, c.I_shared, s2);
        if (sh_tc) {
            gpu::swiglu_mul(I.sh_a, I.shr, I.sh_a, static_cast<size_t>(N) * c.I_shared, s2);   // prefill batches: two tensor-core GEMMs + the SwiGLU
            L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
        } else if (sh_fwht_fuse && !no_fuse && (c.I_shared & 127) == 0 && (D & 255) == 0 && N <= 16 &&
                   ((c.I_shared >> 7) * ((N + 7) / 8)) <= 512) {
            gpu::gemv2_swiglu_fwht128_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, I.sh_a, I.shr, c.I_shared, s2);
        } else {
            L::gemv2_swiglu_s8(e.sh_gate.p, e.sh_up.p, c.I_shared, D, I.xr, N, 0.0f, false, I.sh_a, c.I_shared, s2);
            L::fwht128(I.sh_a, I.shr, N, c.I_shared, s2);
        }
        gemv_dense(e.sh_down, I.shr, N, I.sh_y, D, s2);
        const bool fused_router = !no_fuse && gpu::router_fused_ok(c.n_exp, D, c.top_k, N) && (N <= 4 || I.win_mode);   // 5..16 rows only in a verify window (prompt chunks and batched steps keep their path)
        if (!fused_router) L::gemv_f32(e.sh_gate_w, 1, D, I.x, N, I.sg, s2);   // BF16 tensors are plain (unrotated x)
        if (two) {
            const cudaError_t ce = cudaEventRecord(I.ev_join, s2);
            if (ce != cudaSuccess && stage_err.empty()) stage_err = cudaGetErrorString(ce);
        }
        if (fused_router) {
            gpu::router_fused(e.gate, I.x, e.sh_gate_w, c.n_exp, D, c.top_k, c.norm_topk, N, I.rlog, I.sg, I.ridx, I.rw, I.rctr, st, nullptr, d_router_env, router_n_env);   // router + shared-expert gate dot + softmax/top-k in one launch
        } else {
            L::gemv_f32(e.gate, c.n_exp, D, I.x, N, I.rlog, st);
            gpu::route_topk(I.rlog, N, c.n_exp, c.top_k, c.norm_topk, I.ridx, I.rw, st);
        }
        if (m_->d_usage) elastic_count_route(I.ridx, N * c.top_k, il, c.n_exp, m_->d_usage, st);   // Q4-ELASTIC: the usage of the experts, counted on the device
        if (opt.profile) sec("router_shared");
        if (m_->stager && !m_->stager->stage(il, N * c.top_k, I.ridx, st, stage_err) && stage_err.empty()) stage_err = "expert staging failed";   // the SSD tier: the selected experts become addressable
        moe_routed(*m_, I.moe, I.win_mode ? 0 : opt.moe_tc_min_n, il, N, I.ridx, I.xr, I.gu, I.act, I.ye, st, q4_fused_env, q4_fused_blk);
        if (opt.profile) sec("moe_routed");
        if (two) {
            const cudaError_t ce = cudaStreamWaitEvent(st, I.ev_join, 0);
            if (ce != cudaSuccess && stage_err.empty()) stage_err = cudaGetErrorString(ce);
        }
        if (fuse_inject) gpu::moe_merge_inject(I.ye, I.rw, I.sh_y, I.sg, I.raw, N, c.top_k, D, c.hc, I.h, st);   // decode graph, one token: h += y * inject weights directly
        else gpu::moe_merge(I.ye, I.rw, I.sh_y, I.sg, N, c.top_k, D, I.y, st);
    };
    auto f_final = [&](cudaStream_t st) {
        f_hc_read(m_->mixer, false, st);
        if (n_logits > 0 && I.seg) {   // the last row of each segment that wants logits
            const bool legacy_seg_gather = senv.seg_gather_legacy_copy;
            if (!legacy_seg_gather) {
                // Wave 8: zero-copy when segment rows are contiguous (including n_logits == 1), else single batched gather kernel
                bool contig = true;
                for (int j = 1; j < n_logits; ++j) {
                    if (I.sg_lrow[j] != I.sg_lrow[0] + j) { contig = false; break; }
                }
                if (contig) {
                    const float* xl = I.x + static_cast<size_t>(I.sg_lrow[0]) * D;
                    L::fwht128(xl, I.xlast, n_logits, D, st);
                } else {
                    gpu::gather_rows_f32(I.x, I.xr, I.sg_lrow.data(), n_logits, D, st);
                    L::fwht128(I.xr, I.xlast, n_logits, D, st);
                }
            } else {
                for (int j = 0; j < n_logits; ++j) {
                    if (const cudaError_t me = cudaMemcpyAsync(I.xr + static_cast<size_t>(j) * D, I.x + static_cast<size_t>(I.sg_lrow[j]) * D, static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, st); me != cudaSuccess) {
                        std::fprintf(stderr, "q4lite: legacy seg gather memcpy failed: %s\n", cudaGetErrorString(me));
                        break;
                    }
                }
                L::fwht128(I.xr, I.xlast, n_logits, D, st);
            }
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
        } else if (n_logits > 0) {
            const float* xl = I.x + static_cast<size_t>(N - n_logits) * D;
            L::fwht128(xl, I.xlast, n_logits, D, st);
            gemv_dense(m_->head, I.xlast, n_logits, I.lg, c.V, st);
        }
    };
    // PLE: host hash + SSD gather + upload (eager), then kernels
    auto e_ple_gather = [&](bool& ok) {
        if (I.pre_valid && static_cast<int>(I.pre_ids.size()) == N && std::equal(I.pre_ids.begin(), I.pre_ids.end(), ids) && I.pre_ctx[0] == I.ple_ctx[0] && I.pre_ctx[1] == I.ple_ctx[1]) {
            I.ple_host.swap(I.pre_host);   // gathered during the previous chunk
        } else {
            if (I.seg) {   // consecutive tokens of several sequences: each segment hashes with the context of its slot
                const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
                for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                    const int k = I.sg_slot[j];
                    const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                    I.hash.rows(ids + I.sg_row0[j], I.sg_n[j], cx, I.ple_rows.data() + static_cast<size_t>(I.sg_row0[j]) * stride);
                }
            } else if (I.batch) {   // one token of each of N sequences: every row has the context of its own slot
                const size_t stride = static_cast<size_t>(c.ngram_heads) * (c.ngram - 1);
                for (int i = 0; i < N; ++i) {
                    const int k = I.bslot[i];
                    const int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
                    I.hash.rows(ids + i, 1, cx, I.ple_rows.data() + i * stride);
                }
            } else {
                I.hash.rows(ids, N, I.ple_ctx, I.ple_rows.data());
            }
            if (!I.ple->gather_batch(I.ple_rows.data(), static_cast<size_t>(N), I.ple_host.data(), err)) { err = "PLE gather: " + err; ok = false; return; }
        }
        I.pre_valid = false;
        if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(N) * c.ple_dim * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) { ok = false; return; }
    };
    auto f_ple = [&](int il, cudaStream_t st) {
        const Layer& Ly = m_->layers[il];
        L::fwht128(I.ple_emb, I.ple_embr, N, c.ple_dim, st);
        gemv_dense(Ly.ple.key, I.ple_embr, N, I.ple_key, HD, st);
        gemv_dense(Ly.ple.value, I.ple_embr, N, I.ple_val, D, st);
        const bool fused_ple = !no_fuse && fused_ple_env &&
                               gpu::ple_norm_gate_norm_fused(I.ple_key, Ly.ple.norm_key, I.h, Ly.ple.norm_query,
                                                             I.ple_val, Ly.ple.norm_conv, N, c.hc, D, c.eps,
                                                             I.ple_gv, I.ple_gvn, st);
        if (!fused_ple) {
            gpu::hc_norm(I.ple_key, Ly.ple.norm_key, N, c.hc, D, c.eps, I.ple_kn, st);
            gpu::hc_norm(I.h, Ly.ple.norm_query, N, c.hc, D, c.eps, I.ple_qn, st);
            gpu::ple_gate(I.ple_kn, I.ple_qn, I.ple_val, N, c.hc, D, I.ple_gv, st);
            gpu::hc_norm(I.ple_gv, Ly.ple.norm_conv, N, c.hc, D, c.eps, I.ple_gvn, st);
        }
        if (I.seg) {   // the conv history is per sequence: one call per segment on its slot's history
            for (size_t j = 0; j < I.sg_slot.size(); ++j) {
                const int k = I.sg_slot[j];
                const size_t r0 = static_cast<size_t>(I.sg_row0[j]) * HD;
                gpu::ple_conv_add(I.h + r0, I.ple_gv + r0, I.ple_gvn + r0, Ly.ple.conv, k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, I.sg_n[j], HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.batch) {   // the conv history is per sequence: one call per row on its slot's history
            for (int i = 0; i < N; ++i) {
                const int k = I.bslot[i];
                gpu::ple_conv_add(I.h + static_cast<size_t>(i) * HD, I.ple_gv + static_cast<size_t>(i) * HD, I.ple_gvn + static_cast<size_t>(i) * HD, Ly.ple.conv,
                                  k == I.cur ? I.ple_hist : I.slots[k].hist, I.ple_tmp, 1, HD, c.ple_conv_k, c.ngram, st);
            }
        } else if (I.win_mode) gpu::ple_conv_only(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, N, HD, c.ple_conv_k, c.ngram, st);   // a verify window leaves the history to ple_hist_commit
        else gpu::ple_conv_add(I.h, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, N, HD, c.ple_conv_k, c.ngram, st);
    };

    // STRATA_Q4_D_PLE (default on, =0 off) (decode graph, one token): the PLE rows are only ISSUED here (the SSD reads run on the reader's thread) and collected just before the segment that holds the PLE layer, so the
    // GPU runs embed + the layers before it meanwhile (PleTable::issue / collect; the rows and their decode are the ones gather_batch returns)
    const bool ple_overlap = senv.ple_overlap;
    const bool ple_eager_flag = senv.ple_eager;
    const bool ple_eager_ok = I.graphs || ple_eager_flag;
    const bool ple_split = ple_overlap && I.ple && I.has_ple && N == 1 && n_logits <= 1 && !embd_in && ple_eager_ok && !I.batch && !I.seg && !opt.capture && !opt.profile && !m_->stager && !I.win_req && !I.loop;
    bool ple_collected = !ple_split;
    if (I.ple && I.has_ple) {
        bool pok = true;
        const auto tg0 = std::chrono::steady_clock::now();
        if (ple_split) {
            I.hash.rows(ids, 1, I.ple_ctx, I.ple_rows.data());
            I.pre_valid = false;
            if (!I.ple->issue(I.ple_rows.data())) { err = "PLE issue failed"; return false; }
        } else {
            e_ple_gather(pok);
        }
        if (N == 1) { g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count(); ++g_ple_calls; }
        if (!pok) return false;
    }
    if (I.win_req) {
        // ---- graph-based verify window (spec_launch): embed -> layers (window mixers: state untouched) -> head -> argmax -> accept (device keep), then the commit graph.
        // The first window of each size runs eagerly (kernel warm-up), the second one captures the two graphs, later ones launch them.  No host sync here.
        I.win_req = false;
        if (!I.mix->window_graph_ok(N)) { err = "window graphs are not available for N = " + std::to_string(N); return false; }
        if (N < 2 || N > 16 || n_logits != N) { err = "window: N must be 2..16 with logits for every row"; return false; }
        I.h_p0 = pos_;
        const bool legacy_p0_h2d = senv.spec_scalar_legacy_h2d;
        if (!legacy_p0_h2d) {
            // Wave 11: write pos_ via kernarg launch instead of tiny 4B H2D DMA copy (bit-identical)
            gpu::write_scalar_i32(I.d_p0, pos_, s);
        } else if (!cu_ok(cudaMemcpyAsync(I.d_p0, &I.h_p0, sizeof(int), cudaMemcpyHostToDevice, s), "p0 H2D", err)) return false;
        if (!I.mix->set_window_pos(pos_, N, s, err)) return false;
        I.win_mode = true; g_win_gemv = true;
        auto body_verify = [&](cudaStream_t st) -> bool {
            f_embed(st);
            for (int il = 0; il < c.n_layers; ++il) {
                const Layer& Ly = m_->layers[il];
                if (Ly.ple.present && I.ple) f_ple(il, st);
                f_hc_read(Ly.hc_attn, true, st);
                if (Ly.is_full ? !I.mix->attn_window(il, I.x, I.xr, N, I.y, st, err) : !I.mix->gdn_window(il, I.x, I.xr, N, I.y, st, err)) return false;
                f_inject(st);
                f_hc_read(Ly.hc_mlp, true, st);
                const bool fuse_mi_win = mi_n_env && N >= 2 && N <= 8 && Ly.hc_mlp.inject.p;
                f_moe(il, st, fuse_mi_win, /*xr_ready=*/true);
                if (!stage_err.empty()) { err = stage_err; return false; }
                if (!fuse_mi_win) f_inject(st);
            }
            f_final(st);
            if (!I.win_sample) {   // greedy window: the argmax of every row and the accepted count on the device; a sampling window leaves the logits to the host
                gpu::argmax_rows_q4(I.lg, N, c.V, I.d_argmax, 0, st);
                gpu::spec_accept(I.d_argmax, I.d_ids, N, I.d_keep, st);
            }
            return true;
        };
        auto body_commit = [&](cudaStream_t st) -> bool {
            if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
            if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, HD, c.ple_conv_k, c.ngram, st);
            return true;
        };
        auto capture_graph = [&](cudaGraphExec_t& ge, auto&& body) -> bool {
            if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "window graph begin", err)) return false;
            const bool bok = body(s);
            cudaGraph_t g = nullptr;
            cudaError_t e = cudaStreamEndCapture(s, &g);
            if (!bok || e != cudaSuccess || !g) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("window graph end: ") + cudaGetErrorString(e); else if (bok) err = "window graph end: null graph"; return false; }
            if (ge) { cudaGraphExecDestroy(ge); ge = nullptr; }
            e = cudaGraphInstantiate(&ge, g, 0);
            cudaGraphDestroy(g);
            if (e != cudaSuccess) { ge = nullptr; err = std::string("window graph instantiate: ") + cudaGetErrorString(e); return false; }
            return true;
        };
        const uint32_t cur_win_sig =
            (no_fuse ? 1u : 0u) | (s8f_on ? 2u : 0u) | (one_stream_env ? 4u : 0u) |
            (sh_fwht_fuse ? 8u : 0u) | (mi_n_env ? 16u : 0u) | (fused_ple_env ? 32u : 0u) |
            (d_router_env ? 64u : 0u) | (router_n_env ? 128u : 0u) | ((hc_env & 3u) << 8u) |
            (static_cast<uint32_t>(d_gemv_nmax()) << 10u);
        if (I.win_sig != cur_win_sig) {
            bool has_win_graph = false;
            for (int wn = 0; wn < 17; ++wn) {
                if (I.gwin[wn] || I.gcom[wn] || I.gwinS[wn] || I.gcomS[wn]) { has_win_graph = true; break; }
            }
            if (has_win_graph) (void)cudaStreamSynchronize(s);
            for (int wn = 0; wn < 17; ++wn) {
                if (I.gwin[wn]) { cudaGraphExecDestroy(I.gwin[wn]); I.gwin[wn] = nullptr; }
                if (I.gcom[wn]) { cudaGraphExecDestroy(I.gcom[wn]); I.gcom[wn] = nullptr; }
                if (I.gwinS[wn]) { cudaGraphExecDestroy(I.gwinS[wn]); I.gwinS[wn] = nullptr; }
                if (I.gcomS[wn]) { cudaGraphExecDestroy(I.gcomS[wn]); I.gcomS[wn] = nullptr; }
                I.win_state[wn] = 0;
                I.win_stateS[wn] = 0;
                I.win_stateCS[wn] = 0;
            }
            I.win_sig = cur_win_sig;
        }
        bool ok = true;
        if (I.win_sample) {
            if (I.win_stateS[N] == 0 || !I.graphs) {
                ok = body_verify(s);
                if (ok && I.graphs) I.win_stateS[N] = 1;
            } else {
                if (I.win_stateS[N] == 1) {
                    ok = capture_graph(I.gwinS[N], body_verify);
                    if (ok) I.win_stateS[N] = 2;
                }
                ok = ok && cu_ok(cudaGraphLaunch(I.gwinS[N], s), "window graph launch", err);
            }
        } else if (I.win_state[N] == 0 || !I.graphs) {
            ok = body_verify(s) && body_commit(s);
            if (ok && I.graphs) I.win_state[N] = 1;
        } else {
            if (I.win_state[N] == 1) {
                auto body_verify_commit = [&](cudaStream_t st) -> bool {
                    return body_verify(st) && body_commit(st);
                };
                ok = capture_graph(I.gwin[N], body_verify_commit);
                if (ok) {
                    if (I.gcom[N]) { cudaGraphExecDestroy(I.gcom[N]); I.gcom[N] = nullptr; }
                    I.win_state[N] = 2;
                }
            }
            ok = ok && cu_ok(cudaGraphLaunch(I.gwin[N], s), "window graph launch", err);
        }
        I.win_mode = false; g_win_gemv = false;
        return ok;
    }
    const bool graphs = I.graphs && !embd_in && !I.batch && !I.seg && !(I.loop && !I.loop_bypass) && N == 1 && n_logits <= 1 && !opt.capture && !opt.profile && !m_->stager;   // the SSD tier syncs the stream at every MoE layer
    if (graphs) {
        // ---- decode with CUDA graphs: the GDN / MoE / hyper-connection work between two eager points (the PLE gather, an attention mixer) is one captured graph
        if (I.gdn_pos_dirty || !I.graph_ready) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
        // attention layers inside the graph (device-side position, constant-grid kernels) when the mixers support it: the only eager point left is the PLE gather
        const bool attn_eager_env = senv.attn_eager;
        const bool attn_in_graph = I.mix->decode_graph_ok() && !attn_eager_env;
        const uint32_t cur_dec_sig =
            (no_fuse ? 1u : 0u) | (s8f_on ? 2u : 0u) | (one_stream_env ? 4u : 0u) |
            (sh_fwht_fuse ? 8u : 0u) | (mi_graph_env ? 16u : 0u) | (attn_in_graph ? 32u : 0u) |
            (n_logits > 0 ? 64u : 0u) | (fused_ple_env ? 128u : 0u) | (q4_fused_env ? 256u : 0u) |
            (d_router_env ? 512u : 0u) | (router_n_env ? 1024u : 0u) | ((hc_env & 3u) << 11u) |
            (static_cast<uint32_t>(d_gemv_nmax()) << 13u);
        if (I.gx_sig() != cur_dec_sig) {
            std::vector<cudaGraphExec_t>& gxv = I.gx();
            if (!gxv.empty()) {
                (void)cudaStreamSynchronize(s);
                for (cudaGraphExec_t g : gxv) if (g) cudaGraphExecDestroy(g);
                gxv.clear();
            }
            I.gx_sig() = cur_dec_sig;
        }
        int seg = 0;
        bool ok = true;
        auto run_seg = [&](auto&& body) -> bool {
            std::vector<cudaGraphExec_t>& gxv = I.gx();   // the current slot's graphs
            if (static_cast<int>(gxv.size()) <= seg) gxv.resize(seg + 1, nullptr);
            if (!gxv[seg]) {
                if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "graph begin", err)) return false;
                const bool bok = body(s);
                cudaGraph_t g = nullptr;
                cudaError_t e = cudaStreamEndCapture(s, &g);
                if (!bok || e != cudaSuccess || !g) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("graph end: ") + cudaGetErrorString(e); else if (bok) err = "graph end: null graph"; return false; }
                e = cudaGraphInstantiate(&gxv[seg], g, 0);
                cudaGraphDestroy(g);
                if (e != cudaSuccess) { gxv[seg] = nullptr; err = std::string("graph instantiate: ") + cudaGetErrorString(e); return false; }
            }
            ++seg;
            return cu_ok(cudaGraphLaunch(gxv[seg - 1], s), "graph launch", err);
        };
        // the sequence of segments is the same for every token: each begins where the previous eager point ended
        bool first = true;   // the first segment starts with the embedding
        if (attn_in_graph && !I.mix->set_decode_pos(pos_, s, err)) return false;
        int il = 0;
        bool carry_sub1 = false;   // layer il's attention mixer has just run eagerly: its inject and the mlp half come first in the next segment
        while (il < c.n_layers && ok) {
            const bool is_ple = m_->layers[il].ple.present && I.ple;
            if (is_ple && !ple_collected) {   // the rows issued at the top of forward: wait for them now (the GPU is busy with the segments launched so far), upload, go on
                const auto tg1 = std::chrono::steady_clock::now();
                if (!I.ple->collect(I.ple_host.data(), err)) { err = "PLE collect: " + err; return false; }
                if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(c.ple_dim) * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
                g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg1).count();
                ple_collected = true;
            }
            // one segment: [embed] [ple] ... layers ... up to (and including) the hc read of the next attention layer, or the end
            const int il0 = il;
            const bool carry = carry_sub1;
            const bool first_here = first;
            int stop_attn = -1;   // the attention layer that ends this segment
            int il_end = il0;     // Wave 9: contiguous segment range [il0, il_end] (eliminates per-token heap std::vector<int>)
            for (int l = il0; l < c.n_layers; ++l) {
                il_end = l;
                if (!attn_in_graph && m_->layers[l].is_full && !(l == il0 && carry)) { stop_attn = l; break; }
                if (l + 1 < c.n_layers && m_->layers[l + 1].ple.present && I.ple) break;   // the next layer needs a PLE gather first
            }
            ok = run_seg([&](cudaStream_t st) -> bool {
                if (first_here) f_embed(st);
                if (is_ple) f_ple(il0, st);
                for (int l = il0; l <= il_end; ++l) {
                    const Layer& Ly = m_->layers[l];
                    if (!(l == il0 && carry)) {
                        f_hc_read(Ly.hc_attn, true, st);
                        if (Ly.is_full) {
                            if (!attn_in_graph) break;   // the segment ends before the attention mixer
                            if (!I.mix->attn_decode(l, I.x, I.xr, I.y, st, err)) return false;
                        } else if (!I.mix->gdn(l, I.x, I.xr, N, pos_, I.y, st, err)) {
                            return false;
                        }
                    }
                    f_inject(st);
                    f_hc_read(Ly.hc_mlp, true, st);
                    if (mi_graph_env && Ly.hc_mlp.inject.p) {   // moe_merge + hc_inject in one launch
                        f_moe(l, st, true, /*xr_ready=*/true);
                    } else {
                        f_moe(l, st, false, /*xr_ready=*/true);
                        f_inject(st);
                    }
                }
                if (stop_attn < 0 && il_end + 1 == c.n_layers) f_final(st);
                return true;
            });
            first = false;
            if (!ok) return false;
            if (stop_attn >= 0) {
                // eager attention mixer (position-dependent host arguments), then the next segment carries on with its inject
                if (!I.mix->attn(stop_attn, I.x, I.xr, N, pos_, I.y, s, err)) return false;
                carry_sub1 = true;
                il = stop_attn;
            } else {
                carry_sub1 = false;
                il = il_end + 1;
            }
        }
        if (!ok) return false;
        bool staged_logits = false, staged_argmax = false;
        if (n_logits > 0 && logits) {
            const size_t elems = static_cast<size_t>(n_logits) * c.V;
            logits->resize(elems);
            float* lg_dst = I.ensure_logits_stage(elems);
            staged_logits = (lg_dst != nullptr);
            if (!cu_ok(cudaMemcpyAsync(staged_logits ? lg_dst : logits->data(), I.lg, elems * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
        }
        if (n_logits > 0 && argmax_out) {
            gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
            int* am_dst = argmax_out;
            if (I.h_argmax_stage.is_pinned() && I.h_argmax_stage.size() >= static_cast<size_t>(n_logits)) {
                am_dst = I.h_argmax_stage.data();
                staged_argmax = true;
            }
            if (!cu_ok(cudaMemcpyAsync(am_dst, I.d_argmax, static_cast<size_t>(n_logits) * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
        }
        if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
        if (staged_logits) std::memcpy(logits->data(), I.h_logits_stage.data(), logits->size() * sizeof(float));
        if (staged_argmax) std::memcpy(argmax_out, I.h_argmax_stage.data(), static_cast<size_t>(n_logits) * sizeof(int));
        I.graph_ready = true;
        I.gdn_pos_dirty = true;
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
        last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // ---- generic path (prefill, verify batches, capture, profile)
    if (I.gdn_pos_dirty) { I.mix->sync_gdn_pos(pos_); I.gdn_pos_dirty = false; }
    f_embed(s);
    if (embd_fail) { err = "forward: the picture rows upload failed"; return false; }
    capture(-1, "embed", I.x, D);
    sec("embed");
    const bool loop_run = I.loop != nullptr && !I.loop_bypass;
    int loop_pass = 0;   // the core pass the layer body runs for (0 = stock; the owner's Loop adds LoRAs on the passes >= 1 and on the coda)
    auto run_layer = [&](int il) -> bool {
        const Layer& Ly = m_->layers[il];
        if (opt.capture) capture(il, "h_in", I.h, HD);
        if (Ly.ple.present && I.ple) {
            if (!ple_collected) {
                const auto tg1 = std::chrono::steady_clock::now();
                if (!I.ple->collect(I.ple_host.data(), err)) { err = "PLE collect: " + err; return false; }
                if (!cu_ok(cudaMemcpyAsync(I.ple_emb, I.ple_host.data(), static_cast<size_t>(c.ple_dim) * sizeof(float), cudaMemcpyHostToDevice, s), "ple H2D", err)) return false;
                g_ple_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg1).count();
                ple_collected = true;
            }
            f_ple(il, s);
            capture(il, "after_ple", I.h, HD);
        }
        sec("ple");
        f_hc_read(Ly.hc_attn, true, s);
        sec("hc_pre");
        capture(il, "attn_x", I.x, D);
        const bool okm = I.seg ? (Ly.is_full ? I.mix->attn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err)
                                              : I.mix->gdn_seg(il, I.x, I.xr, N, static_cast<int>(I.sg_slot.size()), I.sg_slot.data(), I.sg_row0.data(), I.sg_n.data(), I.sg_pos.data(), I.y, s, err))
                         : I.batch ? (Ly.is_full ? I.mix->attn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err) : I.mix->gdn_batch(il, I.x, I.xr, N, I.bslot.data(), I.bpos.data(), I.y, s, err))
                                 : (Ly.is_full ? I.mix->attn(il, I.x, I.xr, N, pos_, I.y, s, err) : I.mix->gdn(il, I.x, I.xr, N, pos_, I.y, s, err));
        if (!okm) return false;
        if (loop_run) I.loop->lora_add(0, loop_pass, il, I.x, I.y, N, s);   // the owner's Loop: attn LoRA on the token mixer's output
        capture(il, "mixer_y", I.y, D);
        sec(Ly.is_full ? "attn" : "gdn");
        f_inject(s);
        capture(il, "h_attn", I.h, HD);
        f_hc_read(Ly.hc_mlp, true, s);
        sec("hc_pre");
        capture(il, "mlp_x", I.x, D);
        const bool fuse_mi = ((mi_eager_env && N == 1) || (mi_n_env && N >= 2 && N <= 8)) && !loop_run && !opt.capture && Ly.hc_mlp.inject.p;
        f_moe(il, s, fuse_mi, /*xr_ready=*/true);
        if (!stage_err.empty()) { err = stage_err; return false; }
        if (loop_run) I.loop->lora_add(1, loop_pass, il, I.x, I.y, N, s);   // mlp LoRA on the MoE block's output
        if (opt.capture) {
            capture(il, "moe_y", I.y, D);
            std::vector<int> ri(static_cast<size_t>(N) * c.top_k);
            std::vector<float> rwv(ri.size());
            cudaError_t ce = cudaMemcpyAsync(ri.data(), I.ridx, ri.size() * sizeof(int), cudaMemcpyDeviceToHost, s);
            if (ce == cudaSuccess) ce = cudaMemcpyAsync(rwv.data(), I.rw, rwv.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(s);
            if (ce != cudaSuccess) { err = std::string("capture route dump failed: ") + cudaGetErrorString(ce); return false; }
            std::vector<float> rf(ri.begin(), ri.end());
            cap_["L" + std::to_string(il) + ".route_idx"] = std::move(rf);
            cap_["L" + std::to_string(il) + ".route_w"] = std::move(rwv);
        }
        if (!fuse_mi) f_inject(s);
        capture(il, "h_out", I.h, HD);
        return true;
    };
    if (!loop_run) {
        for (int il = 0; il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    } else {
        // the owner's Loop (q4_loop.hpp): the stock pass over the prelude and the core, T - 1 extra core passes from the core's input state, then the coda
        LoopAdapter& LA = *I.loop;
        const size_t hb = static_cast<size_t>(N) * HD * sizeof(float);
        LA.set_flags(ids, N, pos_, s);
        for (int il = 0; il < LA.core_end(); ++il) {
            if (!run_layer(il)) return false;
            if (il == LA.core_start() - 1 && !cu_ok(cudaMemcpyAsync(I.loop_anchor, I.h, hb, cudaMemcpyDeviceToDevice, s), "loop anchor D2D", err)) return false;
        }
        if (!cu_ok(cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s), "loop mprev D2D", err)) return false;
        for (int p = 1; p < LA.passes(); ++p) {
            loop_pass = p;
            I.mix->set_pass(p);
            if (!cu_ok(cudaMemcpyAsync(I.h, I.loop_anchor, hb, cudaMemcpyDeviceToDevice, s), "loop restore D2D", err)) { I.mix->set_pass(0); return false; }
            for (int il = LA.core_start(); il < LA.core_end(); ++il) {
                LA.mixer(il, I.h, I.loop_mprev, N, s);
                if (!run_layer(il)) { I.mix->set_pass(0); return false; }
            }
            if (!cu_ok(cudaMemcpyAsync(I.loop_mprev, I.h, hb, cudaMemcpyDeviceToDevice, s), "loop mprev D2D", err)) { I.mix->set_pass(0); return false; }
        }
        loop_pass = 0;
        I.mix->set_pass(0);
        for (int il = LA.core_end(); il < c.n_layers; ++il)
            if (!run_layer(il)) return false;
    }
    f_final(s);
    if (I.ple && I.has_ple && !I.hint.empty() && !opt.profile) {
        // the whole chunk is queued: gather the PLE rows of the next chunk (host hash + table reads) while the GPU works
        const int n2 = static_cast<int>(I.hint.size());
        if (n2 <= opt.max_tokens) {
            int32_t ctx[2] = {N >= 2 ? ids[N - 2] : I.ple_ctx[1], ids[N - 1]};
            I.pre_host.alloc(I.ple_host.size(), /*allow_fallback=*/true);
            I.hash.rows(I.hint.data(), n2, ctx, I.pre_rows.data());
            std::string gerr;
            I.pre_valid = I.ple->gather_batch(I.pre_rows.data(), static_cast<size_t>(n2), I.pre_host.data(), gerr);
            I.pre_ids = I.hint;
            I.pre_ctx[0] = ctx[0];
            I.pre_ctx[1] = ctx[1];
        }
        I.hint.clear();
    }
    capture(c.n_layers, "mixer_out", I.x, D);
    sec("hc_final");
    bool staged_logits = false, staged_argmax = false;
    if (n_logits > 0 && logits) {
        const size_t elems = static_cast<size_t>(n_logits) * c.V;
        logits->resize(elems);
        float* lg_dst = I.ensure_logits_stage(elems);
        staged_logits = (lg_dst != nullptr);
        if (!cu_ok(cudaMemcpyAsync(staged_logits ? lg_dst : logits->data(), I.lg, elems * sizeof(float), cudaMemcpyDeviceToHost, s), "logits D2H", err)) return false;
    }
    if (n_logits > 0 && argmax_out) {
        gpu::argmax_rows_q4(I.lg, n_logits, c.V, I.d_argmax, 0, s);
        int* am_dst = argmax_out;
        if (I.h_argmax_stage.is_pinned() && I.h_argmax_stage.size() >= static_cast<size_t>(n_logits)) {
            am_dst = I.h_argmax_stage.data();
            staged_argmax = true;
        }
        if (!cu_ok(cudaMemcpyAsync(am_dst, I.d_argmax, static_cast<size_t>(n_logits) * sizeof(int), cudaMemcpyDeviceToHost, s), "argmax D2H", err)) return false;
    }
    if (!cu_ok(cudaStreamSynchronize(s), "forward", err)) return false;
    if (staged_logits) std::memcpy(logits->data(), I.h_logits_stage.data(), logits->size() * sizeof(float));
    if (staged_argmax) std::memcpy(argmax_out, I.h_argmax_stage.data(), static_cast<size_t>(n_logits) * sizeof(int));
    sec("head_sync");
    // PLE context: the last ngram - 1 tokens of the sequence
    if (I.seg) {   // n consecutive tokens of each segment's slot
        for (size_t j = 0; j < I.sg_slot.size(); ++j) {
            const int k = I.sg_slot[j];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            for (int i = 0; i < I.sg_n[j]; ++i) { cx[0] = cx[1]; cx[1] = ids[I.sg_row0[j] + i]; }
            if (k == I.cur) pos_ += I.sg_n[j]; else I.slots[k].pos += I.sg_n[j];
        }
    } else if (I.batch) {   // one token of each slot: that slot's context and position advance
        for (int i = 0; i < N; ++i) {
            const int k = I.bslot[i];
            int32_t* cx = k == I.cur ? I.ple_ctx : I.slots[k].ctx;
            cx[0] = cx[1];
            cx[1] = ids[i];
            if (k == I.cur) ++pos_; else ++I.slots[k].pos;
        }
    } else {
        for (int i = 0; i < N; ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = ids[i]; }
        pos_ += N;
    }
    last_forward_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool Q4Engine::window_ok(int N) const { return m_ && p_ && p_->mix && p_->cur == 0 && p_->graphs && N >= 2 && N <= 16 && N <= opt.max_tokens && N <= opt.logits_rows && p_->mix->window_graph_ok(N); }

bool Q4Engine::spec_launch(const int* ids, int N, std::string& err, bool sample) {
    if (!p_ || !m_ || !ids) { err = "spec_launch: invalid engine or null ids"; return false; }
    Impl& I = *p_;
    if (!window_ok(N)) { err = "spec_launch: no window graphs for N = " + std::to_string(N); return false; }
    if (I.spec_open) { err = "spec_launch: the eager window was not committed"; return false; }
    I.spec_pos0 = pos_;
    I.spec_ids.assign(ids, ids + N);
    I.win_req = true;
    I.win_sample = sample;
    const bool ok = forward(ids, N, N, nullptr, err, nullptr);
    I.win_req = false;
    I.win_sample = false;
    I.win_n = ok ? N : 0;
    return ok;
}

bool Q4Engine::spec_logits(float* host, int N, std::string& err) {
    if (!p_ || !m_ || !host || N < 1 || N > opt.logits_rows) { err = "spec_logits: invalid arguments"; return false; }
    Impl& I = *p_;
    const size_t elems = static_cast<size_t>(N) * m_->cfg.V;
    const size_t bytes = elems * sizeof(float);
    float* lg_dst = I.ensure_logits_stage(elems);
    const bool staged = (lg_dst != nullptr);
    if (!cu_ok(cudaMemcpyAsync(staged ? lg_dst : host, I.lg, bytes, cudaMemcpyDeviceToHost, I.s), "window logits D2H", err) ||
        !cu_ok(cudaStreamSynchronize(I.s), "window logits", err)) {
        return false;
    }
    if (staged) std::memcpy(host, lg_dst, bytes);
    return true;
}

bool Q4Engine::spec_logits_filtered(gpu::FilteredLogitsRow* host, int N, float margin, std::string& err) {
    if (!p_ || !m_ || !host || N < 1 || N > 16 || N > opt.logits_rows) { err = "spec_logits_filtered: invalid N"; return false; }
    Impl& I = *p_;
    if (!I.d_filt && !dalloc(&I.d_filt, 16, "logits filter dev", err)) return false;
    if (!I.h_filt && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_filt), 16 * sizeof(gpu::FilteredLogitsRow)), "logits filter pinned", err)) return false;
    gpu::logits_filter_rows(I.lg, N, m_->cfg.V, margin, I.d_filt, I.s);
    const size_t bytes = static_cast<size_t>(N) * sizeof(gpu::FilteredLogitsRow);
    if (!cu_ok(cudaMemcpyAsync(I.h_filt, I.d_filt, bytes, cudaMemcpyDeviceToHost, I.s), "window filtered logits D2H", err) ||
        !cu_ok(cudaStreamSynchronize(I.s), "window filtered logits", err)) {
        return false;
    }
    std::memcpy(host, I.h_filt, bytes);
    return true;
}

// the commit of a sampling window with the host's accepted count: d_keep and the token that follows the kept rows (the drafter's refresh reads it from the argmax slots) go in
bool Q4Engine::spec_commit_keep(int keep, int next_tok, std::string& err) {
    if (!p_ || !m_ || !p_->mix) { err = "spec_commit_keep: engine not initialized"; return false; }
    Impl& I = *p_;
    const int N = I.win_n;
    const Q4Cfg& c = m_->cfg;
    if (N < 2 || N > 16 || keep < 1 || keep > N) { err = "spec_commit_keep: keep out of range"; return false; }
    cudaStream_t s = I.s;
    const bool legacy_scalar_h2d = spec_env_load().spec_scalar_legacy_h2d;
    if (!legacy_scalar_h2d) {
        // Wave 8: coalesce 2 tiny 4B H2D DMA copies into 1 kernarg launch (no pinned host staging needed)
        gpu::spec_commit_init(I.d_keep, I.d_argmax + (keep - 1), keep, next_tok, s);
    } else {
        if (!I.h_commit_stage && !cu_ok(cudaMallocHost(reinterpret_cast<void**>(&I.h_commit_stage), 2 * sizeof(int)), "commit stage pinned", err)) return false;
        I.h_commit_stage[0] = keep;
        I.h_commit_stage[1] = next_tok;
        if (!cu_ok(cudaMemcpyAsync(I.d_keep, &I.h_commit_stage[0], sizeof(int), cudaMemcpyHostToDevice, s), "keep H2D", err) ||
            !cu_ok(cudaMemcpyAsync(I.d_argmax + (keep - 1), &I.h_commit_stage[1], sizeof(int), cudaMemcpyHostToDevice, s), "next token H2D", err))
            return false;
    }
    auto body = [&](cudaStream_t st) -> bool {
        if (!I.mix->commit_window(N, I.d_keep, st, err)) return false;
        if (I.ple && I.has_ple) gpu::ple_hist_commit(I.ple_gvn, I.ple_hist, I.ple_tmp, I.d_keep, c.hcD(), c.ple_conv_k, c.ngram, st);
        return true;
    };
    if (I.win_stateCS[N] == 0 || !I.graphs) {
        const bool ok = body(s);
        if (ok && I.graphs) I.win_stateCS[N] = 1;
        return ok;
    }
    if (I.win_stateCS[N] == 1) {
        if (!cu_ok(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "commit graph begin", err)) return false;
        const bool bok = body(s);
        cudaGraph_t g = nullptr;
        cudaError_t e = cudaStreamEndCapture(s, &g);
        if (!bok || e != cudaSuccess || !g) { if (g) cudaGraphDestroy(g); if (e != cudaSuccess) err = std::string("commit graph end: ") + cudaGetErrorString(e); else if (bok) err = "commit graph end: null graph"; return false; }
        if (I.gcomS[N]) { cudaGraphExecDestroy(I.gcomS[N]); I.gcomS[N] = nullptr; }
        e = cudaGraphInstantiate(&I.gcomS[N], g, 0);
        cudaGraphDestroy(g);
        if (e != cudaSuccess) { I.gcomS[N] = nullptr; err = std::string("commit graph instantiate: ") + cudaGetErrorString(e); return false; }
        I.win_stateCS[N] = 2;
    }
    return cu_ok(cudaGraphLaunch(I.gcomS[N], s), "commit graph launch", err);
}

void Q4Engine::spec_finish(int keep) {
    if (!p_ || !p_->mix || keep < 0) return;
    Impl& I = *p_;
    for (int i = 0; i < keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    I.mix->window_committed(I.spec_pos0, keep);
    pos_ = I.spec_pos0 + keep;
    I.gdn_pos_dirty = false;
}

Q4Engine::SpecDev Q4Engine::spec_dev() const { return SpecDev{p_->d_ids, p_->d_argmax, p_->d_keep, p_->d_p0, p_->h}; }

const float* Q4Engine::streams_dev() const { return p_->h; }
cudaStream_t Q4Engine::stream() const { return p_->s; }

bool Q4Engine::forward_spec(const int* ids, int N, int* argmax_out, std::string& err) {
    if (!p_ || !m_ || !p_->mix || !ids) { err = "forward_spec: invalid engine or null ids"; return false; }
    Impl& I = *p_;
    if (N < 2 || N > 16 || N > opt.max_tokens || N > opt.logits_rows) { err = "forward_spec: N must be 2..16 and within max_tokens / logits_rows"; return false; }
    if (I.spec_open) { err = "forward_spec: the previous window was not committed"; return false; }
    if (I.cur != 0) { err = "forward_spec: speculative windows run in slot 0 only"; return false; }
    I.spec_pos0 = pos_;
    I.spec_n = N;
    I.spec_ids.assign(ids, ids + N);
    I.ple_ctx_save[0] = I.ple_ctx[0];
    I.ple_ctx_save[1] = I.ple_ctx[1];
    const size_t hist_bytes = (I.ple_hist && m_->cfg.ple_conv_k > 1 && m_->cfg.ngram > 0) ? sizeof(float) * static_cast<size_t>(m_->cfg.hcD()) * static_cast<size_t>(m_->cfg.ple_conv_k - 1) * static_cast<size_t>(m_->cfg.ngram) : 0;
    if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_snap, I.ple_hist, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple snapshot", err)) return false;
    I.mix->checkpoint();
    // STRATA_Q4_EAGER_VERIFY_OPT (default ON, Delta-KLD=0, =0 disables): enable fused window GEMV/HC/router
    // paths on eager forward_spec (STRATA_HIP_GRAPH=0) for N=2..16, saving up to 514 launches at N=5..8.
    const bool eager_verify_opt = spec_env_load().eager_verify_opt;
    if (eager_verify_opt) { I.win_mode = true; g_win_gemv = true; }
    const bool fwd_ok = forward(ids, N, N, nullptr, err, argmax_out);
    if (eager_verify_opt) { I.win_mode = false; g_win_gemv = false; }
    if (!fwd_ok) {
        std::string rb_err;
        (void) I.mix->rollback(I.spec_pos0, 0, rb_err);
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        if (hist_bytes) {
            const cudaError_t ce = cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s);
            if (ce != cudaSuccess) err = std::string("rollback ple_hist failed: ") + cudaGetErrorString(ce);
        }
        pos_ = I.spec_pos0;
        return false;
    }
    I.spec_open = true;
    return true;
}

bool Q4Engine::spec_commit(int n_keep, std::string& err) {
    if (!p_ || !m_ || !p_->mix) { err = "spec_commit: engine not initialized"; return false; }
    Impl& I = *p_;
    const Q4Cfg& c = m_->cfg;
    if (!I.spec_open) { err = "spec_commit: no open window"; return false; }
    if (n_keep < 1 || n_keep > I.spec_n) { err = "spec_commit: n_keep out of range"; return false; }
    const SpecEnvCfg senv = spec_env_load();
    const bool eager_verify_opt = senv.eager_verify_opt;
    const bool rb_ok = eager_verify_opt ? I.mix->rollback_async(I.spec_pos0, n_keep, I.s, err)
                                        : I.mix->rollback(I.spec_pos0, n_keep, err);
    if (!rb_ok) return false;
    I.spec_open = false;
    if ((n_keep < I.spec_n || eager_verify_opt) && I.ple_hist) {
        // PLE: advance history by n_keep directly from pre-window snapshot (I.ple_snap -> I.ple_hist) on stream I.s.
        // Eliminates redundant D2D restore memcpy, discarded ple_conv_add compute into I.hn, and host pipeline stall.
        const bool legacy_ple_commit = senv.spec_commit_legacy_ple;
        if (legacy_ple_commit) {
            const size_t hist_bytes = (c.ple_conv_k > 1 && c.ngram > 0) ? sizeof(float) * static_cast<size_t>(c.hcD()) * static_cast<size_t>(c.ple_conv_k - 1) * static_cast<size_t>(c.ngram) : 0;
            if (hist_bytes && !cu_ok(cudaMemcpyAsync(I.ple_hist, I.ple_snap, hist_bytes, cudaMemcpyDeviceToDevice, I.s), "ple restore", err)) return false;
            for (const Layer& Ly : m_->layers)
                if (Ly.ple.present) {
                    gpu::ple_conv_add(I.hn, I.ple_gv, I.ple_gvn, Ly.ple.conv, I.ple_hist, I.ple_tmp, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);   // h = scratch (hn): only the history matters
                    break;
                }
            if (!cu_ok(cudaStreamSynchronize(I.s), "spec_commit", err)) return false;
        } else {
            gpu::ple_hist_advance(I.ple_gvn, I.ple_snap, I.ple_hist, n_keep, c.hcD(), c.ple_conv_k, c.ngram, I.s);
        }
    }
    if (n_keep < I.spec_n) {
        I.ple_ctx[0] = I.ple_ctx_save[0];
        I.ple_ctx[1] = I.ple_ctx_save[1];
        for (int i = 0; i < n_keep && i < static_cast<int>(I.spec_ids.size()); ++i) { I.ple_ctx[0] = I.ple_ctx[1]; I.ple_ctx[1] = I.spec_ids[i]; }
    }
    pos_ = I.spec_pos0 + n_keep;
    I.gdn_pos_dirty = true;   // the next graph decode re-syncs the mixers' host position counters
    return true;
}


}  // namespace strata::q4lite
