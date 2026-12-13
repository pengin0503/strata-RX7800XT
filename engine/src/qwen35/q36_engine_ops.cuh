// Included by q36_engine.cu inside struct Engine.

    /// The recurrent state and the cache to a fresh sequence.
    void reset() {
        const auto& g = m->g;
        for (size_t l = 0; l < conv.size(); ++l) {
            if (conv[l]) CK(cudaMemsetAsync(conv[l], 0, (size_t) g.ssm_conv_channels * (g.ssm_d_conv - 1) * 4, st));
            if (S[l]) CK(cudaMemsetAsync(S[l], 0, (size_t) g.ssm_v_heads * g.ssm_state_size * g.ssm_state_size * 4, st));
        }
        CK(cudaMemsetAsync(hlast, 0, (size_t) g.n_embd * 4, st));
        pos = 0;
        sess[(size_t) cur].pos = 0;
        set_delta(0);
        Sess& s0 = sess[(size_t) cur];   // a fresh sequence: the checkpoints of the old one are not its prefixes
        s0.ckpts.clear();
        s0.ckpt_next = 0;
        s0.ckpt_last_k = -1;
    }

    /// The newest GDN checkpoint of session ss at or below `l` (its position), or -1.
    int64_t ckpt_at_or_below(const Sess& ss, size_t l) const {
        int64_t best = -1;
        for (const Ckpt& c : ss.ckpts)
            if (c.pos > best && (size_t) c.pos <= l) best = c.pos;
        return best;
    }
    /// The checkpoints session ss holds.
    int ckpt_count(const Sess& ss) const {
        int n = 0;
        for (const Ckpt& c : ss.ckpts)
            if (c.pos >= 0) ++n;
        return n;
    }
    /// One checkpoint of session ss at position `p`: every GDN layer's conv and S (and hlast) to pinned host memory on
    /// the engine stream, the bytes read only once the stream is idle, then the position recorded and the ring advanced.
    void ckpt_save(Sess& ss, int64_t p) {
        if (ckpt_n <= 0 || ckpt_bytes == 0) return;
        if (ss.ckpts.empty()) ss.ckpts.resize((size_t) ckpt_n);
        Ckpt& c = ss.ckpts[(size_t) (ss.ckpt_next % ckpt_n)];
        c.buf.ensure(ckpt_bytes / 4);
        float* d = c.buf.p;
        size_t off = 0;
        for (size_t l = 0; l < ss.conv.size(); ++l) {
            if (ss.conv[l] == nullptr) continue;
            CK(cudaMemcpyAsync(d + off / 4, ss.conv[l], ckpt_conv_bytes, cudaMemcpyDeviceToHost, st));
            off += ckpt_conv_bytes;
            CK(cudaMemcpyAsync(d + off / 4, ss.S[l], ckpt_S_bytes, cudaMemcpyDeviceToHost, st));
            off += ckpt_S_bytes;
        }
        CK(cudaMemcpyAsync(d + off / 4, ss.hlast, ckpt_h_bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));   // the host bytes are complete before the checkpoint is recorded
        c.pos = p;
        c.rdelta = ss.rdelta;
        ss.ckpt_next = (ss.ckpt_next + 1) % ckpt_n;
        ss.ckpt_last_k = p / std::max<int64_t>(1, ckpt_every);
    }
    /// The current session crossed a multiple of STRATA_Q36_CKPT_EVERY: take a checkpoint (once per multiple).
    void ckpt_maybe() {
        if (ckpt_n <= 0 || ckpt_bytes == 0 || warming) return;
        Sess& ss = sess[(size_t) cur];
        if (pos <= 0) return;
        const int64_t k = pos / std::max<int64_t>(1, ckpt_every);
        if (k <= ss.ckpt_last_k) return;
        ckpt_save(ss, pos);
    }
    /// Session ss resumes at the GDN checkpoint at `p`: its conv / S / hlast bytes back into the layers, the position and
    /// the rotary offset restored, and any checkpoints strictly past `p` invalidated so a diverged branch never resumes
    /// from stale suffix state.  The tokens after it are the caller's to drop (ss.live).  False: no such checkpoint.
    bool ckpt_resume(Sess& ss, int64_t p, int32_t& rdelta) {
        const Ckpt* c = nullptr;
        for (const Ckpt& ck : ss.ckpts)
            if (ck.pos == p && ck.buf.p != nullptr) { c = &ck; break; }
        if (c == nullptr) return false;
        size_t off = 0;
        for (size_t l = 0; l < ss.conv.size(); ++l) {
            if (ss.conv[l] == nullptr) continue;
            CK(cudaMemcpyAsync(ss.conv[l], c->buf.p + off / 4, ckpt_conv_bytes, cudaMemcpyHostToDevice, st));
            off += ckpt_conv_bytes;
            CK(cudaMemcpyAsync(ss.S[l], c->buf.p + off / 4, ckpt_S_bytes, cudaMemcpyHostToDevice, st));
            off += ckpt_S_bytes;
        }
        CK(cudaMemcpyAsync(ss.hlast, c->buf.p + off / 4, ckpt_h_bytes, cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));
        ss.pos = p;
        rdelta = c->rdelta;
        for (Ckpt& ck : ss.ckpts)
            if (ck.pos > p) ck.pos = -1;
        ss.ckpt_last_k = p / std::max<int64_t>(1, ckpt_every);
        if (&ss == &sess[(size_t) cur]) {   // the engine's own copies of the position / offset (the decode graphs read the latter)
            pos = p;
            set_delta(c->rdelta);
        }
        return true;
    }

    /// y [T][n_out] = W x [T][n_in] on the native MMVQ, 8 columns per launch.
    void mm(const Mat& w, const float* xin, float* out, int T) {
        prep(xin, w.n_in, T, q8);
        apply(w, q8, out, T);
    }
    /// y [T][n_out] = W [n_out][n_in] (f32) x [T][n_in]: a decode batch on the warp-per-row kernel, a prompt chunk on
    /// cuBLAS's FP32 GEMM (the router and the GDN alpha / beta stay in FP32, as llama.cpp keeps them).
    void f32mm(const float* W, const float* xin, float* out, int n_in, int n_out, int T) {
        if (T <= 0 || n_in <= 0 || n_out <= 0) return;
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3(rows8(n_out), T), kThreads, 0, st>>>(W, xin, out, n_in, n_out);
            return;
        }
        const bool blas_f32 = std::getenv("STRATA_Q36_BLAS_F32") != nullptr;   // the hipBLAS / cuBLAS SGEMM (A/B)
        if (!blas_f32 && n_in % 4 == 0) {
#if defined(__HIP_PLATFORM_AMD__)
            // RX 7800 XT (60 CUs): target 120 blocks (2 blocks/CU) for balanced split-K occupancy; deterministic fixed-order sum
            constexpr int kTargetBlocks = 120;
#else
            // CUDA sm_86 (RTX 3060, 28 SMs * 4 blocks/SM): balanced split-K occupancy
            constexpr int kTargetBlocks = 112;
#endif
            const int tm = n_out > 64 ? 4 : 1;
            const int gx = (n_out + 63) / 64, gy = (T + 16 * tm - 1) / (16 * tm);
            const int gxy = std::max(1, gx * gy);
            const bool can_split = sk_part != nullptr && (int64_t) n_out <= m->g.n_expert + 1;
            const int want = can_split ? std::max(1, std::min(kSplitK, (kTargetBlocks + gxy - 1) / gxy)) : 1;
            const int kz = std::max(16, (((n_in + want - 1) / want) + 15) / 16 * 16);
            const int splits = (n_in + kz - 1) / kz;
            float* dst = splits > 1 ? sk_part : out;
            if (tm == 4) k_sgemm_nt<4><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            else k_sgemm_nt<1><<<dim3(gx, gy, splits), 256, 0, st>>>(W, xin, dst, n_in, n_out, T, n_out, kz);
            if (splits > 1)
                k_sum_splits<<<grid1((int64_t) T * n_out), kThreads, 0, st>>>(sk_part, out, (int64_t) T * n_out, splits);
            return;
        }
        const float one = 1.0f, zero = 0.0f;
        if (cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, W, n_in, xin, n_in, &zero, out, n_out) !=
            CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "strata-q36: cublasSgemm failed\n");
            std::exit(1);
        }
    }

    /// A batch above kGemmT tokens (a prompt chunk) runs its projections as GEMMs (prefill::Gemm::native: the GGUF
    /// blocks dequantized to FP16, the activations FP16); a decode batch on the native MMVQ (q8_1 activations).
    static constexpr int kGemmT = 8;
    void prep(const float* xin, int n, int T, void* q) {
        if (T > kGemmT) k_to_f16<<<grid1((int64_t) n * T), kThreads, 0, st>>>(xin, x16, (int64_t) n * T);
        else quant(xin, n, T, q);
    }
    void apply(const Mat& w, const void* q, float* out, int T) {
        if (T > kGemmT) gemm.native((const uint16_t*) x16, w.type, w.d, out, T, w.n_out, w.n_in);
        else mmq(w, q, out, T);
    }
    /// x [T][n] -> its q8_1 image (T contiguous columns: one vector of T * n), for every matrix that reads x.
    void quant(const float* xin, int n, int T, void* q) { K::native_quantize_q8_1(xin, q, n * T, 1, st); }
    // ---- decode kernels of this engine (q36_kernels.cuh), each the old kernel's bits (STRATA_Q36_VERIFY=1 compares)
    bool fast_k = !q36_env_old_kernels();
    bool verify_k = q36_env_verify();
    float* vbuf = nullptr;                       // verify scratch
    size_t vbuf_cap = 0;
    long long v_calls = 0, v_bad = 0;
    std::map<std::string, long long> v_by;   // mismatches per check
    void ensure_vbuf(size_t need_floats) {
        const size_t want = std::max<size_t>(need_floats, (size_t) 8 * 16384);
        if (vbuf != nullptr && vbuf_cap >= want) return;
        if (vbuf != nullptr) { cudaFree(vbuf); vbuf = nullptr; vbuf_cap = 0; }
        CK(cudaMalloc((void**) &vbuf, want * sizeof(float)));
        vbuf_cap = want;
    }
    void verify_cmp(const char* what, const float* a, const float* b, size_t n, const std::string& tag = "") {
        CK(cudaStreamSynchronize(st));
        thread_local std::vector<float> ha, hb;
        ha.resize(n);
        hb.resize(n);
        CK(cudaMemcpy(ha.data(), a, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hb.data(), b, n * 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        if (std::memcmp(ha.data(), hb.data(), n * 4) != 0) {
            ++v_bad;
            size_t i = 0;
            while (i < n && std::memcmp(&ha[i], &hb[i], 4) == 0) ++i;
            if (++v_by[what] <= 3) {
                uint32_t ba = 0, bb = 0;
                std::memcpy(&ba, &ha[i], sizeof(ba));
                std::memcpy(&bb, &hb[i], sizeof(bb));
                std::fprintf(stderr, "strata-q36 VERIFY MISMATCH %s%s: first at %zu of %zu: new %g old %g (bits %08x %08x)\n", what,
                             tag.c_str(), i, n, (double) ha[i], (double) hb[i], (unsigned) ba, (unsigned) bb);
            }
        }
    }
    /// A Q8_0 matrix that is not on the packed decode kernel (the shared expert, attention k / v: fewer than 2048
    /// rows) for T <= 8 columns: one warp per row (q36k::k_q8_rows) in place of the 4-warp block of
    /// native_small_mmvq_kernel; the same bits.
    bool q8_small(const Mat& w, const void* q, float* out, int T) {
        if (!fast_k || w.type != 8 || T < 1 || T > 8 || w.n_in % 32 != 0) return false;
        if (K::native_q8_0_packed_eligible(w.n_in, w.n_out) && K::native_q8_0_packed_enabled()) return false;
        const int nb = w.n_in / 32;
        if (nb > 64) return false;
        const void* wp = w.d;
        const half* dpl = nullptr;
        const int NJ = nb <= 32 ? 1 : 2;
#define Q36_Q8(NCV)                                                                                          \
    case NCV:                                                                                                \
        if (NJ == 1) q36k::launch_q8_rows<NCV, 1, false>(wp, dpl, q, out, nb, w.n_out, st);                  \
        else q36k::launch_q8_rows<NCV, 2, false>(wp, dpl, q, out, nb, w.n_out, st);                          \
        break;
        switch (T) { Q36_Q8(1) Q36_Q8(2) Q36_Q8(3) Q36_Q8(4) Q36_Q8(5) Q36_Q8(6) Q36_Q8(7) Q36_Q8(8) }
#undef Q36_Q8
        if (verify_k) {
            ensure_vbuf((size_t) T * (size_t) w.n_out);
            const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
            for (int c0 = 0; c0 < T; c0 += 8) {
                const int nc = std::min(8, T - c0);
                K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, vbuf + (size_t) c0 * w.n_out, w.n_in, w.n_out,
                               nc, st);
            }
            verify_cmp("q8_small", out, vbuf, (size_t) T * w.n_out,
                       " n_in " + std::to_string(w.n_in) + " n_out " + std::to_string(w.n_out) + " T " + std::to_string(T));
        }
        return true;
    }
    // ---- the q8_1 images produced by the norm kernels themselves (fast_k, T <= kGemmT): xq_ready = the layer's input h is
    // already quantized in xq (k_moe_out_small of the layer before), xq_post = the MoE input h is (k_add_rms_q)
    bool xq_ready = false, xq_post = false;
    void* vq = nullptr;
    size_t vq_cap = 0;
    void ensure_vq(size_t need_bytes) {
        if (vq != nullptr && vq_cap >= need_bytes) return;
        if (vq != nullptr) { cudaFree(vq); vq = nullptr; vq_cap = 0; }
        CK(cudaMalloc(&vq, need_bytes));
        vq_cap = need_bytes;
    }
    void verify_q8(const char* what, const float* hsrc, int T, const std::string& tag) {
        const int N = (int) m->g.n_embd;
        const size_t qb = K::native_q8_1_bytes(N, 1);
        ensure_vq(qb * (size_t) std::max(8, T));
        K::native_quantize_q8_1(hsrc, vq, N * T, 1, st);
        const long long before = v_bad;
        verify_cmp(what, (const float*) xq, (const float*) vq, qb * (size_t) T / 4, tag);
        const bool vdebug = std::getenv("STRATA_Q36_VDEBUG") != nullptr;
        if (v_bad != before && vdebug && v_by[what] <= 2) {   // a mismatching block, on the host
            std::vector<uint8_t> a(qb * (size_t) T), b(qb * (size_t) T);
            std::vector<float> hv((size_t) N * T);
            CK(cudaMemcpy(a.data(), xq, a.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), vq, b.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hv.data(), hsrc, hv.size() * 4, cudaMemcpyDeviceToHost));
            for (size_t o = 0; o < a.size(); o += 36)
                if (std::memcmp(&a[o], &b[o], 36) != 0) {
                    const size_t blk = o / 36;
                    float v[32], t[32];
                    for (int l = 0; l < 32; ++l) v[l] = t[l] = hv[blk * 32 + (size_t) l];
                    for (int off = 16; off > 0; off >>= 1) {   // the xor butterfly, lane by lane
                        float u[32];
                        for (int l = 0; l < 32; ++l) u[l] = t[l] + t[l ^ off];
                        std::memcpy(t, u, sizeof(u));
                    }
                    unsigned ds_a, ds_b;
                    const __half t0h = __float2half(t[0]);   // host side: __half_as_ushort is __device__ only
                    unsigned short t0bits;
                    std::memcpy(&t0bits, &t0h, sizeof(t0bits));
                    std::memcpy(&ds_a, &a[o], 4);
                    std::memcpy(&ds_b, &b[o], 4);
                    std::fprintf(stderr, "VDEBUG block %zu: ds new %08x old %08x, qs bytes %s, cpu butterfly sum %.9g (half %04x)\n",
                                 blk, ds_a, ds_b, std::memcmp(&a[o + 4], &b[o + 4], 32) == 0 ? "equal" : "DIFFER", (double) t[0],
                                 (unsigned) t0bits);
                    break;
                }
        }
    }
    void prep_in(int T) {
        if (xq_ready && T <= kGemmT) {
            xq_ready = false;
            return;
        }
        xq_ready = false;
        prep(h, (int) m->g.n_embd, T, xq);
    }
    void add_rms_post(const Layer& L, int T) {
        const int N = (int) m->g.n_embd;
        xq_post = false;
        if (fast_k && T <= kGemmT) {
            if (verify_k) {
                ensure_vx((size_t) T * (size_t) N);
                CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
                k_add_rms<<<T, kThreads, 0, st>>>(vx_, y, L.post_norm, vh_, N, m->eps);
            }
            q36k::k_add_rms_q<<<T, 256, 0, st>>>(x, y, L.post_norm, h, (q36k::QB*) xq, N, m->eps);
            xq_post = true;
            if (verify_k) {
                verify_cmp("add_rms x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                verify_cmp("add_rms h", h, vh_, (size_t) T * N, " T " + std::to_string(T));
                verify_q8("add_rms q8", h, T, " T " + std::to_string(T));
            }
            return;
        }
        k_add_rms<<<T, kThreads, 0, st>>>(x, y, L.post_norm, h, N, m->eps);
    }
    /// The shared expert's gate + up + SwiGLU + q8_1 image (into q8) for T <= 4 rows in one launch (q36k::k_sh_gu), else false.
    bool shared_gu(const Layer& L, int T) {
        const int FS = (int) m->g.n_ff_shexp;
        const Mat &a = L.sh_gate, &b = L.sh_up;
        if (!fast_k || T < 1 || T > 4 || a.type != 8 || b.type != 8 || a.n_in != b.n_in || a.n_out != FS || b.n_out != FS ||
            a.n_in % 32 != 0 || a.n_in / 32 > 64 || a.n_in / 32 <= 32 || FS % 32 != 0 ||
            (K::native_q8_0_packed_eligible(a.n_in, a.n_out) && K::native_q8_0_packed_enabled()))
            return false;
        const int nb = a.n_in / 32;
        const dim3 grid((unsigned) (FS / 32));
        const uint8_t* wa = a.d;
        const uint8_t* wb = b.d;
#define Q36_SH(NCV)                                                                                              \
    case NCV:                                                                                                    \
        q36k::k_sh_gu<NCV, 2, false><<<grid, 1024, 0, st>>>(wa, nullptr, wb, nullptr, (const q36k::QB*) xq,      \
                                                            (q36k::QB*) q8, nb, FS);                             \
        break;
        switch (T) { Q36_SH(1) Q36_SH(2) Q36_SH(3) Q36_SH(4) }
#undef Q36_SH
        if (verify_k) {
            ensure_vbuf((size_t) 16 * (size_t) FS);
            ensure_vq(K::native_q8_1_bytes(std::max<int>((int) m->g.n_embd, FS), 1) * 8u);
            float* vg = vbuf;
            float* vu = vbuf + (size_t) 8 * FS;
            mmq_ref(a, xq, vg, T);
            mmq_ref(b, xq, vu, T);
            K::native_swiglu_quantize_q8_1(vg, vu, vq, FS, T, st);
            verify_cmp("shared_gu q8", (const float*) q8, (const float*) vq, K::native_q8_1_bytes(FS, 1) * (size_t) T / 4,
                       " T " + std::to_string(T));
        }
        return true;
    }
    /// The old products (native MMVQ), for the checks.
    void mmq_ref(const Mat& w, const void* q, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    void group_old(const Layer& L, const int32_t* slot_of, int T, unsigned long long* o_ptr, int32_t* o_start, int32_t* o_ng,
                   int32_t* o_dst, int32_t* o_tok, const uint8_t* wb = nullptr) {
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        const uint8_t* bl = wb ? wb : L.blobs;
        if (slot_of)
            k_group_hy<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, slot_of, bl, L.stride, o_ptr, o_start,
                                               o_ng, o_dst, o_tok);
        else
            k_group<<<1, kThreads, 0, st>>>(ids, n_ent, Kp, (int) m->g.n_expert, bl, L.stride, o_ptr, o_start, o_ng, o_dst,
                                            o_tok);
    }
    /// VERIFY: the old grouping of the current `ids` into scratch, compared with grp_ptr / grp_start / n_groups / ent_dst / ent_tok.
    void group_verify(const Layer& L, const int32_t* slot_of, int T) {
        if (!vgrp) CK(cudaMalloc((void**) &vgrp, 2048));
        unsigned long long* o_ptr = (unsigned long long*) vgrp;
        int32_t* o_start = (int32_t*) (o_ptr + 65);
        int32_t* o_ng = o_start + 66;
        int32_t* o_dst = o_ng + 2;
        int32_t* o_tok = o_dst + 64;
        group_old(L, slot_of, T, o_ptr, o_start, o_ng, o_dst, o_tok);
        CK(cudaStreamSynchronize(st));
        int nn = 0, no = 0;
        CK(cudaMemcpy(&nn, n_groups, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(&no, o_ng, 4, cudaMemcpyDeviceToHost));
        ++v_calls;
        bool bad = nn != no || nn < 0 || nn > 64;
        if (!bad) {
            thread_local std::vector<unsigned long long> a, b;
            thread_local std::vector<int32_t> sa, sb, da, db, ta, tb;
            a.resize((size_t) nn + 1); b.resize((size_t) nn + 1);
            sa.resize((size_t) nn + 1); sb.resize((size_t) nn + 1);
            da.resize(64); db.resize(64); ta.resize(64); tb.resize(64);
            CK(cudaMemcpy(a.data(), grp_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data(), o_ptr, (size_t) nn * 8, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sa.data(), grp_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(sb.data(), o_start, ((size_t) nn + 1) * 4, cudaMemcpyDeviceToHost));
            const int tot = sa[(size_t) nn];
            if (tot < 0 || tot > 64) {
                bad = true;
            } else {
                CK(cudaMemcpy(da.data(), ent_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(db.data(), o_dst, (size_t) tot * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(ta.data(), ent_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(tb.data(), o_tok, (size_t) tot * 4, cudaMemcpyDeviceToHost));
                bad = std::memcmp(a.data(), b.data(), (size_t) nn * 8) != 0 ||
                      std::memcmp(sa.data(), sb.data(), ((size_t) nn + 1) * 4) != 0 ||
                      std::memcmp(da.data(), db.data(), (size_t) tot * 4) != 0 ||
                      std::memcmp(ta.data(), tb.data(), (size_t) tot * 4) != 0;
            }
        }
        if (bad) {
            ++v_bad;
            if (v_bad <= 20) std::fprintf(stderr, "strata-q36 VERIFY MISMATCH group (T %d, groups %d vs %d)\n", T, nn, no);
        }
    }
    bool grouped_by_route = false;   // route_group already filled the group arrays of this layer
    /// The router's top-k and the grouping of the picks in one launch (T <= 8, 256 experts, 8 picks); the logits are in logits_r.
    /// `slot_of`: the hybrid mode's slot table (null: every expert resident).  Returns false when the old kernels must run.
    bool route_group(const Layer& L, const int32_t* slot_of, int T, int ld) {
        const int Kp = (int) m->top_k;
        grouped_by_route = false;
        if (!fast_k || T > 8 || m->g.n_expert != 256 || Kp != 8) return false;
        if (slot_of)
            q36k::k_route_group<true><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, slot_of, L.blobs, L.stride, grp_ptr,
                                                                 grp_start, n_groups, ent_dst, ent_tok);
        else
            q36k::k_route_group<false><<<1, dim3(32, 8), 0, st>>>(logits_r, ids, ewts, T, ld, nullptr, L.blobs, L.stride, grp_ptr,
                                                                  grp_start, n_groups, ent_dst, ent_tok);
        grouped_by_route = true;
        if (verify_k) {
            // the old top-k into scratch, the ids / weights compared, then the old grouping of the new ids
            ensure_vbuf((size_t) 8 * 16384);
            int32_t* vid = (int32_t*) (vbuf + 8 * 8192);
            float* vw = vbuf + 8 * 8192 + 64;
            K::native_router_topk(logits_r, vid, vw, 256, Kp, T, st);
            verify_cmp("route ids", (const float*) ids, (const float*) vid, (size_t) T * Kp, " T " + std::to_string(T));
            verify_cmp("route weights", ewts, vw, (size_t) T * Kp, " T " + std::to_string(T));
            group_verify(L, slot_of, T);
        }
        return true;
    }
    /// The routed entries of T rows grouped per expert (k_group; with slot_of the hybrid mode's k_group_hy).
    void group_entries(const Layer& L, const int32_t* slot_of, int T, const uint8_t* wb = nullptr) {
        if (grouped_by_route) {   // route_group did it
            grouped_by_route = false;
            return;
        }
        const int Kp = (int) m->top_k, n_ent = T * Kp;
        if (fast_k && n_ent <= 64) {
            if (slot_of)
                q36k::k_group_small<true><<<1, 64, 0, st>>>(ids, n_ent, Kp, slot_of, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                            n_groups, ent_dst, ent_tok);
            else
                q36k::k_group_small<false><<<1, 64, 0, st>>>(ids, n_ent, Kp, nullptr, wb ? wb : L.blobs, L.stride, grp_ptr, grp_start,
                                                             n_groups, ent_dst, ent_tok);
            if (verify_k) group_verify(L, slot_of, T);
            return;
        }
        group_old(L, slot_of, T, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, wb);
    }
    void* vgrp = nullptr;
    float *vx_ = nullptr, *vh_ = nullptr;
    size_t vx_cap = 0;
    void ensure_vx(size_t need_floats) {
        const size_t want = std::max<size_t>(need_floats, (size_t) 8 * 2048);
        if (vx_ != nullptr && vh_ != nullptr && vx_cap >= want) return;
        if (vx_ != nullptr) { cudaFree(vx_); vx_ = nullptr; }
        if (vh_ != nullptr) { cudaFree(vh_); vh_ = nullptr; }
        vx_cap = 0;
        CK(cudaMalloc((void**) &vx_, want * sizeof(float)));
        CK(cudaMalloc((void**) &vh_, want * sizeof(float)));
        vx_cap = want;
    }
    /// The MoE block's end (k_moe_out) for T rows.
    void moe_end(int T, const int32_t* prow, const float* shared, const float* sgate, const float* wn, float* hout, int sgs = 1) {
        const int N = (int) m->g.n_embd, Kp = (int) m->top_k;
        const bool small = fast_k && T <= 8 && N <= 2048 && N % 256 == 0 && Kp <= 15;
        if (small && verify_k) {
            ensure_vx((size_t) T * (size_t) N);
            CK(cudaMemcpyAsync(vx_, x, (size_t) T * N * 4, cudaMemcpyDeviceToDevice, st));
            k_moe_out<<<T, kThreads, 0, st>>>(vx_, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, vh_, N, m->eps);
        }
        if (small) {
            const bool mkq = wn != nullptr && hout == h;   // the next layer's input, quantized here
            q36k::k_moe_out_small<<<T, 1024, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps,
                                                      mkq ? (q36k::QB*) xq : nullptr);
            xq_ready = mkq;
            if (verify_k) {
                if (mkq) verify_q8("moe_out q8", hout, T, " T " + std::to_string(T));
                verify_cmp("moe_out x", x, vx_, (size_t) T * N, " T " + std::to_string(T));
                if (wn) verify_cmp("moe_out h", hout, vh_, (size_t) T * N, " T " + std::to_string(T));
            }
            return;
        }
        xq_ready = false;
        k_moe_out<<<T, kThreads, 0, st>>>(x, eparts, prow, ewts, Kp, shared, sgate, sgs, wn, hout, N, m->eps);
    }
    /// y [T][n_out] = W x from x's q8_1 image, 8 columns per launch.
    void mmq(const Mat& w, const void* q, float* out, int T) {
        if (q8_small(w, q, out, T)) return;
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, (const char*) q + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in,
                           w.n_out, nc, st);
        }
    }
