// Shared PLE projection and post-ops for chunk-major and layer-major prefill.
constexpr uint64_t ple_batch_token_bytes(bool low, bool recompute) {
    constexpr uint64_t hd = strata::kernels::NG_HC_DIM;
    // key, query/normalized, optional gated, value, gates, and one or two half planes.
    return ((recompute ? 2 : 3) * hd + N + 4) * sizeof(float) + uint64_t(N) * (low ? 4 : 2) + 4096;
}

constexpr bool ple_batch_budget_ok(uint64_t bytes, bool low, bool recompute) {
    // Keep the established default eligibility threshold, with only the experimental mode
    // requiring a full 64 rows at its actual low-plane setting. Both carve their real width.
    return bytes / ple_batch_token_bytes(recompute && low, recompute) >= 64;
}

// Compute the capacity in unsigned units, then narrow after the int row cap.
constexpr int64_t ple_batch_rows(int64_t tokens, uint64_t scratch_rows) {
    constexpr uint64_t max_rows = (std::numeric_limits<int>::max)();
    return (std::min)(tokens, static_cast<int64_t>((std::min)(scratch_rows, max_rows)));
}

// An LM slot carries either the usual FP32 rows or the exact Q8_0
// image accepted by run_ple_block(). The gather owns its slot until the
// future completes; the compute stream then owns the upload/consume order.
struct PleLmTransfer {
    bool packed = false;
    size_t groups = 0;

    static constexpr bool request(int mode, bool pinned, int64_t tokens) {
        return N == 2048 && (mode == 1 || mode == 2) && pinned && tokens >= 64;
    }
    static constexpr bool request_groups(int mode, bool pinned, int64_t tokens) {
        namespace q = strata::kernels::ple_q8_groups;
        return mode == 2 && request(mode, pinned, tokens) &&
               uint64_t(tokens) >= q::min_tokens && uint64_t(tokens) <= q::max_tokens;
    }

    bool bytes(int64_t tokens, size_t& out) const {
        namespace k = strata::kernels;
        namespace q = strata::kernels::ple_q8_groups;
        const size_t stride = packed ? k::PLE_N_HEADS * k::PLE_ROW_BYTES_Q8_0 : N * sizeof(float);
        if (tokens <= 0 || uint64_t(tokens) > SIZE_MAX / stride) return false;
        if (groups) {
            if (!packed || N != 2048 || !q::valid(size_t(tokens), groups)) return false;
            out = q::payload(size_t(tokens), groups);
        } else {
            out = size_t(tokens) * stride;
        }
        return true;
    }
};

struct PleImageStats {
    int64_t expanded = 0, fused = 0, indexed = 0, tokens = 0;
    bool low = false;
};

template <typename ImplT>
bool run_ple_block(ImplT& m, float* ple_hist, const strata::kernels::PleWeights& pw, void* ple_scratch, int64_t T,
                   bool ple_batch, bool recompute, cudaStream_t cs, PfTimer& pt, double& ms_ple, std::string& err, bool packed_q8 = false,
                   bool fuse_q8 = false, PleImageStats* images = nullptr, size_t distinct = 0) {
    if (images) *images = {};
    if (distinct && (T <= 0 || !fuse_q8 || !packed_q8 || N != 2048 || !strata::kernels::ple_q8_groups::valid((size_t) T, distinct))) {
        err = "prefill PLE: invalid indexed image layout";
        return false;
    }
    if (packed_q8 && !ple_batch) {
        err = "prefill PLE: packed rows require batched projections";
        return false;
    }
    pt.mark(kPfPle, cs);
    const auto tp = Clock::now();
    if (ple_batch) {
        constexpr int64_t HD = strata::kernels::NG_HC_DIM;
        const bool low = bf16x2(m.f16_io);
        const uint64_t per_token = ple_batch_token_bytes(low, recompute);
        const int64_t SB = ple_batch_rows(T, m.region_bytes / per_token);
        if (T > 0 && SB <= 0) {
            err = "prefill PLE: scratch region too small for batched PLE";
            return false;
        }
        for (int64_t s0 = 0; s0 < T; s0 += SB) {
            const int64_t nb = std::min(SB, T - s0);
            uint8_t* q = m.region;
            auto carve_f = [&](size_t nn) { float* p = (float*) q; q += (nn * 4 + 255) & ~(size_t) 255; return p; };
            float* key = carve_f((size_t) nb * HD);
            float* qn = carve_f((size_t) nb * HD);
            float* gated = recompute ? nullptr : carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            uint16_t* e16 = (uint16_t*) carve_f(((size_t) nb * N + 1) / 2);
            uint16_t* e16_lo = low ? (uint16_t*) carve_f(((size_t) nb * N + 1) / 2) : nullptr;
            const float* emb = m.ple_emb + s0 * N;
            const bool fused = packed_q8 && fuse_q8;
            // The native key and value can use different formats. qn is not live until postops,
            // after both GEMMs on cs. Keep the key image separate from the value and its BF16 low bits.
            uint16_t* key_image = fused && !pw.key_bf16 ? reinterpret_cast<uint16_t*>(qn) : nullptr;
            if (packed_q8) {
#if defined(STRATA_USE_HIP)
                const uint8_t* slab = reinterpret_cast<const uint8_t*>(m.ple_emb);
                const uint8_t* raw = slab + (size_t) s0 * strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES_Q8_0;
                if (distinct) {
                    if (!enqueue_ple_q8_group_image(slab, T, distinct, s0, e16, e16_lo, key_image, nb * N, cs)) {
                        err = "prefill PLE: indexed Q8_0 image launch failed";
                        return false;
                    }
                    if (images) ++images->indexed;
                } else if (fused) {
                    if (!enqueue_ple_q8_image(raw, e16, e16_lo, key_image, nb * N, cs)) {
                        err = "prefill PLE: Q8_0 image launch failed";
                        return false;
                    }
                } else {
                    // The packed control borrows val. Both conversions finish on cs before the
                    // beta=0 value GEMM writes val; the low term only reads e16_lo.
                    if (!strata::kernels::enqueue_dequant_q8_0(raw, val, nb * N, cs)) {
                        err = "prefill PLE: Q8_0 dequantization launch failed";
                        return false;
                    }
                    emb = val;
                }
                if (images) {
                    ++(fused ? images->fused : images->expanded);
                    images->tokens += nb;
                    images->low = e16_lo != nullptr;
                }
#else
                err = "prefill PLE: packed transfer requires HIP";
                return false;
#endif
            }
            if (pw.key_bf16 != nullptr) {
                if (!fused) to_bf16(emb, e16, nb * N, cs, e16_lo);
                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
            } else {
                if (!fused) to_f16(emb, e16, nb * N, cs);
                m.gemm.native(fused ? key_image : e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                if (!fused) to_bf16(emb, e16, nb * N, cs, e16_lo);
            }
            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
            if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
            try {
                if (recompute)
                    strata::kernels::native_ple_postops_batch_recompute(key, m.R + s0 * D, val, ple_hist, pw, qn, gate,
                                                                       (int) nb, cs);
                else
                    strata::kernels::native_ple_postops_batch(key, m.R + s0 * D, val, ple_hist, pw, qn, gated,
                                                            gate, (int) nb, cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
        }
    } else {
        for (int64_t t = 0; t < T; ++t) {
            strata::kernels::PleOut po;
            po.normalized = m.ple_norm;
            po.result = m.R + t * D;
            try {
                strata::kernels::ple_block(m.ple_emb + t * N, m.R + t * D, ple_hist, pw, po, ple_scratch, cs);
            } catch (const std::exception& e) { err = std::string("prefill PLE: ") + e.what(); return false; }
            strata::kernels::ple_history_advance(ple_hist, m.ple_norm, cs);
        }
    }
    ms_ple += ms_since(tp);
    return true;
}
