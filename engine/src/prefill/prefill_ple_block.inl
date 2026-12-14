// Shared by chunk-major and layer-major prefill. Only the former can supply direct Q8_0 rows.
template <typename ImplT>
bool run_ple_block(ImplT& m, float* ple_hist, const strata::kernels::PleWeights& pw, void* ple_scratch, int64_t T,
                   bool ple_batch, cudaStream_t cs, PfTimer& pt, double& ms_ple, std::string& err, bool packed_q8 = false) {
    if (packed_q8 && !ple_batch) {
        err = "prefill PLE: packed rows require batched projections";
        return false;
    }
    pt.mark(kPfPle, cs);
    const auto tp = Clock::now();
    if (ple_batch) {
        constexpr int64_t HD = strata::kernels::NG_HC_DIM;
        const uint64_t per_token = (uint64_t) (3 * HD + N + 4) * 4 + (uint64_t) N * (bf16x2(m.f16_io) ? 4 : 2) + 4096;
        const int64_t SB = std::min<int64_t>(T, (int64_t) (m.region_bytes / per_token));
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
            float* gated = carve_f((size_t) nb * HD);
            float* val = carve_f((size_t) nb * N);
            float* gate = carve_f((size_t) nb * 4);
            uint16_t* e16 = (uint16_t*) carve_f(((size_t) nb * N + 1) / 2);
            uint16_t* e16_lo = bf16x2(m.f16_io) ? (uint16_t*) carve_f(((size_t) nb * N + 1) / 2) : nullptr;
            const float* emb = m.ple_emb + s0 * N;
            if (packed_q8) {
                // m.ple_emb keeps the entire packed chunk. Borrow only this subbatch's value output:
                // both key variants finish converting emb on cs before the beta=0 value GEMM writes val.
                // The low BF16 term then reads e16_lo, not emb. No region growth or new device allocation.
#if defined(STRATA_USE_HIP)
                const uint8_t* raw = reinterpret_cast<const uint8_t*>(m.ple_emb) +
                                     (size_t) s0 * strata::kernels::PLE_N_HEADS * strata::kernels::PLE_ROW_BYTES_Q8_0;
                if (!strata::kernels::enqueue_dequant_q8_0(raw, val, nb * N, cs)) {
                    err = "prefill PLE: Q8_0 dequantization launch failed";
                    return false;
                }
                emb = val;
#else
                err = "prefill PLE: packed transfer requires HIP";
                return false;
#endif
            }
            if (pw.key_bf16 != nullptr) {
                to_bf16(emb, e16, nb * N, cs, e16_lo);
                m.gemm.bf16(e16, pw.key_bf16, key, nb, HD, N);
                if (e16_lo) m.gemm.bf16(e16_lo, pw.key_bf16, key, nb, HD, N, 0, 1.0f);
            } else {
                to_f16(emb, e16, nb * N, cs);
                m.gemm.native(e16, pw.key_native_type, pw.key_native_data, key, nb, HD, N);
                to_bf16(emb, e16, nb * N, cs, e16_lo);
            }
            m.gemm.bf16(e16, pw.value_bf16, val, nb, N, N);
            if (e16_lo) m.gemm.bf16(e16_lo, pw.value_bf16, val, nb, N, N, 0, 1.0f);
            try {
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
