// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// MixRuntime chunked prefill pipeline (included inside struct MixRuntime).

    // Model/quant-agnostic reusable prefill arena cache (bounded to protect 16 GiB decode/KV VRAM).
    struct PrefillWorkspaceCache {
        uint8_t* gpu_arena = nullptr;
        size_t gpu_cap = 0;
        unsigned int* last_rctr_ptr = nullptr;
        size_t rctr_zeroed_elems = 0;
        uint8_t* host_arena = nullptr;
        size_t host_cap = 0;
        std::vector<uint32_t> ple_rows_buf[2];

        void release_gpu() noexcept {
            if (gpu_arena) {
                if (hipFree(gpu_arena) != hipSuccess) (void)hipGetLastError();
                gpu_arena = nullptr;
            }
            gpu_cap = 0;
            last_rctr_ptr = nullptr;
            rctr_zeroed_elems = 0;
        }

        void release_host() noexcept {
            if (host_arena) {
                if (hipHostFree(host_arena) != hipSuccess) (void)hipGetLastError();
                host_arena = nullptr;
            }
            host_cap = 0;
        }

        ~PrefillWorkspaceCache() {
            release_gpu();
            release_host();
        }
    };
    PrefillWorkspaceCache pf_ws_cache_;

    // Batched Prefill (Wave 4E): chunked C<=2048 tokens using mix.mad1 -> FP16 dequant + RDNA3 WMMA GEMM.
    // Coalesces temporary workspace into a single 256B-aligned GPU arena and a single 64B-aligned pinned
    // host arena, reusing bounded capacities across turns and releasing oversized arenas on exit so decode VRAM is untouched.
    // Supports Avalon dynamic ubatch (STRATA_MIX_DYNAMIC_UBATCH=1 or max_chunk == -1) clamped to OS safe cap.
    void prefill_chunks(
        const int32_t* ids,
        int total_n,
        int max_chunk,
        const std::function<void(const float* d_h_chunk, int off0, int n)>& on_chunk_h = nullptr) {
        if (!ids || total_n <= 0) return;

        const bool use_pf_combine = env_flag_default_on("STRATA_MIX_PF_COMBINE");
        const bool use_pf_gpu_router = env_flag_enabled("STRATA_MIX_PF_GPU_ROUTER");
        const strata::mix::PrefillWorkspace pf_ws{
            env_flag_enabled("STRATA_MIX_PF_COMPACT_WORKSPACE"),
            use_pf_fuse, use_pf_combine, use_pf_gpu_router, has_layer_lora};
        const bool use_dyn_ubatch = (max_chunk < 0) || env_flag_enabled("STRATA_MIX_DYNAMIC_UBATCH");
        const bool reuse_pf_ws = env_flag_default_on("STRATA_MIX_PF_REUSE_WORKSPACE");
        size_t gpu_retain_cap_b = strata::mix::PrefillWorkspaceReusePolicy::kDefaultGpuRetainCapBytes;
        int64_t retain_mib = 0;
        if (parse_env_i64(std::getenv("STRATA_MIX_PF_GPU_RETAIN_MIB"), retain_mib) && retain_mib >= 0) {
            constexpr uint64_t kBytesPerMiB = 1024ULL * 1024ULL;
            const uint64_t mib_u = static_cast<uint64_t>(retain_mib);
            gpu_retain_cap_b = (mib_u > std::numeric_limits<size_t>::max() / kBytesPerMiB)
                                   ? std::numeric_limits<size_t>::max()
                                   : static_cast<size_t>(mib_u * kBytesPerMiB);
        }
        const bool use_wmma_64x32 = env_flag_enabled("STRATA_MIX_WMMA_64X32");
        const bool use_pf_hc_fuse = env_flag_default_on("STRATA_MIX_PF_HC_FUSE");
        const bool use_pf_wmma_v2 = env_flag_default_on("STRATA_MIX_PF_WMMA_V2");
        const bool use_pf_wmma_router = env_flag_default_on("STRATA_MIX_PF_WMMA_ROUTER");
        const bool use_pf_fp32_sgemm_router = env_flag_default_on("STRATA_MIX_PF_FP32_ROUTER");

        int eff_chunk = (max_chunk > 0) ? max_chunk : 2048;
        if (use_dyn_ubatch) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                const size_t cap_mib = env_safe_cap_mib(15360);
                // Keep 512 MiB safety margin below OS safe cap (zero GTT spill / 0-SSD invariant)
                const size_t safe_ceiling_b = (cap_mib > 512 ? (cap_mib - 512) : cap_mib) * 1024ULL * 1024ULL;
                const size_t raw_headroom_b = (safe_ceiling_b > used_b) ? (safe_ceiling_b - used_b) : 0;
                // Reusable GPU arena is already included in used_b and will be reused or freed before growing.
                const size_t headroom_b = raw_headroom_b + pf_ws_cache_.gpu_cap;
                const size_t fixed_b = 32ULL * 1024ULL * 1024ULL + 16ULL * 1024ULL * 1024ULL; // p_w_bf16 + hipBLAS/alloc pad
                int best_c = 128;
                const int candidates[] = {2048, 1536, 1024, 768, 512, 384, 256, 128};
                for (int cand : candidates) {
                    if (cand > total_n && cand > 128) continue;
                    const size_t cc = static_cast<size_t>(cand);
                    // Conservative prefill workspace budget before optional pruning
                    size_t ws = fixed_b;
                    ws += std::max(cc * kHD, cc * kTopK * kD) * 2ULL; // p_x_bf16
                    ws += cc * (kD + kHD + kHD + kHcRank + kHD + kHc + 3ULL * kD + 8192 + 4096 + 32 + 32
                                + 4096 + 4096 + 512 + 512 + 640 + kNExp + kTopK + 1 + 2ULL * kTopK
                                + 4ULL * kIShared + kD + kTopK * (kD + 2ULL * kIMoe + kIMoe + kD) + kD) * 4ULL;
                    ws += cc * (2ULL * kTopK + 1ULL) * 4ULL + (cc * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
                    if (has_ple) ws += cc * (kPleDim + 5ULL * kHD + kD) * 4ULL;
                    if (pf_ws.layer_lora) {
                        const size_t pf_lora_cap = std::max<size_t>(512ULL, static_cast<size_t>(max_lora_rank));
                        ws += cc * pf_lora_cap * (sizeof(float) + sizeof(uint16_t))
                            + cc * kTopK * sizeof(int);
                    }
                    ws += strata::q4lite::gdn_scratch_bytes(gdn_shape, cand);
                    ws += strata::q4lite::attn_scratch_bytes(attn_shape, cand, max_ctx);
                    if (ws <= headroom_b) {
                        best_c = cand;
                        break;
                    }
                }
                eff_chunk = best_c;
                std::fprintf(stderr, "[mix] dynamic ubatch: used=%.0f MiB cap=%zu MiB headroom=%.0f MiB -> chunk=%d\n",
                             static_cast<double>(used_b) / (1024.0 * 1024.0), cap_mib,
                             static_cast<double>(headroom_b) / (1024.0 * 1024.0), eff_chunk);
            }
        }
        const int Cmax = std::min(total_n, std::max(1, eff_chunk));

        hipblasHandle_t blas = pf_blas;
        if (!blas || !stream || hipblasSetStream(blas, stream) != HIPBLAS_STATUS_SUCCESS) {
            (void)hipGetLastError();
            std::fprintf(stderr, "ERROR: pf hipblasSetStream failed\n");
            std::exit(1);
        }

        const size_t C = static_cast<size_t>(Cmax);
        // Double-buffered host embedding + PLE staging overlap (default ON for multi-chunk prefill;
        // dynamically opt out via STRATA_MIX_PF_ASYNC_PLE=0). Skip second buffer on single-chunk prefill.
        const bool use_pf_async_ple = (total_n > Cmax) && env_flag_default_on("STRATA_MIX_PF_ASYNC_PLE");
        const size_t pf_gdn_sc_bytes = strata::q4lite::gdn_scratch_bytes(gdn_shape, Cmax);
        const size_t pf_attn_sc_bytes = strata::q4lite::attn_scratch_bytes(attn_shape, Cmax, max_ctx);
        const size_t pf_x_bf16_elems = std::max(C * kHD, C * kTopK * kD);
        const size_t pf_lora_cap = std::max<size_t>(512ULL, static_cast<size_t>(max_lora_rank));

        auto align64 = [](size_t x) -> size_t { return strata::mix::align_up_64(x); };
        auto align256 = [](size_t x) -> size_t { return strata::mix::align_up_256(x); };

        uint16_t *p_w_bf16 = nullptr, *p_x_bf16 = nullptr;
        float *p_emb = nullptr, *p_h = nullptr, *p_hn = nullptr, *p_t = nullptr, *p_u = nullptr, *p_raw = nullptr;
        float *p_x = nullptr, *p_xr = nullptr, *p_y = nullptr;
        float *p_qkv = nullptr, *p_z = nullptr, *p_a = nullptr, *p_b = nullptr, *p_mout = nullptr, *p_mrot = nullptr;
        float *p_k = nullptr, *p_v = nullptr, *p_ix = nullptr;
        float *p_rlog = nullptr, *p_rw = nullptr, *p_sg = nullptr;
        float *p_shg = nullptr, *p_shu = nullptr, *p_sha = nullptr, *p_shar = nullptr, *p_shy = nullptr;
        float *p_moe_in = nullptr, *p_gu = nullptr, *p_hrot = nullptr, *p_dn_out = nullptr, *p_moe_out = nullptr;
        float *p_ple_emb = nullptr, *p_ple_key = nullptr, *p_ple_kn = nullptr, *p_ple_qn = nullptr;
        float *p_ple_val = nullptr, *p_ple_gv = nullptr, *p_ple_gvn = nullptr;
        int *p_ridx = nullptr, *p_gather = nullptr, *p_tok_slots = nullptr, *p_slot_eid = nullptr, *p_plan_buf = nullptr;
        strata::kernels::Mix1PrefillTask* p_tasks = nullptr;
        unsigned int *p_rctr = nullptr;
        float *p_scatter_w = nullptr;
        float *p_lora_z = nullptr;
        uint16_t *p_lora_z16 = nullptr;
        uint8_t *p_gdn_sc_buf = nullptr, *p_attn_sc_buf = nullptr;
        uint8_t* pf_gpu_arena = nullptr;

        auto layout_pf_gpu = [&](uint8_t* base) -> size_t {
            size_t off = 0;
            auto take = [&](auto*& ptr, size_t bytes) {
                if (base) ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(base + off);
                off += align256(bytes);
            };
            take(p_w_bf16, 8192ULL * 2048ULL * sizeof(uint16_t));
            take(p_x_bf16, pf_x_bf16_elems * sizeof(uint16_t));
            take(p_emb, C * kD * sizeof(float));
            take(p_h, C * kHD * sizeof(float));
            take(p_hn, C * kHD * sizeof(float));
            take(p_t, C * kHcRank * sizeof(float));
            take(p_u, C * kHD * sizeof(float));
            take(p_raw, C * kHc * sizeof(float));
            take(p_x, C * kD * sizeof(float));
            take(p_xr, C * kD * sizeof(float));
            take(p_y, C * kD * sizeof(float));
            take(p_qkv, C * 8192ULL * sizeof(float));
            take(p_z, C * 4096ULL * sizeof(float));
            take(p_a, C * 32ULL * sizeof(float));
            take(p_b, C * 32ULL * sizeof(float));
            take(p_mout, C * 4096ULL * sizeof(float));
            if (pf_ws.rotation()) take(p_mrot, C * 4096ULL * sizeof(float));
            take(p_k, C * 512ULL * sizeof(float));
            take(p_v, C * 512ULL * sizeof(float));
            take(p_ix, C * 640ULL * sizeof(float));
            take(p_rlog, C * kNExp * sizeof(float));
            take(p_rw, C * kTopK * sizeof(float));
            take(p_sg, C * sizeof(float));
            take(p_ridx, C * kTopK * sizeof(int));
            take(p_rctr, C * sizeof(unsigned int));
            take(p_gather, C * kTopK * sizeof(int));
            if (pf_ws.slots()) take(p_tok_slots, C * kTopK * sizeof(int));
            take(p_tasks, (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask));
            if (pf_ws.scatter()) take(p_scatter_w, C * kTopK * sizeof(float));
            take(p_shg, C * kIShared * sizeof(float));
            take(p_shu, C * kIShared * sizeof(float));
            if (pf_ws.lora_or_unfused()) {
                take(p_sha, C * kIShared * sizeof(float));
                take(p_shar, C * kIShared * sizeof(float));
            }
            take(p_shy, C * kD * sizeof(float));
            {
                const auto ul = strata::kernels::gfx1101_moe::compute_moe_union_layout(
                    C, kTopK, kD, kIMoe, sizeof(float),
                    pf_ws.lora_or_unfused(), pf_ws.rotation(), !pf_ws.can_union_dn_gu());
                if (base) {
                    uint8_t* ub = base + off;
                    p_gu = reinterpret_cast<float*>(ub + ul.gu_off);
                    p_dn_out = reinterpret_cast<float*>(ub + ul.dn_off);
                    if (pf_ws.lora_or_unfused()) p_moe_in = reinterpret_cast<float*>(ub + ul.moe_in_off);
                    if (pf_ws.rotation()) p_hrot = reinterpret_cast<float*>(ub + ul.hrot_off);
                }
                off += ul.total_bytes;
            }
            if (pf_ws.scatter()) take(p_moe_out, C * kD * sizeof(float));
            if (has_ple) {
                take(p_ple_emb, C * kPleDim * sizeof(float));
                take(p_ple_key, C * kHD * sizeof(float));
                take(p_ple_kn, C * kHD * sizeof(float));
                take(p_ple_qn, C * kHD * sizeof(float));
                take(p_ple_val, C * kD * sizeof(float));
                take(p_ple_gv, C * kHD * sizeof(float));
                take(p_ple_gvn, C * kHD * sizeof(float));
            }
            if (pf_ws.layer_lora) {
                take(p_lora_z, C * pf_lora_cap * sizeof(float));
                take(p_lora_z16, C * pf_lora_cap * sizeof(uint16_t));
                take(p_slot_eid, C * kTopK * sizeof(int));
            }
            take(p_gdn_sc_buf, pf_gdn_sc_bytes);
            take(p_attn_sc_buf, pf_attn_sc_bytes);
            if (use_pf_gpu_router) take(p_plan_buf, static_cast<size_t>(4 * kNExp + 3) * sizeof(int32_t));
            return off;
        };
        const size_t pf_gpu_bytes = layout_pf_gpu(nullptr);
        bool reused_gpu_arena = false;
        if (reuse_pf_ws &&
            strata::mix::PrefillWorkspaceReusePolicy::can_reuse_capacity(pf_ws_cache_.gpu_cap, pf_gpu_bytes)) {
            pf_gpu_arena = pf_ws_cache_.gpu_arena;
            reused_gpu_arena = true;
        } else {
            // Release any smaller retained GPU arena before allocating a larger one so peak 16 GiB VRAM never doubles.
            pf_ws_cache_.release_gpu();
            check_hip(hipMalloc(&pf_gpu_arena, pf_gpu_bytes), "pf gpu_arena");
        }
        layout_pf_gpu(pf_gpu_arena);
        const size_t rctr_needed = strata::mix::PrefillWorkspaceReusePolicy::rctr_elems_needed(
            total_n, Cmax, use_pf_wmma_router, use_pf_fp32_sgemm_router);
        const bool same_rctr_ptr = reused_gpu_arena && (pf_ws_cache_.last_rctr_ptr == p_rctr);
        if (strata::mix::PrefillWorkspaceReusePolicy::needs_rctr_zero(
                rctr_needed, same_rctr_ptr, pf_ws_cache_.rctr_zeroed_elems)) {
            check_hip(hipMemsetAsync(p_rctr, 0, rctr_needed * sizeof(unsigned int), stream), "pf rctr 0");
            pf_ws_cache_.last_rctr_ptr = p_rctr;
            pf_ws_cache_.rctr_zeroed_elems = rctr_needed;
        } else if (!reused_gpu_arena) {
            pf_ws_cache_.last_rctr_ptr = p_rctr;
            pf_ws_cache_.rctr_zeroed_elems = 0;
        }

        strata::q4lite::GdnScratch pf_gdn_sc{};
        strata::q4lite::AttnScratch pf_attn_sc{};
        strata::q4lite::gdn_scratch_assign(gdn_shape, Cmax, p_gdn_sc_buf, pf_gdn_sc);
        strata::q4lite::attn_scratch_assign(attn_shape, Cmax, max_ctx, p_attn_sc_buf, pf_attn_sc);

        float *h_emb_p[2] = {nullptr, nullptr}, *h_ple_p[2] = {nullptr, nullptr};
        int32_t *h_ridx_p = nullptr, *h_gather_p = nullptr, *h_tok_slots_p = nullptr, *h_slot_eid_p = nullptr;
        float *h_rw_p = nullptr, *h_scatter_w_p = nullptr;
        strata::kernels::Mix1PrefillTask* h_tasks_p = nullptr;
        uint8_t* pf_host_arena = nullptr;

        auto layout_pf_host = [&](uint8_t* base) -> size_t {
            size_t off = 0;
            auto take = [&](auto*& ptr, size_t bytes) {
                if (base) ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(base + off);
                off += align64(bytes);
            };
            take(h_emb_p[0], C * kD * sizeof(float));
            if (use_pf_async_ple) take(h_emb_p[1], C * kD * sizeof(float));
            if (has_ple) {
                take(h_ple_p[0], C * kPleDim * sizeof(float));
                if (use_pf_async_ple) take(h_ple_p[1], C * kPleDim * sizeof(float));
            }
            if (pf_ws.host_plan()) {
                take(h_ridx_p, C * kTopK * sizeof(int32_t));
                if (pf_ws.scatter()) take(h_rw_p, C * kTopK * sizeof(float));
                take(h_gather_p, C * kTopK * sizeof(int32_t));
                if (pf_ws.slots()) take(h_tok_slots_p, C * kTopK * sizeof(int32_t));
                if (pf_ws.scatter()) take(h_scatter_w_p, C * kTopK * sizeof(float));
                take(h_tasks_p, (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask));
                if (pf_ws.layer_lora) take(h_slot_eid_p, C * kTopK * sizeof(int32_t));
            }
            return off;
        };
        const size_t pf_host_bytes = layout_pf_host(nullptr);
        bool reused_host_arena = false;
        if (reuse_pf_ws &&
            strata::mix::PrefillWorkspaceReusePolicy::can_reuse_capacity(pf_ws_cache_.host_cap, pf_host_bytes)) {
            pf_host_arena = pf_ws_cache_.host_arena;
            reused_host_arena = true;
        } else {
            pf_ws_cache_.release_host();
            check_hip(hipHostMalloc(&pf_host_arena, pf_host_bytes), "pf host_arena");
        }
        layout_pf_host(pf_host_arena);

        auto& h_ple_rows_buf = pf_ws_cache_.ple_rows_buf;
        if (has_ple) {
            const size_t ple_rows_need = C * 16;
            if (h_ple_rows_buf[0].size() < ple_rows_need) h_ple_rows_buf[0].resize(ple_rows_need);
            if (use_pf_async_ple && h_ple_rows_buf[1].size() < ple_rows_need) h_ple_rows_buf[1].resize(ple_rows_need);
        }
        int exp_cnt[kNExp];
        int exp_off[kNExp + 1];
        int exp_cur[kNExp];
        const DecodeStepEnvSnapshot pf_env = DecodeStepEnvSnapshot::capture();
        const int moe_tile = use_pf_wmma_v2 ? 64 : 32;
        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        const float alpha = 1.0f, beta = 0.0f;
        auto f16_gemm_pre = [&](const uint16_t* d_w_f16, const uint16_t* d_in_f16, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (!d_w_f16 || !d_in_f16 || !d_out_f32 || M_rows <= 0 || N_out <= 0 || K_in <= 0) return;
            if (((N_out >= 64 && (N_out & 63) == 0) || (use_wmma_64x32 && N_out >= 32 && (N_out & 31) == 0)) && (K_in & 31) == 0) {
                strata::kernels::mix_f16_wmma_gemm_f32(d_in_f16, d_w_f16, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            hipblasStatus_t st = hipblasGemmEx(
                blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N_out, M_rows, K_in, &alpha,
                d_w_f16, HIP_R_16F, K_in,
                d_in_f16, HIP_R_16F, K_in, &beta,
                d_out_f32, HIP_R_32F, N_out,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st != HIPBLAS_STATUS_SUCCESS) {
                (void)hipGetLastError();
                std::fprintf(stderr, "ERROR: hipblasGemmEx(FP16) failed (%d)\n", static_cast<int>(st));
                std::exit(1);
            }
        };
        auto f16_gemm = [&](const uint16_t* d_w_f16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (!d_w_f16 || !d_in_f32 || !d_out_f32 || M_rows <= 0 || N_out <= 0 || K_in <= 0) return;
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            f16_gemm_pre(d_w_f16, p_x_bf16, d_out_f32, M_rows, N_out, K_in);
        };
        auto bf16_gemm = [&](const uint16_t* d_w_bf16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (!d_w_bf16 || !d_in_f32 || !d_out_f32 || M_rows <= 0 || N_out <= 0 || K_in <= 0) return;
            if (N_out <= 16 && (K_in & 3) == 0) {
                strata::kernels::mix_bf16_gemm_small_n_f32(d_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            strata::kernels::mix_bf16_to_f16_f32(d_w_bf16, p_w_bf16, N_out * K_in, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in);
        };
        auto mad1_gemm = [&](const strata::core::Mix1Mad1Matrix& m, const float* d_in_f32, float* d_out_f32, int M_rows) {
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, m.N, m.K);
        };
        auto mad1_gemm_pre = [&](const strata::core::Mix1Mad1Matrix& m, const uint16_t* d_in_f16, float* d_out_f32, int M_rows) {
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm_pre(p_w_bf16, d_in_f16, d_out_f32, M_rows, m.N, m.K);
        };
        auto pf_dense_lora_add = [&](const uint16_t* d_A_f16, const uint16_t* d_B_f16,
                                     const float* d_in_f32, float* d_out_f32,
                                     int M_rows, int N_out, int R, int K_in, float scale) {
            if (!d_A_f16 || !d_B_f16 || !d_in_f32 || !d_out_f32 || M_rows <= 0 || N_out <= 0 || K_in <= 0 || R <= 0 || scale == 0.0f) return;
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
            hipblasStatus_t st_a = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          R, M_rows, K_in, &a1,
                          d_A_f16, HIP_R_16F, K_in,
                          p_x_bf16, HIP_R_16F, K_in, &b0,
                          p_lora_z, HIP_R_32F, R,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st_a != HIPBLAS_STATUS_SUCCESS) {
                (void)hipGetLastError();
                std::fprintf(stderr, "ERROR: pf_dense_lora_add hipblasGemmEx(A) failed (%d)\n", static_cast<int>(st_a));
                std::exit(1);
            }
            strata::kernels::mix_f32_to_f16_f32(p_lora_z, p_lora_z16, M_rows * R, stream);
            hipblasStatus_t st_b = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          N_out, M_rows, R, &scale,
                          d_B_f16, HIP_R_16F, R,
                          p_lora_z16, HIP_R_16F, R, &b1,
                          d_out_f32, HIP_R_32F, N_out,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st_b != HIPBLAS_STATUS_SUCCESS) {
                (void)hipGetLastError();
                std::fprintf(stderr, "ERROR: pf_dense_lora_add hipblasGemmEx(B) failed (%d)\n", static_cast<int>(st_b));
                std::exit(1);
            }
        };
        auto pf_dense_lora_list = [&](const std::vector<DenseLoraGpu>& list,
                                      const float* d_in_f32, float* d_out_f32,
                                      int M_rows, int N_out, int K_in) {
            for (const auto& lp : list) {
                if (lp.scale == 0.0f || lp.rank <= 0) continue;
                if (lp.is_q8_0) {
                    if (!lp.A_q8 || !lp.B_q8) continue;
                    strata::kernels::mix_dense_lora_add_q8_0_f32(
                        lp.A_q8, lp.B_q8, d_in_f32, p_lora_z, d_out_f32,
                        M_rows, N_out, lp.rank, K_in, lp.scale, stream);
                } else {
                    pf_dense_lora_add(lp.A, lp.B, d_in_f32, d_out_f32, M_rows, N_out, lp.rank, K_in, lp.scale);
                }
            }
        };
        auto hc_read_pf = [&](const strata::core::Mix1HcWeights& hw, int M_rows) {
            if (use_pf_hc_fuse) {
                strata::kernels::mix_hc_norm_f32_f16(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, p_x_bf16, stream);
                strata::kernels::mix_bf16_to_f16_f32(hw.down.d_w, p_w_bf16, kHcRank * kHD, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_t, M_rows, kHcRank, kHD);
                strata::kernels::mix_hc_down_act_f16(p_t, p_x_bf16, M_rows, kHcRank, kHc, stream);
                strata::kernels::mix_bf16_to_f16_f32(hw.up.d_w, p_w_bf16, kHD * kHcRank, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_u, M_rows, kHD, kHcRank);
                if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
                strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
                return;
            }
            strata::q4lite::gpu::hc_norm(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, stream);
            bf16_gemm(hw.down.d_w, p_hn, p_t, M_rows, kHcRank, kHD);
            strata::q4lite::gpu::hc_down_act(p_t, M_rows, kHcRank, kHc, stream);
            if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
            bf16_gemm(hw.up.d_w, p_t, p_u, M_rows, kHD, kHcRank);
            strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
        };

        const int32_t init_ple_ctx[2] = {ple_ctx[0], ple_ctx[1]};
        auto prep_chunk_host = [&](int c_off, int c_n, int buf_idx) {
            for (int i = 0; i < c_n; ++i) {
                model.embed_row_f32(ids[c_off + i], h_emb_p[buf_idx] + static_cast<size_t>(i) * kD);
            }
            if (has_ple && ple_table) {
                std::string perr;
                int32_t chunk_ctx[2] = {init_ple_ctx[0], init_ple_ctx[1]};
                if (c_off >= 2) {
                    chunk_ctx[0] = ids[c_off - 2];
                    chunk_ctx[1] = ids[c_off - 1];
                } else if (c_off == 1) {
                    chunk_ctx[0] = init_ple_ctx[1];
                    chunk_ctx[1] = ids[0];
                }
                ple_hash.rows(ids + c_off, c_n, chunk_ctx, h_ple_rows_buf[buf_idx].data());
                if (!ple_table->gather_batch(h_ple_rows_buf[buf_idx].data(), c_n, h_ple_p[buf_idx], perr)) {
                    std::fprintf(stderr, "ERROR: PLE prefill gather: %s\n", perr.c_str());
                    std::exit(1);
                }
            }
        };

        hipEvent_t ev_h2d[2] = {nullptr, nullptr};
        bool h2d_recorded[2] = {false, false};
        check_hip(hipEventCreateWithFlags(&ev_h2d[0], hipEventDisableTiming), "pf ev_h2d[0]");
        if (use_pf_async_ple) {
            check_hip(hipEventCreateWithFlags(&ev_h2d[1], hipEventDisableTiming), "pf ev_h2d[1]");
        }
        hipEvent_t ev_route_d2h = nullptr;
        if (!use_pf_gpu_router) {
            check_hip(hipEventCreateWithFlags(&ev_route_d2h, hipEventDisableTiming), "pf ev_route_d2h");
        }

        std::thread prefetch_thr;
        int cur_buf = 0;
        if (use_pf_async_ple && total_n > 0) {
            prep_chunk_host(0, std::min(Cmax, total_n), 0);
        }

        for (int off0 = 0; off0 < total_n; off0 += Cmax) {
            const int n = std::min(Cmax, total_n - off0);
            if (use_pf_async_ple) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
            } else {
                if (h2d_recorded[0]) sync_event_query_first(ev_h2d[0], "pf wait h2d[0]");
                prep_chunk_host(off0, n, 0);
                cur_buf = 0;
            }
            check_hip(hipMemcpyAsync(p_emb, h_emb_p[cur_buf], static_cast<size_t>(n) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "pf emb H2D");
            if (has_ple) {
                check_hip(hipMemcpyAsync(p_ple_emb, h_ple_p[cur_buf], static_cast<size_t>(n) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "pf ple H2D");
            }
            check_hip(hipEventRecord(ev_h2d[cur_buf], stream), "pf record ev_h2d");
            h2d_recorded[cur_buf] = true;
            const int next_off = off0 + Cmax;
            if (use_pf_async_ple && next_off < total_n) {
                const int next_n = std::min(Cmax, total_n - next_off);
                const int next_buf = cur_buf ^ 1;
                const bool wait_next_h2d = h2d_recorded[next_buf];
                // Wait for the prior H2D from next_buf inside the prefetch worker so the main
                // thread never stalls before enqueueing the current chunk's GPU layer kernels.
                prefetch_thr = std::thread([&, next_off, next_n, next_buf, wait_next_h2d]() {
                    if (wait_next_h2d) {
                        const hipError_t eq = hipEventQuery(ev_h2d[next_buf]);
                        if (eq == hipErrorNotReady) {
                            check_hip(hipEventSynchronize(ev_h2d[next_buf]), "pf wait next h2d");
                        } else if (eq != hipSuccess) {
                            (void)hipGetLastError();
                            check_hip(eq, "pf wait next h2d");
                        }
                    }
                    prep_chunk_host(next_off, next_n, next_buf);
                });
            }

            strata::q4lite::gpu::hc_repeat(p_emb, n, kHc, kD, p_h, stream);

            for (int il = 0; il < kLayers; ++il) {
                const auto& L = model.layers()[il];
                if (L.ple.present && has_ple) {
                    const bool overlap_ple_q = (stream2 != nullptr && ev_fork != nullptr && ev_join != nullptr);
                    if (overlap_ple_q) {
                        // Overlap norm_query(p_h) on stream2 with key+value GEMMs + norm_key on stream.
                        check_hip(hipEventRecord(ev_fork, stream), "pf ple fork");
                        check_hip(hipStreamWaitEvent(stream2, ev_fork, 0), "pf ple wait fork");
                        strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream2);
                        check_hip(hipEventRecord(ev_join, stream2), "pf ple join");
                    }
                    if (pf_ws.fused) {
                        strata::kernels::mix_f32_to_f16_f32(p_ple_emb, p_x_bf16, n * L.ple.key.K, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.key.d_w, p_w_bf16, L.ple.key.N * L.ple.key.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.value.d_w, p_w_bf16, L.ple.value.N * L.ple.value.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    } else {
                        bf16_gemm(L.ple.key.d_w, p_ple_emb, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        bf16_gemm(L.ple.value.d_w, p_ple_emb, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    }
                    if (overlap_ple_q) {
                        check_hip(hipStreamWaitEvent(stream, ev_join, 0), "pf ple wait join");
                    } else {
                        strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream);
                    }
                    strata::q4lite::gpu::ple_gate(p_ple_kn, p_ple_qn, p_ple_val, n, kHc, kD, p_ple_gv, stream);
                    strata::q4lite::gpu::hc_norm(p_ple_gv, L.ple.norm_conv, n, kHc, kD, kEps, p_ple_gvn, stream);
                    strata::q4lite::gpu::ple_conv_add(p_h, p_ple_gv, p_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                      n, kHD, kPleConvK, kNgram, stream);
                }

                hc_read_pf(L.hc_attn, n);
                if (pf_ws.fused) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, nullptr, p_x_bf16, n, kD, stream);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                }

                if (!L.is_qsa) {
                    if (pf_ws.fused) {
                        mad1_gemm_pre(L.gdn.qkv, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.gdn.z, p_x_bf16, p_z, n);
                    } else {
                        mad1_gemm(L.gdn.qkv, p_xr, p_qkv, n);
                        mad1_gemm(L.gdn.z, p_xr, p_z, n);
                    }
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].gdn_qkv, p_x, p_qkv, n, L.gdn.qkv.N, kD);
                        pf_dense_lora_list(layer_loras[il].gdn_z, p_x, p_z, n, L.gdn.z.N, kD);
                    }
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, p_x, n, p_a, p_b, stream);
                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    runtime_err_.clear();
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], pf_gdn_sc, p_qkv, p_z, p_a, p_b, n, p_mout, stream, runtime_err_)) {
                        (void)hipGetLastError();
                        std::fprintf(stderr, "ERROR: gdn_run pf L%d: %s\n", il, runtime_err_.c_str());
                        std::exit(1);
                    }
                    if (pf_ws.fused) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.gdn.out, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.gdn.out, p_mrot, p_y, n);
                    }
                    if (pf_ws.layer_lora && !layer_loras[il].attn_out.empty()) {
                        pf_dense_lora_list(layer_loras[il].attn_out, p_mout, p_y, n, kD, 4096);
                    }
                } else {
                    if (pf_ws.fused) {
                        mad1_gemm_pre(L.attn.q, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.attn.k, p_x_bf16, p_k, n);
                        mad1_gemm_pre(L.attn.v, p_x_bf16, p_v, n);
                    } else {
                        mad1_gemm(L.attn.q, p_xr, p_qkv, n);
                        mad1_gemm(L.attn.k, p_xr, p_k, n);
                        mad1_gemm(L.attn.v, p_xr, p_v, n);
                    }
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].attn_q, p_x, p_qkv, n, L.attn.q.N, kD);
                        pf_dense_lora_list(layer_loras[il].attn_k, p_x, p_k, n, L.attn.k.N, kD);
                        pf_dense_lora_list(layer_loras[il].attn_v, p_x, p_v, n, L.attn.v.N, kD);
                    }
                    bf16_gemm(L.attn.ix_qk.d_w, p_x, p_ix, n, L.attn.ix_qk.N, L.attn.ix_qk.K);
                    strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                    runtime_err_.clear();
                    if (!strata::q4lite::attn_run(attn_shape, aw, attn_states[il], pf_attn_sc, p_qkv, p_k, p_v, p_ix, n, pos, p_mout, stream, runtime_err_)) {
                        (void)hipGetLastError();
                        std::fprintf(stderr, "ERROR: attn_run pf L%d: %s\n", il, runtime_err_.c_str());
                        std::exit(1);
                    }
                    if (pf_ws.fused) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.attn.o, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.attn.o, p_mrot, p_y, n);
                    }
                    if (pf_ws.layer_lora && !layer_loras[il].attn_out.empty()) {
                        pf_dense_lora_list(layer_loras[il].attn_out, p_mout, p_y, n, kD, 4096);
                    }
                }
                strata::q4lite::gpu::hc_inject(p_h, p_y, p_raw, n, kHc, kD, stream);

                hc_read_pf(L.hc_mlp, n);
                const bool pf_need_sh_lora = (pf_ws.layer_lora && has_active_lora(layer_loras[il].sh_down));
                if (pf_ws.fused && !pf_need_sh_lora) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, p_xr, p_x_bf16, n, kD, stream);
                    mad1_gemm_pre(L.moe.sh_gate, p_x_bf16, p_shg, n);
                    mad1_gemm_pre(L.moe.sh_up, p_x_bf16, p_shu, n);
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_gate, p_x, p_shg, n, kIShared, kD);
                        pf_dense_lora_list(layer_loras[il].sh_up, p_x, p_shu, n, kIShared, kD);
                    }
                    strata::kernels::mix_swiglu_fwht128_batch_f16(p_shg, p_shu, p_x_bf16, n, kIShared, stream);
                    mad1_gemm_pre(L.moe.sh_down, p_x_bf16, p_shy, n);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                    mad1_gemm(L.moe.sh_gate, p_xr, p_shg, n);
                    mad1_gemm(L.moe.sh_up, p_xr, p_shu, n);
                    if (pf_ws.layer_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_gate, p_x, p_shg, n, kIShared, kD);
                        pf_dense_lora_list(layer_loras[il].sh_up, p_x, p_shu, n, kIShared, kD);
                    }
                    strata::kernels::mix_swiglu_mul_f32(p_shg, p_shu, p_sha, n * kIShared, stream);
                    strata::kernels::mix_fwht128_batch_f32(p_sha, p_shar, n, kIShared, stream);
                    mad1_gemm(L.moe.sh_down, p_shar, p_shy, n);
                    if (pf_need_sh_lora) {
                        pf_dense_lora_list(layer_loras[il].sh_down, p_sha, p_shy, n, kD, kIShared);
                    }
                }

                // Router + grouped WMMA MoE
                const int pf_top_k = pf_env.top_k_for_layer(il);
                if (use_pf_wmma_router && n >= 64) {
                    strata::kernels::mix_f32_to_f16_f32(L.moe.gate, p_w_bf16, kNExp * kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_x, p_x_bf16, n * kD, stream);
                    f16_gemm_pre(p_w_bf16, p_x_bf16, p_rlog, n, kNExp, kD);
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, pf_top_k, /*norm_topk=*/true, stream);
                } else if (use_pf_fp32_sgemm_router && n >= 16) {
                    hipblasStatus_t st = hipblasSgemm(
                        blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                        kNExp, n, kD, &alpha,
                        L.moe.gate, kD, p_x, kD, &beta, p_rlog, kNExp);
                    if (st != HIPBLAS_STATUS_SUCCESS) {
                        (void)hipGetLastError();
                        std::fprintf(stderr, "ERROR: hipblasSgemm router failed (%d)\n", static_cast<int>(st));
                        std::exit(1);
                    }
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, pf_top_k, /*norm_topk=*/true, stream);
                } else {
                    strata::q4lite::gpu::router_fused(L.moe.gate, p_x, L.moe.sh_gate_w,
                                                      kNExp, kD, pf_top_k, /*norm_topk=*/true, n,
                                                      p_rlog, p_sg, p_ridx, p_rw, p_rctr, stream);
                }
                const int M_slots = n * pf_top_k;
                const bool pf_need_moe_gu = pf_ws.layer_lora &&
                    (has_active_lora(layer_loras[il].moe_gate) || has_active_lora(layer_loras[il].moe_up));
                const bool pf_need_moe_dn = pf_ws.layer_lora && has_active_lora(layer_loras[il].moe_down);
                int n_tasks = 0;
                const int max_tasks = std::min(M_slots, M_slots / moe_tile + kNExp);
                if (use_pf_gpu_router) {
                    strata::kernels::mix_pf_router_build_plan_gpu(
                        p_ridx, p_rw, p_plan_buf, p_gather,
                        use_pf_combine ? p_tok_slots : nullptr,
                        use_pf_combine ? nullptr : p_scatter_w,
                        (pf_need_moe_gu || pf_need_moe_dn) ? p_slot_eid : nullptr,
                        p_tasks, M_slots, kNExp, pf_top_k, moe_tile, stream);
                } else {
                    check_hip(hipMemcpyAsync(h_ridx_p, p_ridx, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyDeviceToHost, stream), "pf ridx D2H");
                    if (!use_pf_combine) {
                        check_hip(hipMemcpyAsync(h_rw_p, p_rw, static_cast<size_t>(M_slots) * sizeof(float), hipMemcpyDeviceToHost, stream), "pf rw D2H");
                    }
                    check_hip(hipEventRecord(ev_route_d2h, stream), "pf record ev_route_d2h");
                    if (const hipError_t eq = hipEventQuery(ev_route_d2h); eq == hipErrorNotReady) {
                        check_hip(hipEventSynchronize(ev_route_d2h), "pf wait ev_route_d2h");
                    } else if (eq != hipSuccess) {
                        (void)hipGetLastError();
                        check_hip(eq, "pf wait ev_route_d2h");
                    }

                    std::memset(exp_cnt, 0, sizeof(exp_cnt));
                    for (int s = 0; s < M_slots; ++s) {
                        const int e = h_ridx_p[s];
                        if (e >= 0 && e < kNExp) ++exp_cnt[e];
                    }
                    exp_off[0] = 0;
                    for (int e = 0; e < kNExp; ++e) {
                        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                        exp_cur[e] = exp_off[e];
                    }
                    for (int tok = 0, s = 0; tok < n; ++tok) {
                        for (int k = 0; k < pf_top_k; ++k, ++s) {
                            const int e = h_ridx_p[s];
                            if (e < 0 || e >= kNExp) continue;
                            const int dst = exp_cur[e]++;
                            h_gather_p[dst] = tok;
                            if (use_pf_combine) h_tok_slots_p[s] = dst;
                            else h_scatter_w_p[dst] = h_rw_p[s];
                            if (pf_ws.layer_lora) h_slot_eid_p[dst] = e;
                        }
                    }
                    for (int e = 0; e < kNExp; ++e) {
                        const int cnt = exp_cnt[e];
                        if (cnt == 0) continue;
                        const int eo = exp_off[e];
                        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
                            strata::kernels::Mix1PrefillTask tk{};
                            tk.expert = static_cast<uint16_t>(e);
                            tk.count = static_cast<uint16_t>(std::min(moe_tile, cnt - t0));
                            tk.offset = eo + t0;
                            h_tasks_p[n_tasks++] = tk;
                        }
                    }
                    check_hip(hipMemcpyAsync(p_gather, h_gather_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf gather H2D");
                    if (use_pf_combine) {
                        check_hip(hipMemcpyAsync(p_tok_slots, h_tok_slots_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf tok_slots H2D");
                    } else {
                        check_hip(hipMemcpyAsync(p_scatter_w, h_scatter_w_p, static_cast<size_t>(M_slots) * sizeof(float), hipMemcpyHostToDevice, stream), "pf sw H2D");
                    }
                    if (pf_need_moe_gu || pf_need_moe_dn) {
                        check_hip(hipMemcpyAsync(p_slot_eid, h_slot_eid_p, static_cast<size_t>(M_slots) * sizeof(int), hipMemcpyHostToDevice, stream), "pf slot_eid H2D");
                    }
                    if (n_tasks > 0) {
                        check_hip(hipMemcpyAsync(p_tasks, h_tasks_p, static_cast<size_t>(n_tasks) * sizeof(strata::kernels::Mix1PrefillTask), hipMemcpyHostToDevice, stream), "pf tasks H2D");
                    }
                }

                // Single-launch Fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE (all 256 experts, 0 rocBLAS)
                if (pf_ws.fused) {
                    strata::kernels::mix_gather_rows_f32_to_f16(p_xr, p_gather, p_x_bf16, M_slots, kD, stream);
                } else {
                    strata::kernels::mix_gather_rows_f32(p_xr, p_gather, p_moe_in, M_slots, kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_moe_in, p_x_bf16, M_slots * kD, stream);
                }
                if (use_pf_gpu_router) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                }
                if (pf_need_moe_gu) {
                    strata::kernels::mix_gather_rows_f32(p_x, p_gather, p_moe_in, M_slots, kD, stream);
                    apply_moe_gate_up_lora(layer_loras[il], p_moe_in, p_slot_eid, p_gu, M_slots, /*top_k=*/1, stream);
                }

                if (!use_pf_combine) {
                    check_hip(hipMemsetAsync(p_moe_out, 0, static_cast<size_t>(n) * kD * sizeof(float), stream), "pf moe_out 0");
                }
                if (pf_ws.fused) {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f16(p_gu, p_x_bf16, M_slots, kIMoe, stream);
                } else {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f32(p_gu, p_hrot, M_slots, kIMoe, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_hrot, p_x_bf16, M_slots * kIMoe, stream);
                }
                if (use_pf_gpu_router) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_down_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_down_table, p_tasks, max_tasks, p_plan_buf, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                }
                if (pf_need_moe_dn) {
                    apply_moe_down_lora(layer_loras[il], p_gu, p_slot_eid, p_dn_out, n, pf_top_k, stream);
                }
                if (use_pf_combine) {
                    strata::kernels::mix_pf_moe_combine_hc_inject_f32(
                        p_h, p_dn_out, p_tok_slots, p_rw, p_shy, p_sg, p_raw, n, pf_top_k, kHc, kD, stream);
                } else {
                    strata::kernels::mix_scatter_add_weighted_f32(p_dn_out, p_gather, p_scatter_w, p_moe_out, M_slots, kD, stream);
                    strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(p_h, p_moe_out, p_shy, p_sg, p_raw, n, kHc, kD, stream);
                }
            }
            if (on_chunk_h) {
                on_chunk_h(p_h, off0, n);
            }
            pos += n;
            if (use_pf_async_ple) cur_buf ^= 1;
        }
        if (prefetch_thr.joinable()) prefetch_thr.join();
        if (has_ple && total_n > 0) {
            if (total_n >= 2) {
                ple_ctx[0] = ids[total_n - 2];
                ple_ctx[1] = ids[total_n - 1];
            } else {
                ple_ctx[0] = init_ple_ctx[1];
                ple_ctx[1] = ids[0];
            }
        }
        if (const hipError_t sq = hipStreamQuery(stream); sq == hipErrorNotReady) {
            check_hip(hipStreamSynchronize(stream), "pf final sync");
        } else if (sq != hipSuccess) {
            (void)hipGetLastError();
            check_hip(sq, "pf final sync");
        }

        if (ev_route_d2h) (void)hipEventDestroy(ev_route_d2h);
        if (ev_h2d[0]) (void)hipEventDestroy(ev_h2d[0]);
        if (ev_h2d[1]) (void)hipEventDestroy(ev_h2d[1]);
        const size_t final_host_cap = reused_host_arena ? pf_ws_cache_.host_cap : pf_host_bytes;
        if (strata::mix::PrefillWorkspaceReusePolicy::should_retain_after_prefill(
                final_host_cap, strata::mix::PrefillWorkspaceReusePolicy::kDefaultHostRetainCapBytes, reuse_pf_ws)) {
            pf_ws_cache_.host_arena = pf_host_arena;
            pf_ws_cache_.host_cap = final_host_cap;
        } else {
            pf_ws_cache_.host_arena = nullptr;
            pf_ws_cache_.host_cap = 0;
            if (pf_host_arena) (void)hipHostFree(pf_host_arena);
        }

        const size_t final_gpu_cap = reused_gpu_arena ? pf_ws_cache_.gpu_cap : pf_gpu_bytes;
        size_t post_free = 0, post_total = 0;
        const uint64_t free_after = (hipMemGetInfo(&post_free, &post_total) == hipSuccess)
                                        ? static_cast<uint64_t>(post_free) : 0ULL;
        const bool drop_now = strata::mix::should_release_prefill_ws_immediately(
            static_cast<uint64_t>(final_gpu_cap), free_after, static_cast<uint64_t>(gpu_retain_cap_b));
        if (!drop_now && strata::mix::PrefillWorkspaceReusePolicy::should_retain_after_prefill(
                final_gpu_cap, gpu_retain_cap_b, reuse_pf_ws)) {
            pf_ws_cache_.gpu_arena = pf_gpu_arena;
            pf_ws_cache_.gpu_cap = final_gpu_cap;
        } else {
            pf_ws_cache_.gpu_arena = nullptr;
            pf_ws_cache_.gpu_cap = 0;
            pf_ws_cache_.last_rctr_ptr = nullptr;
            pf_ws_cache_.rctr_zeroed_elems = 0;
            if (pf_gpu_arena) (void)hipFree(pf_gpu_arena);
        }
    }
