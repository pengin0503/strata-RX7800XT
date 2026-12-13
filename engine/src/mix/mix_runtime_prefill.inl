// Extracted from mix_main.cpp (MixRuntime chunked prefill pipeline).
    void prefill_chunks(const int32_t* ids, int total_n, int max_chunk) {
        if (!ids || total_n <= 0) return;
        const bool env_dyn_ubatch = []() {
            const char* v = std::getenv("STRATA_MIX_DYNAMIC_UBATCH");
            return v && std::atoi(v) != 0;
        }();
        const bool use_dyn_ubatch = (max_chunk < 0) || env_dyn_ubatch;
        int eff_chunk = (max_chunk > 0) ? max_chunk : 2048;
        if (use_dyn_ubatch) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                const size_t cap_mib = []() -> size_t {
                    size_t cap = 15360;
                    if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                        const long long v = std::atoll(cap_env);
                        if (v >= 4096) cap = static_cast<size_t>(v);
                    }
                    return cap;
                }();
                // Keep 512 MiB safety margin below OS safe cap (zero GTT spill / 0-SSD invariant)
                const size_t safe_ceiling_b = (cap_mib > 512 ? (cap_mib - 512) : cap_mib) * 1024ULL * 1024ULL;
                const size_t headroom_b = (safe_ceiling_b > used_b) ? (safe_ceiling_b - used_b) : 0;
                const size_t fixed_b = 32ULL * 1024ULL * 1024ULL + 16ULL * 1024ULL * 1024ULL; // p_w_bf16 + hipBLAS/alloc pad
                int best_c = 128;
                const int candidates[] = {2048, 1536, 1024, 768, 512, 384, 256, 128};
                for (int cand : candidates) {
                    if (cand > total_n && cand > 128) continue;
                    const size_t cc = static_cast<size_t>(cand);
                    // Exact prefill workspace bytes for cand tokens
                    size_t ws = fixed_b;
                    ws += std::max(cc * kHD, cc * kTopK * kD) * 2ULL; // p_x_bf16
                    ws += cc * (kD + kHD + kHD + kHcRank + kHD + kHc + 3ULL * kD + 8192 + 4096 + 32 + 32
                                + 4096 + 4096 + 512 + 512 + 640 + kNExp + kTopK + 1 + 2ULL * kTopK
                                + 4ULL * kIShared + kD + kTopK * (kD + 2ULL * kIMoe + kIMoe + kD) + kD) * 4ULL;
                    ws += cc * (2ULL * kTopK + 1ULL) * 4ULL + (cc * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
                    if (has_ple) ws += cc * (kPleDim + 5ULL * kHD + kD) * 4ULL;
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

        hipblasHandle_t blas = nullptr;
        if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ERROR: hipblasCreate failed\n");
            std::exit(1);
        }
        (void)hipblasSetStream(blas, stream);

        // Temporary prefill buffers coalesced into a single 256B-aligned GPU arena
        // and a single 64B-aligned pinned host arena (eliminates ~35 hipMalloc/hipFree
        // + up to 6 hipHostMalloc/hipHostFree calls and page-rounding VRAM waste).
        const size_t C = static_cast<size_t>(Cmax);
        const bool use_pf_combine = []() {
            const char* v = std::getenv("STRATA_MIX_PF_COMBINE");
            return !(v && std::atoi(v) == 0);
        }();
        const bool use_pf_async_ple = []() {
            const char* v = std::getenv("STRATA_MIX_PF_ASYNC_PLE");
            return v && std::atoi(v) != 0;
        }();
        const bool use_pf_gpu_route_plan = []() {
            const char* v = std::getenv("STRATA_MIX_PF_GPU_ROUTE_PLAN");
            return v && v[0] == '1' && v[1] == '\0';
        }();

        auto align8 = [](size_t x) -> size_t { return (x + 7u) & ~size_t(7u); };
        auto align64 = [](size_t x) -> size_t { return (x + 63u) & ~size_t(63u); };
        auto align256 = [](size_t x) -> size_t { return (x + 255u) & ~size_t(255u); };

        const size_t moe_meta_max_bytes =
            align8(static_cast<size_t>(has_layer_lora ? 3 : 2) * C * kTopK * sizeof(int32_t)) +
            (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
        const size_t pf_gdn_sc_bytes = strata::q4lite::gdn_scratch_bytes(gdn_shape, Cmax);
        const size_t pf_attn_sc_bytes = strata::q4lite::attn_scratch_bytes(attn_shape, Cmax, max_ctx);
        const size_t pf_x_bf16_elems = std::max(C * kHD, C * kTopK * kD);

        uint16_t *p_w_bf16 = nullptr, *p_x_bf16 = nullptr;
        float *p_emb = nullptr, *p_h = nullptr, *p_hn = nullptr, *p_t = nullptr, *p_u = nullptr, *p_raw = nullptr;
        float *p_x = nullptr, *p_xr = nullptr, *p_y = nullptr;
        float *p_qkv = nullptr, *p_z = nullptr, *p_a = nullptr, *p_b = nullptr, *p_mout = nullptr, *p_mrot = nullptr;
        float *p_k = nullptr, *p_v = nullptr, *p_ix = nullptr;
        float *p_rlog = nullptr, *p_sg = nullptr;
        float *p_shg = nullptr, *p_shu = nullptr, *p_sha = nullptr, *p_shar = nullptr, *p_shy = nullptr;
        float *p_moe_in = nullptr, *p_gu = nullptr, *p_hrot = nullptr, *p_dn_out = nullptr, *p_moe_out = nullptr;
        float *p_ple_emb = nullptr, *p_ple_key = nullptr, *p_ple_kn = nullptr, *p_ple_qn = nullptr;
        float *p_ple_val = nullptr, *p_ple_gv = nullptr, *p_ple_gvn = nullptr;
        uint32_t* p_route_d2h = nullptr;
        uint8_t* p_moe_meta = nullptr;
        int32_t* p_gpu_route_plan = nullptr;
        unsigned int *p_rctr = nullptr;
        float *p_lora_z = nullptr;
        uint16_t *p_lora_z16 = nullptr;
        uint8_t *p_gdn_sc_buf = nullptr, *p_attn_sc_buf = nullptr;
        uint8_t* pf_arena = nullptr;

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
            if (!use_pf_fuse) take(p_mrot, C * 4096ULL * sizeof(float));
            take(p_k, C * 512ULL * sizeof(float));
            take(p_v, C * 512ULL * sizeof(float));
            take(p_ix, C * 640ULL * sizeof(float));
            take(p_rlog, C * kNExp * sizeof(float));
            take(p_sg, C * sizeof(float));
            take(p_route_d2h, 2ULL * C * kTopK * sizeof(uint32_t));
            take(p_rctr, C * sizeof(unsigned int));
            take(p_moe_meta, moe_meta_max_bytes);
            take(p_shg, C * kIShared * sizeof(float));
            take(p_shu, C * kIShared * sizeof(float));
            take(p_sha, C * kIShared * sizeof(float));
            take(p_shar, C * kIShared * sizeof(float));
            take(p_shy, C * kD * sizeof(float));
            if (!use_pf_fuse) take(p_moe_in, C * kTopK * kD * sizeof(float));
            take(p_gu, C * kTopK * 2ULL * kIMoe * sizeof(float));
            if (!use_pf_fuse) take(p_hrot, C * kTopK * kIMoe * sizeof(float));
            take(p_dn_out, C * kTopK * kD * sizeof(float));
            if (!use_pf_combine) take(p_moe_out, C * kD * sizeof(float));
            if (has_ple) {
                take(p_ple_emb, C * kPleDim * sizeof(float));
                take(p_ple_key, C * kHD * sizeof(float));
                take(p_ple_kn, C * kHD * sizeof(float));
                take(p_ple_qn, C * kHD * sizeof(float));
                take(p_ple_val, C * kD * sizeof(float));
                take(p_ple_gv, C * kHD * sizeof(float));
                take(p_ple_gvn, C * kHD * sizeof(float));
            }
            if (has_layer_lora) {
                size_t pf_lora_cap = 512ULL;
                for (const auto& ll : layer_loras) {
                    pf_lora_cap = std::max<size_t>(pf_lora_cap, static_cast<size_t>(ll.attn_r));
                    pf_lora_cap = std::max<size_t>(pf_lora_cap, static_cast<size_t>(ll.sh_r));
                    pf_lora_cap = std::max<size_t>(pf_lora_cap, static_cast<size_t>(ll.moe_r));
                }
                take(p_lora_z, C * pf_lora_cap * sizeof(float));
                take(p_lora_z16, C * pf_lora_cap * sizeof(uint16_t));
            }
            take(p_gdn_sc_buf, pf_gdn_sc_bytes);
            take(p_attn_sc_buf, pf_attn_sc_bytes);
            if (use_pf_gpu_route_plan) {
                take(p_gpu_route_plan, static_cast<size_t>(4 * kNExp + 3) * sizeof(int32_t));
            }
            return off;
        };
        const size_t pf_arena_bytes = layout_pf_gpu(nullptr);
        check_hip(hipMalloc(&pf_arena, pf_arena_bytes), "pf workspace arena");
        (void)layout_pf_gpu(pf_arena);
        check_hip(hipMemsetAsync(p_rctr, 0, C * sizeof(unsigned int), stream), "pf rctr 0");

        // GDN & Attn chunk scratch for Cmax
        strata::q4lite::GdnScratch pf_gdn_sc{};
        strata::q4lite::AttnScratch pf_attn_sc{};
        strata::q4lite::gdn_scratch_assign(gdn_shape, Cmax, p_gdn_sc_buf, pf_gdn_sc);
        strata::q4lite::attn_scratch_assign(attn_shape, Cmax, max_ctx, p_attn_sc_buf, pf_attn_sc);

        // Two-pass 64B-aligned pinned host arena layout (1 hipHostMalloc instead of up to 6).
        float *h_emb_p[2] = {nullptr, nullptr}, *h_ple_p[2] = {nullptr, nullptr};
        uint32_t* h_route_d2h_p = nullptr;
        uint8_t* h_moe_meta_p = nullptr;
        uint8_t* h_pf_pinned_arena = nullptr;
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
            if (!use_pf_gpu_route_plan) {
                take(h_route_d2h_p, 2ULL * C * kTopK * sizeof(uint32_t));
                take(h_moe_meta_p, moe_meta_max_bytes);
            }
            return off;
        };
        const size_t h_pf_pinned_bytes = layout_pf_host(nullptr);
        check_hip(hipHostMalloc(&h_pf_pinned_arena, h_pf_pinned_bytes), "pf pinned host arena");
        (void)layout_pf_host(h_pf_pinned_arena);
        std::vector<uint32_t> h_ple_rows_buf[2];
        h_ple_rows_buf[0].resize(C * 16);
        if (use_pf_async_ple) h_ple_rows_buf[1].resize(C * 16);
        alignas(64) int exp_cnt[kNExp];
        alignas(64) int exp_off[kNExp + 1];
        alignas(64) int exp_cur[kNExp];

        const bool use_wmma_64x32 = []() {
            const char* v = std::getenv("STRATA_MIX_WMMA_64X32");
            return v && std::atoi(v) != 0;
        }();
        const bool use_pf_hc_fuse = []() {
            const char* v = std::getenv("STRATA_MIX_PF_HC_FUSE");
            return v && std::atoi(v) != 0;
        }();
        const float alpha = 1.0f, beta = 0.0f;
        auto f16_gemm_pre = [&](const uint16_t* d_w_f16, const uint16_t* d_in_f16, float* d_out_f32, int M_rows, int N_out, int K_in) {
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
                std::fprintf(stderr, "ERROR: hipblasGemmEx(FP16) failed (%d)\n", static_cast<int>(st));
                std::exit(1);
            }
        };
        auto f16_gemm = [&](const uint16_t* d_w_f16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            f16_gemm_pre(d_w_f16, p_x_bf16, d_out_f32, M_rows, N_out, K_in);
        };
        auto bf16_gemm = [&](const uint16_t* d_w_bf16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (N_out <= 16 && (K_in & 3) == 0) {
                strata::kernels::mix_bf16_gemm_small_n_f32(d_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            strata::kernels::mix_bf16_to_f16_f32(d_w_bf16, p_w_bf16, N_out * K_in, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in);
        };
        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;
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
            if (!d_A_f16 || !d_B_f16 || R <= 0 || scale == 0.0f) return;
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
            hipblasStatus_t st0 = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          R, M_rows, K_in, &a1,
                          d_A_f16, HIP_R_16F, K_in,
                          p_x_bf16, HIP_R_16F, K_in, &b0,
                          p_lora_z, HIP_R_32F, R,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st0 != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: hipblasGemmEx(LoRA A) failed (%d)\n", static_cast<int>(st0));
                std::exit(1);
            }
            strata::kernels::mix_f32_to_f16_f32(p_lora_z, p_lora_z16, M_rows * R, stream);
            hipblasStatus_t st1 = hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          N_out, M_rows, R, &scale,
                          d_B_f16, HIP_R_16F, R,
                          p_lora_z16, HIP_R_16F, R, &b1,
                          d_out_f32, HIP_R_32F, N_out,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st1 != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: hipblasGemmEx(LoRA B) failed (%d)\n", static_cast<int>(st1));
                std::exit(1);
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

        const bool use_pf_wmma_v2 = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_V2");
            return !(v && std::atoi(v) == 0);
        }();
        const bool use_pf_wmma_router = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_ROUTER");
            return v && std::atoi(v) != 0;
        }();
        const int moe_tile = use_pf_wmma_v2 ? 64 : 32;
        std::string err;

        const int32_t init_ple_ctx[2] = {ple_ctx[0], ple_ctx[1]};
        auto prep_chunk_host = [&](int c_off, int c_n, int buf_idx) {
            for (int i = 0; i < c_n; ++i) {
                model.embed_row_f32(ids[c_off + i], h_emb_p[buf_idx] + static_cast<size_t>(i) * kD);
            }
            if (has_ple) {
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
        check_hip(hipEventCreateWithFlags(&ev_h2d[1], hipEventDisableTiming), "pf ev_h2d[1]");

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
                if (h2d_recorded[0]) check_hip(hipEventSynchronize(ev_h2d[0]), "pf wait h2d[0]");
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
                if (h2d_recorded[next_buf]) check_hip(hipEventSynchronize(ev_h2d[next_buf]), "pf wait next h2d");
                prefetch_thr = std::thread(prep_chunk_host, next_off, next_n, next_buf);
            }

            strata::q4lite::gpu::hc_repeat(p_emb, n, kHc, kD, p_h, stream);
            const int M_slots = n * kTopK;
            int* const p_ridx = reinterpret_cast<int*>(p_route_d2h);
            float* const p_rw = reinterpret_cast<float*>(p_route_d2h + M_slots);
            int32_t* const h_ridx_p = reinterpret_cast<int32_t*>(h_route_d2h_p);
            float* const h_rw_p = h_route_d2h_p ? reinterpret_cast<float*>(h_route_d2h_p + M_slots) : nullptr;

            for (int il = 0; il < kLayers; ++il) {
                const auto& L = model.layers()[il];
                if (L.ple.present && has_ple) {
                    if (use_pf_fuse) {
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
                    strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream);
                    strata::q4lite::gpu::ple_gate(p_ple_kn, p_ple_qn, p_ple_val, n, kHc, kD, p_ple_gv, stream);
                    strata::q4lite::gpu::hc_norm(p_ple_gv, L.ple.norm_conv, n, kHc, kD, kEps, p_ple_gvn, stream);
                    strata::q4lite::gpu::ple_conv_add(p_h, p_ple_gv, p_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                      n, kHD, kPleConvK, kNgram, stream);
                }

                hc_read_pf(L.hc_attn, n);
                if (use_pf_fuse) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, nullptr, p_x_bf16, n, kD, stream);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                }

                if (!L.is_qsa) {
                    if (use_pf_fuse) {
                        mad1_gemm_pre(L.gdn.qkv, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.gdn.z, p_x_bf16, p_z, n);
                    } else {
                        mad1_gemm(L.gdn.qkv, p_xr, p_qkv, n);
                        mad1_gemm(L.gdn.z, p_xr, p_z, n);
                    }
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, p_x, n, p_a, p_b, stream);
                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], pf_gdn_sc, p_qkv, p_z, p_a, p_b, n, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: gdn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (use_pf_fuse) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.gdn.out, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.gdn.out, p_mrot, p_y, n);
                    }
                    if (has_layer_lora && layer_loras[il].attn_r > 0) {
                        pf_dense_lora_add(layer_loras[il].attn_A, layer_loras[il].attn_B,
                                          p_mout, p_y, n, kD, layer_loras[il].attn_r, 4096, layer_lora_scale);
                    }
                } else {
                    if (use_pf_fuse) {
                        mad1_gemm_pre(L.attn.q, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.attn.k, p_x_bf16, p_k, n);
                        mad1_gemm_pre(L.attn.v, p_x_bf16, p_v, n);
                    } else {
                        mad1_gemm(L.attn.q, p_xr, p_qkv, n);
                        mad1_gemm(L.attn.k, p_xr, p_k, n);
                        mad1_gemm(L.attn.v, p_xr, p_v, n);
                    }
                    bf16_gemm(L.attn.ix_qk.d_w, p_x, p_ix, n, L.attn.ix_qk.N, L.attn.ix_qk.K);
                    strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                    if (!strata::q4lite::attn_run(attn_shape, aw, attn_states[il], pf_attn_sc, p_qkv, p_k, p_v, p_ix, n, pos, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: attn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (use_pf_fuse) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.attn.o, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.attn.o, p_mrot, p_y, n);
                    }
                    if (has_layer_lora && layer_loras[il].attn_r > 0) {
                        pf_dense_lora_add(layer_loras[il].attn_A, layer_loras[il].attn_B,
                                          p_mout, p_y, n, kD, layer_loras[il].attn_r, 4096, layer_lora_scale);
                    }
                }
                strata::q4lite::gpu::hc_inject(p_h, p_y, p_raw, n, kHc, kD, stream);

                hc_read_pf(L.hc_mlp, n);
                const bool pf_need_sh_lora = (has_layer_lora && layer_loras[il].sh_r > 0);
                if (use_pf_fuse && !pf_need_sh_lora) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, p_xr, p_x_bf16, n, kD, stream);
                    mad1_gemm_pre(L.moe.sh_gate, p_x_bf16, p_shg, n);
                    mad1_gemm_pre(L.moe.sh_up, p_x_bf16, p_shu, n);
                    strata::kernels::mix_swiglu_fwht128_batch_f16(p_shg, p_shu, p_x_bf16, n, kIShared, stream);
                    mad1_gemm_pre(L.moe.sh_down, p_x_bf16, p_shy, n);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                    mad1_gemm(L.moe.sh_gate, p_xr, p_shg, n);
                    mad1_gemm(L.moe.sh_up, p_xr, p_shu, n);
                    strata::kernels::mix_swiglu_mul_f32(p_shg, p_shu, p_sha, n * kIShared, stream);
                    strata::kernels::mix_fwht128_batch_f32(p_sha, p_shar, n, kIShared, stream);
                    mad1_gemm(L.moe.sh_down, p_shar, p_shy, n);
                    if (pf_need_sh_lora) {
                        pf_dense_lora_add(layer_loras[il].sh_A, layer_loras[il].sh_B,
                                          p_sha, p_shy, n, kD, layer_loras[il].sh_r, kIShared, layer_lora_scale);
                    }
                }

                // Router + grouped WMMA MoE
                if (use_pf_wmma_router && n >= 64) {
                    strata::kernels::mix_f32_to_f16_f32(L.moe.gate, p_w_bf16, kNExp * kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_x, p_x_bf16, n * kD, stream);
                    f16_gemm_pre(p_w_bf16, p_x_bf16, p_rlog, n, kNExp, kD);
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, kTopK, /*norm_topk=*/true, stream);
                } else {
                    strata::q4lite::gpu::router_fused(L.moe.gate, p_x, L.moe.sh_gate_w,
                                                      kNExp, kD, kTopK, /*norm_topk=*/true, n,
                                                      p_rlog, p_sg, p_ridx, p_rw, p_rctr, stream);
                }
                const bool need_slot_eid = (has_layer_lora && layer_loras[il].moe_r == 2);
                const size_t slot_bytes = static_cast<size_t>(M_slots) * sizeof(int32_t);
                const size_t off_gather = 0;
                const size_t off_second = slot_bytes;
                const size_t off_slot_eid = 2 * slot_bytes;
                const size_t off_tasks = align8(off_slot_eid + (need_slot_eid ? slot_bytes : 0));

                int* const p_gather = reinterpret_cast<int*>(p_moe_meta + off_gather);
                int* const p_tok_slots = reinterpret_cast<int*>(p_moe_meta + off_second);
                float* const p_scatter_w = reinterpret_cast<float*>(p_moe_meta + off_second);
                int* const p_slot_eid = reinterpret_cast<int*>(p_moe_meta + off_slot_eid);
                auto* const p_tasks = reinterpret_cast<strata::kernels::Mix1PrefillTask*>(p_moe_meta + off_tasks);

                int n_tasks = 0;
                const int max_tasks_gpu = std::min(M_slots, kNExp + M_slots / moe_tile);
                if (use_pf_gpu_route_plan) {
                    // Wave 16: 100% GPU-side router histogram + prefix-sum + scatter + task emission
                    // (eliminates 40x/chunk hipStreamSynchronize + 80x/chunk D2H/H2D DMAs).
                    strata::kernels::mix_pf_router_build_plan_gpu(
                        p_ridx,
                        use_pf_combine ? nullptr : p_rw,
                        p_gpu_route_plan,
                        p_gather,
                        use_pf_combine ? p_tok_slots : nullptr,
                        use_pf_combine ? nullptr : p_scatter_w,
                        need_slot_eid ? p_slot_eid : nullptr,
                        p_tasks,
                        M_slots,
                        kNExp,
                        kTopK,
                        moe_tile,
                        stream);
                } else {
                    // Wave 14a: coalesce routing D2H (ridx + optional rw) into a single contiguous DMA.
                    const size_t route_d2h_bytes = static_cast<size_t>(use_pf_combine ? M_slots : (2 * M_slots)) * sizeof(uint32_t);
                    check_hip(hipMemcpyAsync(h_route_d2h_p, p_route_d2h, route_d2h_bytes, hipMemcpyDeviceToHost, stream), "pf route D2H");
                    check_hip(hipStreamSynchronize(stream), "pf route sync");

                    int32_t* const h_gather_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_gather);
                    int32_t* const h_tok_slots_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_second);
                    float* const h_scatter_w_p = reinterpret_cast<float*>(h_moe_meta_p + off_second);
                    int32_t* const h_slot_eid_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_slot_eid);
                    auto* const h_tasks_p = reinterpret_cast<strata::kernels::Mix1PrefillTask*>(h_moe_meta_p + off_tasks);

                    std::memset(exp_cnt, 0, sizeof(exp_cnt));
                    for (int s = 0; s < M_slots; ++s) {
                        int e = h_ridx_p[s];
                        if (static_cast<unsigned>(e) >= static_cast<unsigned>(kNExp)) {
                            e = 0;
                            h_ridx_p[s] = 0;
                        }
                        ++exp_cnt[e];
                    }
                    exp_off[0] = 0;
                    for (int e = 0; e < kNExp; ++e) {
                        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                        exp_cur[e] = exp_off[e];
                    }
                    if (use_pf_combine) {
                        if (need_slot_eid) {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_tok_slots_p[s] = dst;
                                    h_slot_eid_p[dst] = e;
                                }
                            }
                        } else {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_tok_slots_p[s] = dst;
                                }
                            }
                        }
                    } else {
                        if (need_slot_eid) {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_scatter_w_p[dst] = h_rw_p[s];
                                    h_slot_eid_p[dst] = e;
                                }
                            }
                        } else {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_scatter_w_p[dst] = h_rw_p[s];
                                }
                            }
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
                    // Wave 14a: coalesce gather + tok_slots/scatter_w + optional slot_eid + tasks into a single H2D DMA.
                    const size_t meta_bytes = off_tasks + static_cast<size_t>(n_tasks) * sizeof(strata::kernels::Mix1PrefillTask);
                    check_hip(hipMemcpyAsync(p_moe_meta, h_moe_meta_p, meta_bytes, hipMemcpyHostToDevice, stream), "pf moe_meta H2D");
                }

                // Single-launch Fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE (all 256 experts, 0 rocBLAS)
                if (use_pf_fuse) {
                    strata::kernels::mix_gather_rows_f32_to_f16(p_xr, p_gather, p_x_bf16, M_slots, kD, stream);
                } else {
                    strata::kernels::mix_gather_rows_f32(p_xr, p_gather, p_moe_in, M_slots, kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_moe_in, p_x_bf16, M_slots * kD, stream);
                }
                if (use_pf_gpu_route_plan) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                }

                if (!use_pf_combine) {
                    check_hip(hipMemsetAsync(p_moe_out, 0, static_cast<size_t>(n) * kD * sizeof(float), stream), "pf moe_out 0");
                }
                if (use_pf_fuse) {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f16(p_gu, p_x_bf16, M_slots, kIMoe, stream);
                } else {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f32(p_gu, p_hrot, M_slots, kIMoe, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_hrot, p_x_bf16, M_slots * kIMoe, stream);
                }
                if (use_pf_gpu_route_plan) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_down_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_down_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                }
                if (has_layer_lora && layer_loras[il].moe_r == 2) {
                    strata::kernels::mix_moe_lora_down_r2_add_f16_f32(
                        layer_loras[il].moe_A, layer_loras[il].moe_B, p_gu, p_slot_eid, p_dn_out,
                        n, kTopK, kIMoe, kD, layer_lora_scale, stream);
                }
                if (use_pf_combine) {
                    strata::kernels::mix_pf_moe_combine_hc_inject_f32(
                        p_h, p_dn_out, p_tok_slots, p_rw, p_shy, p_sg, p_raw, n, kTopK, kHc, kD, stream);
                } else {
                    strata::kernels::mix_scatter_add_weighted_f32(p_dn_out, p_gather, p_scatter_w, p_moe_out, M_slots, kD, stream);
                    strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(p_h, p_moe_out, p_shy, p_sg, p_raw, n, kHc, kD, stream);
                }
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
        check_hip(hipStreamSynchronize(stream), "pf final sync");

        // Free temporary prefill workspace (1 hipHostFree + 1 hipFree)
        if (ev_h2d[0]) (void)hipEventDestroy(ev_h2d[0]);
        if (ev_h2d[1]) (void)hipEventDestroy(ev_h2d[1]);
        (void)hipblasDestroy(blas);
        if (h_pf_pinned_arena) { (void)hipHostFree(h_pf_pinned_arena); h_pf_pinned_arena = nullptr; }
        if (pf_arena) { (void)hipFree(pf_arena); pf_arena = nullptr; }
    }

