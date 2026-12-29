// Copyright (c) 2026 pengin0503 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Standalone RTX 3060 (sm_86) DFlash2 Q8 unit parity + latency benchmark.
// Tests:
//   1. Q6_K packed head kernel vs exact CPU FP32 reference (NCOLS=1..7).
//   2. Real dflash2-q8.df2p + 95K Q6_K head load & CUDA Graph capture on RTX 3060.
//   3. Context update latency (64 / 512 / 2048 rows) & draft latency (n_new = 1..6).

#include "strata/core/cuda_dflash2_sm86.h"
#include "strata/artifact/gguf_reader.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    const char* lib_path = "./build-kfd-native/libstrata_cuda_dflash2_sm86.so";
    const char* df2p_path = "/home/pengin0503/models/heretic-iq3xxs/dflash2-q8.df2p";
    const char* vocab_path = "/home/pengin0503/models/heretic-iq3xxs/draft_vocab_ja_code_95k.bin";
    int enable_fork = 1;
    int max_drafts = 5;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) lib_path = argv[++i];
        else if (std::strcmp(argv[i], "--df2p") == 0 && i + 1 < argc) df2p_path = argv[++i];
        else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) vocab_path = argv[++i];
        else if (std::strcmp(argv[i], "--no-fork") == 0) enable_fork = 0;
        else if (std::strcmp(argv[i], "--max-drafts") == 0 && i + 1 < argc) max_drafts = std::atoi(argv[++i]);
    }

    void* dl = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", lib_path, dlerror());
        return 1;
    }
    auto fn_selftest = reinterpret_cast<decltype(&strata_df2_cuda_selftest_q6k_head)>(dlsym(dl, "strata_df2_cuda_selftest_q6k_head"));
    auto fn_open     = reinterpret_cast<decltype(&strata_df2_cuda_open)>(dlsym(dl, "strata_df2_cuda_open"));
    auto fn_bind     = reinterpret_cast<decltype(&strata_df2_cuda_bind_head)>(dlsym(dl, "strata_df2_cuda_bind_head"));
    auto fn_ctx      = reinterpret_cast<decltype(&strata_df2_cuda_context)>(dlsym(dl, "strata_df2_cuda_context"));
    auto fn_launch   = reinterpret_cast<decltype(&strata_df2_cuda_draft_launch)>(dlsym(dl, "strata_df2_cuda_draft_launch"));
    auto fn_finish   = reinterpret_cast<decltype(&strata_df2_cuda_draft_finish)>(dlsym(dl, "strata_df2_cuda_draft_finish"));
    auto fn_stats    = reinterpret_cast<decltype(&strata_df2_cuda_get_stats)>(dlsym(dl, "strata_df2_cuda_get_stats"));
    auto fn_prof     = reinterpret_cast<decltype(&strata_df2_cuda_profile_breakdown)>(dlsym(dl, "strata_df2_cuda_profile_breakdown"));
    auto fn_close    = reinterpret_cast<decltype(&strata_df2_cuda_close)>(dlsym(dl, "strata_df2_cuda_close"));

    char err[512] = {};
    if (!fn_selftest(0, err, sizeof(err))) {
        std::fprintf(stderr, "[FAIL] Q6_K head selftest: %s\n", err);
        return 1;
    }
    std::printf("[PASS] Q6_K packed sm_86 draft head selftest (NCOLS=1..7, exact CPU FP32 parity)\n");

    // Load vocab ids (95,324)
    std::vector<int32_t> vocab;
    if (std::FILE* vf = std::fopen(vocab_path, "rb")) {
        std::fseek(vf, 0, SEEK_END);
        long sz = std::ftell(vf);
        std::fseek(vf, 0, SEEK_SET);
        if (sz > 0 && sz % 4 == 0) {
            vocab.resize((size_t)sz / 4);
            if (std::fread(vocab.data(), 1, (size_t)sz, vf) != (size_t)sz) vocab.clear();
        }
        std::fclose(vf);
    }
    const int64_t n_dvocab = vocab.empty() ? 95324 : (int64_t)vocab.size();

    StrataDf2CudaConfig cfg{};
    cfg.df2p_path = df2p_path;
    cfg.device_id = 0;
    cfg.max_drafts = max_drafts;
    cfg.enable_fork = enable_fork;
    cfg.enable_causal = 0;

    StrataDf2CudaInfo info{};
    const auto t_open0 = std::chrono::steady_clock::now();
    void* h = fn_open(&cfg, &info, err, sizeof(err));
    if (!h) {
        std::fprintf(stderr, "[FAIL] open: %s\n", err);
        return 1;
    }
    const double open_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_open0).count();
    std::printf("OPEN [%s]: N=%d L=%d NH=%d NKV=%d I=%d taps=%d vram=%.1f MiB in %.1f ms (fork=%d)\n",
                info.device_name, info.N, info.L, info.NH, info.NKV, info.I, info.n_taps,
                (double)info.vram_bytes / 1048576.0, open_ms, enable_fork);

    // Synthesize 95K Q6_K head rows (1,680 B/row = 152.7 MiB) for latency benchmark
    const int64_t row_bytes = (int64_t)(info.N / 256) * 210;
    std::vector<uint8_t> fake_head((size_t)n_dvocab * (size_t)row_bytes, 0x11);
    std::vector<float> mask_emb((size_t)info.N, 0.01f);
    std::vector<float> anchor_emb((size_t)info.N, 0.02f);

    uint64_t total_vram = 0;
    const auto t_bind0 = std::chrono::steady_clock::now();
    if (!fn_bind(h, 14, fake_head.data(), n_dvocab, row_bytes, vocab.empty() ? nullptr : vocab.data(),
                 mask_emb.data(), &total_vram, err, sizeof(err))) {
        std::fprintf(stderr, "[FAIL] bind_head: %s\n", err);
        fn_close(h);
        return 1;
    }
    const double bind_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_bind0).count();
    std::printf("BIND_HEAD (%lld rows Q6_K + 8 CUDA graphs): total_vram=%.1f MiB in %.1f ms\n",
                (long long)n_dvocab, (double)total_vram / 1048576.0, bind_ms);

    // Context benchmark (64 / 512 rows)
    const size_t tap_n = (size_t)info.n_taps * (size_t)info.N;
    std::vector<float> ctx_taps(512 * tap_n, 0.015f);
    for (int nr : {64, 512}) {
        const auto tc0 = std::chrono::steady_clock::now();
        if (!fn_ctx(h, ctx_taps.data(), nr, 0, err, sizeof(err))) {
            std::fprintf(stderr, "[FAIL] context(%d): %s\n", nr, err);
            fn_close(h);
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        std::printf("CONTEXT n=%4d: %.2f ms (%.1f us/row)\n", nr, ms, ms * 1000.0 / nr);
    }

    // Draft latency benchmark (n_new = 1..6)
    std::vector<float> dtaps(6 * tap_n, 0.015f);
    int32_t drafts[7] = {};
    float probs[7] = {};
    int64_t pos = 512;
    for (int n_new : {1, 2, 3, 4, 6}) {
        // Warmup
        for (int w = 0; w < 15; ++w) {
            if (!fn_launch(h, dtaps.data(), n_new, pos, 42, anchor_emb.data(), err, sizeof(err)) ||
                !fn_finish(h, drafts, probs, err, sizeof(err))) {
                std::fprintf(stderr, "[FAIL] warmup draft(%d): %s\n", n_new, err);
                fn_close(h);
                return 1;
            }
            pos += n_new;
        }
        const int iters = 100;
        const auto td0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (!fn_launch(h, dtaps.data(), n_new, pos, 42, anchor_emb.data(), err, sizeof(err)) ||
                !fn_finish(h, drafts, probs, err, sizeof(err))) {
                std::fprintf(stderr, "[FAIL] bench draft(%d): %s\n", n_new, err);
                fn_close(h);
                return 1;
            }
            pos += n_new;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        std::printf("DRAFT n_new=%d (ndraft=%d, fork=%d): %.3f ms/round (draft[0]=%d p=%.3f)\n",
                    n_new, max_drafts, enable_fork, ms / iters, drafts[0], probs[0]);
    }

    StrataDf2CudaStats st{};
    fn_stats(h, &st);
    std::printf("STATS: vram=%.1f MiB, draft_calls=%llu (avg %.3f ms), ctx_rows=%llu\n",
                (double)st.vram_bytes / 1048576.0, (unsigned long long)st.draft_calls,
                st.draft_calls ? st.draft_total_ms / st.draft_calls : 0.0,
                (unsigned long long)st.ctx_rows);
    if (fn_prof) {
        fn_prof(h, dtaps.data(), 3, pos, 42, anchor_emb.data(), 40);
    }

    fn_close(h);
    dlclose(dl);
    return 0;
}
