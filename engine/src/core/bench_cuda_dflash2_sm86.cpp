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
#include "strata/core/cuda_dflash2_packet.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {
// The existing STRATA_DF2_TAP_DUMP format is a sequence of native Linux
// int64 (absolute position, rows) and FP32 taps. Keep only the requested
// committed tail, preserving positions; never treat a guessed/partial tail
// as a real capture. No target-model reconstruction or cache restore occurs.
bool read_tap_tail(const char* path, int64_t first, int64_t end, size_t width,
                   std::vector<float>& out) {
    std::error_code ec;
    if(!std::filesystem::is_regular_file(path,ec))return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const auto size = in.tellg();
    if (size < 0 || !width || width > SIZE_MAX / sizeof(float) ||
        width > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
        return false;
    const auto row_bytes = static_cast<std::streamoff>(width * sizeof(float));
    int64_t previous_end=-1, copied=first;
    in.seekg(0);
    while (in.tellg()<size) {
        int64_t hdr[2]{};
        if (!in.read(reinterpret_cast<char*>(hdr),sizeof(hdr))) return false;
        const int64_t pos=hdr[0], rows=hdr[1];
        const auto body=in.tellg();
        if (pos<0 || rows<=0 || pos>INT32_MAX || rows>INT32_MAX-pos ||
            (previous_end>=0 && pos!=previous_end) || body<0 || body>size ||
            rows>(size-body)/row_bytes) return false;
        const int64_t finish=pos+rows;
        const int64_t lo=std::max(pos,first), hi=std::min(finish,end);
        if (lo<hi) {
            if (lo!=copied) return false;
            in.seekg(body+(lo-pos)*row_bytes);
            if (!in.read(reinterpret_cast<char*>(out.data()+static_cast<size_t>(lo-first)*width),
                         static_cast<std::streamsize>((hi-lo)*row_bytes))) return false;
            copied=hi;
        }
        in.seekg(body+rows*row_bytes);
        if (!in) return false;
        previous_end=finish;
    }
    return previous_end==end && copied==end && in.tellg()==size &&
           std::all_of(out.begin(),out.end(),[](float x){return std::isfinite(x);});
}

template<class T>
bool parse_integer(const char* text,T& value) {
    const char* end=text+std::strlen(text);
    auto r=std::from_chars(text,end,value);
    return r.ec==std::errc{} && r.ptr==end;
}
} // namespace

int main(int argc, char** argv) {
    const char* lib_path = "./build-kfd-native/libstrata_cuda_dflash2_sm86.so";
    const char* df2p_path = "/home/pengin0503/models/heretic-iq3xxs/dflash2-q8.df2p";
    const char* vocab_path = "/home/pengin0503/models/heretic-iq3xxs/draft_vocab_ja_code_95k.bin";
    int enable_fork = 1;
    int max_drafts = 5;
    int iterations=100,warmup=15,context_rows=0;
    int64_t long_position=0;
    const char* tap_dump=nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--lib") == 0 && i + 1 < argc) lib_path = argv[++i];
        else if (std::strcmp(argv[i], "--df2p") == 0 && i + 1 < argc) df2p_path = argv[++i];
        else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) vocab_path = argv[++i];
        else if (std::strcmp(argv[i], "--no-fork") == 0) enable_fork = 0;
        else if (std::strcmp(argv[i],"--max-drafts")==0 && i+1<argc && parse_integer(argv[++i],max_drafts)) {}
        else if (std::strcmp(argv[i],"--long-position")==0 && i+1<argc && parse_integer(argv[++i],long_position)) {}
        else if (std::strcmp(argv[i],"--context-rows")==0 && i+1<argc && parse_integer(argv[++i],context_rows)) {}
        else if (std::strcmp(argv[i],"--tap-dump")==0 && i+1<argc) tap_dump=argv[++i];
        else if (std::strcmp(argv[i],"--iterations")==0 && i+1<argc && parse_integer(argv[++i],iterations)) {}
        else if (std::strcmp(argv[i],"--warmup")==0 && i+1<argc && parse_integer(argv[++i],warmup)) {}
        else {
            std::fprintf(stderr,"Unknown or invalid option: %s\n",argv[i]);
            return 2;
        }
    }

    using strata::core::kDf2CudaWindowRows;
    // Five measured widths advance the same ring by 1+2+3+4+6 rows per
    // repetition. Include the last block's speculative physical positions.
    const int64_t first_draft=long_position?long_position:512;
    if (max_drafts<1 || max_drafts>7 || iterations<1 || warmup<0 ||
        long_position<0 || context_rows<0 || context_rows>kDf2CudaWindowRows ||
        (context_rows && !long_position) || (tap_dump && !long_position) ||
        (context_rows>long_position && long_position) ||
        first_draft>INT32_MAX-7 || 16*(int64_t(iterations)+warmup)>INT32_MAX-7-first_draft) {
        std::fprintf(stderr,"Invalid position/ring/iteration geometry\n");
        return 2;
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
    auto fn_execution=reinterpret_cast<decltype(&strata_df2_cuda_get_execution)>(dlsym(dl,"strata_df2_cuda_get_execution"));
    auto fn_launch   = reinterpret_cast<decltype(&strata_df2_cuda_draft_launch)>(dlsym(dl, "strata_df2_cuda_draft_launch"));
    auto fn_finish   = reinterpret_cast<decltype(&strata_df2_cuda_draft_finish)>(dlsym(dl, "strata_df2_cuda_draft_finish"));
    auto fn_stats    = reinterpret_cast<decltype(&strata_df2_cuda_get_stats)>(dlsym(dl, "strata_df2_cuda_get_stats"));
    auto fn_prof     = reinterpret_cast<decltype(&strata_df2_cuda_profile_breakdown)>(dlsym(dl, "strata_df2_cuda_profile_breakdown"));
    auto fn_close    = reinterpret_cast<decltype(&strata_df2_cuda_close)>(dlsym(dl, "strata_df2_cuda_close"));

    if (!fn_selftest || !fn_open || !fn_bind || !fn_ctx || !fn_launch || !fn_finish || !fn_stats || !fn_close) {
        std::fprintf(stderr,"CUDA DFlash2 library is missing required ABI symbols\n");
        dlclose(dl);
        return 1;
    }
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
    if(long_position&&vocab.empty()) {
        std::fprintf(stderr,"long-position screen needs the actual draft vocabulary file\n");
        dlclose(dl);return 2;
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

    if (info.N<=0 || info.n_taps<=0 || info.n_taps>16 ||
        static_cast<size_t>(info.N)>SIZE_MAX/static_cast<size_t>(info.n_taps)/sizeof(float)/kDf2CudaWindowRows) {
        std::fprintf(stderr,"Invalid tap geometry\n");
        fn_close(h);
        return 1;
    }
    // Synthesize 95K Q6_K head rows (1,680 B/row = 152.7 MiB) for latency benchmark
    const int64_t row_bytes = (int64_t)(info.N / 256) * 210;
    if(info.N%256||row_bytes<=0||static_cast<uint64_t>(n_dvocab)>SIZE_MAX/static_cast<size_t>(row_bytes)) {
        std::fprintf(stderr,"invalid head geometry\n");fn_close(h);return 1;
    }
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

    // Context update is standalone: target state is not inferred or restored
    // across candidate binaries. Full-context adoption remains a fresh E2E test.
    const size_t tap_n = (size_t)info.n_taps * (size_t)info.N;
    const int rows=long_position? (context_rows?context_rows:static_cast<int>(
        std::min<int64_t>(long_position,kDf2CudaWindowRows))):512;
    std::vector<float> ctx_taps(static_cast<size_t>(rows)*tap_n,0.015f);
    if (tap_dump && !read_tap_tail(tap_dump,long_position-rows,long_position,tap_n,ctx_taps)) {
        std::fprintf(stderr,"Invalid/incomplete/noncontiguous captured tap tail (position or layout mismatch)\n");
        fn_close(h);
        return 2;
    }
    if (long_position) {
        std::printf("LONG POSITION %lld, resident context rows=%d, context=%s; synthetic head and continuation; screening only\n",
                    (long long)long_position,rows,tap_dump?"captured":"synthetic");
    }
    const std::vector<int> context_sizes=long_position?std::vector<int>{rows}:std::vector<int>{64,512};
    for (int nr : context_sizes) {
        const int64_t p0=long_position?long_position-nr:0;
        const auto tc0 = std::chrono::steady_clock::now();
        if (!fn_ctx(h, ctx_taps.data(), nr, p0, err, sizeof(err))) {
            std::fprintf(stderr, "[FAIL] context(%d): %s\n", nr, err);
            fn_close(h);
            return 1;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        if(long_position)std::printf("CONTEXT n=%4d pos0=%lld: %.2f ms (%.1f us/row)\n",nr,(long long)p0,ms,ms*1000.0/nr);
        else std::printf("CONTEXT n=%4d: %.2f ms (%.1f us/row)\n",nr,ms,ms*1000.0/nr);
    }

    // Follow-up rows are synthetic, even when seeded by captured context.
    std::vector<float> dtaps(6 * tap_n, 0.015f);
    if (tap_dump) for(int r=0;r<6;++r) {
        const size_t slot=static_cast<size_t>(rows-1-r%rows);
        std::copy_n(ctx_taps.data()+slot*tap_n,tap_n,dtaps.data()+r*tap_n);
    }
    int32_t drafts[7] = {};
    float probs[7] = {};
    int64_t pos = first_draft;
    for (int n_new : {1, 2, 3, 4, 6}) {
        // Warmup
        for (int w = 0; w < warmup; ++w) {
            if (!fn_launch(h, dtaps.data(), n_new, pos, 42, anchor_emb.data(), err, sizeof(err)) ||
                !fn_finish(h, drafts, probs, err, sizeof(err))) {
                std::fprintf(stderr, "[FAIL] warmup draft(%d): %s\n", n_new, err);
                fn_close(h);
                return 1;
            }
            pos += n_new;
        }
        const int iters = iterations;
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
        // Keep parity checks and text formatting outside the timing window.
        if(const char* exact=std::getenv("STRATA_DF2_BENCH_EXACT_ROWS");exact && std::strcmp(exact,"1")==0){
            StrataDf2CudaExecution r{};
            if(!fn_execution||!fn_execution(h,&r)||r.n_new!=n_new||r.n_drafts!=max_drafts){
                std::fprintf(stderr,"[FAIL] missing/mismatched post-fence draft receipt\n");fn_close(h);return 1;
            }
            std::printf("DF2_REPLAY device=%d layers=%d head=%d screen=%d bf16kv=%d fork=%d new=%d drafts=%d captures=%llu H2D=%llu D2H=%llu arena=%d demand=%d prefix=%d\n",
                r.device_id,r.layers,r.head_type,r.screened,r.bf16_ring,r.forked,r.n_new,r.n_drafts,
                (unsigned long long)r.graph_captures,(unsigned long long)r.h2d_bytes,(unsigned long long)r.d2h_bytes,
                r.block_arena,r.demand_graph,r.mask_prefix);
            std::printf("DF2_EXACT pos=%lld n_new=%d",(long long)(pos-n_new),n_new);
            for(int i=0;i<7;++i){uint32_t bits;std::memcpy(&bits,&probs[i],sizeof(bits));std::printf(" %d:%08x",drafts[i],unsigned(bits));}
            std::putchar('\n');
        }

    }

    StrataDf2CudaStats st{};
    fn_stats(h, &st);
    std::printf("STATS: vram=%.1f MiB, draft_calls=%llu (avg %.3f ms), ctx_rows=%llu\n",
                (double)st.vram_bytes / 1048576.0, (unsigned long long)st.draft_calls,
                st.draft_calls ? st.draft_total_ms / st.draft_calls : 0.0,
                (unsigned long long)st.ctx_rows);
    if (fn_prof && !long_position) {
        fn_prof(h, dtaps.data(), 3, pos, 42, anchor_emb.data(), 40);
    }

    fn_close(h);
    dlclose(dl);
    return 0;
}
