// engine/src/ngram/bench_cuda_ple_sm86.cpp
// Standalone real-hardware parity + latency benchmark for libstrata_cuda_ple_sm86.so
// Verifies bit-exact 0-ULP FP32 & raw-byte parity against direct GGUF pread + CPU dequant
// across T=1, T=6 (decode), 1024-tok (prefill), and out-of-range sentinel rows.
#include "strata/ngram/cuda_ple_sm86.h"
#include "strata/artifact/dequant.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

void cpu_dequant_row(int fmt, const uint8_t* raw, uint32_t dim, float* out) {
    const uint32_t nb = dim >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        if (fmt == STRATA_PLE_CUDA_FMT_IQ4_NL)      strata::dequantize_iq4_nl(raw + b * 18u, out + b * 32u);
        else if (fmt == STRATA_PLE_CUDA_FMT_Q5_1)   strata::dequantize_q5_1(raw + b * 24u, out + b * 32u);
        else if (fmt == STRATA_PLE_CUDA_FMT_Q8_0)   strata::dequantize_q8_0(raw + b * 34u, out + b * 32u);
        else if (fmt == STRATA_PLE_CUDA_FMT_Q5_0)   strata::dequantize_q5_0(raw + b * 22u, out + b * 32u);
        else if (fmt == STRATA_PLE_CUDA_FMT_Q4_0)   strata::dequantize_q4_0(raw + b * 18u, out + b * 32u);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <libstrata_cuda_ple_sm86.so> <ple.gguf> [reserve_mib=512]\n", argv[0]);
        return 2;
    }
    const char* lib_path  = argv[1];
    const char* gguf_path = argv[2];
    const uint64_t reserve_mib = (argc >= 4) ? std::strtoull(argv[3], nullptr, 10) : 512ull;

    void* dl = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) { std::fprintf(stderr, "[FAIL] dlopen: %s\n", dlerror()); return 1; }
    auto fn_open   = reinterpret_cast<decltype(&strata_ple_cuda_open)>(dlsym(dl, "strata_ple_cuda_open"));
    auto fn_f32    = reinterpret_cast<decltype(&strata_ple_cuda_gather_f32)>(dlsym(dl, "strata_ple_cuda_gather_f32"));
    auto fn_raw    = reinterpret_cast<decltype(&strata_ple_cuda_gather_raw)>(dlsym(dl, "strata_ple_cuda_gather_raw"));
    auto fn_stats  = reinterpret_cast<decltype(&strata_ple_cuda_get_stats)>(dlsym(dl, "strata_ple_cuda_get_stats"));
    auto fn_transfer = reinterpret_cast<decltype(&strata_ple_cuda_get_transfer_stats)>(dlsym(dl,"strata_ple_cuda_get_transfer_stats"));
    auto fn_close  = reinterpret_cast<decltype(&strata_ple_cuda_close)>(dlsym(dl, "strata_ple_cuda_close"));
    if (!fn_open || !fn_f32 || !fn_raw || !fn_stats || !fn_close) {
        std::fprintf(stderr, "[FAIL] missing symbols in %s\n", lib_path);
        return 1;
    }

    strata::GgufFile gguf(gguf_path, strata::GgufFile::Mapping::OnPayload);
    const auto* t = gguf.find("per_layer_token_embd.weight");
    if (!t || t->shape.size() != 2) {
        std::fprintf(stderr, "[FAIL] per_layer_token_embd.weight not found in %s\n", gguf_path);
        return 1;
    }
    const uint32_t dim    = static_cast<uint32_t>(t->shape[0]);
    const uint64_t n_rows = t->shape[1];
    const uint64_t t_off  = gguf.data_start() + t->offset;
    int fmt = -1;
    uint32_t blk_b = 0;
    const char* tn = t->type_name();
    if (std::strcmp(tn, "IQ4_NL") == 0)      { fmt = STRATA_PLE_CUDA_FMT_IQ4_NL; blk_b = 18; }
    else if (std::strcmp(tn, "Q5_1") == 0)   { fmt = STRATA_PLE_CUDA_FMT_Q5_1;   blk_b = 24; }
    else if (std::strcmp(tn, "Q8_0") == 0)   { fmt = STRATA_PLE_CUDA_FMT_Q8_0;   blk_b = 34; }
    else if (std::strcmp(tn, "Q5_0") == 0)   { fmt = STRATA_PLE_CUDA_FMT_Q5_0;   blk_b = 22; }
    else if (std::strcmp(tn, "Q4_0") == 0)   { fmt = STRATA_PLE_CUDA_FMT_Q4_0;   blk_b = 18; }
    else { std::fprintf(stderr, "[FAIL] unsupported type %s\n", tn); return 1; }
    const uint32_t rb = (dim >> 5) * blk_b;

    char err[256] = {};
    void* h = fn_open(0, gguf_path, t_off, n_rows, dim, rb, fmt, reserve_mib << 20, err, sizeof(err));
    if (!h) { std::fprintf(stderr, "[FAIL] open: %s\n", err); return 1; }

    StrataPleCudaStats st{};
    fn_stats(h, &st);
    std::printf("[CUDA PLE] %s | fmt=%s dim=%u rb=%u | rows=%llu (VRAM=%llu [%.2f MiB, %.1f%%] | HOST=%llu [%.2f MiB]) | upload=%.1f ms (%.2f GB/s)\n",
                st.device_name, tn, dim, rb,
                static_cast<unsigned long long>(st.total_rows),
                static_cast<unsigned long long>(st.vram_rows),
                static_cast<double>(st.vram_bytes) / (1024.0 * 1024.0),
                100.0 * static_cast<double>(st.vram_rows) / static_cast<double>(st.total_rows),
                static_cast<unsigned long long>(st.host_rows),
                static_cast<double>(st.host_bytes) / (1024.0 * 1024.0),
                st.upload_ms,
                static_cast<double>(st.vram_bytes + st.host_bytes) / (st.upload_ms * 1e6));

    // Exact bit-for-bit parity across VRAM tier, Host tier (if tiered), and OOB sentinel
    std::vector<uint32_t> test_ids;
    test_ids.reserve(96);
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    auto next_u64 = [&]() { rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27; return rng * 0x2545F4914F6CDD1Dull; };
    for (int i = 0; i < 44; ++i) test_ids.push_back(static_cast<uint32_t>(next_u64() % st.vram_rows));
    for (int i = 0; i < 44; ++i) test_ids.push_back(static_cast<uint32_t>(next_u64() % st.total_rows));
    test_ids.push_back(0u);
    test_ids.push_back(static_cast<uint32_t>(st.vram_rows - 1));
    if (st.vram_rows < st.total_rows) test_ids.push_back(static_cast<uint32_t>(st.vram_rows));
    test_ids.push_back(static_cast<uint32_t>(st.total_rows - 1));
    while (test_ids.size() < 96) test_ids.push_back(static_cast<uint32_t>(st.total_rows + test_ids.size()));

    std::vector<float> got_f32(test_ids.size() * dim);
    std::vector<uint8_t> got_raw(test_ids.size() * rb);
    if (!fn_f32(h, test_ids.data(), test_ids.size(), got_f32.data(), err, sizeof(err)) ||
        !fn_raw(h, test_ids.data(), test_ids.size(), got_raw.data(), err, sizeof(err))) {
        std::fprintf(stderr, "[FAIL] gather: %s\n", err);
        fn_close(h);
        return 1;
    }

    const int fd = ::open(gguf_path, O_RDONLY);
    std::vector<uint8_t> ref_raw(rb);
    std::vector<float> ref_f32(dim);
    double max_abs = 0.0;
    size_t bit_mismatches = 0, raw_mismatches = 0;
    for (size_t i = 0; i < test_ids.size(); ++i) {
        const uint32_t r = test_ids[i];
        if (r >= st.total_rows) {
            std::fill(ref_f32.begin(), ref_f32.end(), 0.0f);
            if (fmt == STRATA_PLE_CUDA_FMT_IQ4_NL) {
                for (uint32_t b = 0; b < (dim >> 5); ++b) {
                    ref_raw[b * 18u + 0] = 0;
                    ref_raw[b * 18u + 1] = 0;
                    std::memset(ref_raw.data() + b * 18u + 2, 0x88, 16);
                }
            } else {
                std::fill(ref_raw.begin(), ref_raw.end(), 0u);
            }
        } else {
            const ssize_t got = ::pread(fd, ref_raw.data(), rb, static_cast<off_t>(t_off + static_cast<uint64_t>(r) * rb));
            if (got != static_cast<ssize_t>(rb)) {
                std::fprintf(stderr, "[FAIL] ref pread failed at row %u\n", r);
                ::close(fd);
                fn_close(h);
                return 1;
            }
            cpu_dequant_row(fmt, ref_raw.data(), dim, ref_f32.data());
        }
        if (std::memcmp(ref_raw.data(), got_raw.data() + i * rb, rb) != 0) ++raw_mismatches;
        for (uint32_t d = 0; d < dim; ++d) {
            const float a = ref_f32[d], b = got_f32[i * dim + d];
            const double diff = std::fabs(static_cast<double>(a) - static_cast<double>(b));
            if (diff > max_abs) max_abs = diff;
            uint32_t ua, ub;
            std::memcpy(&ua, &a, 4); std::memcpy(&ub, &b, 4);
            if (ua != ub) ++bit_mismatches;
        }
    }
    ::close(fd);
    std::printf("[PARITY 96 rows (VRAM+Host+OOB)] max_abs_diff=%.3e | f32_bit_mismatches=%zu | raw_mismatches=%zu -> %s\n",
                max_abs, bit_mismatches, raw_mismatches,
                (max_abs == 0.0 && bit_mismatches == 0 && raw_mismatches == 0) ? "BIT-EXACT PASS" : "FAIL");
    if (max_abs > 0.0 || bit_mismatches != 0 || raw_mismatches != 0) {
        fn_close(h);
        return 1;
    }

    // Real-HW latency sweeps: T=1 (16 rows), T=6 (96 rows), PF1024 (16384 rows), PF8192 (131072 rows)
    for (size_t n_tok : {size_t(1), size_t(6), size_t(1024), size_t(8192)}) {
        const size_t nrows = n_tok * 16;
        std::vector<uint32_t> ids(nrows);
        for (size_t i = 0; i < nrows; ++i) ids[i] = static_cast<uint32_t>(next_u64() % st.total_rows);
        std::vector<float> out(nrows * dim);
        const int iters = (n_tok <= 6) ? 200 : (n_tok <= 1024 ? 20 : 5);
        // Warmup
        for (int w = 0; w < 3; ++w) {
            if(!fn_f32(h,ids.data(),nrows,out.data(),err,sizeof(err))) {
                std::fprintf(stderr,"[FAIL] warmup: %s\n",err);fn_close(h);return 1;
            }
        }
        StrataPleCudaTransferStats before{},after{};
        if(fn_transfer)fn_transfer(h,&before);
        const auto bt0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            if(!fn_f32(h,ids.data(),nrows,out.data(),err,sizeof(err))) {
                std::fprintf(stderr,"[FAIL] timed gather: %s\n",err);fn_close(h);return 1;
            }
        }
        const auto bt1 = std::chrono::steady_clock::now();
        const double avg_us = std::chrono::duration<double, std::micro>(bt1 - bt0).count() / iters;
        const double out_mb = static_cast<double>(nrows * dim * sizeof(float)) / (1024.0 * 1024.0);
        std::printf("[BENCH f32] T=%4zu (%6zu rows, %6.2f MiB logical output): %8.1f us/call",
                    n_tok,nrows,out_mb,avg_us);
        if(fn_transfer) {
            fn_transfer(h,&after);
            const double h2d=double(after.gather_h2d_bytes-before.gather_h2d_bytes)/iters;
            const double d2h=double(after.gather_d2h_bytes-before.gather_d2h_bytes)/iters;
            std::printf(" H2D %.0f B/call D2H %.0f B/call (%.2f GB/s effective round-trip D2H)",h2d,d2h,d2h/(avg_us*1000.));
        }
        std::puts("");
    }

    if(fn_transfer) {
        StrataPleCudaTransferStats traffic{};
        fn_transfer(h,&traffic);
        std::printf("[CUDA PLE TRANSFER] f32_raw_enabled=%u f32_raw_rows=%llu h2d_bytes=%llu d2h_bytes=%llu\n",
            traffic.f32_raw_enabled,static_cast<unsigned long long>(traffic.f32_raw_rows),
            static_cast<unsigned long long>(traffic.gather_h2d_bytes),
            static_cast<unsigned long long>(traffic.gather_d2h_bytes));
    }
    fn_close(h);
    dlclose(dl);
    return 0;
}
