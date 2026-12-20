// src/core/dflash2_parity.cpp - the engine's DFlash2 drafter against the torch port, on a synthetic case (GPU, no model).
//
//     dflash2_parity <pack> <case.bin> [rounds]
//
// case.bin comes from tools/dflash2/mk_parity_case.py: n_ctx random tap rows, an anchor, a random Q8_0 head over a draft-vocabulary subset, the
// target embedding rows of the anchor and the mask token, and the torch answer (tokens, probabilities, the 8 final normalized rows).  The engine's
// drafter reads the same pack (Q8_0 weights, Q8_1 activations), so the rows agree to quantization noise, not bitwise: the test checks the rows'
// cosine similarity, the walk's tokens and the time of a round.
#include "strata/core/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::core::Dflash2Drafter;

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: dflash2_parity <pack> <case.bin> [rounds]\n"); return 2; }
    int rounds = 20;
    if (argc > 3) {
        errno = 0;
        char* end = nullptr;
        const long r = std::strtol(argv[3], &end, 10);
        if (errno != 0 || end == argv[3] || *end != '\0' || r < 1 || r > 1000000) {
            std::fprintf(stderr, "rounds must be an integer in 1..1000000\n");
            return 2;
        }
        rounds = static_cast<int>(r);
    }
    std::FILE* f = std::fopen(argv[2], "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    int32_t hdr[4];
    if (std::fread(hdr, 4, 4, f) != 4) { std::fprintf(stderr, "case file header is cut short\n"); std::fclose(f); return 2; }
    const int n_ctx = hdr[0], anchor = hdr[1], vp = hdr[2];
    if (n_ctx < 2 || vp < 1 || n_ctx > (1 << 20) || vp > (1 << 24)) {
        std::fprintf(stderr, "invalid case header: n_ctx=%d vp=%d\n", n_ctx, vp);
        std::fclose(f);
        return 2;
    }
    const int H = 2560, tapn = 5 * H;
    std::vector<float> taps((size_t) n_ctx * tapn), emb(2 * H), fn_ref(8 * H);
    std::vector<int32_t> dvocab(vp), tok_ref(7);
    std::vector<float> prob_ref(7);
    const size_t row_bytes = (size_t) (H / 32) * 34;
    std::vector<uint8_t> head((size_t) vp * row_bytes);
    bool ok = std::fread(taps.data(), 4, taps.size(), f) == taps.size() && std::fread(emb.data(), 4, emb.size(), f) == emb.size() &&
              std::fread(dvocab.data(), 4, dvocab.size(), f) == dvocab.size() && std::fread(head.data(), 1, head.size(), f) == head.size() &&
              std::fread(tok_ref.data(), 4, 7, f) == 7 && std::fread(prob_ref.data(), 4, 7, f) == 7 && std::fread(fn_ref.data(), 4, fn_ref.size(), f) == fn_ref.size();
    std::fclose(f);
    if (!ok) { std::fprintf(stderr, "case file is cut short\n"); return 2; }

    int dev_count = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&dev_count);
    if (dev_err != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "dflash2_parity: no usable GPU device: %s\n",
                     dev_err != cudaSuccess ? cudaGetErrorString(dev_err) : "device count is 0");
        return 1;
    }
    std::string err;
    Dflash2Drafter d;
    if (!d.load(argv[1], 0, err)) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 1; }
    float *d_taps = nullptr, *d_emb = nullptr;
    uint8_t* d_head = nullptr;
    auto cleanup = [&]() {
        if (d_taps) cudaFree(d_taps);
        if (d_emb) cudaFree(d_emb);
        if (d_head) cudaFree(d_head);
    };
    auto cu_chk = [&](cudaError_t e, const char* what) -> bool {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "dflash2_parity: %s: %s\n", what, cudaGetErrorString(e));
            cleanup();
            return false;
        }
        return true;
    };
    if (!cu_chk(cudaMalloc((void**) &d_taps, taps.size() * 4), "cudaMalloc d_taps") ||
        !cu_chk(cudaMalloc((void**) &d_emb, emb.size() * 4), "cudaMalloc d_emb") ||
        !cu_chk(cudaMalloc((void**) &d_head, head.size()), "cudaMalloc d_head") ||
        !cu_chk(cudaMemcpy(d_taps, taps.data(), taps.size() * 4, cudaMemcpyHostToDevice), "cudaMemcpy d_taps") ||
        !cu_chk(cudaMemcpy(d_emb, emb.data(), emb.size() * 4, cudaMemcpyHostToDevice), "cudaMemcpy d_emb") ||
        !cu_chk(cudaMemcpy(d_head, head.data(), head.size(), cudaMemcpyHostToDevice), "cudaMemcpy d_head"))
        return 1;
    auto embed = [&](const int32_t*, int n, float* out, cudaStream_t cs) {
        if (n <= 0) return;
        cudaMemcpyAsync(out, d_emb, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
        for (int i = 1; i < n; ++i) cudaMemcpyAsync(out + (size_t) i * H, d_emb + H, (size_t) H * 4, cudaMemcpyDeviceToDevice, cs);
    };
    if (!d.bind_raw(embed, d_head, 8, vp, dvocab, err)) { std::fprintf(stderr, "bind: %s\n", err.c_str()); cleanup(); return 1; }
    std::printf("drafter VRAM %.0f MiB\n", (double) d.vram_bytes() / 1048576.0);

    // the context but the last row, then one draft round that adds the last row
    if (!d.context(d_taps, n_ctx - 1, 0, err)) { std::fprintf(stderr, "context: %s\n", err.c_str()); cleanup(); return 1; }
    int32_t drafts[7];
    float probs[7];
    const float* last = d_taps + (size_t) (n_ctx - 1) * tapn;
    if (!d.draft(last, 1, n_ctx - 1, anchor, drafts, probs, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); cleanup(); return 1; }
    std::vector<float> rows;
    if (!d.debug_rows(rows, err) || rows.size() < (size_t) 8 * H) {
        std::fprintf(stderr, "debug_rows: %s\n", err.empty() ? "insufficient output rows" : err.c_str());
        cleanup();
        return 1;
    }
    int bad = 0;
    double min_cos = 1.0;
    for (int r = 0; r < 8; ++r) {
        double dot = 0, na = 0, nb = 0;
        for (int c = 0; c < H; ++c) {
            const double a = rows[(size_t) r * H + c], b = fn_ref[(size_t) r * H + c];
            dot += a * b; na += a * a; nb += b * b;
        }
        const double cs = dot / std::sqrt(na * nb + 1e-30);
        if (!std::isfinite(cs)) min_cos = -1.0;
        else min_cos = (std::min)(min_cos, cs);
        std::printf("row %d: cos %.5f  norm ratio %.4f\n", r, cs, std::sqrt(na / (nb + 1e-30)));
    }
    int same = 0;
    for (int i = 0; i < 7; ++i) {
        same += drafts[i] == tok_ref[i];
        std::printf("draft %d: engine %d (p %.3f)  torch %d (p %.3f)\n", i, drafts[i], probs[i], tok_ref[i], prob_ref[i]);
    }
    if (min_cos < 0.98) { std::printf("FAIL: a final row's cosine similarity %.4f is below 0.98\n", min_cos); ++bad; }
    // timing: the same round again (the graph replays; the ring rewrites the same slot)
    if (!cu_chk(cudaDeviceSynchronize(), "pre-timing sync")) return 1;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i)
        if (!d.draft(last, 1, n_ctx - 1, anchor, drafts, probs, err)) { std::fprintf(stderr, "draft: %s\n", err.c_str()); cleanup(); return 1; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    std::printf("tokens equal %d of 7; %.3f ms per round (1 context row + the block), GPU %.3f ms\n", same, ms, d.rounds > 0 ? d.ms_gpu / (double) d.rounds : 0.0);
    std::printf(bad ? "dflash2_parity: FAIL\n" : "dflash2_parity: ok\n");
    cleanup();
    return bad ? 1 : 0;
}
