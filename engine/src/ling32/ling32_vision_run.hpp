// src/ling32/ling32_vision_run.hpp - the runner's side of picture input (RX 7800 XT gfx1101 / ROCm 10.2 HIP + Zen 5 Linux):
// picks the encoder (GPU at 24 GB of VRAM or more, CPU below, or by flag), encodes the pictures of a prompt, expands the
// placeholders, builds the M-RoPE positions, and prefills the prompt through Ling32Engine::forward_mm in chunks.  Header only (included by ling32_main.cpp).
#pragma once

#include "ling32_engine.hpp"
#include "ling32_vision_gpu.hpp"
#include "strata/ling32/ling32_vision.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace strata::ling32 {

class VisionRun {
public:
    explicit VisionRun(const VisionRunOpts& o) : o_(o) {}
    const VisionCfg& cfg() const noexcept { return cfg_; }
    // "cpu" or "gpu": the backend that encode() uses
    std::string backend() const { return backend_; }
    VisionGpu* gpu() noexcept { return gpu_.get(); }
    const VisionGpuStats& gpu_stats() const noexcept { return gpu_stats_; }   // of the last GPU encode

    bool init(std::string& err) {
        if (o_.file.empty()) { err = "pictures need --vision FILE (Ling-3.2-Air-Vision.strata)"; return false; }
        backend_ = o_.backend;
        if (backend_ == "auto") backend_ = vision_default_backend(vision_gpu_total_bytes(o_.device));
        if (backend_ != "cpu" && backend_ != "gpu") { err = "--vision-device must be auto, cpu or gpu"; return false; }
        if (backend_ == "cpu") {
            cpu_.reset(new VisionWeights);
            if (!cpu_->load(o_.file, err)) return false;
            cfg_ = cpu_->c;
        } else {
            VisionWeights probe;   // config only: the GPU object loads the weights itself on the first picture (and again after an idle unload)
            if (!probe.load(o_.file, err)) return false;
            cfg_ = probe.c;
            gpu_.reset(new VisionGpu(o_.file, o_.device, o_.idle_s));
            gpu_->set_on_unload([] { std::fprintf(stderr, "[vision] picture encoder idle: weights freed from the GPU\n"); });
        }
        return true;
    }

    bool encode(const PreparedImage& im, std::vector<float>& out, std::string& err, double* ms = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        bool ok;
        if (cpu_) {
            ok = vision_encode_cpu(*cpu_, im, out, err, o_.threads);
        } else {
            std::string gerr;
            ok = gpu_->encode(im, out, gerr, nullptr, &gpu_stats_);
            if (!ok) {   // the GPU encoder refuses a picture that does not fit in the free device memory (or fails): this picture goes to the CPU encoder, the next one tries the GPU again
                std::fprintf(stderr, "[vision] GPU encoder: %s; using the CPU encoder for this picture\n", gerr.c_str());
                if (!cpu_fb_) {
                    cpu_fb_.reset(new VisionWeights);
                    if (!cpu_fb_->load(o_.file, err)) { cpu_fb_.reset(); return false; }
                }
                ok = vision_encode_cpu(*cpu_fb_, im, out, err, o_.threads);
            }
        }
        if (ms) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return ok;
    }

private:
    VisionRunOpts o_;
    VisionCfg cfg_;
    std::string backend_;
    std::unique_ptr<VisionWeights> cpu_;
    std::unique_ptr<VisionWeights> cpu_fb_;   // host weights of the CPU fallback of a GPU encoder (loaded on the first picture that needs it)
    std::unique_ptr<VisionGpu> gpu_;
    VisionGpuStats gpu_stats_;
};

struct MmPrompt {
    std::vector<int> ids;              // the full prompt, placeholders expanded
    std::vector<float> emb;            // [n_picture_tokens, D] concatenated picture embeddings
    std::vector<int> row;              // per token: row of `emb` for a picture token, else -1
    MmPositions pos;
    std::vector<int> tokens;           // embeddings of each picture, in prompt order
    int D = 0;
};

// ids: the prompt with either the expanded runs or ONE <|image_pad|> per picture.  Encodes every picture (in prompt order = the order of o.images).
inline bool build_mm_prompt(VisionRun& vr, const VisionRunOpts& o, const std::vector<int>& ids_in, int D, MmPrompt& mp, std::string& err, bool log = true) {
    VisionCfg c = vr.cfg();
    if (o.max_pixels > 0) c.max_pixels = std::min<int64_t>(c.max_pixels, o.max_pixels);
    if (D <= 0 || c.out_dim != D) { err = "vision output width " + std::to_string(c.out_dim) + " != model width " + std::to_string(D); return false; }
    const size_t n_imgs = o.images.size();
    std::vector<PreparedImage> ims(n_imgs);
    std::vector<int> tok;
    tok.reserve(n_imgs);
    std::vector<std::pair<int, int>> grids;
    grids.reserve(n_imgs);
    for (size_t i = 0; i < n_imgs; ++i) {
        if (!vision_prepare_file(c, o.images[i], ims[i], err)) return false;
        tok.push_back(ims[i].tokens());
        grids.emplace_back(ims[i].gh, ims[i].gw);
        if (log && vr.backend() == "cpu" && ims[i].tokens() > 1000)
            std::printf("note: %s is a large picture (%d embeddings) for the CPU encoder; --vision-max-pixels N lowers the budget, --vision-device gpu needs 24 GB or more\n", o.images[i].c_str(), ims[i].tokens());
    }
    // one placeholder per picture (the chat template's <|vision_start|><|image_pad|><|vision_end|>): expand like the processor; a prompt that already carries the full runs is used as it is
    size_t pads = 0, runs = 0;
    bool all_single = true;
    for (size_t i = 0; i < ids_in.size(); ++i)
        if (ids_in[i] == c.image_token) {
            ++pads;
            if (i == 0 || ids_in[i - 1] != c.image_token) ++runs;
            else all_single = false;
        }
    bool need_expand = false;
    for (int t : tok) need_expand = need_expand || t != 1;
    if (runs == n_imgs && pads == runs && all_single && need_expand) {
        if (!vision_expand_pads(c, ids_in, tok, o.newline_id, mp.ids, err)) return false;
    } else {
        mp.ids = ids_in;
    }
    if (!vision_mrope_positions(c, mp.ids, grids, mp.pos, err)) return false;
    mp.D = D;
    mp.tokens = tok;
    mp.row.assign(mp.ids.size(), -1);
    size_t total = 0;
    for (int t : tok) total += static_cast<size_t>(t);
    mp.emb.resize(total * static_cast<size_t>(D));
    std::vector<float> e;   // reused across pictures to avoid repeated heap allocations
    size_t at = 0, k = 0;
    for (size_t i = 0; i < mp.ids.size();) {
        if (mp.ids[i] != c.image_token) { ++i; continue; }
        if (k >= tok.size() || tok[k] < 0 || static_cast<size_t>(tok[k]) > mp.ids.size() - i) {
            err = "image placeholder run length mismatch";
            return false;
        }
        const int tk = tok[k];
        for (int j = 0; j < tk; ++j) mp.row[i + static_cast<size_t>(j)] = static_cast<int>(at + static_cast<size_t>(j));
        e.clear();
        double ms = 0;
        if (!o.ref_dir.empty()) {
            const size_t slash = o.images[k].find_last_of('/');
            std::string stem = o.images[k].substr(slash == std::string::npos ? 0 : slash + 1);
            const size_t dot = stem.find_last_of('.');
            if (dot != std::string::npos) stem.resize(dot);
            std::ifstream rf(o.ref_dir + "/" + stem + ".out.f32", std::ios::binary);
            e.resize(static_cast<size_t>(tk) * static_cast<size_t>(D));
            if (!rf || !rf.read(reinterpret_cast<char*>(e.data()), static_cast<std::streamsize>(e.size() * sizeof(float)))) {
                err = "cannot read the reference embeddings " + o.ref_dir + "/" + stem + ".out.f32";
                return false;
            }
        } else if (!vr.encode(ims[k], e, err, &ms)) return false;
        const size_t expect_n = static_cast<size_t>(tk) * static_cast<size_t>(D);
        if (e.size() != expect_n) { err = "encoder returned " + std::to_string(e.size() / static_cast<size_t>(D)) + " rows, expected " + std::to_string(tk); return false; }
        for (size_t j = 0; j < expect_n; ++j)
            if (__builtin_expect(!std::isfinite(e[j]), 0)) { err = "NaN / Inf in the picture embeddings of " + o.images[k]; return false; }
        std::memcpy(mp.emb.data() + at * static_cast<size_t>(D), e.data(), expect_n * sizeof(float));
        if (log) std::printf("picture %zu: %s -> %dx%d, %d embeddings, %s encoder %.0f ms\n", k + 1, o.images[k].c_str(), ims[k].w, ims[k].h, tk, vr.backend().c_str(), ms);
        at += static_cast<size_t>(tk);
        i += static_cast<size_t>(tk);
        ++k;
    }
    return true;
}

// prefill mp.ids in chunks through forward_mm; the logits of the last token go to `last`; afterwards the rope delta of the following text is set on the engine
// on_chunk(done, total) after every chunk (false: stop here, *cancelled = true and the rope delta stays unset); the engine state is then the partial prompt
inline bool prefill_mm(Ling32Engine& E, int chunk, const MmPrompt& mp, std::vector<float>* last, std::string& err, const std::function<bool(int, int)>& on_chunk = nullptr, bool* cancelled = nullptr) {
    const int D = mp.D, V = E.model().cfg.V, n_all = static_cast<int>(mp.ids.size());
    if (chunk <= 0 || D <= 0 || V <= 0) { err = "prefill_mm: invalid chunk, embedding width, or vocab size"; return false; }
    const size_t max_n = static_cast<size_t>(std::min(chunk, std::max(n_all, 1)));
    std::vector<float> emb;
    std::vector<uint8_t> flag;
    std::vector<int> mpos;
    std::vector<float> lg;   // reused across chunks (only populated on is_last)
    emb.reserve(max_n * static_cast<size_t>(D));
    flag.reserve(max_n);
    mpos.reserve(max_n * 3);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
    for (int t0 = 0; t0 < n_all; t0 += chunk) {
        const int n = std::min(chunk, n_all - t0);
        const size_t nu = static_cast<size_t>(n);
        // embed_override only reads emb[i] where flag[i] != 0; skip full zero-fill per chunk.
        emb.resize(nu * static_cast<size_t>(D));
        flag.resize(nu);
        std::memset(flag.data(), 0, nu);
        mpos.resize(nu * 3);
        bool any = false;
        const int* p0 = mp.pos.p[0].data() + t0;
        const int* p1 = mp.pos.p[1].data() + t0;
        const int* p2 = mp.pos.p[2].data() + t0;
        for (int i = 0; i < n; ++i) {
            const int r = mp.row[static_cast<size_t>(t0 + i)];
            if (r >= 0) {
                std::memcpy(emb.data() + static_cast<size_t>(i) * static_cast<size_t>(D),
                            mp.emb.data() + static_cast<size_t>(r) * static_cast<size_t>(D), row_bytes);
                flag[static_cast<size_t>(i)] = 1;
                any = true;
            }
            int* mp_dst = mpos.data() + static_cast<size_t>(i) * 3;
            mp_dst[0] = p0[i];
            mp_dst[1] = p1[i];
            mp_dst[2] = p2[i];
        }
        Ling32Engine::MmChunk mm;
        mm.mpos = mpos.data();
        if (any) { mm.embeds = emb.data(); mm.is_embed = flag.data(); }
        const bool is_last = t0 + n >= n_all;
        if (!E.forward_mm(mp.ids.data() + t0, n, is_last ? 1 : 0, is_last ? &lg : nullptr, mm, err)) return false;
        if (is_last && last) {
            if (lg.size() < static_cast<size_t>(V)) { err = "prefill_mm: short logits buffer"; return false; }
            last->assign(lg.end() - V, lg.end());
        }
        if (on_chunk && !on_chunk(t0 + n, n_all) && !is_last) {
            if (cancelled) *cancelled = true;
            return true;
        }
    }
    E.set_rope_delta(mp.pos.delta);
    return true;
}

// Batch of picture prompts in ONE engine process (the model is loaded once).  One line per run:  tag;ids_file;backend;image[,image...];gen
//   backend: cpu | gpu | none (text only); ids_file: comma separated token ids (one <|image_pad|> per picture, or the full runs); greedy decoding, stops on 156895 / 156892.
// Prints  RUN <tag> ... GEN: ids  lines.  A GPU encoder object lives for the whole batch (like in a server), so its idle unload can happen between runs.
inline int run_mm_batch(Ling32Engine& E, const std::string& batch_file, const VisionRunOpts& base, int chunk, int D, std::string& err) {
    std::ifstream bf(batch_file);
    if (!bf) { err = "cannot open " + batch_file; return 1; }
    const int V = E.model().cfg.V;
    if (chunk <= 0 || V <= 0 || D <= 0) { err = "run_mm_batch: invalid chunk, vocab, or embedding width"; return 1; }
    std::string line;
    std::unique_ptr<VisionRun> gpu_run;
    std::vector<float> lg;
    std::vector<float> last;
    std::vector<int> out;
    std::vector<float> margin;
    while (std::getline(bf, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        f.reserve(8);
        std::stringstream ls(line);
        for (std::string t; std::getline(ls, t, ';');) f.push_back(std::move(t));
        if (f.size() < 5) { err = "bad batch line: " + line; return 1; }
        const std::string& tag = f[0];
        VisionRunOpts vo = base;
        vo.backend = f[2];
        if (vo.backend.rfind("ref:", 0) == 0) { vo.ref_dir = vo.backend.substr(4); vo.backend = "cpu"; }   // backend "ref:DIR": reference embeddings from DIR (the CPU object only supplies the config)
        vo.images.clear();
        for (std::stringstream is(f[3]); is.good();) { std::string t; std::getline(is, t, ','); if (!t.empty()) vo.images.push_back(std::move(t)); }
        const int gen = std::atoi(f[4].c_str());
        std::vector<int> ids;
        {
            std::ifstream idf(f[1]);
            std::string t;
            while (std::getline(idf, t, ',')) ids.push_back(std::atoi(t.c_str()));
        }
        if (ids.empty()) { err = "no ids in " + f[1]; return 1; }
        E.reset();
        const auto t0 = std::chrono::steady_clock::now();
        last.clear();
        MmPrompt mp;
        double t_vis = 0;
        if (vo.backend == "none") {
            mp.ids = ids;
            for (size_t t = 0; t < ids.size(); t += static_cast<size_t>(chunk)) {
                const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(chunk), ids.size() - t));
                const bool is_last = t + static_cast<size_t>(n) >= ids.size();
                if (!E.forward(ids.data() + t, n, is_last ? 1 : 0, is_last ? &lg : nullptr, err)) return 1;
                if (is_last) {
                    if (lg.size() < static_cast<size_t>(V)) { err = "run_mm_batch: short logits buffer"; return 1; }
                    last.assign(lg.end() - V, lg.end());
                }
            }
        } else {
            // the CPU encoder object is cheap to recreate (the host weights are read once per run: 0.6 s); the GPU one is kept so that its idle clock runs across the runs
            std::unique_ptr<VisionRun> cpu_run;
            VisionRun* vr = nullptr;
            if (vo.backend == "gpu") {
                if (!gpu_run) { gpu_run.reset(new VisionRun(vo)); if (!gpu_run->init(err)) return 1; }
                vr = gpu_run.get();
            } else {
                cpu_run.reset(new VisionRun(vo));
                if (!cpu_run->init(err)) return 1;
                vr = cpu_run.get();
            }
            if (!build_mm_prompt(*vr, vo, ids, D, mp, err, false)) return 1;
            if (f.size() >= 6 && std::atof(f[5].c_str()) > 0) {
                // test knob: relative noise on every picture embedding value (seed in field 7); shows how far the greedy text moves for a perturbation of the size of the encoders' difference
                const float eps = static_cast<float>(std::atof(f[5].c_str()));
                uint64_t s = f.size() >= 7 ? std::strtoull(f[6].c_str(), nullptr, 10) * 2654435761ull + 12345ull : 12345ull;
                for (float& v : mp.emb) {
                    s = s * 6364136223846793005ull + 1442695040888963407ull;
                    v *= 1.0f + eps * (static_cast<float>(s >> 40) / 8388608.0f - 1.0f);
                }
            }
            t_vis = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("RUN %s: %zu pictures, encoder %s, %zu prompt tokens, pictures ready in %.2f s\n", tag.c_str(), vo.images.size(), vr->backend().c_str(), mp.ids.size(), t_vis);
            if (!prefill_mm(E, chunk, mp, &last, err)) return 1;
        }
        const double t_pre = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.clear();
        margin.clear();
        if (gen > 0) {
            out.reserve(static_cast<size_t>(gen));
            margin.reserve(static_cast<size_t>(gen));
        }
        const auto td = std::chrono::steady_clock::now();
        for (int i = 0; i < gen; ++i) {
            if (last.size() < static_cast<size_t>(V)) { err = "run_mm_batch: missing logits row"; return 1; }
            // Single-pass top-1 + top-2 scan over V logits (halves host memory traffic per generated token).
            int next = 0;
            float best = -INFINITY, second = -INFINITY;
            const float* lp = last.data();
            for (int v = 0; v < V; ++v) {
                const float val = lp[v];
                if (val > best) {
                    second = best;
                    best = val;
                    next = v;
                } else if (val > second) {
                    second = val;
                }
            }
            margin.push_back(best - second);
            out.push_back(next);
            if (next == 156895 || next == 156892) break;
            if (!E.forward(&next, 1, 1, &last, err)) return 1;
        }
        const double t_gen = std::chrono::duration<double>(std::chrono::steady_clock::now() - td).count();
        bool bad = false;
        for (float v : last) {
            if (__builtin_expect(!std::isfinite(v), 0)) { bad = true; break; }
        }
        std::printf("RUN %s: prompt %zu tokens, ready+prefill %.2f s, generated %zu tokens in %.2f s (%.1f tok/s)%s\nGEN %s:", tag.c_str(), mp.ids.size(), t_pre, out.size(), t_gen, out.size() / std::max(1e-9, t_gen),
                    bad ? "  NaN/Inf IN LOGITS" : "", tag.c_str());
        for (int t : out) std::printf(" %d", t);
        std::printf("\nMARGIN %s:", tag.c_str());
        for (float m : margin) std::printf(" %.4f", m);
        std::printf("\n");
        std::fflush(stdout);
    }
    if (gpu_run) {   // memory behaviour of the GPU encoder after the last picture: the idle unload
        size_t f0 = 0, t0m = 0, f1 = 0;
        cudaMemGetInfo(&f0, &t0m);
        std::printf("VISION GPU encoder: %s, %.0f MiB held by it, device free %.0f MiB; waiting for the idle unload (%.0f s configured)\n", gpu_run->gpu()->loaded() ? "loaded" : "unloaded",
                    gpu_run->gpu()->device_bytes() / 1048576.0, f0 / 1048576.0, base.idle_s);
        const auto th = std::chrono::steady_clock::now();
        while (gpu_run->gpu()->loaded() && std::chrono::duration<double>(std::chrono::steady_clock::now() - th).count() < base.idle_s + 30) std::this_thread::sleep_for(std::chrono::milliseconds(500));
        cudaMemGetInfo(&f1, &t0m);
        std::printf("VISION GPU encoder: %s after %.1f s idle (unload count %d), device free %.0f MiB (%+.0f MiB)\n", gpu_run->gpu()->loaded() ? "STILL LOADED" : "unloaded",
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - th).count(), gpu_run->gpu()->unload_count(), f1 / 1048576.0, (static_cast<double>(f1) - static_cast<double>(f0)) / 1048576.0);
    }
    return 0;
}

}  // namespace strata::ling32
